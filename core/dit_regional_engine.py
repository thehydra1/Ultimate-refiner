"""
DiT Regional Attention & Isolation Engine for Hydra's Refiner Nodes (`Ultimate Refiner`).

Supports all major Flow-Matching DiT families via automatic architecture dispatch:
1. Cross-Attention DiTs (`Anima` / `MiniTrainDIT` / `Cosmos Predict2`, `Wan`):
   - Runs `Anima`'s `LLMAdapter` (`preprocess_text_embeds`) once per region (cached).
   - Single-Q / Batched-KV `cross_attn` coupling with exact partition-of-unity feathered
     spatial weighting, cutout occlusion, smooth cosine step-window release, and optional
     per-region negative prompts.
   - Early-step `self_attn` cross-region anti-bleed isolation (`Region A <-> Region B`)
     preserving `attn1_patch` (Attention Focus / PAG) and `DiT FreeU` forward hooks.
2. Joint-Attention / MMDiT & Single-Stream DiTs (`Flux 1`, `Flux 2`, `Krea 2`,
   `Ideogram 4`, `Qwen-Image`, `Lumina 2` / `NextDiT`):
   - Concatenates `[Base/Global, Region 1, ..., Region K]` prompt embeddings into one
     single forward pass (1x speed; works on both CFG > 1 and distilled CFG = 1.0 models).
   - Injects a continuous feathered additive float `attn_mask` `[1, 1, L_total, L_total]`:
       * Text -> Text: block-diagonal isolation so region prompts never cross-contaminate.
       * Image -> Text: exact soft `log(w)` feathered weighting with smooth release to Global.
       * Text -> Image: region-scoped visual readback to prevent MMDiT text-stream bleed.
       * Image -> Image: optional early-step cross-region anti-bleed barrier.
   - Isolates `Krea 2`'s `TextFusionTransformer` (`txtfusion`) via block-diagonal text masking.
3. Universal Masked Conditioning Fallback:
   - Any unrecognized DiT automatically uses ComfyUI native masked conditioning with smooth
     step windows and complementary base masks.
4. Per-Region LoRAs (4D & 5D Latent Safe):
   - Uses ComfyUI native `HookGroup` with properly dimensioned masks (`[1, 1, H, W]` for 5D
     `[B, C, T, H, W]` latents and `[1, H, W]` for 4D `[B, C, H, W]` latents).
"""

from __future__ import annotations

import copy
import logging
import math
import weakref
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .detail_daemon import estimate_step_progress_from_sigma
from .patchers import (
    _attach_diffusion_model_wrapper,
    _compute_wrapper_step_state,
    _find_transformer_options,
    _get_model_sigma_bounds,
)
from .regional_engine import (
    _combine_prompt_parts,
    _compute_context_fingerprint,
    _extract_crossattn_tensor,
    _is_hooked_lora_pass,
    _pad_context_to_len,
    _run_attention,
    build_region_lora_hooks_and_clip,
    encode_prompt_with_clip,
    evaluate_region_gate,
    infer_spatial_hw,
)
from .moss_layout import (
    build_moss_hires_global_caption,
    compile_studio_state_to_moss_prompt,
    parse_and_repair_llm_moss_output,
)
from .regional_syntax import (
    INHERITANCE_MODES,
    compose_region_masks,
    compute_normalized_attention_weights,
    filter_active_regions,
)


DIT_LATENT_TYPES = [
    "Auto (Detect From Model)",
    "DiT 16ch 5D (Anima / Qwen / Krea 2 / Wan)",
    "DiT 16ch 4D (Flux 1 / SD3.5 / Lumina)",
    "DiT 128ch 4D (Flux 2 / Ideogram 4 / Kromoss / MOSS-Image)",
]

_MASK_BLOCK_VAL = -10000.0


# ---------------------------------------------------------------------------
# Architecture & Latent Shape Auto-Detection
# ---------------------------------------------------------------------------

def detect_dit_regional_backend(model) -> Tuple[str, str]:
    """
    Auto-detects the optimal DiT regional attention backend for `model`.
    Returns `(backend_kind, arch_tag)`:
      - `("moss_native_bbox", "moss_image")` — MOSS-Image / Kromoss (Native JSON BBox)
      - `("cross_attn_predict2", "anima")` — Anima / MiniTrainDIT / Cosmos Predict2
      - `("cross_attn_wan", "wan")` — Wan 2.1 / 2.2
      - `("joint_flux", "flux")` — Flux 1 / Flux 2 Klein / Chroma
      - `("joint_krea2", "krea2")` — Krea 2 RAW / Turbo
      - `("joint_ideogram4", "ideogram4")` — Ideogram 4 FP8
      - `("joint_qwen", "qwen_image")` — Qwen-Image / Qwen-Image 2.1 / MageFlow
      - `("joint_lumina", "lumina2")` — Lumina 2 / Z-Image / NextDiT
      - `("masked_fallback", "generic_dit")` — Universal ComfyUI masked fallback
    """
    inner = getattr(model, "model", None)
    dm = getattr(inner, "diffusion_model", None)
    if dm is None:
        return "masked_fallback", "generic_dit"

    dm_name = dm.__class__.__name__.lower()

    # 0. Native BBox DiTs: MOSS-Image / Kromoss
    if "moss" in dm_name or (
        hasattr(dm, "video_embedder")
        and hasattr(dm, "shared_block_modulation")
        and hasattr(dm, "layers")
    ):
        return "moss_native_bbox", "moss_image"

    # 1. Cross-Attention DiTs: Anima / MiniTrainDIT / Cosmos Predict2
    blocks = getattr(dm, "blocks", None)
    if blocks is not None and len(blocks) > 0:
        b0 = blocks[0]
        if hasattr(b0, "cross_attn") and hasattr(b0, "self_attn"):
            ca = getattr(b0, "cross_attn", None)
            if ca is not None and hasattr(ca, "q_proj") and hasattr(ca, "k_proj") and hasattr(ca, "v_proj"):
                tag = "anima" if ("anima" in dm_name or hasattr(dm, "llm_adapter")) else "cosmos"
                return "cross_attn_predict2", tag
            if ca is not None and hasattr(ca, "q") and hasattr(ca, "k") and hasattr(ca, "v"):
                return "cross_attn_wan", "wan"

    # 2. Joint-Attention: Krea 2 (`SingleStreamDiT` with `txtfusion` + `blocks`)
    if hasattr(dm, "txtfusion") and blocks is not None and len(blocks) > 0:
        return "joint_krea2", "krea2"

    # 3. Joint-Attention: Flux 1 / Flux 2 / Chroma (`double_blocks` + `single_blocks`)
    if hasattr(dm, "double_blocks") and hasattr(dm, "single_blocks"):
        return "joint_flux", "flux"

    # 4. Ideogram 4 (`layers` + `llm_cond_proj`):
    #    Ideogram 4's packed Qwen3-VL sequence rejects concatenated multi-header prompts via its
    #    internal safety-screen fallback; route cleanly through native per-region masked velocity
    #    blending (`masked_fallback`) so each region runs a 100% native Qwen3-VL sequence!
    if "ideogram" in dm_name or (hasattr(dm, "layers") and hasattr(dm, "llm_cond_proj")):
        return "masked_fallback", "ideogram4"

    # 5. Joint-Attention: Qwen-Image (`transformer_blocks` + `txt_in`)
    tblocks = getattr(dm, "transformer_blocks", None)
    if tblocks is not None and len(tblocks) > 0 and hasattr(tblocks[0], "attn") and hasattr(dm, "txt_in"):
        return "joint_qwen", "qwen_image"

    # 6. Joint-Attention: Lumina 2 / NextDiT (`layers` + `cap_embedder`)
    if hasattr(dm, "layers") and hasattr(dm, "cap_embedder"):
        return "joint_lumina", "lumina2"

    return "masked_fallback", "generic_dit"


def resolve_dit_latent_spec(
    model,
    latent_type: str = "Auto (Detect From Model)",
) -> Tuple[int, int, bool]:
    """
    Returns `(latent_channels, spatial_downscale, is_5d)` for empty latent allocation
    and 4D/5D Hook-LoRA mask shaping.
    """
    lt = str(latent_type or "Auto (Detect From Model)")
    if "128ch" in lt or "Flux 2" in lt or "Ideogram" in lt or "Kromoss" in lt or "MOSS" in lt:
        return 128, 16, False
    if "16ch 5D" in lt:
        return 16, 8, True
    if "16ch 4D" in lt:
        return 16, 8, False

    # Auto-detect from ComfyUI `model.model.latent_format`
    inner = getattr(model, "model", None)
    lf = getattr(inner, "latent_format", None)
    if lf is not None:
        ch = int(getattr(lf, "latent_channels", 16))
        down = int(getattr(lf, "spacial_downscale_ratio", 8))
        dims = int(getattr(lf, "latent_dimensions", 2))
        return ch, down, (dims == 3)

    dm = getattr(inner, "diffusion_model", None)
    dm_name = dm.__class__.__name__.lower() if dm is not None else ""
    if "ideogram" in dm_name or "moss" in dm_name or (
        dm is not None and hasattr(dm, "video_embedder") and hasattr(dm, "shared_block_modulation")
    ):
        return 128, 16, False
    if any(k in dm_name for k in ("anima", "cosmos", "predict2", "wan", "qwen", "krea")):
        return 16, 8, True
    return 16, 8, False


def _attach_mask_and_hooks_to_cond_nd(
    conditioning: List[List[Any]],
    mask_2d: torch.Tensor,
    strength: float,
    start_step: float,
    end_step: float,
    hooks: Any = None,
    is_5d_latent: bool = False,
) -> List[List[Any]]:
    """
    Applies ComfyUI native `mask`, `mask_strength`, `start_percent`, `end_percent`,
    and optional `HookGroup` onto a CONDITIONING list, properly dimensioned for BOTH
    4D (`[1, H, W]`) and 5D (`[1, 1, H, W]`) DiT latents so `samplers.py` never
    hits a broadcast mismatch on 5D models (Anima / Qwen / Krea 2 / Wan).
    """
    if mask_2d.ndim == 2:
        m = mask_2d.unsqueeze(0).unsqueeze(0) if is_5d_latent else mask_2d.unsqueeze(0)
    elif mask_2d.ndim == 3 and is_5d_latent:
        m = mask_2d.unsqueeze(1)
    else:
        m = mask_2d

    values: Dict[str, Any] = {
        "mask": m,
        "mask_strength": float(strength),
        "set_area_to_bounds": False,
        "start_percent": float(max(0.0, min(1.0, start_step))),
        "end_percent": float(max(0.0, min(1.0, end_step))),
    }

    try:
        import node_helpers
        out = node_helpers.conditioning_set_values(conditioning, values)
    except Exception:
        out = []
        for entry in conditioning:
            d = copy.copy(entry[1]) if len(entry) > 1 and isinstance(entry[1], dict) else {}
            d.update(values)
            out.append([entry[0], d])

    if hooks is not None:
        try:
            import comfy.hooks
            out = comfy.hooks.set_hooks_for_conditioning(out, hooks)
        except Exception:
            for entry in out:
                if len(entry) > 1 and isinstance(entry[1], dict):
                    entry[1]["hooks"] = hooks
    return out


# ---------------------------------------------------------------------------
# Joint-Attention Continuous Feathered Mask Builder (1-Pass MMDiT / Single-Stream)
# ---------------------------------------------------------------------------

def build_joint_regional_attention_bias(
    token_spans: List[Tuple[int, int]],
    total_txt_len: int,
    base_alpha: torch.Tensor,
    reg_alphas: torch.Tensor,
    active_region_masks: torch.Tensor,
    active_gates: List[float],
    anti_bleed_eff: float = 0.0,
    txt_padding_mask: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Builds a continuous additive float attention bias `[1, 1, L_total, L_total]`
    for packed `[txt_0, txt_1, ..., txt_K, img_0, ..., img_{L_img-1}]` sequences:
      - Text -> Text: block-diagonal (`0.0` within each segment, `_MASK_BLOCK_VAL` across segments).
      - Image -> Text: exact soft `log(w)` feathered weight (`w = base_alpha` for Global/Base,
        `w = reg_alphas[r]` for Region `r`), smoothly releasing to 100% Global as regions end.
      - Text -> Image: Global reads full image (`0.0`); Region `r` reads only patches where
        `reg_alphas[r]` or `active_region_masks[r]` is active (prevents MMDiT text-stream bleed).
      - Image -> Image: `0.0` everywhere except cross-region pairs (`Region A <-> Region B`)
        dampened by `-anti_bleed_eff * 10.0 * cross`.
      - Padding columns (where `txt_padding_mask == 0`) are hard-masked to `_MASK_BLOCK_VAL`.
    """
    device = base_alpha.device
    l_txt = int(total_txt_len)
    l_img = int(base_alpha.shape[0])
    l_tot = l_txt + l_img

    bias = torch.full((l_tot, l_tot), _MASK_BLOCK_VAL, device=device, dtype=torch.float32)

    # 1. Text -> Text: strictly block-diagonal per prompt segment
    for s_lo, s_hi in token_spans:
        if s_hi > s_lo:
            bias[s_lo:s_hi, s_lo:s_hi] = 0.0

    # 2. Image -> Text (rows = image tokens, cols = text segments)
    #    and Text -> Image (rows = text segments, cols = image tokens)
    if len(token_spans) >= 1:
        b_lo, b_hi = token_spans[0]
        if b_hi > b_lo:
            w_b = base_alpha.clamp(0.0, 1.0)
            b_log = torch.where(
                w_b > 1e-4,
                torch.log(w_b.clamp(min=1e-4)).clamp(min=-12.0, max=0.0),
                torch.full_like(w_b, _MASK_BLOCK_VAL),
            )
            bias[l_txt:, b_lo:b_hi] = b_log.unsqueeze(1)
            # Global/Base text can observe the full canvas for scene-wide coherence
            bias[b_lo:b_hi, l_txt:] = 0.0

    num_reg_spans = min(len(token_spans) - 1, int(reg_alphas.shape[0]))
    for r_i in range(num_reg_spans):
        r_lo, r_hi = token_spans[r_i + 1]
        if r_hi <= r_lo:
            continue
        w_r = reg_alphas[r_i].clamp(0.0, 1.0)
        r_log = torch.where(
            w_r > 1e-4,
            torch.log(w_r.clamp(min=1e-4)).clamp(min=-12.0, max=0.0),
            torch.full_like(w_r, _MASK_BLOCK_VAL),
        )
        # Image -> Region r text: soft feathered weight
        bias[l_txt:, r_lo:r_hi] = r_log.unsqueeze(1)

        # Region r text -> Image: attend strictly to Region r's patches (avoiding all-masked NaN rows!)
        if float(w_r.max().item()) > 1e-4:
            ti_bias = torch.where(
                w_r > 0.03,
                torch.log(w_r.clamp(min=0.03)).clamp(min=-6.0, max=0.0),
                torch.full_like(w_r, _MASK_BLOCK_VAL),
            )
            bias[r_lo:r_hi, l_txt:] = ti_bias.unsqueeze(0)
        else:
            # Region fully released: keep text rows finite via self-attention (already 0.0 on diag)
            pass

    # 3. Image -> Image: open globally, minus cross-region anti-bleed penalty during early steps
    bias[l_txt:, l_txt:] = 0.0
    if anti_bleed_eff > 1e-4 and active_region_masks.shape[0] >= 2:
        gates_t = torch.tensor(active_gates[: active_region_masks.shape[0]], device=device, dtype=torch.float32).unsqueeze(1)
        R = (active_region_masks * gates_t).clamp(0.0, 1.0)
        r_sum = R.sum(dim=0, keepdim=True).clamp(min=1.0)
        R = R / r_sum
        cov = R.sum(dim=0)
        cross = (torch.outer(cov, cov) - (R.t() @ R)).clamp(0.0, 1.0)
        bias[l_txt:, l_txt:] = -float(anti_bleed_eff) * 10.0 * cross

    # 4. Respect any original padding tokens in concatenated text segments
    if txt_padding_mask is not None:
        pad_vec = txt_padding_mask.reshape(-1)[:l_txt].to(device=device)
        is_pad = pad_vec <= 0.5
        if bool(is_pad.any()):
            pad_idx = torch.nonzero(is_pad, as_tuple=False).squeeze(-1)
            bias[:, pad_idx] = _MASK_BLOCK_VAL
            # Keep self-diagonal 0.0 on padded text rows so softmax never divides 0/0 -> NaN
            bias[pad_idx, pad_idx] = 0.0

    return bias.to(dtype=dtype).unsqueeze(0).unsqueeze(0)


# ---------------------------------------------------------------------------
# DiT Regional Execution Plan Builder
# ---------------------------------------------------------------------------

def _concatenate_joint_conditionings(
    cond_list: List[List[List[Any]]],
) -> Tuple[List[List[Any]], List[Tuple[int, int]], Optional[torch.Tensor]]:
    """
    Concatenates a list of ComfyUI `CONDITIONING` objects `[base, reg_1, ..., reg_K]`
    along the token sequence dimension (`dim=1`) for 1-Pass Joint-Attention DiTs.
    Preserves `pooled_output` / `guidance` from `cond_list[0]` and concatenates
    `attention_mask` when present on any segment.
    Returns `(merged_conditioning, token_spans, concat_padding_mask_1d_or_None)`.
    """
    tensors: List[torch.Tensor] = []
    spans: List[Tuple[int, int]] = []
    any_attn_mask = False
    raw_masks: List[Optional[torch.Tensor]] = []
    cursor = 0

    for cond in cond_list:
        t = _extract_crossattn_tensor(cond)  # [1, L, D]
        l_seg = int(t.shape[1])
        tensors.append(t)
        spans.append((cursor, cursor + l_seg))
        cursor += l_seg

        d = cond[0][1] if (cond and len(cond[0]) > 1 and isinstance(cond[0][1], dict)) else {}
        am = d.get("attention_mask", None)
        if isinstance(am, torch.Tensor):
            any_attn_mask = True
            raw_masks.append(am)
        else:
            raw_masks.append(None)

    cat_tensor = torch.cat(tensors, dim=1)
    base_meta = copy.copy(cond_list[0][0][1]) if (cond_list and cond_list[0] and len(cond_list[0][0]) > 1 and isinstance(cond_list[0][0][1], dict)) else {}

    concat_pad_mask: Optional[torch.Tensor] = None
    if any_attn_mask:
        ref_am = next(m for m in raw_masks if m is not None)
        am_parts: List[torch.Tensor] = []
        for idx, am in enumerate(raw_masks):
            l_seg = spans[idx][1] - spans[idx][0]
            if am is None:
                am_parts.append(torch.ones((1, l_seg), dtype=ref_am.dtype, device=ref_am.device))
            else:
                am_2d = am.unsqueeze(0) if am.ndim == 1 else am[:1]
                if am_2d.shape[1] < l_seg:
                    pad_m = torch.ones((1, l_seg - am_2d.shape[1]), dtype=am_2d.dtype, device=am_2d.device)
                    am_2d = torch.cat([am_2d, pad_m], dim=1)
                elif am_2d.shape[1] > l_seg:
                    am_2d = am_2d[:, :l_seg]
                am_parts.append(am_2d.to(dtype=ref_am.dtype, device=ref_am.device))
        merged_am = torch.cat(am_parts, dim=1)
        base_meta["attention_mask"] = merged_am
        concat_pad_mask = merged_am[0].detach().cpu().float()
        if "num_tokens" in base_meta:
            base_meta["num_tokens"] = max(1, int(merged_am.sum().item()))

    return [[cat_tensor, base_meta]], spans, concat_pad_mask


def build_dit_regional_execution_plan(
    model,
    clip,
    studio_state: Dict[str, Any],
    external_bindings: Optional[Dict[Any, Dict[str, Any]]] = None,
    work_height: int = 256,
    work_width: int = 256,
    latent_type: str = "Auto (Detect From Model)",
    lora_loader_fn: Optional[Callable] = None,
    hook_builder_fn: Optional[Callable] = None,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
    layout_json_override: str = "",
) -> Dict[str, Any]:
    """
    Compiles the Studio state + optional `Regional Binder` overrides into a DiT-specific
    regional execution plan supporting MOSS-Image/Kromoss Native BBox, Cross-Attention DiTs,
    1-Pass Joint-Attention DiTs, and Universal Masked Fallback, with 4D/5D-safe Hook-LoRA
    conditioning assembly.
    """
    backend_kind, arch_tag = detect_dit_regional_backend(model)
    latent_ch, latent_down, is_5d = resolve_dit_latent_spec(model, latent_type)

    bindings = external_bindings or {}
    inheritance_mode = studio_state.get("inheritance_mode", INHERITANCE_MODES[0])
    global_pos = studio_state.get("global_positive", "")
    global_neg = studio_state.get("global_negative", "")
    base_bg = studio_state.get("base_background_prompt", "")

    if inheritance_mode == "Global Prefix + Separate Base/BG" and base_bg.strip():
        base_pos_text = _combine_prompt_parts(global_pos, base_bg)
    else:
        base_pos_text = global_pos

    all_regions = studio_state.get("regions") or []
    active_pairs = filter_active_regions(all_regions)
    active_regions = [r for _, r in active_pairs]

    ext_masks_by_active: Dict[int, torch.Tensor] = {}
    for active_i, (orig_i, reg) in enumerate(active_pairs):
        b = bindings.get(orig_i) or bindings.get(reg.get("name"))
        if b and b.get("mask") is not None:
            ext_masks_by_active[active_i] = b["mask"]

    composed_masks = compose_region_masks(
        active_regions,
        height=work_height,
        width=work_width,
        external_masks=ext_masks_by_active,
        apply_feather=True,
    )

    moss_mode = str(studio_state.get("moss_mode") or "auto").strip().lower()
    if backend_kind == "moss_native_bbox" and moss_mode == "attention_masks":
        # Allow advanced users to force masked fallback instead of native JSON
        backend_kind = "masked_fallback"
    elif moss_mode in ("native_bbox", "single_prompt"):
        backend_kind = "moss_native_bbox"

    # =========================================================================
    # BACKEND 0: MOSS-Image / Kromoss Native BBox JSON (1-Pass + Optional Hook-LoRA)
    # =========================================================================
    if backend_kind == "moss_native_bbox":
        eff_w = int(target_width if target_width is not None else studio_state.get("width", 1024))
        eff_h = int(target_height if target_height is not None else studio_state.get("height", 1024))
        eff_w = max(16, (eff_w // 16) * 16)
        eff_h = max(16, (eff_h // 16) * 16)

        override_str = str(layout_json_override or "").strip()
        if override_str:
            compiled_prompt = override_str
            hires_caption = ""
            if override_str.startswith("{"):
                try:
                    import json as _json
                    parsed_ov = _json.loads(override_str)
                    if isinstance(parsed_ov, dict):
                        if parsed_ov.get("bbox_coord_space") == "abs_centralized":
                            compiled_prompt = _json.dumps(parsed_ov, ensure_ascii=False, separators=(",", ":"))
                            hires_caption = build_moss_hires_global_caption(parsed_ov)
                        else:
                            compiled_prompt, rep_draft, _ = parse_and_repair_llm_moss_output(
                                override_str, width=eff_w, height=eff_h
                            )
                            hires_caption = build_moss_hires_global_caption(rep_draft or studio_state)
                except Exception:
                    compiled_prompt, rep_draft, _ = parse_and_repair_llm_moss_output(
                        override_str, width=eff_w, height=eff_h
                    )
                    hires_caption = build_moss_hires_global_caption(rep_draft or override_str)
            if not hires_caption:
                hires_caption = build_moss_hires_global_caption(override_str) or base_pos_text
            if moss_mode == "single_prompt":
                compiled_prompt = hires_caption
        elif moss_mode == "single_prompt":
            # Single-prompt / no-split mode: emit clean coordinate-free prose directly (no BBox JSON)
            single_txt = build_moss_hires_global_caption(studio_state) or base_pos_text
            compiled_prompt = single_txt
            hires_caption = single_txt
        else:
            compiled_prompt, draft_dict = compile_studio_state_to_moss_prompt(
                studio_state,
                width=eff_w,
                height=eff_h,
                active_regions=active_regions,
                region_masks=composed_masks,
            )
            hires_caption = build_moss_hires_global_caption(draft_dict) or base_pos_text

        base_pos_cond = encode_prompt_with_clip(clip, compiled_prompt)
        base_neg_cond = encode_prompt_with_clip(clip, global_neg)
        hires_pos_cond = (
            list(base_pos_cond)
            if hires_caption.strip() == compiled_prompt.strip()
            else encode_prompt_with_clip(clip, hires_caption)
        )

        # Optional Hybrid Per-Region LoRA Hooks (only if regions actually attach LoRAs/hooks)
        hooked_conds: List[List[Any]] = []
        hooked_masks: List[torch.Tensor] = []
        hooked_end_steps: List[float] = []
        for active_i, (orig_i, reg) in enumerate(active_pairs):
            b = bindings.get(orig_i) or bindings.get(reg.get("name")) or {}
            region_hooks, reg_clip = build_region_lora_hooks_and_clip(
                clip=clip,
                region_loras=reg.get("loras"),
                existing_hooks=b.get("hooks", None),
                lora_loader_fn=lora_loader_fn,
                hook_builder_fn=hook_builder_fn,
            )
            if region_hooks is None:
                continue
            lora_str = float(b.get("lora_strength", reg.get("lora_strength", 1.0)))
            r_start = float(reg.get("start_step", 0.0))
            r_end = float(reg.get("end_step", 0.80))
            hook_cond_src = b.get("conditioning")
            if hook_cond_src is None:
                # Use the region's native JSON-aligned prose or encode the compiled prompt under reg_clip
                reg_txt = str(reg.get("positive") or "").strip()
                hook_cond_src = encode_prompt_with_clip(reg_clip, reg_txt or compiled_prompt)
            hooked_entry = _attach_mask_and_hooks_to_cond_nd(
                hook_cond_src,
                mask_2d=composed_masks[active_i],
                strength=lora_str,
                start_step=r_start,
                end_step=r_end,
                hooks=region_hooks,
                is_5d_latent=is_5d,
            )
            for _he in hooked_entry:
                if len(_he) > 1 and isinstance(_he[1], dict):
                    _he[1]["ur_regional_hook"] = True
            hooked_conds.extend(hooked_entry)
            hooked_masks.append(composed_masks[active_i])
            hooked_end_steps.append(r_end)

        if hooked_conds:
            hooked_union = torch.stack(hooked_masks, dim=0).max(dim=0).values.clamp(0.0, 1.0)
            base_w = float(max(0.0, min(1.0, studio_state.get("base_weight", 0.25))))
            comp_base_mask = ((1.0 - hooked_union) + hooked_union * base_w).clamp(0.0, 1.0)
            max_hook_end = max(hooked_end_steps) if hooked_end_steps else 1.0
            base_during = _attach_mask_and_hooks_to_cond_nd(
                base_pos_cond,
                mask_2d=comp_base_mask,
                strength=1.0,
                start_step=0.0,
                end_step=max_hook_end,
                hooks=None,
                is_5d_latent=is_5d,
            )
            final_positive = list(base_during)
            final_positive.extend(hooked_conds)
            if max_hook_end < 0.999:
                final_positive.extend(
                    _attach_mask_and_hooks_to_cond_nd(
                        base_pos_cond,
                        mask_2d=torch.ones_like(comp_base_mask),
                        strength=1.0,
                        start_step=max_hook_end,
                        end_step=1.0,
                        hooks=None,
                        is_5d_latent=is_5d,
                    )
                )
        else:
            final_positive = list(base_pos_cond)

        base_pos_fp = _compute_context_fingerprint(_extract_crossattn_tensor(base_pos_cond))
        return {
            "backend_kind": "moss_native_bbox",
            "arch_tag": arch_tag,
            "latent_channels": latent_ch,
            "latent_downscale": latent_down,
            "is_5d_latent": is_5d,
            "positive": final_positive,
            "negative": base_neg_cond,
            "hires_positive": hires_pos_cond,
            "compiled_prompt": compiled_prompt,
            "base_pos_cond": base_pos_cond,
            "pos_conds": [],
            "neg_conds": [],
            "active_regions": active_regions,
            "region_masks": composed_masks,
            "has_any_custom_negative": False,
            "base_pos_fingerprint": base_pos_fp,
            "hooked_fingerprints": [],
            "joint_token_spans": [],
            "joint_total_txt_len": 0,
            "joint_pad_mask": None,
        }

    base_pos_cond = encode_prompt_with_clip(clip, base_pos_text)
    base_neg_cond = encode_prompt_with_clip(clip, global_neg)

    pos_conds: List[List[List[Any]]] = []
    neg_conds: List[Optional[List[List[Any]]]] = []
    region_hooks_list: List[Any] = []
    hooked_conds: List[List[Any]] = []
    hooked_masks: List[torch.Tensor] = []
    hooked_end_steps: List[float] = []
    hooked_fingerprints: List[Tuple[int, torch.Tensor]] = []
    has_any_custom_negative = False

    for active_i, (orig_i, reg) in enumerate(active_pairs):
        b = bindings.get(orig_i) or bindings.get(reg.get("name")) or {}

        region_hooks, reg_clip = build_region_lora_hooks_and_clip(
            clip=clip,
            region_loras=reg.get("loras"),
            existing_hooks=b.get("hooks", None),
            lora_loader_fn=lora_loader_fn,
            hook_builder_fn=hook_builder_fn,
        )
        region_hooks_list.append(region_hooks)

        if b.get("conditioning") is not None:
            reg_pos_cond = b["conditioning"]
        else:
            reg_pos_txt = reg.get("positive", "")
            if inheritance_mode == "Pure Separate (Classic)":
                full_pos = reg_pos_txt.strip() if reg_pos_txt.strip() else base_pos_text
            else:
                full_pos = _combine_prompt_parts(global_pos, reg_pos_txt)
            reg_pos_cond = encode_prompt_with_clip(reg_clip, full_pos)

        pos_conds.append(reg_pos_cond)
        pos_tensor = _extract_crossattn_tensor(reg_pos_cond)

        if b.get("negative_conditioning") is not None:
            neg_conds.append(b["negative_conditioning"])
            has_any_custom_negative = True
        elif reg.get("negative", "").strip():
            full_neg = _combine_prompt_parts(global_neg, reg["negative"])
            neg_conds.append(encode_prompt_with_clip(reg_clip, full_neg))
            has_any_custom_negative = True
        else:
            neg_conds.append(None)

        if region_hooks is not None:
            lora_str = float(b.get("lora_strength", reg.get("lora_strength", 1.0)))
            r_start = float(reg.get("start_step", 0.0))
            r_end = float(reg.get("end_step", 0.80))
            hooked_entry = _attach_mask_and_hooks_to_cond_nd(
                reg_pos_cond,
                mask_2d=composed_masks[active_i],
                strength=lora_str,
                start_step=r_start,
                end_step=r_end,
                hooks=region_hooks,
                is_5d_latent=is_5d,
            )
            for _he in hooked_entry:
                if len(_he) > 1 and isinstance(_he[1], dict):
                    _he[1]["ur_regional_hook"] = True
            hooked_conds.extend(hooked_entry)
            hooked_masks.append(composed_masks[active_i])
            hooked_end_steps.append(r_end)
            hooked_fingerprints.append(_compute_context_fingerprint(pos_tensor))

    is_joint_backend = backend_kind.startswith("joint_")
    joint_token_spans: List[Tuple[int, int]] = []
    joint_total_txt_len = 0
    joint_pad_mask: Optional[torch.Tensor] = None

    if is_joint_backend and active_regions:
        # 1-Pass Joint Attention: pack [Base, Region 1, ..., Region K] along token sequence dim
        primary_pos_cond, joint_token_spans, joint_pad_mask = _concatenate_joint_conditionings(
            [base_pos_cond] + pos_conds
        )
        joint_total_txt_len = joint_token_spans[-1][1] if joint_token_spans else 0
    elif backend_kind == "masked_fallback" and active_regions:
        # Universal fallback: ComfyUI native masked conditioning per region + complementary base
        base_w = float(max(0.0, min(1.0, studio_state.get("base_weight", 0.25))))
        all_union = torch.stack(composed_masks, dim=0).max(dim=0).values.clamp(0.0, 1.0)
        comp_base = ((1.0 - all_union) + all_union * base_w).clamp(0.0, 1.0)
        max_end = max(float(r.get("end_step", 0.80)) for r in active_regions)

        primary_pos_cond = _attach_mask_and_hooks_to_cond_nd(
            base_pos_cond, comp_base, 1.0, 0.0, max_end, hooks=None, is_5d_latent=is_5d
        )
        for active_i, reg in enumerate(active_regions):
            primary_pos_cond.extend(
                _attach_mask_and_hooks_to_cond_nd(
                    pos_conds[active_i],
                    mask_2d=composed_masks[active_i],
                    strength=float(reg.get("weight", 1.0)),
                    start_step=float(reg.get("start_step", 0.0)),
                    end_step=float(reg.get("end_step", 0.80)),
                    hooks=region_hooks_list[active_i],
                    is_5d_latent=is_5d,
                )
            )
        if max_end < 0.999:
            primary_pos_cond.extend(
                _attach_mask_and_hooks_to_cond_nd(
                    base_pos_cond,
                    mask_2d=torch.ones_like(comp_base),
                    strength=1.0,
                    start_step=max_end,
                    end_step=1.0,
                    hooks=None,
                    is_5d_latent=is_5d,
                )
            )
    else:
        primary_pos_cond = list(base_pos_cond)

    # Assemble final positive CONDITIONING with optional Per-Region Hook-LoRA entries
    if hooked_conds and backend_kind != "masked_fallback":
        hooked_union = torch.stack(hooked_masks, dim=0).max(dim=0).values.clamp(0.0, 1.0)
        base_w = float(max(0.0, min(1.0, studio_state.get("base_weight", 0.25))))
        comp_base_mask = ((1.0 - hooked_union) + hooked_union * base_w).clamp(0.0, 1.0)
        max_hook_end = max(hooked_end_steps) if hooked_end_steps else 1.0

        base_during = _attach_mask_and_hooks_to_cond_nd(
            primary_pos_cond,
            mask_2d=comp_base_mask,
            strength=1.0,
            start_step=0.0,
            end_step=max_hook_end,
            hooks=None,
            is_5d_latent=is_5d,
        )
        final_positive = list(base_during)
        final_positive.extend(hooked_conds)
        if max_hook_end < 0.999:
            base_after = _attach_mask_and_hooks_to_cond_nd(
                base_pos_cond,
                mask_2d=torch.ones_like(comp_base_mask),
                strength=1.0,
                start_step=max_hook_end,
                end_step=1.0,
                hooks=None,
                is_5d_latent=is_5d,
            )
            final_positive.extend(base_after)
    else:
        final_positive = list(primary_pos_cond)

    base_pos_fp = _compute_context_fingerprint(_extract_crossattn_tensor(primary_pos_cond))

    return {
        "backend_kind": backend_kind,
        "arch_tag": arch_tag,
        "latent_channels": latent_ch,
        "latent_downscale": latent_down,
        "is_5d_latent": is_5d,
        "positive": final_positive,
        "negative": base_neg_cond,
        "hires_positive": list(base_pos_cond),
        "compiled_prompt": base_pos_text,
        "base_pos_cond": base_pos_cond,
        "pos_conds": pos_conds,
        "neg_conds": neg_conds,
        "active_regions": active_regions,
        "region_masks": composed_masks,
        "has_any_custom_negative": has_any_custom_negative,
        "base_pos_fingerprint": base_pos_fp,
        "hooked_fingerprints": hooked_fingerprints,
        "joint_token_spans": joint_token_spans,
        "joint_total_txt_len": joint_total_txt_len,
        "joint_pad_mask": joint_pad_mask,
    }


# ---------------------------------------------------------------------------
# DiT Regional Attention Patcher (Cross-Attention + Joint-Attention)
# ---------------------------------------------------------------------------

def _preprocess_single_anima_cond(dm, cond: List[List[Any]], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Runs `dm.preprocess_text_embeds(...)` (Anima `LLMAdapter`) once when `t5xxl_ids`
    is present on a region conditioning, mirroring `comfy/model_base.py:Anima.extra_conds`.
    """
    t = _extract_crossattn_tensor(cond)
    meta = cond[0][1] if (cond and len(cond[0]) > 1 and isinstance(cond[0][1], dict)) else {}
    t5_ids = meta.get("t5xxl_ids", None)
    if t5_ids is not None and hasattr(dm, "preprocess_text_embeds"):
        t5_w = meta.get("t5xxl_weights", None)
        if isinstance(t5_ids, torch.Tensor) and t5_ids.ndim == 1:
            t5_ids = t5_ids.unsqueeze(0)
        if isinstance(t5_w, torch.Tensor) and t5_w.ndim == 1:
            t5_w = t5_w.unsqueeze(0).unsqueeze(-1)
        with torch.no_grad():
            out = dm.preprocess_text_embeds(
                t.to(device=device, dtype=dtype),
                t5_ids.to(device=device),
                t5xxl_weights=t5_w.to(device=device, dtype=dtype) if isinstance(t5_w, torch.Tensor) else None,
            )
        return out
    return t.to(device=device, dtype=dtype)


def _merge_additive_masks(
    existing_mask: Optional[torch.Tensor],
    joint_bias: torch.Tensor,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    """Combines an optional model `attn_mask` (bool or float) with `joint_bias` `[B_or_1, 1, L, L]`."""
    jb = joint_bias.to(dtype=target_dtype)
    if existing_mask is None:
        return jb
    em = existing_mask
    if em.dtype == torch.bool:
        em_f = torch.zeros_like(em, dtype=target_dtype).masked_fill_(~em, _MASK_BLOCK_VAL)
    else:
        em_f = em.to(dtype=target_dtype)
    if em_f.ndim == 2:
        em_f = em_f.unsqueeze(0).unsqueeze(0)
    elif em_f.ndim == 3:
        em_f = em_f.unsqueeze(1)
    # Broadcast-safe addition (handles [B, 1, 1, L] or [B, 1, L, L])
    return (em_f + jb).clamp(min=_MASK_BLOCK_VAL, max=0.0)


def apply_dit_regional_attention_patch(
    model,
    plan: Dict[str, Any],
    studio_state: Dict[str, Any],
):
    """
    Clones `model` and attaches the appropriate DiT Regional Attention patch:
      - `cross_attn_predict2` / `cross_attn_wan`: 1-Pass Single-Q / Batched-KV `cross_attn`
        coupling + early-step `self_attn` anti-bleed (Anima / Cosmos / Wan).
      - `joint_*`: 1-Pass continuous feathered Joint-Attention masking (Flux / Flux 2 /
        Krea 2 / Ideogram 4 / Qwen-Image / Lumina 2).
      - `moss_native_bbox`: returns cloned model untouched (1-pass native JSON BBox).
      - `masked_fallback`: returns cloned model untouched (masks already live on `positive`).
    All temporary per-step module hooks live strictly inside `try/finally` so shared
    `diffusion_model` instances never leak stale hooks.
    """
    m = model.clone()
    active_regions: List[Dict[str, Any]] = plan["active_regions"]
    backend_kind: str = plan.get("backend_kind", "masked_fallback")
    if not active_regions or backend_kind in ("masked_fallback", "moss_native_bbox"):
        return m

    region_masks_list: List[torch.Tensor] = plan["region_masks"]
    masks_stack_cpu = torch.stack(region_masks_list, dim=0).float()  # [K, H, W]
    region_weights_cpu = torch.tensor(
        [float(r.get("weight", 1.0)) for r in active_regions], dtype=torch.float32
    )
    region_starts = [float(r.get("start_step", 0.0)) for r in active_regions]
    region_ends = [float(r.get("end_step", 0.80)) for r in active_regions]

    base_weight = float(studio_state.get("base_weight", 0.25))
    smooth_release_width = float(studio_state.get("smooth_release_width", 0.12))
    anti_bleed_strength = float(studio_state.get("anti_bleed_strength", 0.30))
    anti_bleed_end = float(studio_state.get("anti_bleed_end", 0.45))

    s_max, s_min = _get_model_sigma_bounds(m, is_flow_matching=True)

    resized_masks_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}

    def _get_resized_masks(h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (h, w, str(device))
        cached = resized_masks_cache.get(key)
        if cached is not None:
            return cached
        if len(resized_masks_cache) > 24:
            resized_masks_cache.clear()
        mode = "area" if (h <= masks_stack_cpu.shape[1] and w <= masks_stack_cpu.shape[2]) else "bilinear"
        kw = {} if mode == "area" else {"align_corners": False}
        res = F.interpolate(masks_stack_cpu.unsqueeze(1), size=(h, w), mode=mode, **kw)[:, 0]
        flat = res.reshape(res.shape[0], h * w).to(device=device, dtype=torch.float32)
        resized_masks_cache[key] = flat
        return flat

    def _get_active_gates(t_prog: float) -> List[float]:
        return [
            evaluate_region_gate(t_prog, region_starts[i], region_ends[i], smooth_release_width)
            for i in range(len(active_regions))
        ]

    # =========================================================================
    # BACKEND 1: Cross-Attention DiTs (Anima / MiniTrainDIT / Cosmos / Wan)
    # =========================================================================
    if backend_kind in ("cross_attn_predict2", "cross_attn_wan"):
        pos_conds_raw = plan["pos_conds"]
        neg_conds_raw = plan["neg_conds"]
        base_pos_raw = plan["base_pos_cond"]
        has_any_custom_neg = bool(plan["has_any_custom_negative"])
        hooked_fps_raw = plan["hooked_fingerprints"]

        # Preprocessed track cache keyed by (device, dtype)
        track_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
        ab_bias_cache: Dict[Tuple[int, int, int, str, str], torch.Tensor] = {}

        def _get_cross_tracks(dm, device: torch.device, dtype: torch.dtype) -> Dict[str, Any]:
            key = (str(device), str(dtype))
            cached = track_cache.get(key)
            if cached is not None:
                return cached
            if len(track_cache) > 4:
                track_cache.clear()
            base_emb = _preprocess_single_anima_cond(dm, base_pos_raw, device, dtype)
            pos_embs = [_preprocess_single_anima_cond(dm, c, device, dtype) for c in pos_conds_raw]
            neg_embs = [
                _preprocess_single_anima_cond(dm, c, device, dtype) if c is not None else None
                for c in neg_conds_raw
            ]
            # Recompute post-adapter fingerprints if Hook-LoRAs are present
            base_fp = _compute_context_fingerprint(base_emb)
            h_fps = []
            if hooked_fps_raw:
                for p_emb in pos_embs:
                    h_fps.append(_compute_context_fingerprint(p_emb))
            entry = {
                "pos": pos_embs,
                "neg": neg_embs,
                "base_fp": base_fp,
                "hooked_fps": h_fps if hooked_fps_raw else [],
            }
            track_cache[key] = entry
            return entry

        m_ref = weakref.ref(m)

        def _cross_attn_dit_wrapper(executor, *args, **kwargs):
            m_obj = m_ref()
            dm = getattr(executor, "class_obj", None) or (
                getattr(getattr(m_obj, "model", None), "diffusion_model", None) if m_obj is not None else None
            )
            if dm is None or len(args) < 2:
                return executor(*args, **kwargs)

            x_in = args[0]
            t_in = args[1]
            to = _find_transformer_options(args, kwargs)
            if to.get("_ur_in_tiled_upscaler", False) or to.get("_ur_fast_guidance_pass", False):
                return executor(*args, **kwargs)

            t_prog, is_partial, _ = _compute_wrapper_step_state(
                None, t_in, to, is_flow_matching=True, s_max=s_max, s_min=s_min
            )
            if is_partial:
                return executor(*args, **kwargs)

            gates = _get_active_gates(t_prog)
            active_indices = [i for i, g in enumerate(gates) if g > 1e-4]
            if not active_indices:
                return executor(*args, **kwargs)

            blocks = getattr(dm, "blocks", None)
            if not blocks:
                return executor(*args, **kwargs)

            # Determine spatial patch grid `(H_p, W_p)` from input tensor & patch_spatial
            p_sp = int(getattr(dm, "patch_spatial", getattr(dm, "patch_size", 2)))
            h_lat, w_lat = int(x_in.shape[-2]), int(x_in.shape[-1])
            h_p = int(math.ceil(h_lat / float(max(1, p_sp))))
            w_p = int(math.ceil(w_lat / float(max(1, p_sp))))
            t_frames = int(x_in.shape[-3]) if x_in.ndim == 5 else 1

            cond_or_uncond = to.get("cond_or_uncond", None)
            resized_masks = _get_resized_masks(h_p, w_p, x_in.device)  # [K, h_p*w_p]
            reg_weights_dev = region_weights_cpu.to(device=x_in.device, dtype=torch.float32)

            # Pre-resolve tracks once per step (runs Anima LLMAdapter once on step 0, then cached!)
            tracks_info = _get_cross_tracks(dm, x_in.device, x_in.dtype)
            pos_dev = tracks_info["pos"]
            neg_dev = tracks_info["neg"]
            base_fp = tracks_info["base_fp"]
            hooked_fps = tracks_info["hooked_fps"]

            # Precompute step anti-bleed gate
            ab_base_gate = (
                evaluate_region_gate(t_prog, 0.0, anti_bleed_end, smooth_release_width)
                if (anti_bleed_strength > 1e-4 and len(active_indices) >= 2 and (h_p * w_p * t_frames) <= 4608)
                else 0.0
            )
            if t_prog < 0.05:
                ab_warmup = 0.0
            else:
                ab_warmup = min(1.0, (t_prog - 0.05) / 0.06)

            saved_forwards: List[Tuple[Any, Any]] = []
            n_blocks = max(1, len(blocks))

            try:
                for blk_idx, blk in enumerate(blocks):
                    ca = getattr(blk, "cross_attn", None)
                    if ca is not None and hasattr(ca, "q_proj") and hasattr(ca, "k_proj"):
                        orig_ca_fwd = ca.forward

                        def _make_predict2_ca_fwd(attn_mod, orig_fn):
                            def _wrapped_ca(x_q, context=None, rope_emb=None, transformer_options={}):
                                if context is None:
                                    return orig_fn(x_q, context, rope_emb=rope_emb, transformer_options=transformer_options)

                                B, L_q, _ = x_q.shape
                                cur_flags = (
                                    list(cond_or_uncond)
                                    if (cond_or_uncond and len(cond_or_uncond) == B)
                                    else [0] * B
                                )

                                # Build per-batch coupling specs
                                per_batch = []
                                any_coupled = False
                                all_ctx_tracks = []
                                max_len = int(context.shape[1])

                                for b in range(B):
                                    flag = cur_flags[b]
                                    base_c = context[b : b + 1]
                                    base_len = int(base_c.shape[1])
                                    if flag == 0:
                                        if hooked_fps and _is_hooked_lora_pass(context[b], base_fp, hooked_fps):
                                            s_idx = len(all_ctx_tracks)
                                            all_ctx_tracks.append(base_c)
                                            per_batch.append({"coupled": False, "base_idx": s_idx, "base_len": base_len})
                                            continue
                                        any_coupled = True
                                        s_idx = len(all_ctx_tracks)
                                        all_ctx_tracks.append(base_c)
                                        r_entries = []
                                        for r_i in active_indices:
                                            rt = pos_dev[r_i].to(device=context.device, dtype=context.dtype)
                                            r_len = int(rt.shape[1])
                                            if r_len > max_len:
                                                max_len = r_len
                                            t_idx = len(all_ctx_tracks)
                                            all_ctx_tracks.append(rt)
                                            r_entries.append((r_i, t_idx, r_len))
                                        per_batch.append({
                                            "coupled": True,
                                            "is_neg": False,
                                            "base_idx": s_idx,
                                            "base_len": base_len,
                                            "reg_tracks": r_entries,
                                        })
                                    elif flag == 1 and has_any_custom_neg:
                                        neg_act = [r_i for r_i in active_indices if neg_dev[r_i] is not None]
                                        if not neg_act:
                                            s_idx = len(all_ctx_tracks)
                                            all_ctx_tracks.append(base_c)
                                            per_batch.append({"coupled": False, "base_idx": s_idx, "base_len": base_len})
                                            continue
                                        any_coupled = True
                                        s_idx = len(all_ctx_tracks)
                                        all_ctx_tracks.append(base_c)
                                        r_entries = []
                                        for r_i in neg_act:
                                            rt = neg_dev[r_i].to(device=context.device, dtype=context.dtype)
                                            r_len = int(rt.shape[1])
                                            if r_len > max_len:
                                                max_len = r_len
                                            t_idx = len(all_ctx_tracks)
                                            all_ctx_tracks.append(rt)
                                            r_entries.append((r_i, t_idx, r_len))
                                        per_batch.append({
                                            "coupled": True,
                                            "is_neg": True,
                                            "base_idx": s_idx,
                                            "base_len": base_len,
                                            "reg_tracks": r_entries,
                                        })
                                    else:
                                        s_idx = len(all_ctx_tracks)
                                        all_ctx_tracks.append(base_c)
                                        per_batch.append({"coupled": False, "base_idx": s_idx, "base_len": base_len})

                                if not any_coupled:
                                    return orig_fn(x_q, context, rope_emb=rope_emb, transformer_options=transformer_options)

                                # Single-Q projection + batched KV projection through real LoRA-aware layers!
                                n_heads = int(attn_mod.n_heads)
                                head_dim = int(attn_mod.head_dim)
                                q_proj_out = attn_mod.q_proj(x_q).view(B, L_q, n_heads, head_dim)
                                q_normed = attn_mod.q_norm(q_proj_out)  # [B, L_q, H, D]

                                padded = [_pad_context_to_len(t, max_len) for t in all_ctx_tracks]
                                stacked_ctx = torch.cat(padded, dim=0)  # [N_t, max_len, C_ctx]
                                n_t = stacked_ctx.shape[0]
                                k_all = attn_mod.k_norm(attn_mod.k_proj(stacked_ctx).view(n_t, max_len, n_heads, head_dim))
                                v_all = attn_mod.v_norm(attn_mod.v_proj(stacked_ctx).view(n_t, max_len, n_heads, head_dim))

                                # Group SDPA calls by exact token length so padding never leaks into softmax
                                jobs_by_len: Dict[int, List[Tuple[int, int]]] = {}
                                for b, spec in enumerate(per_batch):
                                    jobs_by_len.setdefault(spec["base_len"], []).append((b, spec["base_idx"]))
                                    if spec["coupled"]:
                                        for _, t_idx, r_len in spec["reg_tracks"]:
                                            jobs_by_len.setdefault(r_len, []).append((b, t_idx))

                                track_outs: Dict[int, torch.Tensor] = {}
                                for tok_len, pairs in jobs_by_len.items():
                                    b_ids = [p[0] for p in pairs]
                                    t_ids = [p[1] for p in pairs]
                                    q_g = q_normed[b_ids]                  # [G, L_q, H, D]
                                    k_g = k_all[t_ids, :tok_len, :, :]     # [G, tok_len, H, D]
                                    v_g = v_all[t_ids, :tok_len, :, :]     # [G, tok_len, H, D]
                                    res_g = attn_mod.attn_op(q_g, k_g, v_g, transformer_options=transformer_options)
                                    for idx_g, (_, t_idx) in enumerate(pairs):
                                        track_outs[t_idx] = res_g[idx_g]   # [L_q, H*D]

                                # Spatial blending on `(h_p, w_p)` (repeat across T if temporal)
                                if h_p * w_p == L_q:
                                    cur_masks = resized_masks
                                else:
                                    cur_h, cur_w = infer_spatial_hw(L_q // max(1, t_frames), [B, 1, h_p, w_p])
                                    cur_masks = _get_resized_masks(cur_h, cur_w, x_q.device)
                                    if t_frames > 1 and cur_masks.shape[1] * t_frames == L_q:
                                        cur_masks = cur_masks.repeat(1, t_frames)

                                final_list: List[torch.Tensor] = []
                                for b, spec in enumerate(per_batch):
                                    base_o = track_outs[spec["base_idx"]]
                                    if not spec["coupled"]:
                                        final_list.append(base_o)
                                        continue
                                    r_entries = spec["reg_tracks"]
                                    r_ids = [e[0] for e in r_entries]
                                    sub_m = cur_masks[r_ids]
                                    sub_w = reg_weights_dev[r_ids]
                                    sub_g = torch.tensor([gates[i] for i in r_ids], device=x_q.device, dtype=torch.float32)
                                    eff_bw = max(0.35, base_weight) if spec.get("is_neg", False) else base_weight
                                    b_alpha, r_alphas = compute_normalized_attention_weights(
                                        sub_m, sub_w, sub_g, base_weight=eff_bw
                                    )
                                    acc = base_o * b_alpha.to(base_o.dtype).unsqueeze(-1)
                                    for li, (_, t_idx, _) in enumerate(r_entries):
                                        acc = acc + track_outs[t_idx] * r_alphas[li].to(base_o.dtype).unsqueeze(-1)
                                    final_list.append(acc)

                                combined = torch.stack(final_list, dim=0)
                                return attn_mod.output_dropout(attn_mod.output_proj(combined))

                            return _wrapped_ca

                        ca.forward = _make_predict2_ca_fwd(ca, orig_ca_fwd)
                        saved_forwards.append((ca, orig_ca_fwd))

                    # Optional early-step anti-bleed on `blk.self_attn`
                    sa = getattr(blk, "self_attn", None)
                    if ab_base_gate > 1e-4 and sa is not None and hasattr(sa, "compute_qkv"):
                        depth_frac = blk_idx / float(max(1, n_blocks - 1))
                        if depth_frac < 0.25:
                            layer_scale = 0.40 * ab_warmup
                        elif depth_frac <= 0.85:
                            layer_scale = 1.0
                        else:
                            layer_scale = 0.50
                        eff_ab = anti_bleed_strength * ab_base_gate * layer_scale
                        if eff_ab > 1e-4:
                            orig_sa_fwd = sa.forward

                            def _make_predict2_sa_fwd(attn_mod, orig_fn, cur_eff_ab):
                                def _wrapped_sa(x_q, context=None, rope_emb=None, transformer_options={}):
                                    B, S, _ = x_q.shape
                                    if S > 4608 or context is not None:
                                        return orig_fn(x_q, context, rope_emb=rope_emb, transformer_options=transformer_options)
                                    cur_flags = (
                                        list(cond_or_uncond)
                                        if (cond_or_uncond and len(cond_or_uncond) == B)
                                        else [0] * B
                                    )
                                    cond_ids = [b for b, f in enumerate(cur_flags) if f == 0]
                                    if not cond_ids:
                                        return orig_fn(x_q, context, rope_emb=rope_emb, transformer_options=transformer_options)

                                    # Compute QKV using real module (preserves attn1_patch / RoPE / QK-Norm!)
                                    q, k, v = attn_mod.compute_qkv(
                                        x_q, None, rope_emb=rope_emb, transformer_options=transformer_options
                                    )  # [B, S, H, D]
                                    step_bkt = int(round(cur_eff_ab * 24.0))
                                    c_key = (h_p, w_p, step_bkt, str(q.device), str(q.dtype))
                                    bias_mat = ab_bias_cache.get(c_key)
                                    if bias_mat is None:
                                        if len(ab_bias_cache) > 12:
                                            ab_bias_cache.clear()
                                        sub_m = resized_masks[active_indices]
                                        if t_frames > 1 and sub_m.shape[1] * t_frames == S:
                                            sub_m = sub_m.repeat(1, t_frames)
                                        sub_g = torch.tensor(
                                            [gates[i] for i in active_indices], device=q.device, dtype=torch.float32
                                        ).unsqueeze(1)
                                        R = (sub_m * sub_g).clamp(0.0, 1.0)
                                        R = R / R.sum(dim=0, keepdim=True).clamp(min=1.0)
                                        cov = R.sum(dim=0)
                                        cross = (torch.outer(cov, cov) - (R.t() @ R)).clamp(0.0, 1.0)
                                        bias_mat = (-cur_eff_ab * 10.0 * cross).to(dtype=q.dtype).unsqueeze(0).unsqueeze(0)
                                        ab_bias_cache[c_key] = bias_mat

                                    q_h = q.transpose(1, 2)  # [B, H, S, D]
                                    k_h = k.transpose(1, 2)
                                    v_h = v.transpose(1, 2)
                                    uncond_ids = [b for b, f in enumerate(cur_flags) if f != 0]
                                    if not uncond_ids:
                                        attn_out = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=bias_mat)
                                        res = attn_out.transpose(1, 2).reshape(B, S, -1)
                                    else:
                                        res = torch.empty((B, S, q.shape[2] * q.shape[3]), device=q.device, dtype=q.dtype)
                                        c_out = F.scaled_dot_product_attention(
                                            q_h[cond_ids], k_h[cond_ids], v_h[cond_ids], attn_mask=bias_mat
                                        )
                                        res[cond_ids] = c_out.transpose(1, 2).reshape(len(cond_ids), S, -1)
                                        u_out = attn_mod.attn_op(
                                            q[uncond_ids], k[uncond_ids], v[uncond_ids], transformer_options=transformer_options
                                        )
                                        res[uncond_ids] = u_out
                                    return attn_mod.output_dropout(attn_mod.output_proj(res))

                                return _wrapped_sa

                            sa.forward = _make_predict2_sa_fwd(sa, orig_sa_fwd, eff_ab)
                            saved_forwards.append((sa, orig_sa_fwd))

                return executor(*args, **kwargs)
            finally:
                for mod, orig_fn in saved_forwards:
                    mod.forward = orig_fn

        return _attach_diffusion_model_wrapper(m, _cross_attn_dit_wrapper)

    # =========================================================================
    # BACKEND 2: 1-Pass Joint-Attention DiTs (Flux / Flux 2 / Krea 2 / Ideogram 4 / Qwen / Lumina)
    # =========================================================================
    token_spans: List[Tuple[int, int]] = plan["joint_token_spans"]
    total_txt_len: int = int(plan["joint_total_txt_len"])
    joint_pad_mask_cpu: Optional[torch.Tensor] = plan["joint_pad_mask"]
    joint_bias_cache: Dict[Tuple[int, int, int, int, str, str], torch.Tensor] = {}
    txt_seg_mask_cache: Dict[Tuple[str, str], torch.Tensor] = {}

    def _get_txt_segment_mask(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), str(dtype))
        cached = txt_seg_mask_cache.get(key)
        if cached is not None:
            return cached
        m_txt = torch.full((total_txt_len, total_txt_len), _MASK_BLOCK_VAL, device=device, dtype=torch.float32)
        for s_lo, s_hi in token_spans:
            if s_hi > s_lo:
                m_txt[s_lo:s_hi, s_lo:s_hi] = 0.0
        out = m_txt.to(dtype=dtype).unsqueeze(0).unsqueeze(0)
        txt_seg_mask_cache[key] = out
        return out

    def _get_step_joint_bias(
        l_img: int,
        h_ref: int,
        w_ref: int,
        gates: List[float],
        eff_ab: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        gh, gw = infer_spatial_hw(l_img, [1, 1, h_ref, w_ref])
        g_key = int(round(sum(gates) * 32.0))
        ab_key = int(round(eff_ab * 24.0))
        key = (gh, gw, g_key, ab_key, str(device), str(dtype))
        cached = joint_bias_cache.get(key)
        if cached is not None:
            return cached
        if len(joint_bias_cache) > 12:
            joint_bias_cache.clear()

        r_masks = _get_resized_masks(gh, gw, device)  # [K, l_img]
        r_weights = region_weights_cpu.to(device=device, dtype=torch.float32)
        r_gates = torch.tensor(gates, device=device, dtype=torch.float32)
        b_alpha, r_alphas = compute_normalized_attention_weights(
            r_masks, r_weights, r_gates, base_weight=base_weight
        )
        jb = build_joint_regional_attention_bias(
            token_spans=token_spans,
            total_txt_len=total_txt_len,
            base_alpha=b_alpha,
            reg_alphas=r_alphas,
            active_region_masks=r_masks,
            active_gates=gates,
            anti_bleed_eff=eff_ab,
            txt_padding_mask=joint_pad_mask_cpu,
            dtype=dtype,
        )
        joint_bias_cache[key] = jb
        return jb

    def _build_batch_joint_mask(
        batch_size: int,
        l_total: int,
        cond_or_uncond: Optional[List[int]],
        existing_mask: Optional[torch.Tensor],
        h_ref: int,
        w_ref: int,
        gates: List[float],
        eff_ab: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        l_img = l_total - total_txt_len
        if l_img <= 0:
            return existing_mask
        cur_flags = (
            list(cond_or_uncond)
            if (cond_or_uncond and len(cond_or_uncond) == batch_size)
            else [0] * batch_size
        )
        if not any(f == 0 for f in cur_flags):
            return existing_mask

        jb_single = _get_step_joint_bias(l_img, h_ref, w_ref, gates, eff_ab, device, dtype)  # [1, 1, L, L]
        if all(f == 0 for f in cur_flags):
            return _merge_additive_masks(existing_mask, jb_single, dtype)

        # Mixed cond/uncond batch with identical token count: apply regional mask strictly to cond items!
        per_b = []
        zeros_m = torch.zeros_like(jb_single)
        for f in cur_flags:
            per_b.append(jb_single if f == 0 else zeros_m)
        jb_batch = torch.cat(per_b, dim=0)  # [B, 1, L, L]
        return _merge_additive_masks(existing_mask, jb_batch, dtype)

    m_ref = weakref.ref(m)

    def _joint_dit_wrapper(executor, *args, **kwargs):
        m_obj = m_ref()
        dm = getattr(executor, "class_obj", None) or (
            getattr(getattr(m_obj, "model", None), "diffusion_model", None) if m_obj is not None else None
        )
        if dm is None or len(args) < 2:
            return executor(*args, **kwargs)

        x_in = args[0]
        t_in = args[1]
        ctx_in = args[2] if len(args) >= 3 else kwargs.get("context", None)
        to = _find_transformer_options(args, kwargs)

        # Skip on tiled/partial passes, fast guidance passes, or non-concatenated context (uncond / Hook-LoRA)
        if to.get("_ur_in_tiled_upscaler", False) or to.get("_ur_fast_guidance_pass", False):
            return executor(*args, **kwargs)
        if not isinstance(ctx_in, torch.Tensor) or ctx_in.ndim < 2 or int(ctx_in.shape[1]) != total_txt_len:
            return executor(*args, **kwargs)

        t_prog, is_partial, _ = _compute_wrapper_step_state(
            None, t_in, to, is_flow_matching=True, s_max=s_max, s_min=s_min
        )
        if is_partial:
            return executor(*args, **kwargs)

        gates = _get_active_gates(t_prog)
        h_ref, w_ref = int(x_in.shape[-2]), int(x_in.shape[-1])
        cond_or_uncond = to.get("cond_or_uncond", None)

        ab_gate = (
            evaluate_region_gate(t_prog, 0.0, anti_bleed_end, smooth_release_width)
            if (anti_bleed_strength > 1e-4 and sum(1 for g in gates if g > 1e-4) >= 2)
            else 0.0
        )
        ab_warmup = 0.0 if t_prog < 0.05 else min(1.0, (t_prog - 0.05) / 0.06)
        eff_ab = anti_bleed_strength * ab_gate * ab_warmup

        handles = []
        saved_forwards: List[Tuple[Any, Any]] = []
        injected_patch_list: Optional[Tuple[list, Any]] = None

        try:
            # A. Krea 2: isolate `TextFusionTransformer` across segments + inject mask via `attn1_patch`
            if backend_kind == "joint_krea2" and hasattr(dm, "txtfusion"):
                def _krea_txtfusion_pre_hook(mod, m_args, m_kwargs):
                    if len(m_args) >= 1 and isinstance(m_args[0], torch.Tensor) and int(m_args[0].shape[1]) == total_txt_len:
                        new_kw = dict(m_kwargs)
                        new_kw["mask"] = _get_txt_segment_mask(m_args[0].device, m_args[0].dtype)
                        return m_args, new_kw
                    return None

                handles.append(dm.txtfusion.register_forward_pre_hook(_krea_txtfusion_pre_hook, with_kwargs=True))

            # B. Flux / Flux 2 / Krea 2: inject continuous additive mask via `transformer_options["patches"]["attn1_patch"]`
            if backend_kind in ("joint_flux", "joint_krea2"):
                def _joint_attn1_patch(q, k, v, pe=None, attn_mask=None, extra_options={}):
                    # q is [B, H, L_total, D]
                    l_tot = int(q.shape[2])
                    img_slice = extra_options.get("img_slice", None)
                    if img_slice is not None and int(img_slice[0]) != total_txt_len:
                        return {"q": q, "k": k, "v": v, "pe": pe, "attn_mask": attn_mask}
                    new_mask = _build_batch_joint_mask(
                        batch_size=int(q.shape[0]),
                        l_total=l_tot,
                        cond_or_uncond=extra_options.get("cond_or_uncond", cond_or_uncond),
                        existing_mask=attn_mask,
                        h_ref=h_ref,
                        w_ref=w_ref,
                        gates=gates,
                        eff_ab=eff_ab,
                        device=q.device,
                        dtype=q.dtype,
                    )
                    return {"q": q, "k": k, "v": v, "pe": pe, "attn_mask": new_mask}

                patches = to.setdefault("patches", {})
                a1_list = patches.setdefault("attn1_patch", [])
                a1_list.append(_joint_attn1_patch)
                injected_patch_list = (a1_list, _joint_attn1_patch)

            # C. Ideogram 4: inject continuous additive mask into every `layer.attention` via `forward_pre_hook`
            elif backend_kind == "joint_ideogram4" and hasattr(dm, "layers"):
                for layer in dm.layers:
                    attn_mod = getattr(layer, "attention", None)
                    if attn_mod is None:
                        continue

                    def _ideo_attn_pre_hook(mod, m_args):
                        # Ideogram4Attention.forward(self, x, attn_mask, freqs_cis, transformer_options={})
                        if len(m_args) < 2 or not isinstance(m_args[0], torch.Tensor):
                            return m_args
                        x_seq = m_args[0]
                        if int(x_seq.shape[1]) <= total_txt_len:
                            return m_args
                        new_mask = _build_batch_joint_mask(
                            batch_size=int(x_seq.shape[0]),
                            l_total=int(x_seq.shape[1]),
                            cond_or_uncond=cond_or_uncond,
                            existing_mask=m_args[1],
                            h_ref=h_ref,
                            w_ref=w_ref,
                            gates=gates,
                            eff_ab=eff_ab,
                            device=x_seq.device,
                            dtype=x_seq.dtype,
                        )
                        return (m_args[0], new_mask, *m_args[2:])

                    handles.append(attn_mod.register_forward_pre_hook(_ideo_attn_pre_hook))

            # D. Qwen-Image: wrap `blk.attn.forward` (since upstream `attn1_patch` ignores returned `attn_mask`)
            elif backend_kind == "joint_qwen" and hasattr(dm, "transformer_blocks"):
                for blk in dm.transformer_blocks:
                    attn_mod = getattr(blk, "attn", None)
                    if attn_mod is None or not hasattr(attn_mod, "to_q"):
                        continue
                    orig_q_fwd = attn_mod.forward

                    def _make_qwen_attn_fwd(am, orig_fn):
                        def _wrapped_qwen_attn(
                            hidden_states,
                            encoder_hidden_states=None,
                            encoder_hidden_states_mask=None,
                            attention_mask=None,
                            image_rotary_emb=None,
                            transformer_options={},
                        ):
                            if encoder_hidden_states is None or int(encoder_hidden_states.shape[1]) != total_txt_len:
                                return orig_fn(
                                    hidden_states,
                                    encoder_hidden_states=encoder_hidden_states,
                                    encoder_hidden_states_mask=encoder_hidden_states_mask,
                                    attention_mask=attention_mask,
                                    image_rotary_emb=image_rotary_emb,
                                    transformer_options=transformer_options,
                                )
                            from comfy.ldm.flux.math import apply_rope1
                            from comfy.ldm.modules.attention import optimized_attention_masked

                            seq_txt = int(encoder_hidden_states.shape[1])
                            bs, seq_img, _ = hidden_states.shape
                            img_q = am.norm_q(am.to_q(hidden_states).view(bs, seq_img, am.heads, -1).transpose(1, 2).contiguous())
                            img_k = am.norm_k(am.to_k(hidden_states).view(bs, seq_img, am.heads, -1).transpose(1, 2).contiguous())
                            img_v = am.to_v(hidden_states).view(bs, seq_img, am.heads, -1).transpose(1, 2)
                            txt_q = am.norm_added_q(am.add_q_proj(encoder_hidden_states).view(bs, seq_txt, am.heads, -1).transpose(1, 2).contiguous())
                            txt_k = am.norm_added_k(am.add_k_proj(encoder_hidden_states).view(bs, seq_txt, am.heads, -1).transpose(1, 2).contiguous())
                            txt_v = am.add_v_proj(encoder_hidden_states).view(bs, seq_txt, am.heads, -1).transpose(1, 2)

                            jq = torch.cat([txt_q, img_q], dim=2)
                            jk = torch.cat([txt_k, img_k], dim=2)
                            jv = torch.cat([txt_v, img_v], dim=2)

                            base_mask = None
                            if encoder_hidden_states_mask is not None:
                                base_mask = torch.zeros((bs, 1, seq_txt + seq_img), dtype=hidden_states.dtype, device=hidden_states.device)
                                base_mask[:, 0, :seq_txt] = encoder_hidden_states_mask

                            t_patches = transformer_options.get("patches", {})
                            ex_opts = transformer_options.copy()
                            ex_opts["img_slice"] = [seq_txt, seq_txt + seq_img]
                            if "attn1_patch" in t_patches:
                                for p in t_patches["attn1_patch"]:
                                    out = p(jq, jk, jv, pe=image_rotary_emb, attn_mask=base_mask, extra_options=ex_opts)
                                    jq, jk, jv = out.get("q", jq), out.get("k", jk), out.get("v", jv)
                                    image_rotary_emb = out.get("pe", image_rotary_emb)
                                    base_mask = out.get("attn_mask", base_mask)

                            joint_mask = _build_batch_joint_mask(
                                batch_size=bs,
                                l_total=seq_txt + seq_img,
                                cond_or_uncond=transformer_options.get("cond_or_uncond", cond_or_uncond),
                                existing_mask=base_mask,
                                h_ref=h_ref,
                                w_ref=w_ref,
                                gates=gates,
                                eff_ab=eff_ab,
                                device=jq.device,
                                dtype=jq.dtype,
                            )

                            jq = apply_rope1(jq, image_rotary_emb)
                            jk = apply_rope1(jk, image_rotary_emb)
                            j_out = optimized_attention_masked(
                                jq, jk, jv, am.heads, joint_mask, transformer_options=transformer_options, skip_reshape=True
                            )
                            txt_out = am.to_add_out(j_out[:, :seq_txt, :])
                            img_out = am.to_out[1](am.to_out[0](j_out[:, seq_txt:, :]))
                            return img_out, txt_out

                        return _wrapped_qwen_attn

                    attn_mod.forward = _make_qwen_attn_fwd(attn_mod, orig_q_fwd)
                    saved_forwards.append((attn_mod, orig_q_fwd))

            # E. Lumina 2 / NextDiT: inject continuous additive mask into `layer.attention` via `forward_pre_hook`
            elif backend_kind == "joint_lumina" and hasattr(dm, "layers"):
                for layer in dm.layers:
                    attn_mod = getattr(layer, "attention", None)
                    if attn_mod is None:
                        continue

                    def _lumina_pre_hook(mod, m_args):
                        # JointAttention.forward(self, x, x_mask, freqs_cis, transformer_options={})
                        if len(m_args) < 2 or not isinstance(m_args[0], torch.Tensor):
                            return m_args
                        x_seq = m_args[0]
                        if int(x_seq.shape[1]) <= total_txt_len:
                            return m_args
                        new_mask = _build_batch_joint_mask(
                            batch_size=int(x_seq.shape[0]),
                            l_total=int(x_seq.shape[1]),
                            cond_or_uncond=cond_or_uncond,
                            existing_mask=m_args[1],
                            h_ref=h_ref,
                            w_ref=w_ref,
                            gates=gates,
                            eff_ab=eff_ab,
                            device=x_seq.device,
                            dtype=x_seq.dtype,
                        )
                        return (m_args[0], new_mask, *m_args[2:])

                    handles.append(attn_mod.register_forward_pre_hook(_lumina_pre_hook))

            return executor(*args, **kwargs)
        finally:
            for h in handles:
                h.remove()
            for mod, orig_fn in saved_forwards:
                mod.forward = orig_fn
            if injected_patch_list is not None:
                lst, fn = injected_patch_list
                try:
                    lst.remove(fn)
                except ValueError:
                    pass

    return _attach_diffusion_model_wrapper(m, _joint_dit_wrapper)
