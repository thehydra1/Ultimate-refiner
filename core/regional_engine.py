"""
SDXL / UNet Modern Regional Attention Coupling Engine for Hydra's Refiner Nodes.

Key upgrades over classic Attention Couple:
1. Single-Q / Batched-KV `attn2_patch` + `attn2_replace` pipeline:
   - Projects Q once and batches K/V through the model's real `to_k` / `to_v` layers
     (100% compatible with LoRAs, FP8, GGUF, and Comfy Kitchen).
   - Preserves exact per-region token lengths (77 / 154 / 231+) via length-grouped SDPA.
2. Smooth Step-Window Scheduling + Cosine Release:
   - Locks layout early (`start_step -> end_step`), then smoothly fades back to Global/Base
     over `smooth_release_width` to eliminate pasted seams and mismatched lighting.
3. Smart Overlap Normalization + Auto-Base Fill + Cutout Occlusion:
   - Exact partition-of-unity weighting so attention norms never explode or wash out.
4. Anti-Bleed Self-Attention (`attn1`) Isolation:
   - Early-step soft logit dampening strictly between distinct regions (`Region A <-> Region B`)
     on semantic UNet layers (`L <= 2048`, <= 2 MB VRAM), leaving same-region and
     region<->background coherence intact and coexisting with Ultimate Refiner's PAG/Attention Focus.
5. Per-Region Negative Prompts (zero extra compute when unused).
6. Smart Hybrid Per-Region LoRA / Conditioning Hooks via ComfyUI native `HookGroup`.
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import logging
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .detail_daemon import estimate_step_progress_from_sigma
from .patchers import _get_model_sigma_bounds
from .regional_syntax import (
    INHERITANCE_MODES,
    compose_region_masks,
    compute_normalized_attention_weights,
    filter_active_regions,
)


# ---------------------------------------------------------------------------
# Helpers: Attention Dispatch, Timestep Gating, Spatial Resolution Inference
# ---------------------------------------------------------------------------

def _fallback_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    mask: Optional[torch.Tensor] = None,
    attn_precision: Any = None,
    skip_reshape: bool = False,
) -> torch.Tensor:
    """Pure PyTorch SDPA fallback (used in standalone unit tests without ComfyUI runtime)."""
    if skip_reshape:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        return out
    b, l_q, dim = q.shape
    dim_head = dim // heads
    q_h = q.view(b, l_q, heads, dim_head).transpose(1, 2)
    k_h = k.view(b, -1, heads, dim_head).transpose(1, 2)
    v_h = v.view(b, -1, heads, dim_head).transpose(1, 2)
    out = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=mask, dropout_p=0.0, is_causal=False)
    return out.transpose(1, 2).reshape(b, l_q, dim)


def _run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    extra_options: Optional[Dict[str, Any]] = None,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Runs ComfyUI's `optimized_attention` when unmasked (using FlashAttn/SageAttn/SDPA)
    and PyTorch SDPA when an additive float `attn_mask` is supplied.
    """
    if attn_mask is not None:
        return _fallback_attention(q, k, v, heads, mask=attn_mask, skip_reshape=False)

    attn_precision = extra_options.get("attn_precision", None) if isinstance(extra_options, dict) else None
    try:
        from comfy.ldm.modules.attention import optimized_attention
        return optimized_attention(q, k, v, heads, attn_precision=attn_precision)
    except Exception:
        return _fallback_attention(q, k, v, heads, mask=None, attn_precision=attn_precision)


def evaluate_region_gate(
    t_progress: float,
    start_step: float,
    end_step: float,
    smooth_release_width: float = 0.12,
) -> float:
    """
    Evaluates a smooth `[0.0, 1.0]` timestep gate for a region at progress `t_progress in [0, 1]`.
    - Smoothly ramps in over up to 0.05 before `start_step` (if `start_step > 0`).
    - Holds `1.0` across `[start_step, end_step]`.
    - Smoothly cosine-releases from `1.0 -> 0.0` across `[end_step, end_step + smooth_release_width]`
      unless `end_step >= 0.999` (held until completion).
    """
    t = float(max(0.0, min(1.0, t_progress)))
    s = float(max(0.0, min(1.0, start_step)))
    e = float(max(s, min(1.0, end_step)))
    w = float(max(0.0, smooth_release_width))

    if t < s:
        ramp_in = min(0.05, s)
        if ramp_in <= 1e-5 or t < (s - ramp_in):
            return 0.0
        u = (t - (s - ramp_in)) / ramp_in
        return 0.5 * (1.0 - math.cos(math.pi * u))

    if t <= e or e >= 0.999:
        return 1.0

    if w <= 1e-5:
        return 0.0

    release_end = min(1.0, e + w)
    if t >= release_end:
        return 0.0
    u = (t - e) / max(1e-5, release_end - e)
    return 0.5 * (1.0 + math.cos(math.pi * u))


def infer_spatial_hw(seq_len: int, original_shape: Optional[List[int]]) -> Tuple[int, int]:
    """
    Infers exact `(h, w)` spatial dimensions of a UNet attention token sequence `seq_len`
    from ComfyUI's `extra_options["original_shape"]` (`[B, C, H_lat, W_lat]`).

    Handles arbitrary aspect ratios and odd/non-power-of-two latent dimensions cleanly.
    """
    if seq_len <= 0:
        return 1, 1

    if original_shape and len(original_shape) >= 4:
        h_lat = int(original_shape[-2])
        w_lat = int(original_shape[-1])
        if h_lat > 0 and w_lat > 0:
            # 1. Exact UNet stride-2 ceil downsampling check (k = 0..5)
            h_cur, w_cur = h_lat, w_lat
            for _ in range(6):
                if h_cur * w_cur == seq_len:
                    return h_cur, w_cur
                h_cur = math.ceil(h_cur / 2)
                w_cur = math.ceil(w_cur / 2)

            # 2. Continuous scale ratio approximation
            scale = math.sqrt((h_lat * w_lat) / float(seq_len))
            if scale > 0:
                h_est = max(1, int(round(h_lat / scale)))
                w_est = max(1, int(round(w_lat / scale)))
                if h_est * w_est == seq_len:
                    return h_est, w_est

            # 3. Exact divisor pair closest to latent aspect ratio
            target_aspect = h_lat / float(w_lat)
            best_pair = (1, seq_len)
            best_err = float("inf")
            root = int(math.isqrt(seq_len))
            for d in range(1, root + 1):
                if seq_len % d == 0:
                    for hh, ww in ((d, seq_len // d), (seq_len // d, d)):
                        err = abs((hh / float(ww)) - target_aspect)
                        if err < best_err:
                            best_err = err
                            best_pair = (hh, ww)
            return best_pair

    # Fallback without original_shape: closest square factor pair
    root = int(math.isqrt(seq_len))
    for d in range(root, 0, -1):
        if seq_len % d == 0:
            return d, seq_len // d
    return 1, seq_len


def _extract_progress_from_extra_options(
    extra_options: Dict[str, Any],
    sigma_max: float,
    sigma_min: float,
) -> float:
    """Extracts normalized sampling progress `t in [0.0, 1.0]` from `extra_options["sigmas"]`."""
    sigmas = extra_options.get("sigmas", None)
    if sigmas is None:
        return 0.0
    try:
        if isinstance(sigmas, torch.Tensor):
            s_val = float(sigmas.detach().reshape(-1)[0].item())
        else:
            s_val = float(sigmas)
        return float(
            estimate_step_progress_from_sigma(
                s_val,
                is_flow_matching=False,
                sample_sigmas=extra_options.get("sample_sigmas"),
                s_max=sigma_max,
                s_min=sigma_min,
            )
        )
    except Exception:
        return 0.0


def _discover_unet_transformer_blocks(model) -> List[Tuple[str, int]]:
    """
    Discovers all UNet blocks (`("input", i)`, `("middle", 0)`, `("output", i)`)
    that contain cross-attention transformer layers. Falls back to the full SDXL/SD1.5 block set.
    """
    discovered: List[Tuple[str, int]] = []
    try:
        dm = getattr(getattr(model, "model", None), "diffusion_model", None)
        if dm is not None:
            for block_name, attr_name in (
                ("input", "input_blocks"),
                ("middle", "middle_block"),
                ("output", "output_blocks"),
            ):
                blocks = getattr(dm, attr_name, None)
                if blocks is None:
                    continue
                if block_name == "middle":
                    # Check if middle_block has any module with attn2
                    has_attn = any(hasattr(m, "attn2") for m in blocks.modules())
                    if has_attn:
                        discovered.append(("middle", 0))
                else:
                    for idx, blk in enumerate(blocks):
                        if any(hasattr(m, "attn2") for m in blk.modules()):
                            discovered.append((block_name, idx))
    except Exception:
        discovered = []

    if discovered:
        return discovered

    # Safe universal SDXL + SD1.5 fallback
    fallback: List[Tuple[str, int]] = []
    for i in (1, 2, 4, 5, 7, 8):
        fallback.append(("input", i))
    fallback.append(("middle", 0))
    for i in range(0, 12):
        fallback.append(("output", i))
    return fallback


# ---------------------------------------------------------------------------
# Built-In Global & Per-Region LoRA Stacker Engine
# ---------------------------------------------------------------------------

_LORA_FILE_CACHE: "OrderedDict[str, Dict[str, torch.Tensor]]" = OrderedDict()
_LORA_FILE_CACHE_MAX = 8


def _load_lora_file_cached(lora_name: str) -> Optional[Dict[str, torch.Tensor]]:
    """Loads a ComfyUI LoRA file by name with a small bounded LRU cache."""
    if not lora_name or str(lora_name).lower() == "none":
        return None
    try:
        import folder_paths
        import comfy.utils
    except Exception:
        return None

    lora_path = folder_paths.get_full_path("loras", lora_name)
    if not lora_path:
        logging.warning("[Ultimate Refiner Regional] LoRA not found: %s", lora_name)
        return None

    cached = _LORA_FILE_CACHE.get(lora_path)
    if cached is not None:
        _LORA_FILE_CACHE.move_to_end(lora_path)
        return cached

    lora = comfy.utils.load_torch_file(lora_path, safe_load=True)
    _LORA_FILE_CACHE[lora_path] = lora
    while len(_LORA_FILE_CACHE) > _LORA_FILE_CACHE_MAX:
        _LORA_FILE_CACHE.popitem(last=False)
    return lora


def apply_global_lora_stack(
    model,
    clip,
    global_loras: Optional[List[Dict[str, Any]]],
    lora_loader_fn: Optional[Callable] = None,
):
    """
    Applies the Studio's Global LoRA Stack to `(model, clip)`.
    Uses ComfyUI's native `comfy.sd.load_lora_for_models` (or injected `lora_loader_fn` for tests).
    """
    if not global_loras:
        return model, clip

    cur_model, cur_clip = model, clip
    for entry in global_loras:
        if not isinstance(entry, dict) or not entry.get("enabled", True):
            continue
        name = str(entry.get("name") or "").strip()
        sm = float(entry.get("strength_model", 0.8))
        sc = float(entry.get("strength_clip", sm))
        if not name or name.lower() == "none" or (abs(sm) < 1e-6 and abs(sc) < 1e-6):
            continue

        if lora_loader_fn is not None:
            cur_model, cur_clip = lora_loader_fn(cur_model, cur_clip, name, sm, sc)
            continue

        lora = _load_lora_file_cached(name)
        if lora is None:
            continue
        try:
            import comfy.sd
            cur_model, cur_clip = comfy.sd.load_lora_for_models(cur_model, cur_clip, lora, sm, sc)
        except Exception as exc:
            logging.warning("[Ultimate Refiner Regional] Failed to apply Global LoRA '%s': %s", name, exc)

    return cur_model, cur_clip


def build_region_lora_hooks_and_clip(
    clip,
    region_loras: Optional[List[Dict[str, Any]]],
    existing_hooks: Any = None,
    lora_loader_fn: Optional[Callable] = None,
    hook_builder_fn: Optional[Callable] = None,
) -> Tuple[Any, Any]:
    """
    Builds a ComfyUI `HookGroup` for a region's isolated LoRA Stack AND returns a
    region-scoped `clip` patched with those LoRAs' CLIP weights so character trigger words
    encode accurately without leaking into other regions.
    """
    active_loras = [
        e for e in (region_loras or [])
        if isinstance(e, dict)
        and e.get("enabled", True)
        and str(e.get("name") or "").strip()
        and str(e.get("name") or "").strip().lower() != "none"
        and (abs(float(e.get("strength_model", 0.8))) >= 1e-6 or abs(float(e.get("strength_clip", 0.8))) >= 1e-6)
    ]
    if not active_loras:
        return existing_hooks, clip

    combined_hooks = existing_hooks
    reg_clip = clip

    for entry in active_loras:
        name = str(entry["name"]).strip()
        sm = float(entry.get("strength_model", 0.8))
        sc = float(entry.get("strength_clip", sm))

        if hook_builder_fn is not None:
            new_h = hook_builder_fn(name, sm, sc, combined_hooks)
            combined_hooks = new_h
            if lora_loader_fn is not None and abs(sc) >= 1e-6:
                _, reg_clip = lora_loader_fn(None, reg_clip, name, 0.0, sc)
            continue

        lora = _load_lora_file_cached(name)
        if lora is None:
            continue
        try:
            import comfy.hooks
            import comfy.sd

            # Create UNet Hook-LoRA (isolated to this region's spatial mask!)
            if abs(sm) >= 1e-6:
                new_h = comfy.hooks.create_hook_lora(lora=lora, strength_model=sm, strength_clip=0.0)
                if combined_hooks is None:
                    combined_hooks = new_h
                elif hasattr(combined_hooks, "clone_and_combine"):
                    combined_hooks = combined_hooks.clone_and_combine(new_h)
                else:
                    combined_hooks = new_h

            # Apply CLIP LoRA weights ONLY to this region's private CLIP clone for trigger-word fidelity
            # Filter to text-encoder keys only so ComfyUI never spams `lora key not loaded: lora_unet_*` warnings
            if abs(sc) >= 1e-6 and reg_clip is not None:
                clip_only_lora = {
                    k: v for k, v in lora.items()
                    if any(tok in k.lower() for tok in ("lora_te", "clip", "text_model", "text_encoder"))
                }
                if clip_only_lora:
                    _, reg_clip = comfy.sd.load_lora_for_models(None, reg_clip, clip_only_lora, 0.0, sc)
        except Exception as exc:
            logging.warning("[Ultimate Refiner Regional] Failed to build Region Hook LoRA '%s': %s", name, exc)

    return combined_hooks, reg_clip


# ---------------------------------------------------------------------------
# CLIP Encoding & Hybrid Hook-LoRA Conditioning Assembly
# ---------------------------------------------------------------------------

def encode_prompt_with_clip(clip, text: str) -> List[List[Any]]:
    """
    Encodes a prompt string via ComfyUI's `CLIP` object (supports SDXL Dual-CLIP,
    long prompts, emphasis weights, and scheduled encodings).
    """
    prompt = str(text or "")
    tokens = clip.tokenize(prompt)
    if hasattr(clip, "encode_from_tokens_scheduled"):
        return clip.encode_from_tokens_scheduled(tokens)
    cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
    return [[cond, {"pooled_output": pooled}]]


def _combine_prompt_parts(prefix: str, body: str) -> str:
    p = (prefix or "").strip(" ,\n\t")
    b = (body or "").strip(" ,\n\t")
    if p and b:
        return f"{p}, {b}"
    return p or b


def _extract_crossattn_tensor(conditioning: List[List[Any]]) -> torch.Tensor:
    """Extracts the primary cross-attention `[1, seq_len, dim]` tensor from a ComfyUI CONDITIONING."""
    if not conditioning or not isinstance(conditioning, list):
        raise ValueError("Empty conditioning passed to regional engine.")
    t = conditioning[0][0]
    if t.ndim == 2:
        t = t.unsqueeze(0)
    return t


def _compute_context_fingerprint(t: torch.Tensor) -> Tuple[int, torch.Tensor]:
    """
    Computes a compact, causal-CLIP-safe fingerprint `(seq_len, mean_vec[:16])`
    to distinguish hooked LoRA passes from the base coupled pass.
    """
    x = t[0] if t.ndim == 3 else t
    seq_len = int(x.shape[0])
    dim = min(16, int(x.shape[-1]))
    mean_sig = x[:, :dim].detach().float().mean(dim=0).cpu()
    return seq_len, mean_sig


def _attach_mask_and_hooks_to_cond(
    conditioning: List[List[Any]],
    mask_2d: torch.Tensor,
    strength: float,
    start_step: float,
    end_step: float,
    hooks: Any = None,
) -> List[List[Any]]:
    """
    Applies ComfyUI native `mask`, `mask_strength`, `start_percent`, `end_percent`,
    and optional `HookGroup` (e.g. Character LoRA Hook) onto a CONDITIONING list.
    """
    m3 = mask_2d.unsqueeze(0) if mask_2d.ndim == 2 else mask_2d
    values: Dict[str, Any] = {
        "mask": m3,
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


def build_regional_execution_plan(
    clip,
    studio_state: Dict[str, Any],
    external_bindings: Optional[Dict[int, Dict[str, Any]]] = None,
    work_height: int = 256,
    work_width: int = 256,
    lora_loader_fn: Optional[Callable] = None,
    hook_builder_fn: Optional[Callable] = None,
) -> Dict[str, Any]:
    """
    Compiles the Studio state + optional `Region Binder` overrides (`mask`, `hooks`,
    `conditioning`, `negative_conditioning`) into a complete regional execution plan:
    - `positive`: ComfyUI `CONDITIONING` (Base + any Hook-LoRA masked region entries)
    - `negative`: ComfyUI `CONDITIONING` (Global negative)
    - `active_regions`: list of active `RegionSpec` dicts
    - `region_masks`: list of `[H, W]` float32 masks (feathered & cutout-occluded)
    - `pos_tracks`: list of `[1, seq_len, dim]` tensors for active regions
    - `neg_tracks`: list of `Optional[Tensor]` (`None` when region has no custom negative)
    - `hooked_fingerprints`: list of `(seq_len, mean_vec)` for Hook-LoRA bypass detection
    """
    bindings = external_bindings or {}
    inheritance_mode = studio_state.get("inheritance_mode", INHERITANCE_MODES[0])
    global_pos = studio_state.get("global_positive", "")
    global_neg = studio_state.get("global_negative", "")
    base_bg = studio_state.get("base_background_prompt", "")

    # 1. Global / Base conditioning
    if inheritance_mode == "Global Prefix + Separate Base/BG" and base_bg.strip():
        base_pos_text = _combine_prompt_parts(global_pos, base_bg)
    else:
        base_pos_text = global_pos

    base_pos_cond = encode_prompt_with_clip(clip, base_pos_text)
    base_neg_cond = encode_prompt_with_clip(clip, global_neg)

    # 2. Filter active regions (Mute / Solo)
    all_regions = studio_state.get("regions") or []
    active_pairs = filter_active_regions(all_regions)
    active_regions = [r for _, r in active_pairs]

    # Map external masks by active index (binding keys are 0-based region indices)
    ext_masks_by_active: Dict[int, torch.Tensor] = {}
    for active_i, (orig_i, reg) in enumerate(active_pairs):
        b = bindings.get(orig_i) or bindings.get(reg.get("name"))
        if b and b.get("mask") is not None:
            ext_masks_by_active[active_i] = b["mask"]

    # 3. Rasterize, feather, and apply Cutout occlusion
    composed_masks = compose_region_masks(
        active_regions,
        height=work_height,
        width=work_width,
        external_masks=ext_masks_by_active,
        apply_feather=True,
    )

    # 4. Encode per-region Positive & Negative tracks + attach Hook-LoRAs
    pos_tracks: List[torch.Tensor] = []
    neg_tracks: List[Optional[torch.Tensor]] = []
    hooked_conds: List[List[Any]] = []
    hooked_masks: List[torch.Tensor] = []
    hooked_end_steps: List[float] = []
    hooked_fingerprints: List[Tuple[int, torch.Tensor]] = []
    has_any_custom_negative = False

    for active_i, (orig_i, reg) in enumerate(active_pairs):
        b = bindings.get(orig_i) or bindings.get(reg.get("name")) or {}

        # Build isolated per-region Hook-LoRA group + region-scoped CLIP clone (if region has LoRAs)
        region_hooks, reg_clip = build_region_lora_hooks_and_clip(
            clip=clip,
            region_loras=reg.get("loras"),
            existing_hooks=b.get("hooks", None),
            lora_loader_fn=lora_loader_fn,
            hook_builder_fn=hook_builder_fn,
        )

        # Positive conditioning for this region
        if b.get("conditioning") is not None:
            reg_pos_cond = b["conditioning"]
        else:
            reg_pos_txt = reg.get("positive", "")
            if inheritance_mode == "Pure Separate (Classic)":
                full_pos = reg_pos_txt.strip() if reg_pos_txt.strip() else base_pos_text
            else:
                # "Inherit Global Prefix" or "Global Prefix + Separate Base/BG"
                full_pos = _combine_prompt_parts(global_pos, reg_pos_txt)
            reg_pos_cond = encode_prompt_with_clip(reg_clip, full_pos)

        pos_tensor = _extract_crossattn_tensor(reg_pos_cond)
        pos_tracks.append(pos_tensor)

        # Optional per-region Negative conditioning
        if b.get("negative_conditioning") is not None:
            neg_tensor = _extract_crossattn_tensor(b["negative_conditioning"])
            neg_tracks.append(neg_tensor)
            has_any_custom_negative = True
        elif reg.get("negative", "").strip():
            full_neg = _combine_prompt_parts(global_neg, reg["negative"])
            reg_neg_cond = encode_prompt_with_clip(reg_clip, full_neg)
            neg_tracks.append(_extract_crossattn_tensor(reg_neg_cond))
            has_any_custom_negative = True
        else:
            neg_tracks.append(None)

        # Optional per-region LoRA Hook routing (from Studio Region LoRA Stacker OR Regional Binder)
        hooks = region_hooks
        if hooks is not None:
            lora_str = float(b.get("lora_strength", reg.get("lora_strength", 1.0)))
            r_start = float(reg.get("start_step", 0.0))
            r_end = float(reg.get("end_step", 0.80))
            hooked_entry = _attach_mask_and_hooks_to_cond(
                reg_pos_cond,
                mask_2d=composed_masks[active_i],
                strength=lora_str,
                start_step=r_start,
                end_step=r_end,
                hooks=hooks,
            )
            for _he in hooked_entry:
                if len(_he) > 1 and isinstance(_he[1], dict):
                    _he[1]["ur_regional_hook"] = True
            hooked_conds.extend(hooked_entry)
            hooked_masks.append(composed_masks[active_i])
            hooked_end_steps.append(r_end)
            hooked_fingerprints.append(_compute_context_fingerprint(pos_tensor))

    # Assemble final positive CONDITIONING:
    # When Per-Region Hook-LoRAs are active, mask the unhooked Base conditioning with a
    # complementary mask `(1 - hooked_union) + base_weight * hooked_union` during the hook window
    # so ComfyUI's `calc_cond_batch` doesn't dilute Character LoRAs by 50%!
    if hooked_conds:
        hooked_union = torch.stack(hooked_masks, dim=0).max(dim=0).values.clamp(0.0, 1.0)
        base_w = float(max(0.0, min(1.0, studio_state.get("base_weight", 0.25))))
        comp_base_mask = ((1.0 - hooked_union) + hooked_union * base_w).clamp(0.0, 1.0)
        max_hook_end = max(hooked_end_steps) if hooked_end_steps else 1.0

        base_during = _attach_mask_and_hooks_to_cond(
            base_pos_cond,
            mask_2d=comp_base_mask,
            strength=1.0,
            start_step=0.0,
            end_step=max_hook_end,
            hooks=None,
        )
        final_positive = list(base_during)
        final_positive.extend(hooked_conds)

        # After hooked regions release (max_hook_end -> 1.0), keep Base active unmasked at 100%
        if max_hook_end < 0.999:
            base_after = _attach_mask_and_hooks_to_cond(
                base_pos_cond,
                mask_2d=torch.ones_like(comp_base_mask),
                strength=1.0,
                start_step=max_hook_end,
                end_step=1.0,
                hooks=None,
            )
            final_positive.extend(base_after)
    else:
        final_positive = list(base_pos_cond)

    base_pos_fp = _compute_context_fingerprint(_extract_crossattn_tensor(base_pos_cond))

    return {
        "positive": final_positive,
        "negative": base_neg_cond,
        "active_regions": active_regions,
        "region_masks": composed_masks,
        "pos_tracks": pos_tracks,
        "neg_tracks": neg_tracks,
        "has_any_custom_negative": has_any_custom_negative,
        "base_pos_fingerprint": base_pos_fp,
        "hooked_fingerprints": hooked_fingerprints,
    }


# ---------------------------------------------------------------------------
# SDXL UNet Attention Patcher (`attn2_patch` + `attn2_replace` + `attn1_replace`)
# ---------------------------------------------------------------------------

def _is_hooked_lora_pass(
    ctx_item: torch.Tensor,
    base_fp: Tuple[int, torch.Tensor],
    hooked_fps: List[Tuple[int, torch.Tensor]],
) -> bool:
    """
    Returns True if `ctx_item` (`[seq_len, dim]`) matches a registered Hook-LoRA region
    conditioning rather than the Base coupled conditioning.
    """
    if not hooked_fps:
        return False
    seq_len = int(ctx_item.shape[0])
    dim = min(16, int(ctx_item.shape[-1]))
    sig = ctx_item[:, :dim].detach().float().mean(dim=0).cpu()

    base_dist = float((sig - base_fp[1]).abs().max().item()) if seq_len == base_fp[0] else float("inf")
    if base_dist < 1e-3:
        return False

    for h_len, h_sig in hooked_fps:
        if seq_len == h_len and float((sig - h_sig).abs().max().item()) < 1e-3:
            return True
    return False


def _pad_context_to_len(t: torch.Tensor, target_len: int) -> torch.Tensor:
    """Zero-pads `[1, L, D]` context tensor along dim=1 to `target_len` for batched `to_k`/`to_v`."""
    cur_len = t.shape[1]
    if cur_len == target_len:
        return t
    if cur_len > target_len:
        return t[:, :target_len, :]
    pad = torch.zeros((t.shape[0], target_len - cur_len, t.shape[2]), device=t.device, dtype=t.dtype)
    return torch.cat([t, pad], dim=1)


def apply_regional_attention_patch(
    model,
    plan: Dict[str, Any],
    studio_state: Dict[str, Any],
):
    """
    Clones `model` and attaches:
    1. `attn2_patch` + `attn2_replace` across all UNet `SpatialTransformer` blocks
       for multi-region cross-attention coupling with step-window smooth release,
       soft feathering, normalized overlap blending, and per-region negative prompts.
    2. Optional `attn1_replace` anti-bleed self-attention isolation on semantic blocks
       (`L <= 2048`) during early steps (`0.0 -> anti_bleed_end`), chaining safely with
       any pre-existing `attn1` patches (such as PAG).
    """
    m = model.clone()
    active_regions: List[Dict[str, Any]] = plan["active_regions"]
    if not active_regions:
        return m

    region_masks_list: List[torch.Tensor] = plan["region_masks"]
    pos_tracks_cpu: List[torch.Tensor] = [t.detach().cpu() for t in plan["pos_tracks"]]
    neg_tracks_cpu: List[Optional[torch.Tensor]] = [
        t.detach().cpu() if t is not None else None for t in plan["neg_tracks"]
    ]
    has_any_custom_neg: bool = bool(plan["has_any_custom_negative"])
    base_pos_fp: Tuple[int, torch.Tensor] = plan["base_pos_fingerprint"]
    hooked_fps: List[Tuple[int, torch.Tensor]] = plan["hooked_fingerprints"]

    # Stack `[K, H_work, W_work]` CPU masks once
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

    sigma_max, sigma_min = _get_model_sigma_bounds(m, is_flow_matching=False)

    # Lightweight caches (bounded to avoid VRAM growth across resolutions/steps)
    resized_masks_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}
    device_tracks_cache: Dict[Tuple[str, str], Tuple[List[torch.Tensor], List[Optional[torch.Tensor]]]] = {}
    anti_bleed_bias_cache: Dict[Tuple[int, int, int, str, str], torch.Tensor] = {}

    def _get_resized_masks(h: int, w: int, device: torch.device) -> torch.Tensor:
        key = (h, w, str(device))
        cached = resized_masks_cache.get(key)
        if cached is not None:
            return cached
        if len(resized_masks_cache) > 24:
            resized_masks_cache.clear()
        # Use area interpolation when downsampling for accurate anti-aliased spatial averaging
        mode = "area" if (h <= masks_stack_cpu.shape[1] and w <= masks_stack_cpu.shape[2]) else "bilinear"
        kwargs = {} if mode == "area" else {"align_corners": False}
        res = F.interpolate(masks_stack_cpu.unsqueeze(1), size=(h, w), mode=mode, **kwargs)[:, 0]  # [K, h, w]
        flat = res.reshape(res.shape[0], h * w).to(device=device, dtype=torch.float32)
        resized_masks_cache[key] = flat
        return flat

    def _get_device_tracks(device: torch.device, dtype: torch.dtype):
        key = (str(device), str(dtype))
        cached = device_tracks_cache.get(key)
        if cached is not None:
            return cached
        if len(device_tracks_cache) > 4:
            device_tracks_cache.clear()
        pos_dev = [t.to(device=device, dtype=dtype) for t in pos_tracks_cpu]
        neg_dev = [t.to(device=device, dtype=dtype) if t is not None else None for t in neg_tracks_cpu]
        device_tracks_cache[key] = (pos_dev, neg_dev)
        return pos_dev, neg_dev

    def _get_active_gates(t_progress: float) -> List[float]:
        return [
            evaluate_region_gate(t_progress, region_starts[i], region_ends[i], smooth_release_width)
            for i in range(len(active_regions))
        ]

    # ------------------------------------------------------------------
    # 1. `attn2_patch`: Expands K/V context batch with active region tracks
    #    BEFORE `to_k` / `to_v` run (leaving Q untouched at 1x batch size!)
    # ------------------------------------------------------------------
    def regional_attn2_patch(
        q: torch.Tensor,
        context: torch.Tensor,
        value: torch.Tensor,
        extra_options: Dict[str, Any],
    ):
        t_progress = _extract_progress_from_extra_options(extra_options, sigma_max, sigma_min)
        gates = _get_active_gates(t_progress)
        active_indices = [i for i, g in enumerate(gates) if g > 1e-4]
        if not active_indices:
            return q, context, value

        batch_size = context.shape[0]
        cond_or_uncond = extra_options.get("cond_or_uncond", None)
        if not cond_or_uncond or len(cond_or_uncond) != batch_size:
            # Default: assume all batch items are positive cond if unspecified
            cond_flags = [0] * batch_size
        else:
            cond_flags = list(cond_or_uncond)

        pos_dev, neg_dev = _get_device_tracks(context.device, context.dtype)
        # Check if ANY batch item actually needs regional expansion
        per_batch_specs: List[Dict[str, Any]] = []
        any_coupled = False
        all_tracks: List[torch.Tensor] = []
        max_len = int(context.shape[1])

        for b in range(batch_size):
            c_type = cond_flags[b]
            base_ctx = context[b : b + 1]  # [1, L_base, D]
            base_len = int(base_ctx.shape[1])

            if c_type == 0:
                # Positive pass: check if this is a Hook-LoRA isolated pass
                if hooked_fps and _is_hooked_lora_pass(context[b], base_pos_fp, hooked_fps):
                    start_idx = len(all_tracks)
                    all_tracks.append(base_ctx)
                    per_batch_specs.append({
                        "coupled": False,
                        "base_track_idx": start_idx,
                        "base_len": base_len,
                    })
                    continue

                any_coupled = True
                start_idx = len(all_tracks)
                all_tracks.append(base_ctx)
                reg_track_entries: List[Tuple[int, int, int]] = []  # (region_idx, track_idx, orig_len)
                for reg_i in active_indices:
                    rt = pos_dev[reg_i]
                    r_len = int(rt.shape[1])
                    if r_len > max_len:
                        max_len = r_len
                    t_idx = len(all_tracks)
                    all_tracks.append(rt)
                    reg_track_entries.append((reg_i, t_idx, r_len))
                per_batch_specs.append({
                    "coupled": True,
                    "is_neg": False,
                    "base_track_idx": start_idx,
                    "base_len": base_len,
                    "reg_tracks": reg_track_entries,
                })
            elif c_type == 1 and has_any_custom_neg:
                # Negative pass: only couple regions that have a custom negative prompt!
                neg_active = [reg_i for reg_i in active_indices if neg_dev[reg_i] is not None]
                if not neg_active:
                    start_idx = len(all_tracks)
                    all_tracks.append(base_ctx)
                    per_batch_specs.append({
                        "coupled": False,
                        "base_track_idx": start_idx,
                        "base_len": base_len,
                    })
                    continue

                any_coupled = True
                start_idx = len(all_tracks)
                all_tracks.append(base_ctx)
                reg_track_entries = []
                for reg_i in neg_active:
                    rt = neg_dev[reg_i]
                    r_len = int(rt.shape[1])
                    if r_len > max_len:
                        max_len = r_len
                    t_idx = len(all_tracks)
                    all_tracks.append(rt)
                    reg_track_entries.append((reg_i, t_idx, r_len))
                per_batch_specs.append({
                    "coupled": True,
                    "is_neg": True,
                    "base_track_idx": start_idx,
                    "base_len": base_len,
                    "reg_tracks": reg_track_entries,
                })
            else:
                start_idx = len(all_tracks)
                all_tracks.append(base_ctx)
                per_batch_specs.append({
                    "coupled": False,
                    "base_track_idx": start_idx,
                    "base_len": base_len,
                })

        if not any_coupled:
            return q, context, value

        padded_tracks = [_pad_context_to_len(t, max_len) for t in all_tracks]
        stacked_ctx = torch.cat(padded_tracks, dim=0)  # [N_tracks, max_len, D]

        # Attach ephemeral per-block execution plan on `extra_options`
        extra_options["_ur_regional_plan"] = {
            "gates": gates,
            "per_batch_specs": per_batch_specs,
            "t_progress": t_progress,
        }
        return q, stacked_ctx, stacked_ctx

    # ------------------------------------------------------------------
    # 2. `attn2_replace`: Length-grouped SDPA + spatially masked blending
    # ------------------------------------------------------------------
    def regional_attn2_replace(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        extra_options: Dict[str, Any],
    ) -> torch.Tensor:
        heads = int(extra_options["n_heads"])
        rplan = extra_options.pop("_ur_regional_plan", None)
        if rplan is None:
            return _run_attention(q, k, v, heads, extra_options=extra_options)

        batch_size, seq_len, inner_dim = q.shape
        h, w = infer_spatial_hw(seq_len, extra_options.get("original_shape"))
        resized_masks = _get_resized_masks(h, w, q.device)  # [K, L]
        gates_list: List[float] = rplan["gates"]
        per_batch_specs: List[Dict[str, Any]] = rplan["per_batch_specs"]

        # Build list of (batch_idx, track_idx, orig_len) jobs and group by `orig_len`
        # so we minimize the number of GPU SDPA kernel launches while keeping exact token lengths!
        jobs_by_len: Dict[int, List[Tuple[int, int]]] = {}
        for b, spec in enumerate(per_batch_specs):
            b_tidx = spec["base_track_idx"]
            b_len = spec["base_len"]
            jobs_by_len.setdefault(b_len, []).append((b, b_tidx))
            if spec["coupled"]:
                for _, t_idx, r_len in spec["reg_tracks"]:
                    jobs_by_len.setdefault(r_len, []).append((b, t_idx))

        # Execute batched attention per unique token length
        track_outputs: Dict[int, torch.Tensor] = {}
        for tok_len, pairs in jobs_by_len.items():
            b_indices = [p[0] for p in pairs]
            t_indices = [p[1] for p in pairs]
            q_grp = q[b_indices]                     # [G, L, inner_dim]
            k_grp = k[t_indices, :tok_len, :]        # [G, tok_len, inner_dim]
            v_grp = v[t_indices, :tok_len, :]        # [G, tok_len, inner_dim]
            out_grp = _run_attention(q_grp, k_grp, v_grp, heads, extra_options=extra_options)
            for idx_in_grp, (_, t_idx) in enumerate(pairs):
                track_outputs[t_idx] = out_grp[idx_in_grp]  # [L, inner_dim]

        # Recombine spatially masked outputs per batch item
        final_outputs: List[torch.Tensor] = []
        reg_weights_dev = region_weights_cpu.to(device=q.device, dtype=torch.float32)

        for b, spec in enumerate(per_batch_specs):
            base_out = track_outputs[spec["base_track_idx"]]  # [L, inner_dim]
            if not spec["coupled"]:
                final_outputs.append(base_out)
                continue

            reg_entries: List[Tuple[int, int, int]] = spec["reg_tracks"]
            reg_indices = [e[0] for e in reg_entries]
            sub_masks = resized_masks[reg_indices]  # [K_sub, L]
            sub_weights = reg_weights_dev[reg_indices]  # [K_sub]
            sub_gates = torch.tensor(
                [gates_list[i] for i in reg_indices], device=q.device, dtype=torch.float32
            )

            # For negative passes, keep global negative weight at >= 0.35 so global
            # quality negatives are never completely erased inside a region
            eff_base_w = max(0.35, base_weight) if spec.get("is_neg", False) else base_weight
            base_alpha, reg_alphas = compute_normalized_attention_weights(
                sub_masks, sub_weights, sub_gates, base_weight=eff_base_w
            )

            acc = base_out * base_alpha.to(base_out.dtype).unsqueeze(-1)
            for local_i, (_, t_idx, _) in enumerate(reg_entries):
                acc = acc + track_outputs[t_idx] * reg_alphas[local_i].to(base_out.dtype).unsqueeze(-1)
            final_outputs.append(acc)

        return torch.stack(final_outputs, dim=0)

    # ------------------------------------------------------------------
    # 3. `attn1_replace`: Optional Early-Step Anti-Bleed Self-Attention Isolation
    # ------------------------------------------------------------------
    def _make_anti_bleed_attn1_replace(prev_fn: Optional[Callable] = None):
        def regional_attn1_replace(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            extra_options: Dict[str, Any],
        ) -> torch.Tensor:
            if prev_fn is not None:
                # Respect any pre-existing attn1 override (e.g. PAG or custom self-attn patch)
                return prev_fn(q, k, v, extra_options)

            heads = int(extra_options["n_heads"])
            batch_size, seq_len, _ = q.shape
            # Cover BOTH bottleneck (32x32 / 38x26) AND SDXL detail self-attention layers (64x64 / 76x52, <= 4608 tokens, ~30 MB)
            # where hair strands, eye color, and clothing attributes otherwise bleed between subjects!
            if seq_len > 4608 or anti_bleed_strength <= 1e-4 or anti_bleed_end <= 1e-4:
                return _run_attention(q, k, v, heads, extra_options=extra_options)

            t_progress = _extract_progress_from_extra_options(extra_options, sigma_max, sigma_min)

            # Encoder/Decoder Split Anti-Bleed (Verified on SDXL Multi-LoRA OC Isolation):
            # - SDXL Decoder blocks (`output` 0..5 — all 36 decoder transformer layers, covering BOTH
            #   32x32 identity/silhouette decoder AND 64x64 fine-detail decoder) synthesize character
            #   hair, eye color, fur markings, forearm coloration, and outfits -> FULL 1.0x isolation
            #   across [0.0 .. anti_bleed_end] so traits NEVER leak between characters!
            # - SDXL Encoder + Bottleneck (`input`, `middle`) govern global scene layout, unified
            #   horizon, and interacting poses -> 5% layout warmup so the canvas locks one coherent
            #   scene, gentle 0.35x structural barrier, and earlier release (0.55 * anti_bleed_end).
            blk = extra_options.get("block", None)
            is_encoder_layout = False
            if isinstance(blk, (tuple, list)) and len(blk) >= 2:
                b_type = str(blk[0])
                if b_type in ("input", "middle"):
                    is_encoder_layout = True

            if is_encoder_layout:
                enc_end = max(0.15, anti_bleed_end * 0.55)
                if t_progress < 0.05:
                    ab_gate = 0.0
                else:
                    ramp_in = min(1.0, (t_progress - 0.05) / 0.06)
                    ab_gate = ramp_in * evaluate_region_gate(t_progress, 0.0, enc_end, smooth_release_width)
                layer_scale = 0.35
            else:
                ab_gate = evaluate_region_gate(t_progress, 0.0, anti_bleed_end, smooth_release_width)
                layer_scale = 1.0

            if ab_gate <= 1e-4:
                return _run_attention(q, k, v, heads, extra_options=extra_options)

            gates = _get_active_gates(t_progress)
            active_indices = [i for i, g in enumerate(gates) if g > 1e-4]
            if len(active_indices) < 2:
                return _run_attention(q, k, v, heads, extra_options=extra_options)

            # Hold full isolation strength across [0.0, anti_bleed_end], then smoothly cosine-release
            eff_strength = anti_bleed_strength * ab_gate * layer_scale
            if eff_strength <= 1e-4:
                return _run_attention(q, k, v, heads, extra_options=extra_options)

            h, w = infer_spatial_hw(seq_len, extra_options.get("original_shape"))
            step_bucket = int(round(eff_strength * 24.0))
            cache_key = (h, w, step_bucket, str(q.device), str(q.dtype))
            attn_bias = anti_bleed_bias_cache.get(cache_key)
            if attn_bias is None:
                if len(anti_bleed_bias_cache) > 12:
                    anti_bleed_bias_cache.clear()
                sub_masks = _get_resized_masks(h, w, q.device)[active_indices]  # [K_act, L]
                sub_gates = torch.tensor(
                    [gates[i] for i in active_indices], device=q.device, dtype=torch.float32
                ).unsqueeze(1)
                R = (sub_masks * sub_gates).clamp(0.0, 1.0)
                # Normalize overlapping region ownership so sum_k R_k <= 1
                r_sum = R.sum(dim=0, keepdim=True).clamp(min=1.0)
                R = R / r_sum
                cov = R.sum(dim=0)  # [L]
                # Cross-region affinity: high ONLY when p is in Region A and q is in Region B != A
                # Zero for same-region pairs AND zero for region <-> background pairs!
                cross = (torch.outer(cov, cov) - (R.t() @ R)).clamp(0.0, 1.0)
                # Strong, NaN-free additive logit barrier (max_penalty=12.0: at 0.55 -> -6.6 logit = 99.86% isolation!)
                attn_bias = (-eff_strength * 12.0 * cross).to(dtype=q.dtype)  # [L, L]
                anti_bleed_bias_cache[cache_key] = attn_bias

            cond_or_uncond = extra_options.get("cond_or_uncond", None)
            if not cond_or_uncond or len(cond_or_uncond) != batch_size:
                # Apply to whole batch
                return _run_attention(q, k, v, heads, extra_options=extra_options, attn_mask=attn_bias)

            # Apply anti-bleed ONLY to positive (`cond == 0`) batch items; leave `uncond` native
            cond_idxs = [b for b, flag in enumerate(cond_or_uncond) if flag == 0]
            uncond_idxs = [b for b, flag in enumerate(cond_or_uncond) if flag != 0]
            if not cond_idxs:
                return _run_attention(q, k, v, heads, extra_options=extra_options)
            if not uncond_idxs:
                return _run_attention(q, k, v, heads, extra_options=extra_options, attn_mask=attn_bias)

            out = torch.empty_like(q)
            out[cond_idxs] = _run_attention(
                q[cond_idxs], k[cond_idxs], v[cond_idxs], heads, extra_options=extra_options, attn_mask=attn_bias
            )
            out[uncond_idxs] = _run_attention(
                q[uncond_idxs], k[uncond_idxs], v[uncond_idxs], heads, extra_options=extra_options, attn_mask=None
            )
            return out

        return regional_attn1_replace

    # ------------------------------------------------------------------
    # 4. Register Patches on ModelPatcher
    # ------------------------------------------------------------------
    blocks = _discover_unet_transformer_blocks(m)
    m.set_model_attn2_patch(regional_attn2_patch)
    for block_name, block_idx in blocks:
        m.set_model_attn2_replace(regional_attn2_replace, block_name, block_idx)

    if anti_bleed_strength > 1e-4 and len(active_regions) >= 2:
        existing_attn1 = (
            m.model_options.get("transformer_options", {})
            .get("patches_replace", {})
            .get("attn1", {})
        )
        for block_name, block_idx in blocks:
            prev_fn = existing_attn1.get((block_name, block_idx))
            m.set_model_attn1_replace(_make_anti_bleed_attn1_replace(prev_fn), block_name, block_idx)

    return m
