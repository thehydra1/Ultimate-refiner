"""
Model Patching Engines for Hydra's Refiner Nodes (Ultimate Refiner):
1. Architecture Auto-Detection (SDXL UNet vs. Anima Cosmos DiT, Krea 2 MMDiT, Ideogram 4 FP8 Single-Stream DiT)
2. FreeU V2 (Fourier-space UNet backbone & skip connection modulation with step-window gating)
3. DiT FreeU (Attention vs. MLP residual spectral balancer with orthonormal 2D Fourier basis)
4. PAG (Perturbed Attention Guidance — aligned with `comfy_extras/nodes_pag.py`)
5. SAG (Self-Attention Guidance — aligned with `comfy_extras/nodes_sag.py`)
6. APG (Adaptive Projected Guidance), Rescale CFG, Spectral 3-Band CFG & Smart Cross-Modulation
7. Split-Brain Timestep (Depth-wise Sigma / AdaLN Decoupler for SDXL UNet & DiT)

UNet Fourier skip-connection filtering concept & baseline math adapted from FreeU
(Copyright (c) 2023 Chenyang Si, MIT License). See THIRD_PARTY_NOTICES.md.
"""

import math
import weakref
from typing import Tuple, Optional, Dict, Any, List
import torch
import torch.nn.functional as F

from .presets import normalize_architecture_name
from .detail_daemon import (
    _get_cached_sigmas_cpu,
    estimate_step_progress_from_sigma,
    evaluate_detail_daemon_at_t,
    is_partial_denoise_schedule,
)


def detect_model_architecture(model, user_choice: str = "Auto-Detect") -> Tuple[str, bool, bool]:
    """
    Determines the active model architecture and returns:
    `(resolved_arch_name, is_unet, is_flow_matching)`
    """
    if user_choice and user_choice != "Auto-Detect":
        canon = normalize_architecture_name(user_choice)
        is_unet = "SDXL" in canon or "UNet" in canon
        is_flow = not is_unet
        return canon, is_unet, is_flow

    inner_model = getattr(model, "model", None)
    model_config = getattr(inner_model, "model_config", None)
    unet_config: Dict[str, Any] = getattr(model_config, "unet_config", {}) if model_config else {}
    diffusion_model = getattr(inner_model, "diffusion_model", None)

    dm_name = diffusion_model.__class__.__name__.lower() if diffusion_model is not None else ""
    inner_name = inner_model.__class__.__name__.lower() if inner_model is not None else ""
    class_name = f"{dm_name} {inner_name}".strip()
    config_name = model_config.__class__.__name__.lower() if model_config is not None else ""
    image_model_tag = str(unet_config.get("image_model", "")).lower() if isinstance(unet_config, dict) else ""
    combined_id = f"{class_name} {config_name} {image_model_tag}"

    model_sampling = None
    try:
        model_sampling = model.get_model_object("model_sampling")
    except Exception:
        model_sampling = getattr(inner_model, "model_sampling", None)

    sigma_max = 14.6146
    if model_sampling is not None:
        smx = getattr(model_sampling, "sigma_max", None)
        if smx is not None:
            try:
                sigma_max = float(smx.detach().reshape(-1)[0]) if isinstance(smx, torch.Tensor) else float(smx)
            except Exception:
                pass

    if "ideogram" in combined_id or unet_config.get("num_layers") == 34:
        return "Ideogram 4 FP8", False, True

    if "anima" in combined_id or "cosmos" in combined_id:
        return "Anima", False, True

    if "krea" in combined_id or "mmdit" in combined_id or "singlestreamdit" in dm_name:
        return "Krea 2 RAW", False, True

    if any(tok in combined_id for tok in ("minimax", "h3_image", "h3image", "flux", "qwen", "wan", "lumina", "hunyuan", "fibo", "moss", "omnigen", "hidream", "zimage")):
        return "Anima", False, True

    has_unet_blocks = (
        diffusion_model is not None
        and hasattr(diffusion_model, "output_blocks")
        and hasattr(diffusion_model, "middle_block")
    )

    if sigma_max <= 1.05 and not has_unet_blocks:
        return "Anima", False, True

    return "SDXL", True, False


_FOURIER_MASK_CACHE: Dict[Tuple[Any, int, int, int, float, bool], torch.Tensor] = {}
_GAUSSIAN_KERNEL_CACHE: Dict[Tuple[Any, int, int, float], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_model_sigma_bounds(model, is_flow_matching: bool = False) -> Tuple[float, float]:
    """
    Extracts `(sigma_max, sigma_min)` as Python floats once at patch registration time
    so UNet hooks never need to query `model_sampling` or call `.item()` per block.
    """
    s_max = 1.0 if is_flow_matching else 14.614642
    s_min = 0.001 if is_flow_matching else 0.0291675
    if model is None:
        return s_max, s_min
    model_sampling = None
    try:
        model_sampling = model.get_model_object("model_sampling")
    except Exception:
        inner = getattr(model, "model", None)
        model_sampling = getattr(inner, "model_sampling", None)
    if model_sampling is not None:
        try:
            smx = getattr(model_sampling, "sigma_max", None)
            smn = getattr(model_sampling, "sigma_min", None)
            if smx is not None:
                s_max = float(smx.detach().reshape(-1)[0]) if isinstance(smx, torch.Tensor) else float(smx)
            if smn is not None:
                s_min = float(smn.detach().reshape(-1)[0]) if isinstance(smn, torch.Tensor) else float(smn)
        except Exception:
            pass
    return s_max, s_min


def _extract_sigma_float_fast(sigmas: Optional[torch.Tensor]) -> float:
    """
    Reads scalar sigma safely without caching by `id(sigmas)` (which can collide across steps
    under `torch.inference_mode()` when temporary `timestep` tensor addresses are reused).
    """
    if sigmas is None:
        return 1.0
    if not isinstance(sigmas, torch.Tensor):
        return float(sigmas)
    try:
        return float(sigmas.detach().reshape(-1)[0])
    except Exception:
        return 1.0


def _resolve_step_info_cached(
    transformer_options: dict,
    s_max: float,
    s_min: float,
    is_flow_matching: bool,
    local_slot: list,
) -> Optional[Tuple[float, float, float, bool, bool]]:
    """
    Returns `(sigma_val, t_prog, local_t_prog, is_partial, has_sigmas)` with at most ONE
    GPU->CPU scalar read per outer sampling step across all 70+ attention/output blocks.
    Checks shared `transformer_options["_ur_step_info"]` first, then a 1-slot weakref
    cache keyed by the current step's `sigmas` tensor object identity.
    """
    sigmas = transformer_options.get("sigmas", None)
    sig_ver = (
        (int(sigmas._version) if (isinstance(sigmas, torch.Tensor) and not sigmas.is_inference()) else 0)
        if isinstance(sigmas, torch.Tensor)
        else 0
    )
    step_info = transformer_options.get("_ur_step_info", None)
    if step_info is not None:
        if len(step_info) >= 7:
            if sigmas is None or (step_info[5] is sigmas and step_info[6] == sig_ver):
                return (
                    float(step_info[0]),
                    float(step_info[1]),
                    float(step_info[2]),
                    bool(step_info[3]),
                    bool(step_info[4]),
                )
        elif len(step_info) >= 5:
            return (
                float(step_info[0]),
                float(step_info[1]),
                float(step_info[2]),
                bool(step_info[3]),
                bool(step_info[4]),
            )
        else:
            return (
                float(step_info[0]),
                float(step_info[1]),
                float(step_info[1]),
                bool(step_info[2]),
                bool(step_info[3]),
            )

    if sigmas is None:
        return None

    if local_slot[0] is not None:
        cached_sig = local_slot[0]()
        if cached_sig is sigmas and local_slot[1] == sig_ver and local_slot[2] is not None:
            info = local_slot[2]
            transformer_options["_ur_step_info"] = (
                info[0], info[1], info[2], info[3], info[4], sigmas, sig_ver
            )
            return info

    sigma_val = _extract_sigma_float_fast(sigmas)
    sample_sigmas = transformer_options.get("sample_sigmas", None)
    has_sigmas = sample_sigmas is not None and isinstance(sample_sigmas, torch.Tensor) and len(sample_sigmas) > 2
    is_partial = is_partial_denoise_schedule(
        sample_sigmas, s_max=s_max, is_flow_matching=is_flow_matching, transformer_options=transformer_options
    )
    t_prog = estimate_step_progress_from_sigma(
        sigma_val,
        is_flow_matching=is_flow_matching,
        sample_sigmas=sample_sigmas,
        s_max=s_max,
        s_min=s_min,
        transformer_options=transformer_options,
    )
    local_t_prog = t_prog
    if has_sigmas:
        try:
            active_sigs = _get_cached_sigmas_cpu(sample_sigmas, transformer_options=transformer_options)[:-1]
            idx = int((active_sigs - sigma_val).abs().argmin())
            local_t_prog = float(max(0.0, min(1.0, idx / float(max(1, len(active_sigs) - 1)))))
        except Exception:
            pass

    info = (sigma_val, t_prog, local_t_prog, is_partial, has_sigmas)
    transformer_options["_ur_step_info"] = (
        sigma_val, t_prog, local_t_prog, is_partial, has_sigmas, sigmas, sig_ver
    )
    if isinstance(sigmas, torch.Tensor):
        try:
            local_slot[0] = weakref.ref(sigmas)
            local_slot[1] = sig_ver
            local_slot[2] = info
        except TypeError:
            pass
    return info


@torch.no_grad()
def _fourier_filter(x: torch.Tensor, threshold: int, scale: float, preserve_dc: bool = False) -> torch.Tensor:
    """
    Applies a Hermitian-symmetric low-frequency real 2D Fourier filter (`rfftn`/`irfftn`)
    multiplier `scale` to spatial tensor `x`. Runs in float32 to prevent half/fp8 FFT
    precision errors, using a cached `[1, 1, H, W // 2 + 1]` mask (2x faster & half memory vs complex fftn).
    """
    orig_dtype = x.dtype
    x_f32 = x.float()
    _, _, H, W = x_f32.shape

    key = (x.device, H, W, int(threshold), round(float(scale), 4), bool(preserve_dc))
    mask = _FOURIER_MASK_CACHE.get(key)
    if mask is None:
        th = max(0, int(threshold))
        fy_idx = torch.fft.fftfreq(H, d=1.0 / float(H), device=x.device).abs().view(1, 1, H, 1)
        fx_idx = torch.fft.rfftfreq(W, d=1.0 / float(W), device=x.device).abs().view(1, 1, 1, W // 2 + 1)
        low_region = (fy_idx <= float(th) + 1e-4) & (fx_idx <= float(th) + 1e-4)
        mask = torch.where(low_region, torch.tensor(float(scale), device=x.device, dtype=torch.float32), torch.ones((1, 1, H, W // 2 + 1), device=x.device, dtype=torch.float32))
        if preserve_dc:
            # Keep the exact (0, 0) zero-frequency DC mean untouched so skip connection ambient darkness is preserved
            mask[..., 0, 0] = 1.0
        if len(_FOURIER_MASK_CACHE) > 64:
            _FOURIER_MASK_CACHE.clear()
        _FOURIER_MASK_CACHE[key] = mask

    x_freq = torch.fft.rfftn(x_f32, dim=(-2, -1))
    x_filtered = torch.fft.irfftn(x_freq * mask, s=(H, W), dim=(-2, -1))
    return x_filtered.to(orig_dtype)


def apply_freeu_v2(
    model,
    enabled: bool = True,
    b1: float = 1.1,
    b2: float = 1.2,
    s1: float = 0.9,
    s2: float = 0.2,
    start_pct: float = 0.0,
    end_pct: float = 1.0,
    is_unet: bool = True,
    preserve_dc_luminance: bool = False,
    full_denoise_overrides: Optional[Dict[str, Any]] = None,
):
    """
    Applies FreeU V2 with step-window gating (`start_pct` to `end_pct`).
    - Automatically bypasses if `is_unet` is False (e.g., on Anima, Krea 2, or Ideogram 4 FP8).
    - Automatically bypasses on partial-denoise schedules (`sample_sigmas[0] < s_max * 0.78`, e.g. USDU / HiresFix)
      so skip connections (`s2`) are never suppressed inside tiled upscaling passes!
    - On 100%-denoise base schedules, uses `full_denoise_overrides` (when provided) so `highres_bbox_reduction`
      never alters the 1MP base generation seed composition!
    """
    fd = full_denoise_overrides or {}
    fd_enabled = bool(fd.get("freeu_enabled", enabled))
    if (not enabled and not fd_enabled) or not is_unet:
        return model

    fd_b1 = float(fd.get("freeu_b1", b1))
    fd_b2 = float(fd.get("freeu_b2", b2))
    fd_s1 = float(fd.get("freeu_s1", s1))
    fd_s2 = float(fd.get("freeu_s2", s2))
    fd_start = float(fd.get("freeu_start", start_pct))
    fd_end = float(fd.get("freeu_end", end_pct))

    is_noop_red = (
        abs(b1 - 1.0) < 1e-4
        and abs(b2 - 1.0) < 1e-4
        and abs(s1 - 1.0) < 1e-4
        and abs(s2 - 1.0) < 1e-4
    )
    is_noop_fd = (
        abs(fd_b1 - 1.0) < 1e-4
        and abs(fd_b2 - 1.0) < 1e-4
        and abs(fd_s1 - 1.0) < 1e-4
        and abs(fd_s2 - 1.0) < 1e-4
    )
    if is_noop_red and is_noop_fd:
        return model

    scale_dict_red = {1280: (b1, s1), 640: (b2, s2)}
    scale_dict_fd = {1280: (fd_b1, fd_s1), 640: (fd_b2, fd_s2)}
    s_max, s_min = _get_model_sigma_bounds(model, is_flow_matching=False)
    has_window_gate = (start_pct > 0.0 or end_pct < 1.0) or (fd_start > 0.0 or fd_end < 1.0)
    lock_dc = bool(preserve_dc_luminance)
    step_slot: list = [None, 0, None]

    def output_block_patch(h: torch.Tensor, hsp: torch.Tensor, transformer_options: dict):
        if transformer_options.get("_ur_in_tiled_upscaler", False):
            return h, hsp
        info = _resolve_step_info_cached(transformer_options, s_max, s_min, False, step_slot)
        if info is not None:
            _, t_prog, _, is_partial, _ = info
            if is_partial:
                return h, hsp
            use_fd = bool(fd) and (not is_partial)
            cur_start = fd_start if use_fd else start_pct
            cur_end = fd_end if use_fd else end_pct
            if has_window_gate and (t_prog < cur_start or t_prog > cur_end):
                return h, hsp
            active_scale_dict = scale_dict_fd if use_fd else scale_dict_red
        else:
            active_scale_dict = scale_dict_fd if bool(fd) else scale_dict_red

        channels = int(h.shape[1])
        scale = active_scale_dict.get(channels, None)
        if scale is not None:
            backbone_scale, skip_scale = scale
            hidden_mean = h.mean(dim=1, keepdim=True)
            B = hidden_mean.shape[0]
            hidden_max, _ = torch.max(hidden_mean.view(B, -1), dim=-1, keepdim=True)
            hidden_min, _ = torch.min(hidden_mean.view(B, -1), dim=-1, keepdim=True)
            denom = (hidden_max - hidden_min).clamp(min=1e-6)
            hidden_mean = (hidden_mean - hidden_min.unsqueeze(2).unsqueeze(3)) / denom.unsqueeze(2).unsqueeze(3)
            # Sharpen backbone mask (`hidden_mean ** 1.5`) so FreeU backbone amplification focuses on the
            # primary subject instead of boosting weak background activations into miniature character clones!
            hidden_focus = hidden_mean.clamp(0.0, 1.0) ** 1.5

            half_c = channels // 2
            if lock_dc:
                orig_mean = h[:, :half_c].mean(dim=(-2, -1), keepdim=True)
                scaled_h = h[:, :half_c] * ((backbone_scale - 1.0) * hidden_focus + 1.0)
                new_mean = scaled_h.mean(dim=(-2, -1), keepdim=True)
                h[:, :half_c] = scaled_h - (new_mean - orig_mean)
            else:
                h[:, :half_c] = h[:, :half_c] * ((backbone_scale - 1.0) * hidden_focus + 1.0)
            hsp_filtered = _fourier_filter(hsp, threshold=1, scale=skip_scale, preserve_dc=lock_dc)
            # Protect encoder skip connections (`hsp`) so style LoRAs in encoder `input_blocks`
            # retain their full surface rendering & shading smoothness while still preventing BG clones!
            bg_protect = (0.48 + (1.0 - hidden_focus) * 0.34).clamp(0.0, 0.85).to(dtype=hsp.dtype)
            if bg_protect.shape[-2:] != hsp.shape[-2:]:
                bg_protect = F.interpolate(bg_protect.float(), size=hsp.shape[-2:], mode="bilinear", align_corners=False).to(dtype=hsp.dtype)
            hsp = torch.lerp(hsp_filtered, hsp, bg_protect)

        return h, hsp

    model.set_model_output_block_patch(output_block_patch)
    return model


def _should_skip_attention_focus_dit(model) -> bool:
    """
    Returns True for real DiTs where pre-projection `attn1_patch` QK temperature scaling is either:
    1. Mathematically cancelled out by downstream QK-RMSNorm (Cosmos / Anima, Ideogram 4, MOSS), OR
    2. Disables fused attention/RoPE/KV-prefix kernels (Qwen-Image-2.1 `rms_rope`/`prefix_cache`,
       Flux/Chroma chunked attention).
    """
    dm = getattr(getattr(model, "model", None), "diffusion_model", None)
    if dm is None:
        return False
    dm_name = dm.__class__.__name__.lower()
    if any(tok in dm_name for tok in ("cosmos", "minitraindit", "anima", "qwenimage21", "qwen_image21", "flux", "chroma", "ideogram", "moss")):
        return True
    if hasattr(dm, "prefix_cache") or hasattr(dm, "double_blocks"):
        return True
    blocks, _ = _discover_dit_blocks(dm)
    if blocks:
        b0 = blocks[0]
        sa = getattr(b0, "self_attn", getattr(b0, "attention", getattr(b0, "attn", None)))
        if sa is not None and (
            (hasattr(sa, "q_norm") and hasattr(sa, "k_norm"))
            or (hasattr(sa, "norm_q") and hasattr(sa, "norm_k"))
            or hasattr(sa, "qknorm")
        ):
            return True
    return False


def apply_attention_focus(
    model,
    enabled: bool = True,
    scale: float = 1.10,
    start_pct: float = 0.20,
    end_pct: float = 0.85,
    early_creative_warmth: float = 0.0,
    is_flow_matching: bool = False,
    full_denoise_overrides: Optional[Dict[str, Any]] = None,
):
    """
    Applies Step-Gated Self-Attention Temperature Scaling via `set_model_attn1_patch`.
    - Strictly returns `model` with zero hooks attached when `enabled=False` or on QK-RMSNorm /
      fused-kernel DiTs (Anima/Cosmos, Qwen-2.1, Flux, Ideogram 4, MOSS).
    - Caches step progress once per outer step (zero per-block `.cpu()` syncs) and avoids
      redundant `value_attn1.contiguous()` copies.
    """
    fd = full_denoise_overrides or {}
    fd_enabled = bool(fd.get("attn_focus_enabled", enabled))
    if not enabled and not fd_enabled:
        return model

    if _should_skip_attention_focus_dit(model):
        return model

    fd_scale = float(fd.get("attn_focus_scale", scale))
    fd_start = float(fd.get("attn_focus_start", start_pct))
    fd_end = float(fd.get("attn_focus_end", end_pct))
    fd_warmth = 0.0
    if bool(fd.get("cads_enabled", False)):
        fd_warmth += float(fd.get("cads_creativity", 0.0))
    if bool(fd.get("weirdness_enabled", False)):
        fd_warmth += float(fd.get("weirdness_amount", 0.0)) * 0.65
    if not fd:
        fd_warmth = early_creative_warmth

    active_focus_red = bool(enabled) and abs(scale - 1.0) > 1e-4
    active_warmth_red = bool(enabled) and early_creative_warmth > 1e-4
    active_focus_fd = bool(fd_enabled) and abs(fd_scale - 1.0) > 1e-4
    active_warmth_fd = bool(fd_enabled) and fd_warmth > 1e-4
    if not (active_focus_red or active_warmth_red or active_focus_fd or active_warmth_fd):
        return model

    eff_scale_red = 1.0 + (float(scale) - 1.0) * 0.50
    eff_scale_fd = 1.0 + (float(fd_scale) - 1.0) * 0.50
    q_k_mult_red = math.sqrt(max(0.5, min(2.0, eff_scale_red)))
    warm_qk_mult_red = math.sqrt(max(0.86, 1.0 - min(0.14, float(early_creative_warmth) * 0.18)))
    q_k_mult_fd = math.sqrt(max(0.5, min(2.0, eff_scale_fd)))
    warm_qk_mult_fd = math.sqrt(max(0.86, 1.0 - min(0.14, float(fd_warmth) * 0.18)))

    s_max, s_min = _get_model_sigma_bounds(model, is_flow_matching=is_flow_matching)
    step_slot: list = [None, 0, None]

    def attn1_temperature_patch(
        n: torch.Tensor,
        context_attn1: torch.Tensor,
        value_attn1: torch.Tensor,
        extra_options: Optional[dict] = None,
        **kwargs,
    ):
        is_dict_api = extra_options is None or ("pe" in kwargs) or ("attn_mask" in kwargs)
        eo = extra_options if isinstance(extra_options, dict) else kwargs.get("extra_options", {})
        if not isinstance(eo, dict):
            eo = {}

        def _ret(q_t: torch.Tensor, k_t: torch.Tensor, v_t: torch.Tensor):
            if is_dict_api:
                out = {"q": q_t, "k": k_t, "v": v_t}
                if "pe" in kwargs:
                    out["pe"] = kwargs["pe"]
                if "attn_mask" in kwargs:
                    out["attn_mask"] = kwargs["attn_mask"]
                return out
            return q_t, k_t, v_t

        if eo.get("_ur_in_tiled_upscaler", False):
            return _ret(n, context_attn1, value_attn1)

        info = _resolve_step_info_cached(eo, s_max, s_min, is_flow_matching, step_slot)
        if info is not None:
            _, t_prog, local_t_prog, is_partial, _ = info
        else:
            t_prog = 0.5
            local_t_prog = 0.5
            is_partial = False

        use_fd = bool(fd) and (not is_partial)
        if is_partial:
            return _ret(n, context_attn1, value_attn1)
        cur_focus = active_focus_fd if use_fd else active_focus_red
        cur_warmth = (active_warmth_fd if use_fd else active_warmth_red) and (not is_partial)
        cur_start = fd_start if use_fd else start_pct
        cur_end = fd_end if use_fd else end_pct
        cur_qk_mult = q_k_mult_fd if use_fd else q_k_mult_red
        cur_warm_mult = warm_qk_mult_fd if use_fd else warm_qk_mult_red

        if cur_focus and (cur_start <= local_t_prog <= cur_end):
            q_scaled = (n * cur_qk_mult).contiguous()
            k_scaled = q_scaled if (context_attn1 is n) else (context_attn1 * cur_qk_mult).contiguous()
            return _ret(q_scaled, k_scaled, value_attn1)
        if cur_warmth and t_prog < min(0.20, cur_start):
            q_warm = (n * cur_warm_mult).contiguous()
            k_warm = q_warm if (context_attn1 is n) else (context_attn1 * cur_warm_mult).contiguous()
            return _ret(q_warm, k_warm, value_attn1)
        return _ret(n, context_attn1, value_attn1)

    if hasattr(model, "set_model_attn1_patch"):
        model.set_model_attn1_patch(attn1_temperature_patch)
    return model


@torch.no_grad()
def _gaussian_blur_2d(x: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    """Applies a fast separable 2D Gaussian blur to a 4D `[B, C, H, W]` or 5D `[B, C, T, H, W]` latent tensor."""
    if sigma <= 0.05 or x.ndim < 4:
        return x
    if x.ndim == 5:
        B5, C5, T5, H5, W5 = x.shape
        x_4d = x.permute(0, 2, 1, 3, 4).reshape(B5 * T5, C5, H5, W5)
        out_4d = _gaussian_blur_2d(x_4d, sigma=sigma)
        return out_4d.reshape(B5, T5, C5, H5, W5).permute(0, 2, 1, 3, 4).contiguous()

    kernel_size = int(2 * math.ceil(2.5 * sigma) + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1

    C = int(x.shape[1])
    H, W = int(x.shape[-2]), int(x.shape[-1])
    if H <= 1 and W <= 1:
        return x
    orig_dtype = x.dtype
    x_f32 = x.float()
    pad = kernel_size // 2
    pad_w = min(pad, max(0, W - 1))
    pad_h = min(pad, max(0, H - 1))

    key = (x.device, C, kernel_size, round(float(sigma), 4))
    cached_kernels = _GAUSSIAN_KERNEL_CACHE.get(key)
    if cached_kernels is None:
        coords = torch.arange(kernel_size, dtype=torch.float32, device=x.device) - (kernel_size - 1) / 2.0
        g_1d = torch.exp(-(coords ** 2) / (2.0 * (sigma ** 2)))
        g_1d = g_1d / g_1d.sum()
        k_h = g_1d.view(1, 1, 1, kernel_size).expand(C, 1, 1, kernel_size).contiguous()
        k_v = g_1d.view(1, 1, kernel_size, 1).expand(C, 1, kernel_size, 1).contiguous()
        if len(_GAUSSIAN_KERNEL_CACHE) > 64:
            _GAUSSIAN_KERNEL_CACHE.clear()
        _GAUSSIAN_KERNEL_CACHE[key] = (k_h, k_v)
    else:
        k_h, k_v = cached_kernels

    out = x_f32
    if pad_w > 0:
        if pad_w < pad:
            trim = pad - pad_w
            kw = k_h[:, :, :, trim : kernel_size - trim]
            kw = kw / kw.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        else:
            kw = k_h
        out = F.pad(out, (pad_w, pad_w, 0, 0), mode="reflect")
        out = F.conv2d(out, kw, groups=C)
    if pad_h > 0:
        if pad_h < pad:
            trim = pad - pad_h
            kh = k_v[:, :, trim : kernel_size - trim, :]
            kh = kh / kh.sum(dim=-2, keepdim=True).clamp(min=1e-8)
        else:
            kh = k_v
        out = F.pad(out, (0, 0, pad_h, pad_h), mode="reflect")
        out = F.conv2d(out, kh, groups=C)
    return out.to(orig_dtype)


def _evaluate_calc_cond_batch(model_obj, model_options: dict, x: torch.Tensor, sigma: torch.Tensor, cond):
    """
    Runs a single conditional pass using `comfy.samplers.calc_cond_batch` when running inside ComfyUI,
    or falls back to calling `model_obj(x, sigma)` directly in standalone unit tests.
    """
    try:
        import comfy.samplers  # type: ignore

        out = comfy.samplers.calc_cond_batch(model_obj, [cond], x, sigma, model_options)
        return out[0]
    except Exception:
        if callable(model_obj):
            return model_obj(x, sigma, model_options=model_options)
        raise


def _unwrap_diffusion_model(dm: Any) -> Any:
    """Unwraps `torch.compile` `OptimizedModule` (`_orig_mod`) wrappers to the raw `nn.Module`."""
    while dm is not None and hasattr(dm, "_orig_mod"):
        orig = getattr(dm, "_orig_mod", None)
        if orig is None or orig is dm:
            break
        dm = orig
    return dm


def _strip_fast_guidance_wrappers(container: dict) -> None:
    """
    Removes Ultimate Refiner's no-op-on-PAG `diffusion_model` and `apply_model` wrappers
    (`split_brain_wrapper`, `dit_freeu_wrapper`, marked `_ur_skip_on_fast_guidance = True`)
    from a shallow-copied options dict so ComfyUI's `WrapperExecutor` avoids redundant
    Python call-stack frames during PAG/SAG passes (eliminating CPython 3.12 frame-chunk
    thrashing without disturbing any external custom node or `torch.compile` wrappers).
    """
    wrappers = container.get("wrappers")
    if not isinstance(wrappers, dict):
        return
    target_keys = ("diffusion_model", "apply_model")
    if not any(k in wrappers for k in target_keys):
        return
    wrappers_copy = wrappers.copy()
    for target_key in target_keys:
        if target_key not in wrappers_copy:
            continue
        w_entry = wrappers_copy[target_key]
        if isinstance(w_entry, dict):
            new_w = {}
            for wk, wlist in w_entry.items():
                if isinstance(wlist, list):
                    kept = [fn for fn in wlist if not getattr(fn, "_ur_skip_on_fast_guidance", False)]
                    if kept:
                        new_w[wk] = kept
                else:
                    new_w[wk] = wlist
            if new_w:
                wrappers_copy[target_key] = new_w
            else:
                wrappers_copy.pop(target_key, None)
        elif isinstance(w_entry, list):
            kept = [fn for fn in w_entry if not getattr(fn, "_ur_skip_on_fast_guidance", False)]
            if kept:
                wrappers_copy[target_key] = kept
            else:
                wrappers_copy.pop(target_key, None)
    container["wrappers"] = wrappers_copy


def _make_fast_guidance_options(
    model_options: dict,
    perturbed_attention_fn=None,
    pag_block: str = "middle",
    pag_block_index: int = 0,
) -> dict:
    """
    Constructs lightweight `model_options` for PAG/SAG perturbed passes:
    - Strips `output_block_patch` (FreeU 2D FFTs) and `attn1_patch` (Attention Focus) so the
      perturbed pass does not redundantly execute 2D FFTs across UNet output blocks.
    - Strips Ultimate Refiner's own skipped `diffusion_model` wrappers (`split_brain_wrapper`,
      `dit_freeu_wrapper`) so `WrapperExecutor` does not add redundant stack frames on PAG/SAG.
    - Sets `_ur_fast_guidance_pass = True` so `detail_daemon_unet_wrapper` skips FFT micro-noise,
      band-pass noise, pink noise, and conditioning rotations during the perturbed pass.
    """
    opts = model_options.copy()
    to_orig = opts.get("transformer_options", {})
    to = to_orig.copy() if isinstance(to_orig, dict) else {}
    to["_ur_fast_guidance_pass"] = True

    if "patches" in to and isinstance(to["patches"], dict):
        patches_copy = to["patches"].copy()
        patches_copy.pop("output_block_patch", None)
        patches_copy.pop("attn1_patch", None)
        to["patches"] = patches_copy

    _strip_fast_guidance_wrappers(to)
    _strip_fast_guidance_wrappers(opts)
    opts["transformer_options"] = to

    if perturbed_attention_fn is not None:
        try:
            import comfy.model_patcher  # type: ignore

            opts = comfy.model_patcher.set_model_options_patch_replace(
                opts, perturbed_attention_fn, "attn1", pag_block, pag_block_index
            )
        except Exception:
            patches_replace = to.get("patches_replace", {}).copy()
            attn1_replacements = patches_replace.get("attn1", {}).copy()
            attn1_replacements[(pag_block, pag_block_index)] = perturbed_attention_fn
            attn1_replacements[(pag_block, pag_block_index, 0)] = perturbed_attention_fn
            patches_replace["attn1"] = attn1_replacements
            to["patches_replace"] = patches_replace
            opts["transformer_options"] = to

    return opts


def _select_dit_pag_target(model_or_dm) -> Tuple[Optional[Any], int, Optional[Any]]:
    """
    Locates a single middle transformer block (and its self-attention submodule) on a DiT
    for opt-in single-block identity-V PAG. Returns `(dm, mid_idx, target_mod)` or `(None, -1, None)`
    when the model has no discoverable DiT blocks.
    """
    dm = getattr(getattr(model_or_dm, "model", None), "diffusion_model", None)
    if dm is None:
        dm = getattr(model_or_dm, "diffusion_model", model_or_dm)
    blocks, fam = _discover_dit_blocks(dm)
    if not blocks:
        return None, -1, None
    mid_idx = len(blocks) // 2
    mid_blk = blocks[mid_idx]
    target_mod = None
    if fam == "double" and hasattr(mid_blk, "img_attn"):
        target_mod = mid_blk.img_attn
    else:
        target_mod = getattr(mid_blk, "self_attn", getattr(mid_blk, "attention", getattr(mid_blk, "attn", None)))
    if target_mod is None:
        target_mod = mid_blk
    return dm, mid_idx, target_mod


def _identity_v_attention_override(original_func, *args, **kwargs):
    """
    Single-block DiT identity-V PAG override for ComfyUI's `@wrap_attn` (`optimized_attention` /
    `optimized_attention_masked`). Replaces attention mixing with `I @ V = V` strictly when
    self-attention is executing inside the single target middle DiT block.
    """
    to = kwargs.get("transformer_options", None)
    if not isinstance(to, dict) and len(args) > 5 and isinstance(args[5], dict):
        to = args[5]
    gate_box = to.get("_ur_dit_pag_gate", None) if isinstance(to, dict) else None
    target_idx = to.get("_ur_dit_pag_block_index", -1) if isinstance(to, dict) else -1
    in_target = bool(gate_box and gate_box[0]) or (
        isinstance(to, dict) and target_idx >= 0 and to.get("block_index", -2) == target_idx and not gate_box
    )
    if not in_target or len(args) < 3:
        return original_func(*args, **kwargs)

    q, k, v = args[0], args[1], args[2]
    if not (isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)):
        return original_func(*args, **kwargs)

    skip_reshape = bool(kwargs.get("skip_reshape", False))
    skip_output_reshape = bool(kwargs.get("skip_output_reshape", False))

    # Only perturb self-attention (skip cross-attention where L_q != L_k)
    seq_dim = -2 if (skip_reshape and q.ndim == 4) else 1
    if q.shape[seq_dim] != k.shape[seq_dim]:
        return original_func(*args, **kwargs)

    if skip_reshape and v.ndim == 4:
        if q.ndim == 4 and v.shape[1] != q.shape[1] and v.shape[1] > 0 and (q.shape[1] % v.shape[1] == 0):
            v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
        if skip_output_reshape:
            return v
        B, H, S, D = v.shape
        return v.transpose(1, 2).reshape(B, S, H * D)

    return v


def apply_pag_and_sag(
    model,
    pag_enabled: bool = False,
    pag_scale: float = 1.5,
    pag_start: float = 0.0,
    pag_end: float = 1.0,
    sag_enabled: bool = False,
    sag_scale: float = 0.5,
    sag_blur_sigma: float = 2.0,
    sag_start: float = 0.0,
    sag_end: float = 1.0,
    is_unet: bool = True,
    is_flow_matching: bool = False,
    pag_block: str = "middle",
    pag_block_index: int = 0,
    pag_sigma_start: Optional[float] = None,
    pag_sigma_end: Optional[float] = None,
    highpass_color_lock: bool = False,
    full_denoise_overrides: Optional[Dict[str, Any]] = None,
):
    """
    Patches `set_model_sampler_post_cfg_function` to run step-gated PAG and/or SAG:
    - Attaches zero SAG hooks or Gaussian blur allocations when `sag_scale <= 0` or `not sag_enabled`.
    - On UNet (`is_unet=True`), restricts PAG strictly to `(pag_block, pag_block_index)`.
    - On DiT (`is_unet=False`), guards against unsupported DiTs without UNet `middle_block` `attn1`
      replace; when explicitly enabled on a supported DiT, routes through single-block identity-V PAG
      on the middle transformer block instead of wasting a no-op forward pass.
    - Short-circuits when `CFG == 1.0` (`cond_scale ~= 1.0`) and guards SAG against `uncond is None`.
    """
    fd = full_denoise_overrides or {}
    fd_pag_enabled = bool(fd.get("pag_enabled", pag_enabled))
    fd_pag_scale = float(fd.get("pag_scale", pag_scale))
    fd_pag_start = float(fd.get("pag_start", pag_start))
    fd_pag_end = float(fd.get("pag_end", pag_end))

    fd_sag_enabled = bool(fd.get("sag_enabled", sag_enabled))
    fd_sag_scale = float(fd.get("sag_scale", sag_scale))
    fd_sag_start = float(fd.get("sag_start", sag_start))
    fd_sag_end = float(fd.get("sag_end", sag_end))

    active_pag = (bool(pag_enabled) and float(pag_scale) > 0.0 and float(pag_end) > float(pag_start)) or (
        fd_pag_enabled and fd_pag_scale > 0.0 and fd_pag_end > fd_pag_start
    )
    active_sag = bool(is_unet) and (
        (bool(sag_enabled) and float(sag_scale) > 0.0 and float(sag_end) > float(sag_start))
        or (fd_sag_enabled and fd_sag_scale > 0.0 and fd_sag_end > fd_sag_start)
    )

    # Guard against DiTs that lack both UNet middle_block attn1 replace and discoverable DiT blocks
    dit_pag_target = (None, -1, None)
    if active_pag and not is_unet:
        dit_pag_target = _select_dit_pag_target(model)
        if dit_pag_target[0] is None:
            active_pag = False

    if not active_pag and not active_sag:
        return model

    s_max, s_min = _get_model_sigma_bounds(model, is_flow_matching=is_flow_matching)
    has_explicit_sigma_window = pag_sigma_start is not None or pag_sigma_end is not None
    sig_high = float(pag_sigma_start) if (pag_sigma_start is not None and pag_sigma_start > 0.0) else float("inf")
    sig_low = float(pag_sigma_end) if (pag_sigma_end is not None and pag_sigma_end >= 0.0) else 0.0

    def perturbed_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, extra_options: dict, mask=None):
        return v

    def post_cfg_guidance_fn(args: dict):
        model_options = args["model_options"]
        if model_options.get("_ur_in_tiled_upscaler", False) or model_options.get("transformer_options", {}).get("_ur_in_tiled_upscaler", False):
            return args["denoised"]
        denoised = args["denoised"]
        cond_scale_arg = args.get("cond_scale", None)
        if cond_scale_arg is not None and abs(float(cond_scale_arg) - 1.0) < 1e-4:
            return denoised
        sigma = args["sigma"]

        sigma_val = _extract_sigma_float_fast(sigma)
        if has_explicit_sigma_window and not (sig_low <= sigma_val <= sig_high) and not active_sag:
            return denoised

        to_dict = model_options.get("transformer_options", {})
        sample_sigmas = to_dict.get("sample_sigmas", None)
        has_sigmas = sample_sigmas is not None and isinstance(sample_sigmas, torch.Tensor) and len(sample_sigmas) > 2
        is_partial = is_partial_denoise_schedule(
            sample_sigmas, s_max=s_max, is_flow_matching=is_flow_matching, transformer_options=to_dict
        )

        if is_partial:
            # Partial-denoise schedule (e.g. USDU / FaceDetailer / HiresFix tiles):
            # PAG and SAG require whole-canvas receptive fields; running attention perturbation
            # on cropped sub-tiles causes extra limbs and hallucinated background creatures!
            return denoised

        use_fd = bool(fd) and (not is_partial)

        cur_pag_en = fd_pag_enabled if use_fd else bool(pag_enabled)
        cur_pag_scale = fd_pag_scale if use_fd else float(pag_scale)
        cur_pag_start = fd_pag_start if use_fd else float(pag_start)
        cur_pag_end = fd_pag_end if use_fd else float(pag_end)

        cur_sag_en = fd_sag_enabled if use_fd else bool(sag_enabled)
        cur_sag_scale = fd_sag_scale if use_fd else float(sag_scale)
        cur_sag_start = fd_sag_start if use_fd else float(sag_start)
        cur_sag_end = fd_sag_end if use_fd else float(sag_end)

        if has_sigmas:
            try:
                active_sigs = _get_cached_sigmas_cpu(sample_sigmas, transformer_options=to_dict)[:-1]
                n_st = max(1, len(active_sigs))
                idx = int((active_sigs - sigma_val).abs().argmin())
                t_prog = float(max(0.0, min(1.0, idx / float(max(1, n_st - 1)))))
            except Exception:
                t_prog = estimate_step_progress_from_sigma(
                    sigma_val,
                    is_flow_matching=is_flow_matching,
                    sample_sigmas=sample_sigmas,
                    s_max=s_max,
                    s_min=s_min,
                    transformer_options=to_dict,
                )
        else:
            t_prog = estimate_step_progress_from_sigma(
                sigma_val,
                is_flow_matching=is_flow_matching,
                sample_sigmas=sample_sigmas,
                s_max=s_max,
                s_min=s_min,
                transformer_options=to_dict,
            )

        cond_denoised = args["cond_denoised"]
        run_pag = (
            active_pag
            and cur_pag_en
            and cur_pag_scale > 0.0
            and (cur_pag_start <= t_prog <= cur_pag_end)
            and (not has_explicit_sigma_window or (sig_low <= sigma_val <= sig_high))
            and (cond_denoised is not None)
        )
        run_sag = (
            cur_sag_en
            and cur_sag_scale > 0.0
            and bool(is_unet)
            and (cur_sag_start <= t_prog <= cur_sag_end)
            and (args.get("uncond", None) is not None)
        )

        if not run_pag and not run_sag:
            return denoised

        model_obj = args["model"]
        x = args["input"]
        cond = args.get("cond", None)
        uncond = args.get("uncond", None)
        uncond_denoised = args.get("uncond_denoised", None)
        result = denoised

        # 1. Perturbed Attention Guidance (PAG)
        if run_pag:
            if is_unet:
                pag_opts = _make_fast_guidance_options(
                    model_options,
                    perturbed_attention_fn=perturbed_attention,
                    pag_block=pag_block,
                    pag_block_index=pag_block_index,
                )
                try:
                    pag_denoised = _evaluate_calc_cond_batch(model_obj, pag_opts, x, sigma, cond)
                    pag_delta = cond_denoised - pag_denoised
                    if highpass_color_lock and min(pag_delta.shape[2:]) > 4:
                        # Strip low-frequency color/brightness bleaching from PAG while keeping 100% structural sharpness
                        pag_delta = pag_delta - _gaussian_blur_2d(pag_delta, sigma=2.8)
                    result = result + pag_delta * float(cur_pag_scale)
                except Exception:
                    blurred_pred = _gaussian_blur_2d(cond_denoised, sigma=1.35)
                    result = result + (cond_denoised - blurred_pred) * (float(cur_pag_scale) * 0.35)
            else:
                # Opt-in single-block DiT identity-V PAG on middle transformer block
                _, mid_idx, target_mod = dit_pag_target
                if target_mod is not None:
                    pag_opts = _make_fast_guidance_options(model_options, perturbed_attention_fn=None)
                    pag_to = pag_opts["transformer_options"]
                    gate_box = [False]
                    pag_to["_ur_dit_pag_gate"] = gate_box
                    pag_to["_ur_dit_pag_block_index"] = int(mid_idx)
                    prev_override = pag_to.get("optimized_attention_override", None)
                    if prev_override is not None:
                        def _chained_override(orig_fn, *oa, **okw):
                            return _identity_v_attention_override(
                                lambda *ia, **ikw: prev_override(orig_fn, *ia, **ikw), *oa, **okw
                            )
                        pag_to["optimized_attention_override"] = _chained_override
                    else:
                        pag_to["optimized_attention_override"] = _identity_v_attention_override

                    pag_handles = []
                    if hasattr(target_mod, "register_forward_pre_hook") and hasattr(target_mod, "register_forward_hook"):
                        def _enter_mid(_m, _inp):
                            gate_box[0] = True
                        def _exit_mid(_m, _inp, _out):
                            gate_box[0] = False
                        pag_handles.append(target_mod.register_forward_pre_hook(_enter_mid))
                        pag_handles.append(target_mod.register_forward_hook(_exit_mid))
                    try:
                        pag_denoised = _evaluate_calc_cond_batch(model_obj, pag_opts, x, sigma, cond)
                        pag_delta = cond_denoised - pag_denoised
                        if highpass_color_lock and min(pag_delta.shape[-2:]) > 4:
                            pag_delta = pag_delta - _gaussian_blur_2d(pag_delta, sigma=2.8)
                        result = result + pag_delta * float(cur_pag_scale)
                    except Exception:
                        pass
                    finally:
                        gate_box[0] = False
                        for h in pag_handles:
                            h.remove()

        # 2. Self-Attention Guidance (SAG — strictly gated, zero hooks when sag_scale <= 0)
        if run_sag:
            base_pred = uncond_denoised if uncond_denoised is not None else cond_denoised
            base_cond = uncond if uncond_denoised is not None else cond
            if base_pred is not None and min(base_pred.shape[2:]) > 4:
                spatial_energy = base_pred.abs().mean(dim=1, keepdim=True)
                b_sz = spatial_energy.shape[0]
                threshold = spatial_energy.view(b_sz, -1).mean(dim=-1, keepdim=True).unsqueeze(2).unsqueeze(3)
                attn_mask = (spatial_energy > threshold).to(base_pred.dtype)

                blurred_x0 = _gaussian_blur_2d(base_pred, sigma=float(sag_blur_sigma))
                degraded = blurred_x0 * attn_mask + base_pred * (1.0 - attn_mask)
                degraded_noised = degraded + x - base_pred

                sag_opts = _make_fast_guidance_options(model_options, perturbed_attention_fn=None)
                try:
                    sag_denoised = _evaluate_calc_cond_batch(
                        model_obj, sag_opts, degraded_noised, sigma, base_cond
                    )
                    result = result + (degraded - sag_denoised) * float(cur_sag_scale)
                except Exception:
                    pass

        return result

    model.set_model_sampler_post_cfg_function(post_cfg_guidance_fn)
    return model


def _project_apg_guidance(
    cond: torch.Tensor,
    uncond: torch.Tensor,
    apg_eta: float = 0.85,
) -> torch.Tensor:
    """
    Computes the Adaptive Projected Guidance (APG) update vector `delta_apg` from `cond` and `uncond`
    (in denoised x_0 or v-prediction space).
    Decomposes `diff = cond - uncond` into:
    - `diff_parallel`: component parallel to `cond` (causes saturation burn & highlight clipping)
    - `diff_orthogonal`: component orthogonal to `cond` (adds structure, detail & prompt fidelity)
    Returns `diff_orthogonal + apg_eta * diff_parallel`.
    """
    orig_dtype = cond.dtype
    c_f32 = cond.float()
    u_f32 = uncond.float()
    diff = c_f32 - u_f32

    B = c_f32.shape[0]
    c_flat = c_f32.view(B, -1)
    d_flat = diff.view(B, -1)

    c_norm_sq = (c_flat * c_flat).sum(dim=-1, keepdim=True).clamp(min=1e-6)
    dot_prod = (d_flat * c_flat).sum(dim=-1, keepdim=True)
    proj_scale = (dot_prod / c_norm_sq).view(B, *([1] * (c_f32.ndim - 1)))

    diff_parallel = proj_scale * c_f32
    diff_orthogonal = diff - diff_parallel

    eta = float(max(0.0, min(1.0, apg_eta)))
    delta_apg = diff_orthogonal + eta * diff_parallel
    return delta_apg.to(orig_dtype)


def apply_rescale_cfg(
    model,
    enabled: bool = False,
    multiplier: float = 0.0,
    guidance_mode: str = "Disabled",
    apg_eta: float = 0.85,
    smart_auto_balance: bool = False,
    dd_params: Optional[Dict[str, Any]] = None,
    pag_params: Optional[Dict[str, Any]] = None,
    is_flow_matching: bool = False,
    full_denoise_overrides: Optional[Dict[str, Any]] = None,
    spectral_dc_scale: float = 0.55,
    spectral_mid_scale: float = 1.10,
    spectral_high_early: float = 0.72,
    spectral_high_late: float = 1.06,
    spectral_low_cut: float = 0.06,
    spectral_high_cut: float = 0.36,
):
    """
    Patches `set_model_sampler_cfg_function` using ComfyUI's exact `nodes_model_advanced.py`
    equations (`v-prediction` space for EPS/SDXL and `x_0` space for Flow-Matching models),
    and supports Radial 2D Spectral 3-Band CFG (DC lighting anti-burn + Mid anatomy + Late HF detail).
    Remember that in ComfyUI (`samplers.py` line 596):
        `cfg_result = x - model_options["sampler_cfg_function"](args)`
    So `sampler_cfg_function` MUST return `x_orig - x_0_final`!
    """
    fd = full_denoise_overrides or {}
    fd_enabled = bool(fd.get("rescale_cfg_enabled", enabled))
    fd_multiplier = float(fd.get("rescale_cfg_multiplier", multiplier))
    fd_guidance_mode = str(fd.get("guidance_mode", guidance_mode))
    fd_apg_eta = float(fd.get("apg_eta", apg_eta))
    fd_smart = bool(fd.get("smart_auto_balance", smart_auto_balance))

    fd_dc_scale = float(fd.get("spectral_dc_scale", spectral_dc_scale))
    fd_mid_scale = float(fd.get("spectral_mid_scale", spectral_mid_scale))
    fd_high_early = float(fd.get("spectral_high_early", spectral_high_early))
    fd_high_late = float(fd.get("spectral_high_late", spectral_high_late))
    fd_low_cut = float(fd.get("spectral_low_cut", spectral_low_cut))
    fd_high_cut = float(fd.get("spectral_high_cut", spectral_high_cut))

    use_norm_red = enabled and guidance_mode != "Disabled" and multiplier > 1e-4
    use_norm_fd = fd_enabled and fd_guidance_mode != "Disabled" and fd_multiplier > 1e-4
    if not use_norm_red and not use_norm_fd and not smart_auto_balance and not fd_smart:
        return model

    fd_dd = (
        {
            "enabled": bool(fd.get("detail_daemon_enabled", dd_params.get("enabled", False) if dd_params else False)),
            "amount": float(fd.get("detail_amount", dd_params.get("amount", 0.1) if dd_params else 0.1)),
            "start": float(fd.get("dd_start", dd_params.get("start", 0.2) if dd_params else 0.2)),
            "end": float(fd.get("dd_end", dd_params.get("end", 0.8) if dd_params else 0.8)),
            "bias": float(fd.get("dd_bias", dd_params.get("bias", 0.5) if dd_params else 0.5)),
            "exponent": float(fd.get("dd_exponent", dd_params.get("exponent", 1.0) if dd_params else 1.0)),
            "fade": float(fd.get("dd_fade", dd_params.get("fade", 0.0) if dd_params else 0.0)),
            "smooth": bool(fd.get("dd_smooth", dd_params.get("smooth", True) if dd_params else True)),
        }
        if fd
        else dd_params
    )
    fd_pag = (
        {
            "enabled": bool(fd.get("pag_enabled", pag_params.get("enabled", False) if pag_params else False)),
            "scale": float(fd.get("pag_scale", pag_params.get("scale", 1.3) if pag_params else 1.3)),
            "start": float(fd.get("pag_start", pag_params.get("start", 0.0) if pag_params else 0.0)),
            "end": float(fd.get("pag_end", pag_params.get("end", 1.0) if pag_params else 1.0)),
        }
        if fd
        else pag_params
    )

    mult_red = float(max(0.0, min(1.0, multiplier)))
    eta_red = float(max(0.0, min(1.0, apg_eta)))
    mult_fd = float(max(0.0, min(1.0, fd_multiplier)))
    eta_fd = float(max(0.0, min(1.0, fd_apg_eta)))

    is_flow = is_flow_matching
    is_v_pred = False
    ms = None
    try:
        ms = model.get_model_object("model_sampling")
    except Exception:
        ms = None
    if ms is not None:
        try:
            import comfy.model_sampling  # type: ignore

            if isinstance(ms, comfy.model_sampling.CONST):
                is_flow = True
            if isinstance(ms, comfy.model_sampling.V_PREDICTION):
                is_v_pred = True
        except Exception:
            pass
        if not is_v_pred:
            ms_name = type(ms).__name__.lower()
            if "v_pred" in ms_name or "vpred" in ms_name:
                is_v_pred = True

    s_max, s_min = _get_model_sigma_bounds(model, is_flow_matching=is_flow)

    def _compute_t_progress(sigma, sample_sigmas, has_sigmas, to_dict=None) -> float:
        if sigma is None:
            return 0.5
        sigma_val = _extract_sigma_float_fast(sigma)
        if has_sigmas:
            try:
                active_sigs = _get_cached_sigmas_cpu(sample_sigmas, transformer_options=to_dict)[:-1]
                idx = int((active_sigs - sigma_val).abs().argmin())
                return float(max(0.0, min(1.0, idx / float(max(1, len(active_sigs) - 1)))))
            except Exception:
                pass
        return estimate_step_progress_from_sigma(
            sigma_val,
            is_flow_matching=is_flow,
            sample_sigmas=sample_sigmas,
            s_max=s_max,
            s_min=s_min,
            transformer_options=to_dict,
        )

    def rescale_and_apg_cfg_fn(args: dict):
        x_orig = args["input"]
        cond_scale = float(args["cond_scale"])
        # Short-circuit CFG == 1.0 or CFG-free (input_uncond is None) passes so APG/Rescale/Spectral
        # never treat ComfyUI's dummy zero uncond_denoised as a real negative prediction!
        if abs(cond_scale - 1.0) < 1e-4 or ("input_uncond" in args and args["input_uncond"] is None):
            if "cond" in args and args["cond"] is not None:
                return args["cond"]
            return x_orig - args["cond_denoised"]

        mo = args.get("model_options", {})
        to_dict = mo.get("transformer_options", {}) if isinstance(mo, dict) else {}
        if mo.get("_ur_in_tiled_upscaler", False) or to_dict.get("_ur_in_tiled_upscaler", False):
            # Honor Disabled / Full Bypass strictly on tiled upscaler passes (never leak mult_fd!)
            if not use_norm_red:
                x_0_c = args["cond_denoised"] if args.get("cond_denoised", None) is not None else (x_orig - args["cond"])
                x_0_u = args["uncond_denoised"] if args.get("uncond_denoised", None) is not None else (x_orig - args["uncond"])
                return x_orig - (x_0_u + cond_scale * (x_0_c - x_0_u))
            sigma_tile = args.get("sigma", None)
            cur_mult = mult_red
            cur_gmode_tile = guidance_mode
            is_spec_tile = str(cur_gmode_tile).startswith("Spectral 3-Band")
            cur_dc_tile = max(0.65, float(spectral_dc_scale))
            if (not is_flow) and sigma_tile is not None and "cond" in args and "uncond" in args:
                cond_eps = args["cond"]
                uncond_eps = args["uncond"]
                orig_dtype = x_orig.dtype
                x_orig_f = x_orig.float()
                cond_f = cond_eps.float()
                uncond_f = uncond_eps.float()
                sig = sigma_tile.float().view(sigma_tile.shape[:1] + (1,) * (cond_eps.ndim - 1)).clamp(min=1e-6)
                sig_sq_p1 = sig * sig + 1.0
                sig_norm = torch.sqrt(sig_sq_p1)
                x = x_orig_f / sig_sq_p1
                v_cond = ((x - (x_orig_f - cond_f)) * sig_norm) / sig
                v_uncond = ((x - (x_orig_f - uncond_f)) * sig_norm) / sig
                v_delta = v_cond - v_uncond
                if is_spec_tile and cur_mult > 1e-4:
                    v_spec = _spectral_3band_filter_delta(
                        v_delta,
                        t_prog=0.5,
                        dc_scale=cur_dc_tile,
                        mid_scale=1.0,
                        high_early=1.0,
                        high_late=1.0,
                        low_cut=spectral_low_cut,
                        high_cut=spectral_high_cut,
                    )
                    v_delta = cur_mult * v_spec + (1.0 - cur_mult) * v_delta
                    v_final = v_uncond + cond_scale * v_delta
                else:
                    v_cfg = v_uncond + cond_scale * v_delta
                    if cur_mult > 1e-4:
                        dims = tuple(range(1, v_cond.ndim))
                        ro_pos = torch.std(v_cond, dim=dims, keepdim=True)
                        ro_cfg = torch.std(v_cfg, dim=dims, keepdim=True).clamp(min=1e-8)
                        v_rescaled = v_cfg * (ro_pos / ro_cfg)
                        v_final = cur_mult * v_rescaled + (1.0 - cur_mult) * v_cfg
                    else:
                        v_final = v_cfg
                return (x_orig_f - (x - v_final * sig / sig_norm)).to(orig_dtype)
            x_0_cond = args["cond_denoised"] if args.get("cond_denoised", None) is not None else (x_orig - args["cond"])
            x_0_uncond = args["uncond_denoised"] if args.get("uncond_denoised", None) is not None else (x_orig - args["uncond"])
            delta_tile = x_0_cond - x_0_uncond
            if is_spec_tile and cur_mult > 1e-4:
                d_spec = _spectral_3band_filter_delta(
                    delta_tile,
                    t_prog=0.5,
                    dc_scale=cur_dc_tile,
                    mid_scale=1.0,
                    high_early=1.0,
                    high_late=1.0,
                    low_cut=spectral_low_cut,
                    high_cut=spectral_high_cut,
                )
                delta_tile = cur_mult * d_spec + (1.0 - cur_mult) * delta_tile
                x_0_pred = x_0_uncond + cond_scale * delta_tile
            else:
                x_0_pred = x_0_uncond + cond_scale * delta_tile
                if cur_mult > 1e-4:
                    dims = tuple(range(1, x_0_cond.ndim))
                    ro_pos = torch.std(x_0_cond, dim=dims, keepdim=True)
                    ro_cfg = torch.std(x_0_pred, dim=dims, keepdim=True).clamp(min=1e-8)
                    x_0_rescaled = x_0_pred * (ro_pos / ro_cfg)
                    x_0_pred = cur_mult * x_0_rescaled + (1.0 - cur_mult) * x_0_pred
            return x_orig - x_0_pred
        sigma = args.get("sigma", None)

        sample_sigmas = to_dict.get("sample_sigmas", None)
        has_sigmas = sample_sigmas is not None and isinstance(sample_sigmas, torch.Tensor) and len(sample_sigmas) > 2
        is_partial = is_partial_denoise_schedule(
            sample_sigmas, s_max=s_max, is_flow_matching=is_flow, transformer_options=to_dict
        )
        # If sample_sigmas is absent (e.g. third-party/custom samplers), preserve full-denoise CFG settings
        # instead of silently falling back to partial-denoise tile reduction!
        use_fd = bool(fd) and (not is_partial)

        cur_use_norm = use_norm_fd if use_fd else use_norm_red
        cur_mult = mult_fd if use_fd else mult_red
        cur_eta = eta_fd if use_fd else eta_red
        cur_gmode = fd_guidance_mode if use_fd else guidance_mode
        cur_smart = fd_smart if use_fd else smart_auto_balance

        cur_dc = fd_dc_scale if use_fd else float(spectral_dc_scale)
        cur_mid = fd_mid_scale if use_fd else float(spectral_mid_scale)
        cur_he = fd_high_early if use_fd else float(spectral_high_early)
        cur_hl = fd_high_late if use_fd else float(spectral_high_late)
        cur_lc = fd_low_cut if use_fd else float(spectral_low_cut)
        cur_hc = fd_high_cut if use_fd else float(spectral_high_cut)

        effective_scale = cond_scale
        t_prog_cached: Optional[float] = None

        # 1. Smart Cross-Modulation: Auto-dip CFG slightly when Detail Daemon & PAG peak
        if cur_smart and effective_scale > 1.25 and sigma is not None:
            try:
                cur_dd = fd_dd if use_fd else dd_params
                cur_pag = fd_pag if use_fd else pag_params
                t_prog = _compute_t_progress(sigma, sample_sigmas, has_sigmas, to_dict=to_dict)
                t_prog_cached = t_prog

                dip_factor = 0.0
                if cur_dd and cur_dd.get("enabled"):
                    dd_v = abs(
                        evaluate_detail_daemon_at_t(
                            t_prog,
                            start=cur_dd.get("start", 0.2),
                            end=cur_dd.get("end", 0.8),
                            bias=cur_dd.get("bias", 0.5),
                            amount=cur_dd.get("amount", 0.1),
                            exponent=cur_dd.get("exponent", 1.0),
                            fade=cur_dd.get("fade", 0.0),
                            smooth=cur_dd.get("smooth", True),
                        )
                    )
                    dip_factor += min(0.10, dd_v * 0.25)

                if cur_pag and cur_pag.get("enabled"):
                    p_s = float(cur_pag.get("start", 0.0))
                    p_e = float(cur_pag.get("end", 1.0))
                    if p_s <= t_prog <= p_e:
                        dip_factor += min(0.06, float(cur_pag.get("scale", 1.3)) * 0.025)

                dip_factor = min(0.15, dip_factor)
                effective_scale = 1.0 + (cond_scale - 1.0) * (1.0 - dip_factor)
            except Exception:
                pass

        if abs(effective_scale - 1.0) < 1e-4:
            if "cond" in args and args["cond"] is not None:
                return args["cond"]
            return x_orig - args["cond_denoised"]

        # Extract x_0 denoised predictions (or reconstruct from x_orig - args["cond"] in unit tests)
        x_0_cond = args.get("cond_denoised", None)
        x_0_uncond = args.get("uncond_denoised", None)
        if x_0_cond is None:
            x_0_cond = x_orig - args["cond"]
        if x_0_uncond is None:
            x_0_uncond = x_orig - args["uncond"]

        if not cur_use_norm:
            x_0_plain = x_0_uncond + effective_scale * (x_0_cond - x_0_uncond)
            return x_orig - x_0_plain

        is_spectral = str(cur_gmode).startswith("Spectral 3-Band")
        if is_spectral and t_prog_cached is None:
            t_prog_cached = _compute_t_progress(sigma, sample_sigmas, has_sigmas, to_dict=to_dict)

        # 2A. Flow-Matching or missing sigma: operate directly in x_0 denoised space
        if is_flow or sigma is None:
            if is_spectral:
                base_delta = (
                    _project_apg_guidance(x_0_cond, x_0_uncond, apg_eta=cur_eta)
                    if "APG" in cur_gmode
                    else (x_0_cond - x_0_uncond)
                )
                spec_delta = _spectral_3band_filter_delta(
                    base_delta,
                    t_prog=t_prog_cached if t_prog_cached is not None else 0.5,
                    dc_scale=cur_dc,
                    mid_scale=cur_mid,
                    high_early=cur_he,
                    high_late=cur_hl,
                    low_cut=cur_lc,
                    high_cut=cur_hc,
                    is_flow_matching=True,
                )
                raw_delta = x_0_cond - x_0_uncond
                final_delta = cur_mult * spec_delta + (1.0 - cur_mult) * raw_delta
                x_0_final = x_0_uncond + effective_scale * final_delta
                return x_orig - x_0_final

            if "APG" in cur_gmode:
                delta = _project_apg_guidance(x_0_cond, x_0_uncond, apg_eta=cur_eta)
                x_0_guided = x_0_uncond + effective_scale * delta
            else:
                x_0_guided = x_0_uncond + effective_scale * (x_0_cond - x_0_uncond)

            if cur_gmode.startswith("APG Only"):
                x_0_std_cfg = x_0_uncond + effective_scale * (x_0_cond - x_0_uncond)
                x_0_final = cur_mult * x_0_guided + (1.0 - cur_mult) * x_0_std_cfg
                return x_orig - x_0_final

            dims = tuple(range(1, x_0_cond.ndim))
            ro_pos = x_0_cond.std(dim=dims, keepdim=True)
            ro_cfg = x_0_guided.std(dim=dims, keepdim=True).clamp(min=1e-8)
            x_0_rescaled = x_0_guided * (ro_pos / ro_cfg)
            x_0_final = cur_mult * x_0_rescaled + (1.0 - cur_mult) * x_0_guided
            return x_orig - x_0_final

        # 2B. EPS / SDXL Diffusion Models: use ComfyUI's exact v-prediction space conversion
        # (matches comfy_extras/nodes_model_advanced.py lines 304-322), computed in float32 to
        # prevent fp16 overflow on V-Prediction ZSNR sigma_max (~4518^2 = 2.04e7 > fp16 max 65504).
        cond_eps = args["cond"]
        uncond_eps = args["uncond"]
        orig_dtype = x_orig.dtype
        x_orig_f = x_orig.float()
        cond_f = cond_eps.float()
        uncond_f = uncond_eps.float()
        sig = sigma.float().view(sigma.shape[:1] + (1,) * (cond_eps.ndim - 1)).clamp(min=1e-6)
        sig_sq_p1 = sig * sig + 1.0
        sig_norm = torch.sqrt(sig_sq_p1)

        x = x_orig_f / sig_sq_p1
        v_cond = ((x - (x_orig_f - cond_f)) * sig_norm) / sig
        v_uncond = ((x - (x_orig_f - uncond_f)) * sig_norm) / sig

        if is_spectral:
            if "APG" in cur_gmode:
                delta_x0 = _project_apg_guidance(x_0_cond, x_0_uncond, apg_eta=cur_eta).float()
                v_delta_base = ((x - (x_0_uncond.float() + delta_x0)) * sig_norm) / sig - v_uncond
            else:
                v_delta_base = v_cond - v_uncond
            v_delta_spec = _spectral_3band_filter_delta(
                v_delta_base,
                t_prog=t_prog_cached if t_prog_cached is not None else 0.5,
                dc_scale=cur_dc,
                mid_scale=cur_mid,
                high_early=cur_he,
                high_late=cur_hl,
                low_cut=cur_lc,
                high_cut=cur_hc,
            )
            v_delta_raw = v_cond - v_uncond
            v_spec_cfg = v_uncond + effective_scale * (cur_mult * v_delta_spec + (1.0 - cur_mult) * v_delta_raw)
            if is_v_pred and cur_mult > 1e-4:
                # V-Pred checkpoints require v-space variance matching alongside spectral band shaping;
                # scale the variance-matching blend proportionally by cur_mult so cur_mult=0 -> raw CFG!
                dims = tuple(range(1, v_cond.ndim))
                ro_pos = torch.std(v_cond, dim=dims, keepdim=True)
                ro_cfg = torch.std(v_spec_cfg, dim=dims, keepdim=True).clamp(min=1e-8)
                v_rescaled = v_spec_cfg * (ro_pos / ro_cfg)
                vp_w = 0.65 * cur_mult
                v_final = vp_w * v_rescaled + (1.0 - vp_w) * v_spec_cfg
            else:
                v_final = v_spec_cfg
            return (x_orig_f - (x - v_final * sig / sig_norm)).to(orig_dtype)

        if "APG" in cur_gmode:
            delta_x0 = _project_apg_guidance(x_0_cond, x_0_uncond, apg_eta=cur_eta).float()
            x_0_guided = x_0_uncond.float() + effective_scale * delta_x0
            v_cfg = ((x - x_0_guided) * sig_norm) / sig
        else:
            v_cfg = v_uncond + effective_scale * (v_cond - v_uncond)

        if cur_gmode.startswith("APG Only"):
            v_raw = v_uncond + effective_scale * (v_cond - v_uncond)
            v_final = cur_mult * v_cfg + (1.0 - cur_mult) * v_raw
        else:
            dims = tuple(range(1, v_cond.ndim))
            ro_pos = torch.std(v_cond, dim=dims, keepdim=True)
            ro_cfg = torch.std(v_cfg, dim=dims, keepdim=True).clamp(min=1e-8)
            v_rescaled = v_cfg * (ro_pos / ro_cfg)
            v_final = cur_mult * v_rescaled + (1.0 - cur_mult) * v_cfg

        return (x_orig_f - (x - v_final * sig / sig_norm)).to(orig_dtype)

    model.set_model_sampler_cfg_function(rescale_and_apg_cfg_fn)
    return model


_LATENT_BASIS_CACHE: Dict[Tuple[Any, int, Any], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_latent_luminance_and_temp_basis(
    device: torch.device,
    channels: int,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns `(lum_vec, temp_vec)` shaped `[1, C, 1, 1]` derived directly from ComfyUI's
    `latent_formats.py` (`SDXL.latent_rgb_factors` for 4-channel latents and `Flux`/`SD3`
    for 16-channel latents):
    - For SDXL (4 channels):
      * C0 = +0.728 (Primary positive luminance)
      * C1 = -0.056 (Cool cyan/blue vs warm red)
      * C2 = +0.165 (Warm yellow-green highlight lift)
      * C3 = -0.506 (Negative shadow luminance; positive C3 deepens dark shadows)
    """
    key = (device, int(channels), dtype)
    cached = _LATENT_BASIS_CACHE.get(key)
    if cached is not None:
        return cached

    if channels == 4:
        lum_list = [0.800, 0.000, 0.000, -0.600]
        temp_list = [0.060, -0.780, 0.420, -0.100]
    elif channels == 16:
        lum_list = [
            -0.032, 0.015, 0.082, -0.015,
            0.036, 0.088, 0.024, -0.018,
            -0.025, -0.042, -0.008, 0.095,
            0.022, -0.096, -0.048, -0.068,
        ]
        norm = math.sqrt(sum(v * v for v in lum_list)) or 1.0
        lum_list = [v / norm for v in lum_list]
        temp_list = [
            -0.050, 0.080, -0.020, 0.040,
            0.060, -0.030, 0.050, -0.040,
            0.030, 0.050, -0.070, 0.020,
            -0.040, 0.030, 0.060, -0.050,
        ]
    else:
        lum_list = [1.0 if i == 0 else (-0.45 if i == channels - 1 else 0.0) for i in range(channels)]
        temp_list = [0.0 for _ in range(channels)]

    lum_vec = torch.tensor(lum_list, dtype=dtype, device=device).view(1, channels, 1, 1)
    temp_vec = torch.tensor(temp_list, dtype=dtype, device=device).view(1, channels, 1, 1)
    if len(_LATENT_BASIS_CACHE) > 32:
        _LATENT_BASIS_CACHE.clear()
    _LATENT_BASIS_CACHE[key] = (lum_vec, temp_vec)
    return lum_vec, temp_vec


def apply_latent_lighting_grade(
    model,
    exposure_bias: float = 0.0,
    contrast_gain: float = 1.0,
    ambient_shift: Optional[float] = None,
    emissive_boost: float = 0.0,
    temp_shift: float = 0.0,
    start_pct: float = 0.28,
    end_pct: float = 0.96,
    is_flow_matching: bool = False,
):
    """
    Opt-in 3D Spatially-Selective Multi-Channel Latent Relighting during mid-to-late steps ([0.28, 0.96]).
    - Returns `model` untouched with zero hooks when `exposure_bias == 0.0`, `ambient_shift == 0.0`,
      `emissive_boost == 0.0`, and `contrast_gain == 1.0` (default for `Preset Default (Standard)`).
    - Strictly bypasses early steps (`t < 0.28`) so scene layout, monitor count, and character pose are
      100% locked before relighting begins.
    - Continues through `t = 0.96` so the UNet does not overwrite/heal the lighting during the final half
      of sampling, while preserving 100% of local high-frequency latent detail (`denoised - lowpass(denoised)`).
    """
    amb_val = float(ambient_shift) if ambient_shift is not None else float(exposure_bias)
    exp_val = float(exposure_bias)
    con_val = float(contrast_gain)
    emi_val = float(emissive_boost)
    tmp_val = float(temp_shift)

    if (
        abs(exp_val) < 1e-4
        and abs(amb_val) < 1e-4
        and abs(emi_val) < 1e-4
        and abs(tmp_val) < 1e-4
        and abs(con_val - 1.0) < 1e-4
    ):
        return model

    s_max, s_min = _get_model_sigma_bounds(model, is_flow_matching=is_flow_matching)

    def post_cfg_lighting_fn(args: dict):
        denoised = args["denoised"]
        sigma = args.get("sigma", None)
        model_options = args.get("model_options", {})

        sigma_val = _extract_sigma_float_fast(sigma)
        sample_sigmas = model_options.get("transformer_options", {}).get("sample_sigmas", None)
        if is_partial_denoise_schedule(sample_sigmas, s_max=s_max, is_flow_matching=is_flow_matching):
            # Do not double-apply 3D latent relighting on partial-denoise USDU/HiresFix passes
            # (the base image already has the lighting grade baked in)
            return denoised
        t_prog = estimate_step_progress_from_sigma(
            sigma_val,
            is_flow_matching=is_flow_matching,
            sample_sigmas=sample_sigmas,
            s_max=s_max,
            s_min=s_min,
        )
        if t_prog < start_pct or t_prog > end_pct:
            return denoised

        if t_prog < start_pct + 0.14:
            ramp = (t_prog - start_pct) / 0.14
            envelope = 0.5 * (1.0 - math.cos(math.pi * ramp))
        elif t_prog > end_pct - 0.08:
            ramp = (end_pct - t_prog) / 0.08
            envelope = 0.5 * (1.0 - math.cos(math.pi * max(0.0, ramp)))
        else:
            envelope = 1.0

        orig_dtype = denoised.dtype
        orig_shape = denoised.shape
        is_5d = denoised.ndim == 5
        if is_5d:
            B5, C5, T5, H5, W5 = orig_shape
            x0 = denoised.float().permute(0, 2, 1, 3, 4).reshape(B5 * T5, C5, H5, W5)
        elif denoised.ndim == 4:
            x0 = denoised.float()
        else:
            return denoised
        B, C, H, W = x0.shape

        lum_vec, temp_vec = _get_latent_luminance_and_temp_basis(x0.device, C, torch.float32)

        x0_low = _gaussian_blur_2d(x0, sigma=1.6) if min(H, W) > 4 else x0
        x0_high = x0 - x0_low

        lat_lum = (x0_low * lum_vec).sum(dim=1, keepdim=True)
        lum_mean = lat_lum.mean(dim=(-2, -1), keepdim=True)
        lum_std = lat_lum.std(dim=(-2, -1), keepdim=True).clamp(min=0.25)
        norm_lum = ((lat_lum - lum_mean) / (2.2 * lum_std)).clamp(-1.0, 1.0)
        lum_01 = 0.5 * (norm_lum + 1.0)

        ambient_mask = torch.pow((1.0 - lum_01).clamp(0.0, 1.0), 1.35) * (0.35 + 0.65 * (lum_01 * 3.5).clamp(0.0, 1.0))
        emissive_mask = torch.pow((lum_01 - 0.48).clamp(0.0, 1.0) / 0.52, 1.6)

        step_gain = 0.34 * envelope
        delta_lum = (
            amb_val * ambient_mask
            + emi_val * emissive_mask
            + (con_val - 1.0) * 0.85 * norm_lum
        ) * step_gain

        x0_relit_low = x0_low + delta_lum * lum_vec
        if abs(tmp_val) > 1e-4:
            wb_mask = (4.0 * lum_01 * (1.0 - lum_01) + 0.20).clamp(0.0, 1.0)
            x0_relit_low = x0_relit_low + (tmp_val * step_gain * 0.45) * wb_mask * temp_vec

        out = x0_relit_low + x0_high
        if is_5d:
            out = out.reshape(B5, T5, C5, H5, W5).permute(0, 2, 1, 3, 4).contiguous()
        return out.to(orig_dtype)

    model.set_model_sampler_post_cfg_function(post_cfg_lighting_fn)
    return model


# =============================================================================
# 6. Spectral 3-Band CFG (3-Band Radial 2D Frequency Guidance)
# =============================================================================
_SPECTRAL_CFG_MASK_CACHE: Dict[Tuple[Any, int, int, float, float], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_spectral_3band_masks(
    device: torch.device,
    H: int,
    W: int,
    low_cut: float = 0.06,
    high_cut: float = 0.36,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns cached radial 2D rfft2 band weights `(W_dc, W_mid, W_high)` shaped `[1, 1, H, W // 2 + 1]`
    in `float32`, summing strictly to `1.0` at every frequency bin.
    """
    lc = float(max(0.015, min(0.25, low_cut)))
    hc = float(max(lc + 0.06, min(0.85, high_cut)))
    key = (device, int(H), int(W), round(lc, 4), round(hc, 4))
    cached = _SPECTRAL_CFG_MASK_CACHE.get(key)
    if cached is not None:
        return cached

    fy = torch.fft.fftfreq(H, device=device, dtype=torch.float32)
    fx = torch.fft.rfftfreq(W, device=device, dtype=torch.float32)
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / 0.5  # 0 at DC, 1 at axial Nyquist

    w_low = max(0.02, lc * 0.65)
    w_high = max(0.06, hc * 0.35)

    u_dc = ((r - (lc - 0.5 * w_low)) / w_low).clamp(0.0, 1.0)
    W_dc = 0.5 * (1.0 + torch.cos(math.pi * u_dc))

    u_hi = ((r - (hc - 0.5 * w_high)) / w_high).clamp(0.0, 1.0)
    W_high = 0.5 * (1.0 - torch.cos(math.pi * u_hi))

    W_mid = (1.0 - W_dc - W_high).clamp(min=0.0)
    total = (W_dc + W_mid + W_high).clamp(min=1e-6)
    W_dc = (W_dc / total).view(1, 1, H, W // 2 + 1)
    W_mid = (W_mid / total).view(1, 1, H, W // 2 + 1)
    W_high = (W_high / total).view(1, 1, H, W // 2 + 1)

    if len(_SPECTRAL_CFG_MASK_CACHE) > 64:
        _SPECTRAL_CFG_MASK_CACHE.clear()
    _SPECTRAL_CFG_MASK_CACHE[key] = (W_dc, W_mid, W_high)
    return W_dc, W_mid, W_high


@torch.no_grad()
def _spectral_3band_filter_delta(
    delta: torch.Tensor,
    t_prog: float = 0.5,
    dc_scale: float = 0.55,
    mid_scale: float = 1.10,
    high_early: float = 0.72,
    high_late: float = 1.06,
    low_cut: float = 0.06,
    high_cut: float = 0.36,
    is_flow_matching: bool = False,
) -> torch.Tensor:
    """
    Splits a 4D `[B, C, H, W]` or 5D `[B, C, T, H, W]` guidance delta into 3 radial 2D
    frequency bands:
      1. DC / Macro-Lighting (`dc_scale`): prevents high-CFG contrast burn & neon color cast.
      2. Mid Structural / Anatomy (`mid_scale`): holds pose, hands, and prompt fidelity.
      3. High Micro-Texture (`high_early -> high_late`): damps early edge ringing, ramps crisp late polish.
    """
    if (
        abs(float(dc_scale) - 1.0) < 1e-4
        and abs(float(mid_scale) - 1.0) < 1e-4
        and abs(float(high_early) - 1.0) < 1e-4
        and abs(float(high_late) - 1.0) < 1e-4
    ):
        return delta

    orig_dtype = delta.dtype
    is_5d = delta.ndim == 5
    if is_5d:
        B5, C5, T5, H, W = delta.shape
        d_f32 = delta.float().permute(0, 2, 1, 3, 4).reshape(B5 * T5, C5, H, W)
    elif delta.ndim == 4:
        d_f32 = delta.float()
        H, W = int(d_f32.shape[-2]), int(d_f32.shape[-1])
    else:
        return delta

    if min(H, W) < 4:
        return delta

    W_dc, W_mid, W_high = _get_spectral_3band_masks(
        d_f32.device, H, W, low_cut=low_cut, high_cut=high_cut
    )

    t_c = float(max(0.0, min(1.0, t_prog)))
    u_h = max(0.0, min(1.0, (t_c - 0.42) / 0.44))
    s_h = 0.5 * (1.0 - math.cos(math.pi * u_h))
    eff_high = float(high_early) + (float(high_late) - float(high_early)) * s_h

    if t_c > 0.72:
        u_m = max(0.0, min(1.0, (t_c - 0.72) / 0.28))
        eff_mid = float(mid_scale) + (1.0 + (float(mid_scale) - 1.0) * 0.5 - float(mid_scale)) * u_m
    else:
        eff_mid = float(mid_scale)

    if is_flow_matching:
        # Preserve 100% native DC conditioning during early Flow-Matching genesis (t <= 0.24) so
        # unconditional layout/poster priors (e.g., Ideogram 4 graphic banners) cannot leak into
        # composition, then cosine-ramp smoothly to dc_scale across t in [0.24, 0.44].
        u_dc = max(0.0, min(1.0, (t_c - 0.24) / 0.20))
        s_dc = 0.5 * (1.0 - math.cos(math.pi * u_dc))
        eff_dc = 1.0 + (float(dc_scale) - 1.0) * s_dc
    else:
        eff_dc = float(dc_scale)

    gain = eff_dc * W_dc + eff_mid * W_mid + eff_high * W_high
    d_freq = torch.fft.rfftn(d_f32, dim=(-2, -1))
    d_out = torch.fft.irfftn(d_freq * gain, s=(H, W), dim=(-2, -1))

    if is_5d:
        d_out = d_out.reshape(B5, T5, C5, H, W).permute(0, 2, 1, 3, 4).contiguous()
    return d_out.to(orig_dtype)


def apply_spectral_cfg(
    model,
    enabled: bool = True,
    dc_scale: float = 0.55,
    mid_scale: float = 1.10,
    high_early: float = 0.72,
    high_late: float = 1.06,
    low_cut: float = 0.06,
    high_cut: float = 0.36,
    combine_apg: bool = False,
    apg_eta: float = 0.85,
    multiplier: float = 1.0,
    is_flow_matching: bool = False,
):
    """
    Standalone Spectral 3-Band CFG wrapper used by `UltimateRefinerSpectralCFG`.
    """
    if not enabled or float(multiplier) <= 1e-4:
        return model
    gmode = "Spectral 3-Band + APG Hybrid" if combine_apg else "Spectral 3-Band CFG"
    return apply_rescale_cfg(
        model,
        enabled=True,
        multiplier=float(multiplier),
        guidance_mode=gmode,
        apg_eta=float(apg_eta),
        smart_auto_balance=False,
        is_flow_matching=is_flow_matching,
        spectral_dc_scale=float(dc_scale),
        spectral_mid_scale=float(mid_scale),
        spectral_high_early=float(high_early),
        spectral_high_late=float(high_late),
        spectral_low_cut=float(low_cut),
        spectral_high_cut=float(high_cut),
    )


# =============================================================================
# 7. Shared Diffusion Model Wrapper Helpers (DiT FreeU & Split-Brain Timestep)
# =============================================================================
def _find_transformer_options(args: tuple, kwargs: dict) -> dict:
    """Safely locates `transformer_options` across all ComfyUI UNet & DiT forward signatures."""
    to = kwargs.get("transformer_options", None)
    if isinstance(to, dict) and to:
        return to
    for item in reversed(args):
        if isinstance(item, dict):
            return item
    return to if isinstance(to, dict) else {}


def _attach_diffusion_model_wrapper(model, wrapper_fn):
    """
    Registers a wrapper around `diffusion_model._forward(...)` using ComfyUI's native
    `ModelPatcher.add_wrapper("diffusion_model", ...)` when available, or composes cleanly
    on `set_model_unet_function_wrapper` for mock/test patchers.
    """
    if hasattr(model, "add_wrapper"):
        model.add_wrapper("diffusion_model", wrapper_fn)
        return model

    if hasattr(model, "set_model_unet_function_wrapper"):
        existing_wrapper = getattr(model, "model_options", {}).get("model_function_wrapper", None)
        model_ref = weakref.ref(model)

        def composed_unet_wrapper(apply_model_fn, args_dict):
            m_obj = model_ref()
            dm = getattr(getattr(m_obj, "model", None), "diffusion_model", None) if m_obj is not None else None
            x_in = args_dict["input"]
            t_in = args_dict["timestep"]
            c_in = args_dict.get("c", {})
            to_in = c_in.get("transformer_options", {}) if isinstance(c_in, dict) else {}

            class _LocalExecutor:
                def __init__(self, target_dm):
                    self.class_obj = target_dm

                def __call__(self, *call_args, **call_kwargs):
                    new_args = dict(args_dict)
                    if len(call_args) >= 2:
                        new_args["input"] = call_args[0]
                        new_args["timestep"] = call_args[1]
                    if existing_wrapper is not None:
                        return existing_wrapper(apply_model_fn, new_args)
                    return apply_model_fn(new_args["input"], new_args["timestep"], **new_args["c"])

            return wrapper_fn(_LocalExecutor(dm), x_in, t_in, transformer_options=to_in)

        model.set_model_unet_function_wrapper(composed_unet_wrapper)
    return model


def _compute_wrapper_step_state(
    model,
    timesteps: Any,
    transformer_options: dict,
    is_flow_matching: bool,
    s_max: float,
    s_min: float,
) -> Tuple[float, bool, bool]:
    """Computes `(t_prog, is_partial, has_sigmas)` with zero CPU stalls when cached on `transformer_options`."""
    sigmas = transformer_options.get("sigmas", None)
    step_info = transformer_options.get("_ur_step_info", None)
    if step_info is not None:
        if len(step_info) >= 7:
            cur_sig = sigmas if sigmas is not None else timesteps
            cur_ver = (
                int(cur_sig._version)
                if (isinstance(cur_sig, torch.Tensor) and not cur_sig.is_inference())
                else 0
            )
            if cur_sig is None or (step_info[5] is cur_sig and step_info[6] == cur_ver):
                return float(step_info[2]), bool(step_info[3]), bool(step_info[4])
        elif len(step_info) >= 5:
            _, t_prog, local_t_prog, is_partial, has_sigmas = step_info
            return float(local_t_prog), bool(is_partial), bool(has_sigmas)
        else:
            _, t_prog, is_partial, has_sigmas = step_info
            return float(t_prog), bool(is_partial), bool(has_sigmas)

    sample_sigmas = transformer_options.get("sample_sigmas", None)
    has_sigmas = sample_sigmas is not None and isinstance(sample_sigmas, torch.Tensor) and len(sample_sigmas) > 2
    is_partial = is_partial_denoise_schedule(
        sample_sigmas, s_max=s_max, is_flow_matching=is_flow_matching, transformer_options=transformer_options
    )

    if sigmas is not None:
        sigma_val = _extract_sigma_float_fast(sigmas)
        t_prog = estimate_step_progress_from_sigma(
            sigma_val,
            is_flow_matching=is_flow_matching,
            sample_sigmas=sample_sigmas,
            s_max=s_max,
            s_min=s_min,
            transformer_options=transformer_options,
        )
        local_t_prog = t_prog
        if has_sigmas:
            try:
                active_sigs = _get_cached_sigmas_cpu(sample_sigmas, transformer_options=transformer_options)[:-1]
                idx = int((active_sigs - sigma_val).abs().argmin())
                local_t_prog = float(max(0.0, min(1.0, idx / float(max(1, len(active_sigs) - 1)))))
            except Exception:
                pass
        return local_t_prog, is_partial, has_sigmas

    # Fallback if sigmas isn't populated in transformer_options (e.g. raw mock tests)
    t_val = _extract_sigma_float_fast(timesteps)
    if t_val > 2.0:
        t_prog = float(max(0.0, min(1.0, 1.0 - (t_val / 1000.0))))
    else:
        t_prog = float(max(0.0, min(1.0, 1.0 - (t_val / max(1e-4, s_max)))))
    return t_prog, is_partial, has_sigmas


# =============================================================================
# 8. DiT FreeU — Attention vs. MLP Residual Spectral Balancer
# =============================================================================
_DIT_FOURIER_BASIS_CACHE: Dict[Tuple[Any, int, int, int, bool], torch.Tensor] = {}


def _get_lowfreq_fourier_basis_2d(
    device: torch.device,
    gh: int,
    gw: int,
    threshold: int = 1,
    preserve_dc: bool = True,
) -> torch.Tensor:
    """
    Returns an orthonormal real 2D DFT basis `[gh * gw, M]` (`float32`) spanning the exact
    low-frequency rectangle `ky in [-threshold..threshold], kx in [-threshold..threshold]`.
    When `preserve_dc=True`, mode `(0, 0)` is excluded so zero-frequency shadow luminance stays locked.
    """
    th = max(1, int(threshold))
    key = (device, int(gh), int(gw), th, bool(preserve_dc))
    cached = _DIT_FOURIER_BASIS_CACHE.get(key)
    if cached is not None:
        return cached

    y = torch.arange(gh, device=device, dtype=torch.float32)[:, None]
    x = torch.arange(gw, device=device, dtype=torch.float32)[None, :]
    norm_factor = 1.0 / math.sqrt(float(max(1, gh * gw)))
    pair_factor = math.sqrt(2.0) * norm_factor

    modes: List[torch.Tensor] = []
    seen_pairs = set()
    for ky in range(-th, th + 1):
        for kx in range(-th, th + 1):
            uy = ky % gh
            ux = kx % gw
            neg_y = (-uy) % gh
            neg_x = (-ux) % gw
            if (uy, ux) in seen_pairs:
                continue
            if uy == neg_y and ux == neg_x:
                seen_pairs.add((uy, ux))
                if preserve_dc and uy == 0 and ux == 0:
                    continue
                phase = 2.0 * math.pi * ((uy * y) / float(gh) + (ux * x) / float(gw))
                modes.append(torch.cos(phase).reshape(-1) * norm_factor)
            else:
                seen_pairs.add((uy, ux))
                seen_pairs.add((neg_y, neg_x))
                phase = 2.0 * math.pi * ((uy * y) / float(gh) + (ux * x) / float(gw))
                modes.append(torch.cos(phase).reshape(-1) * pair_factor)
                modes.append(torch.sin(phase).reshape(-1) * pair_factor)

    if not modes:
        basis = torch.zeros((gh * gw, 0), device=device, dtype=torch.float32)
    else:
        basis = torch.stack(modes, dim=1)  # [L, M]

    if len(_DIT_FOURIER_BASIS_CACHE) > 64:
        _DIT_FOURIER_BASIS_CACHE.clear()
    _DIT_FOURIER_BASIS_CACHE[key] = basis
    return basis


@torch.no_grad()
def _filter_dit_mlp_tokens(
    tokens: torch.Tensor,
    gh: int,
    gw: int,
    mlp_dampen: float = 0.86,
    mlp_hf_boost: float = 1.04,
    threshold: int = 1,
    preserve_dc: bool = True,
) -> torch.Tensor:
    """
    Applies FreeU-equivalent spectral filtering to DiT MLP residual tokens `[B, gh*gw, D]`
    using the orthonormal 2D Fourier basis with 2 GEMMs total (down from 4 via DC subtraction).
    """
    if gh < 4 or gw < 4 or tokens.shape[1] != gh * gw:
        return tokens
    damp_delta = float(mlp_dampen) - 1.0
    hf_delta = float(mlp_hf_boost) - 1.0
    if abs(damp_delta) < 1e-4 and abs(hf_delta) < 1e-4:
        return tokens

    orig_dtype = tokens.dtype
    tok_f32 = tokens.float()
    basis_no_dc = _get_lowfreq_fourier_basis_2d(tokens.device, gh, gw, threshold=threshold, preserve_dc=True)
    if basis_no_dc.shape[1] > 0:
        coeffs = torch.matmul(basis_no_dc.t(), tok_f32)  # [B, M, D]
        low_no_dc = torch.matmul(basis_no_dc, coeffs)    # [B, L, D]
    else:
        low_no_dc = torch.zeros_like(tok_f32)

    out_f32 = tok_f32
    need_dc = (not preserve_dc and abs(damp_delta) >= 1e-4) or (abs(hf_delta) >= 1e-4)
    dc = tok_f32.mean(dim=1, keepdim=True) if need_dc else None

    if abs(damp_delta) >= 1e-4:
        low_band = low_no_dc if preserve_dc else (low_no_dc + dc)
        out_f32 = out_f32 + damp_delta * low_band

    if abs(hf_delta) >= 1e-4:
        high_band = tok_f32 - (low_no_dc + dc)
        out_f32 = out_f32 + hf_delta * high_band

    return out_f32.to(orig_dtype)


@torch.no_grad()
def _boost_dit_attn_tokens(
    tokens: torch.Tensor,
    attn_boost: float = 1.06,
    preserve_dc: bool = True,
) -> torch.Tensor:
    """
    Sharpens subject structural activations in DiT Attention residuals `[B, L, D]`
    using saliency focus (`norm_act ** 1.5`) akin to FreeU backbone modulation.
    """
    if abs(attn_boost - 1.0) < 1e-4 or tokens.shape[1] < 4:
        return tokens
    orig_dtype = tokens.dtype
    tok_f32 = tokens.float()
    energy = tok_f32.abs().mean(dim=-1, keepdim=True)  # [B, L, 1]
    e_min = energy.min(dim=1, keepdim=True).values
    e_max = energy.max(dim=1, keepdim=True).values
    denom = (e_max - e_min).clamp(min=1e-6)
    focus = ((energy - e_min) / denom).clamp(0.0, 1.0) ** 1.5
    scaled = tok_f32 * (1.0 + (float(attn_boost) - 1.0) * focus)
    if preserve_dc:
        orig_mean = tok_f32.mean(dim=1, keepdim=True)
        new_mean = scaled.mean(dim=1, keepdim=True)
        scaled = scaled - (new_mean - orig_mean)
    return scaled.to(orig_dtype)


def _apply_to_dit_image_tokens(
    tensor: torch.Tensor,
    gh: int,
    gw: int,
    transformer_options: dict,
    fn,
    img_first: bool = False,
) -> torch.Tensor:
    """
    Uniformly extracts the spatial image token segment from 5D `[B, T, H, W, D]` (Anima/Cosmos)
    or 3D `[B, L_seq, D]` (Flux, Krea 2, Ideogram 4, Qwen-Image, MOSS-Image) outputs, applies
    `fn(img_tok, gh, gw)`, and restores the exact original tensor layout.
    """
    if tensor.ndim == 5:
        B5, T5, H5, W5, D5 = tensor.shape
        flat = tensor.reshape(B5 * T5, H5 * W5, D5)
        mod = fn(flat, H5, W5)
        return mod.reshape(B5, T5, H5, W5, D5)

    if tensor.ndim != 3:
        return tensor

    B, L_seq, D = tensor.shape
    L_img = gh * gw
    if L_img <= 0:
        return tensor

    if L_seq == L_img:
        return fn(tensor, gh, gw)

    if L_seq > L_img and L_seq % L_img == 0 and not img_first:
        T_frames = L_seq // L_img
        if T_frames <= 32:
            flat = tensor.reshape(B * T_frames, L_img, D)
            mod = fn(flat, gh, gw)
            return mod.reshape(B, L_seq, D)

    img_slice = transformer_options.get("img_slice", None)
    if isinstance(img_slice, (list, tuple)) and len(img_slice) == 2:
        start_i = int(img_slice[0])
        if 0 <= start_i and start_i + L_img <= L_seq:
            out = tensor.clone()
            out[:, start_i : start_i + L_img, :] = fn(tensor[:, start_i : start_i + L_img, :], gh, gw)
            return out

    if L_seq > L_img:
        if img_first:
            # MOSS-Image packs `[img_tokens, txt_tokens, ...]`
            out = tensor.clone()
            out[:, :L_img, :] = fn(tensor[:, :L_img, :], gh, gw)
            return out
        # Ideogram 4 / Qwen-2.1 conditional packs `[text_tokens, image_tokens]`
        start_i = L_seq - L_img
        out = tensor.clone()
        out[:, start_i:, :] = fn(tensor[:, start_i:, :], gh, gw)
        return out

    return tensor


def _discover_dit_blocks(dm) -> Tuple[List[Any], str]:
    """Returns `(blocks_list, family_tag)` for Flux, Anima/Cosmos, Krea 2, Qwen-Image/2.1, MOSS, or Ideogram 4 DiTs."""
    if dm is None:
        return [], "none"
    if hasattr(dm, "double_blocks") and len(getattr(dm, "double_blocks")) > 0:
        return list(dm.double_blocks), "double"
    if hasattr(dm, "transformer_blocks") and len(getattr(dm, "transformer_blocks")) > 0:
        return list(dm.transformer_blocks), "transformer_blocks"
    if hasattr(dm, "blocks") and len(getattr(dm, "blocks")) > 0:
        return list(dm.blocks), "blocks"
    if hasattr(dm, "layers") and len(getattr(dm, "layers")) > 0:
        return list(dm.layers), "layers"
    if hasattr(dm, "single_blocks") and len(getattr(dm, "single_blocks")) > 0:
        return list(dm.single_blocks), "single"
    return [], "none"


def _index_dit_freeu_targets(dm) -> Tuple[List[Any], List[Any], str, bool]:
    """
    Pre-indexes the <=6 mid-depth `(attn_mods, mlp_mods, fam, is_moss)` target modules once per
    `diffusion_model` instance so neither outer_sample nor per-step wrappers re-scan blocks.
    """
    blocks, fam = _discover_dit_blocks(dm)
    if not blocks:
        return [], [], "none", False
    is_moss = "moss" in dm.__class__.__name__.lower()
    n_blk = len(blocks)
    lo_i = max(0, int(round(n_blk * 0.25)))
    hi_i = max(lo_i + 1, min(n_blk, int(round(n_blk * 0.80))))
    span = hi_i - lo_i
    if span <= 6:
        target_indices = list(range(lo_i, hi_i))
    else:
        target_indices = sorted({lo_i + int(round(k * (span - 1) / 5.0)) for k in range(6)})

    attn_mods: List[Any] = []
    mlp_mods: List[Any] = []
    for idx in target_indices:
        blk = blocks[idx]
        proj_dict = getattr(blk, "proj", None)
        is_moss_proj = isinstance(proj_dict, torch.nn.ModuleDict)
        attn_mod = None
        if fam == "double" and hasattr(blk, "img_attn"):
            attn_mod = getattr(blk.img_attn, "proj", blk.img_attn)
        elif is_moss_proj and "o" in proj_dict:
            attn_mod = proj_dict["o"]
        else:
            attn_mod = getattr(blk, "self_attn", getattr(blk, "attention", getattr(blk, "attn", None)))
        if attn_mod is not None and hasattr(attn_mod, "register_forward_hook"):
            attn_mods.append(attn_mod)

        mlp_mod = None
        if hasattr(blk, "img_mlp"):
            mlp_mod = blk.img_mlp
        elif is_moss_proj and "ffn_down" in proj_dict:
            mlp_mod = proj_dict["ffn_down"]
        else:
            mlp_mod = getattr(blk, "mlp", getattr(blk, "feed_forward", getattr(blk, "ffn", None)))
        if mlp_mod is not None and hasattr(mlp_mod, "register_forward_hook"):
            mlp_mods.append(mlp_mod)
    return attn_mods, mlp_mods, fam, is_moss


def apply_dit_freeu(
    model,
    enabled: bool = False,
    attn_boost: float = 1.06,
    mlp_dampen: float = 0.86,
    mlp_hf_boost: float = 1.04,
    start_pct: float = 0.35,
    end_pct: float = 0.62,
    is_unet: bool = False,
    is_flow_matching: bool = True,
    preserve_dc: bool = True,
    threshold: int = 1,
    full_denoise_overrides: Optional[Dict[str, Any]] = None,
):
    """
    DiT FreeU: Attention vs. MLP/FFN Residual Spectral Balancer for Flow-Matching DiTs.
    - Returns `model` untouched (zero hooks) on SDXL UNets or when disabled / identity multipliers.
    - Uses pre-indexed target modules and persistent stateless hooks installed ONCE per
      `outer_sample` run (preserving `torch.compile` guards across all steps) and cleanly
      removed on sampling exit so shared `diffusion_model` instances never leak stale hooks.
    """
    if is_unet:
        return model

    fd = full_denoise_overrides or {}
    fd_enabled = bool(fd.get("dit_freeu_enabled", enabled))
    if not enabled and not fd_enabled:
        return model

    fd_attn = float(fd.get("dit_attn_boost", attn_boost))
    fd_mlp = float(fd.get("dit_mlp_dampen", mlp_dampen))
    fd_hf = float(fd.get("dit_mlp_hf_boost", mlp_hf_boost))
    fd_start = float(fd.get("dit_freeu_start", start_pct))
    fd_end = float(fd.get("dit_freeu_end", end_pct))

    noop_red = (
        abs(float(attn_boost) - 1.0) < 1e-4
        and abs(float(mlp_dampen) - 1.0) < 1e-4
        and abs(float(mlp_hf_boost) - 1.0) < 1e-4
    )
    noop_fd = (
        abs(fd_attn - 1.0) < 1e-4
        and abs(fd_mlp - 1.0) < 1e-4
        and abs(fd_hf - 1.0) < 1e-4
    )
    if noop_red and noop_fd:
        return model

    need_attn_hook = (abs(float(attn_boost) - 1.0) >= 1e-4) or (abs(fd_attn - 1.0) >= 1e-4)
    need_mlp_hook = (
        (abs(float(mlp_dampen) - 1.0) >= 1e-4)
        or (abs(float(mlp_hf_boost) - 1.0) >= 1e-4)
        or (abs(fd_mlp - 1.0) >= 1e-4)
        or (abs(fd_hf - 1.0) >= 1e-4)
    )

    s_max, s_min = _get_model_sigma_bounds(model, is_flow_matching=is_flow_matching)
    model_ref = weakref.ref(model)

    # Pre-index target modules once per diffusion_model
    target_cache: Dict[str, Any] = {"dm_ref": None, "attn_mods": [], "mlp_mods": [], "is_moss": False}

    def _get_targets(dm):
        ref = target_cache["dm_ref"]
        if ref is not None and ref() is dm:
            return target_cache["attn_mods"], target_cache["mlp_mods"], target_cache["is_moss"]
        attn_mods, mlp_mods, _fam, is_moss = _index_dit_freeu_targets(dm)
        try:
            target_cache["dm_ref"] = weakref.ref(dm)
        except TypeError:
            target_cache["dm_ref"] = None
        target_cache["attn_mods"] = attn_mods
        target_cache["mlp_mods"] = mlp_mods
        target_cache["is_moss"] = is_moss
        return attn_mods, mlp_mods, is_moss

    # Mutable per-step state read by stateless persistent hooks (zero hook mutations per step!)
    ctx: Dict[str, Any] = {
        "active": False,
        "gh": 0,
        "gw": 0,
        "to": {},
        "cur_attn": 1.0,
        "cur_mlp": 1.0,
        "cur_hf": 1.0,
        "is_moss": False,
    }

    def _stateless_attn_hook(module, inp, out):
        if not ctx["active"] or abs(ctx["cur_attn"] - 1.0) < 1e-4:
            return out
        cur_attn = ctx["cur_attn"]
        gh, gw, to, is_moss = ctx["gh"], ctx["gw"], ctx["to"], ctx["is_moss"]
        if isinstance(out, tuple) and len(out) >= 1 and isinstance(out[0], torch.Tensor):
            mod_img = _apply_to_dit_image_tokens(
                out[0],
                gh,
                gw,
                to,
                lambda tok, _h, _w: _boost_dit_attn_tokens(tok, attn_boost=cur_attn, preserve_dc=preserve_dc),
                img_first=is_moss,
            )
            return (mod_img,) + out[1:]
        if not isinstance(out, torch.Tensor):
            return out
        return _apply_to_dit_image_tokens(
            out,
            gh,
            gw,
            to,
            lambda tok, _h, _w: _boost_dit_attn_tokens(tok, attn_boost=cur_attn, preserve_dc=preserve_dc),
            img_first=is_moss,
        )

    def _stateless_mlp_hook(module, inp, out):
        if not ctx["active"] or (abs(ctx["cur_mlp"] - 1.0) < 1e-4 and abs(ctx["cur_hf"] - 1.0) < 1e-4):
            return out
        cur_mlp, cur_hf = ctx["cur_mlp"], ctx["cur_hf"]
        gh, gw, to, is_moss = ctx["gh"], ctx["gw"], ctx["to"], ctx["is_moss"]
        if not isinstance(out, torch.Tensor):
            return out
        return _apply_to_dit_image_tokens(
            out,
            gh,
            gw,
            to,
            lambda tok, cur_h, cur_w: _filter_dit_mlp_tokens(
                tok, cur_h, cur_w, mlp_dampen=cur_mlp, mlp_hf_boost=cur_hf, threshold=threshold, preserve_dc=preserve_dc
            ),
            img_first=is_moss,
        )

    def _install_stateless_hooks(dm) -> List[Any]:
        attn_mods, mlp_mods, _ = _get_targets(dm)
        handles: List[Any] = []
        if need_attn_hook:
            for am in attn_mods:
                handles.append(am.register_forward_hook(_stateless_attn_hook))
        if need_mlp_hook:
            for mm in mlp_mods:
                handles.append(mm.register_forward_hook(_stateless_mlp_hook))
        return handles

    # dm_id -> [refcount, handles_list] so nested/overlapping pre_run/cleanup scopes stay balanced
    installed_handles: Dict[int, List[Any]] = {}

    def _acquire_dit_hooks(dm) -> List[Any]:
        dm_id = id(dm)
        entry = installed_handles.get(dm_id)
        if entry is not None:
            entry[0] += 1
            return entry[1]
        handles = _install_stateless_hooks(dm)
        installed_handles[dm_id] = [1, handles]
        return handles

    def _release_dit_hooks(dm) -> None:
        if dm is not None:
            dm_id = id(dm)
            entry = installed_handles.get(dm_id)
            if entry is not None:
                entry[0] -= 1
                if entry[0] <= 0:
                    installed_handles.pop(dm_id, None)
                    for h in entry[1]:
                        h.remove()
        else:
            for entry in list(installed_handles.values()):
                for h in entry[1]:
                    h.remove()
            installed_handles.clear()

    def _pre_run_dit_freeu(mp):
        dm = _unwrap_diffusion_model(getattr(getattr(mp, "model", None), "diffusion_model", None))
        if dm is None:
            return
        _acquire_dit_hooks(dm)
        ctx["active"] = False

    def _cleanup_dit_freeu(mp):
        ctx["active"] = False
        ctx["to"] = {}
        dm = _unwrap_diffusion_model(getattr(getattr(mp, "model", None), "diffusion_model", None))
        _release_dit_hooks(dm)

    def _outer_sample_dit_freeu(executor, *args, **kwargs):
        m_obj = model_ref()
        dm = getattr(getattr(m_obj, "model", None), "diffusion_model", None) if m_obj is not None else None
        if dm is None:
            guider = getattr(executor, "class_obj", None)
            dm = getattr(getattr(getattr(guider, "model_patcher", None), "model", None), "diffusion_model", None)
        dm = _unwrap_diffusion_model(dm)
        if dm is None:
            return executor(*args, **kwargs)
        _acquire_dit_hooks(dm)
        ctx["active"] = False
        try:
            return executor(*args, **kwargs)
        finally:
            ctx["active"] = False
            ctx["to"] = {}
            _release_dit_hooks(dm)

    def dit_freeu_wrapper(executor, *args, **kwargs):
        m_obj = model_ref()
        dm = getattr(executor, "class_obj", None) or (
            getattr(getattr(m_obj, "model", None), "diffusion_model", None) if m_obj is not None else None
        )
        dm = _unwrap_diffusion_model(dm)
        if dm is None or len(args) < 2:
            ctx["active"] = False
            return executor(*args, **kwargs)

        x_in = args[0]
        t_in = args[1]
        to = _find_transformer_options(args, kwargs)

        if to.get("_ur_in_tiled_upscaler", False) or to.get("_ur_fast_guidance_pass", False):
            ctx["active"] = False
            return executor(*args, **kwargs)

        t_prog, is_partial, _ = _compute_wrapper_step_state(
            None, t_in, to, is_flow_matching=is_flow_matching, s_max=s_max, s_min=s_min
        )
        if is_partial:
            ctx["active"] = False
            return executor(*args, **kwargs)

        use_fd = bool(fd) and (not is_partial)
        cur_en = fd_enabled if use_fd else bool(enabled)
        if not cur_en:
            ctx["active"] = False
            return executor(*args, **kwargs)

        cur_start = fd_start if use_fd else float(start_pct)
        cur_end = fd_end if use_fd else float(end_pct)
        if t_prog < cur_start or t_prog > cur_end:
            ctx["active"] = False
            return executor(*args, **kwargs)

        cur_attn = fd_attn if use_fd else float(attn_boost)
        cur_mlp = fd_mlp if use_fd else float(mlp_dampen)
        cur_hf = fd_hf if use_fd else float(mlp_hf_boost)
        if abs(cur_attn - 1.0) < 1e-4 and abs(cur_mlp - 1.0) < 1e-4 and abs(cur_hf - 1.0) < 1e-4:
            ctx["active"] = False
            return executor(*args, **kwargs)

        attn_mods, mlp_mods, is_moss = _get_targets(dm)
        if (not attn_mods and not mlp_mods) or x_in.ndim < 4:
            ctx["active"] = False
            return executor(*args, **kwargs)

        dm_cls_lower = dm.__class__.__name__.lower()
        is_ideogram_prepacked = (
            ("ideogram" in dm_cls_lower and int(x_in.shape[1]) >= 64)
            or (
                getattr(dm, "ae_channels", None) is not None
                and getattr(dm, "patch_size", None) == 2
                and int(x_in.shape[1]) == int(getattr(dm, "ae_channels")) * 4
            )
        )
        if is_ideogram_prepacked or is_moss:
            ph = pw = 1
        else:
            p_raw = getattr(dm, "patch_size", getattr(dm, "patch", getattr(dm, "patch_spatial", 2)))
            if isinstance(p_raw, (tuple, list)):
                ph, pw = int(p_raw[-2]), int(p_raw[-1])
            else:
                ph = pw = max(1, int(p_raw))
        H_lat, W_lat = int(x_in.shape[-2]), int(x_in.shape[-1])

        ctx["gh"] = int(math.ceil(H_lat / float(ph)))
        ctx["gw"] = int(math.ceil(W_lat / float(pw)))
        ctx["to"] = to
        ctx["cur_attn"] = cur_attn
        ctx["cur_mlp"] = cur_mlp
        ctx["cur_hf"] = cur_hf
        ctx["is_moss"] = is_moss
        ctx["active"] = True

        if id(dm) in installed_handles:
            try:
                return executor(*args, **kwargs)
            finally:
                ctx["active"] = False
                ctx["to"] = {}

        # Standalone direct wrapper call fallback (outside pre_run / outer_sample)
        temp_handles = _install_stateless_hooks(dm)
        try:
            return executor(*args, **kwargs)
        finally:
            ctx["active"] = False
            ctx["to"] = {}
            for h in temp_handles:
                h.remove()

    dit_freeu_wrapper._ur_skip_on_fast_guidance = True  # type: ignore[attr-defined]
    if hasattr(model, "add_callback"):
        model.add_callback("on_pre_run", _pre_run_dit_freeu)
        model.add_callback("on_cleanup", _cleanup_dit_freeu)
    elif hasattr(model, "add_wrapper"):
        model.add_wrapper("outer_sample", _outer_sample_dit_freeu)
    return _attach_diffusion_model_wrapper(model, dit_freeu_wrapper)


# =============================================================================
# 9. Split-Brain Timestep — Depth-Wise Sigma / AdaLN Decoupler (SDXL + DiT)
# =============================================================================
def _sinusoidal_timestep_embedding_fallback(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device) / max(1, half)
    )
    args = timesteps.reshape(-1)[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def _get_unet_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    try:
        from comfy.ldm.modules.diffusionmodules.util import timestep_embedding  # type: ignore

        return timestep_embedding(timesteps, dim, repeat_only=False)
    except Exception:
        return _sinusoidal_timestep_embedding_fallback(timesteps, dim)


def _get_flux_timestep_embedding(timesteps: torch.Tensor, dim: int = 256) -> torch.Tensor:
    try:
        from comfy.ldm.flux.layers import timestep_embedding  # type: ignore

        return timestep_embedding(timesteps, dim)
    except Exception:
        return _sinusoidal_timestep_embedding_fallback(timesteps, dim)


def _replace_arg_or_kwarg_tensor(args: tuple, kwargs: dict, pos_idx: int, kw_name: str, delta_fn):
    """Helper to shift a positional or keyword tensor inside a `forward_pre_hook` without mutating caller buffers."""
    if kw_name in kwargs and isinstance(kwargs[kw_name], torch.Tensor):
        new_kw = dict(kwargs)
        new_kw[kw_name] = delta_fn(kwargs[kw_name])
        return args, new_kw
    if len(args) > pos_idx and isinstance(args[pos_idx], torch.Tensor):
        new_args = list(args)
        new_args[pos_idx] = delta_fn(args[pos_idx])
        return tuple(new_args), kwargs
    return None


def _index_split_brain_targets(dm) -> Dict[str, Any]:
    """
    Pre-indexes Split-Brain target modules and static depth weights ONCE per `diffusion_model`
    instance, completely eliminating per-step `seq_blk.modules()` walks.
    """
    info: Dict[str, Any] = {"family": "none", "targets": []}
    if dm is None:
        return info

    # 1. SDXL / UNet
    if hasattr(dm, "time_embed") and hasattr(dm, "input_blocks") and hasattr(dm, "output_blocks"):
        in_targets: List[Tuple[Any, float]] = []
        out_targets: List[Tuple[Any, float]] = []
        n_in = max(1, len(dm.input_blocks))
        for idx, seq_blk in enumerate(dm.input_blocks):
            w = 1.0 - (idx / float(n_in))
            if w <= 0.05:
                continue
            for mod in seq_blk.modules():
                if getattr(mod, "emb_layers", None) is not None and not getattr(mod, "skip_t_emb", False):
                    in_targets.append((mod, w))
        n_out = max(1, len(dm.output_blocks))
        for idx, seq_blk in enumerate(dm.output_blocks):
            w = (idx + 1) / float(n_out)
            if w <= 0.05:
                continue
            for mod in seq_blk.modules():
                if getattr(mod, "emb_layers", None) is not None and not getattr(mod, "skip_t_emb", False):
                    out_targets.append((mod, w))
        info["family"] = "unet"
        info["mc"] = int(getattr(dm, "model_channels", 320))
        info["in_targets"] = in_targets
        info["out_targets"] = out_targets
        return info

    # 2. Flux / Chroma
    if hasattr(dm, "time_in") and hasattr(dm, "double_blocks"):
        params_obj = getattr(dm, "params", None)
        if getattr(params_obj, "global_modulation", False):
            return info
        all_blks = [(b, 2, "vec") for b in dm.double_blocks] + [(b, 1, "vec") for b in getattr(dm, "single_blocks", [])]
        n_tot = max(1, len(all_blks))
        targets = []
        for idx, (blk, pos_idx, kw_name) in enumerate(all_blks):
            alpha = 1.0 - 2.0 * (idx / float(max(1, n_tot - 1)))
            if abs(alpha) < 0.05:
                continue
            targets.append((blk, pos_idx, kw_name, alpha))
        info["family"] = "flux"
        info["targets"] = targets
        return info

    # 3. Krea 2
    if hasattr(dm, "tmlp") and hasattr(dm, "tproj") and hasattr(dm, "blocks"):
        blks = list(dm.blocks)
        n_tot = max(1, len(blks))
        targets = []
        for idx, blk in enumerate(blks):
            alpha = 1.0 - 2.0 * (idx / float(max(1, n_tot - 1)))
            if abs(alpha) < 0.05:
                continue
            targets.append((blk, alpha))
        info["family"] = "krea2"
        info["tdim"] = int(getattr(dm, "tdim", 256))
        info["targets"] = targets
        return info

    # 4. Anima / Cosmos
    if hasattr(dm, "t_embedder") and hasattr(dm, "t_embedding_norm") and hasattr(dm, "blocks"):
        blks = list(dm.blocks)
        n_tot = max(1, len(blks))
        if n_tot >= 4:
            alphas = [math.sin(2.0 * math.pi * (idx / float(n_tot - 1))) for idx in range(n_tot)]
        else:
            alphas = [1.0 - 2.0 * (idx / float(max(1, n_tot - 1))) for idx in range(n_tot)]
        targets = [(blk, idx) for idx, blk in enumerate(blks) if abs(alphas[idx]) >= 0.05]
        final_lyr = getattr(dm, "final_layer", None)
        has_final = (
            final_lyr is not None
            and hasattr(final_lyr, "register_forward_pre_hook")
            and abs(alphas[-1]) >= 0.05
        )
        info["family"] = "anima"
        info["n_tot"] = n_tot
        info["alphas"] = alphas
        info["targets"] = targets
        info["final_lyr"] = final_lyr if has_final else None
        return info

    # 5. Ideogram 4
    if hasattr(dm, "t_embedding") and hasattr(dm, "adaln_proj") and hasattr(dm, "layers"):
        lyrs = list(dm.layers)
        n_tot = max(1, len(lyrs))
        targets = []
        for idx, lyr in enumerate(lyrs):
            alpha = 1.0 - 2.0 * (idx / float(max(1, n_tot - 1)))
            if abs(alpha) < 0.05:
                continue
            targets.append((lyr, alpha))
        info["family"] = "ideogram4"
        info["targets"] = targets
        return info

    return info


def apply_split_brain_timestep(
    model,
    enabled: bool = False,
    tilt: float = 0.0,
    start_pct: float = 0.35,
    end_pct: float = 0.82,
    is_unet: bool = True,
    is_flow_matching: bool = False,
    full_denoise_overrides: Optional[Dict[str, Any]] = None,
):
    """
    Split-Brain Timestep (Depth-Wise Sigma / AdaLN Decoupler) for SDXL UNet & DiT models.
    - Pre-indexes target modules once per `diffusion_model` (zero per-step `.modules()` walks).
    - Uses persistent stateless pre-hooks installed ONCE per `outer_sample` (preserving `torch.compile`
      guards across all steps) and cleanly removed on exit.
    - Eliminates `t_f32.max()` GPU-to-CPU sync and batches the 3 `time_embed`/`adaln` forwards into 1.
    """
    fd = full_denoise_overrides or {}
    fd_enabled = bool(fd.get("split_brain_enabled", enabled))
    if not enabled and not fd_enabled:
        return model

    fd_tilt = float(fd.get("split_brain_tilt", tilt))
    fd_start = float(fd.get("split_brain_start", start_pct))
    fd_end = float(fd.get("split_brain_end", end_pct))

    if abs(float(tilt)) < 1e-4 and abs(fd_tilt) < 1e-4:
        return model

    s_max, s_min = _get_model_sigma_bounds(model, is_flow_matching=is_flow_matching)
    # Determine timestep upper bound statically at patch time (zero per-step t.max() D2H sync!)
    ms_multiplier: Optional[float] = None
    try:
        ms_obj = model.get_model_object("model_sampling")
        if ms_obj is not None:
            mult_attr = getattr(ms_obj, "multiplier", None)
            if mult_attr is not None:
                ms_multiplier = float(mult_attr)
    except Exception:
        pass

    model_ref = weakref.ref(model)
    index_cache: Dict[str, Any] = {"dm_ref": None, "info": None}

    def _get_sb_index(dm) -> Dict[str, Any]:
        ref = index_cache["dm_ref"]
        if ref is not None and ref() is dm and index_cache["info"] is not None:
            return index_cache["info"]
        info = _index_split_brain_targets(dm)
        try:
            index_cache["dm_ref"] = weakref.ref(dm)
        except TypeError:
            index_cache["dm_ref"] = None
        index_cache["info"] = info
        return info

    # Mutable per-step context read by stateless persistent hooks
    sb_ctx: Dict[str, Any] = {
        "active": False,
        "d_early": None,
        "d_late": None,
        "emb_all": None,
        "lora_chunks": None,
    }

    def _replace_anima_emb_and_lora(m_args, m_kwargs, emb_target, lora_target):
        res = _replace_arg_or_kwarg_tensor(
            m_args, m_kwargs, 1, "emb_B_T_D", lambda v: emb_target.to(v.dtype)
        )
        if res is None:
            cur_args, cur_kwargs = m_args, m_kwargs
        else:
            cur_args, cur_kwargs = res
        if (
            lora_target is not None
            and "adaln_lora_B_T_3D" in cur_kwargs
            and isinstance(cur_kwargs["adaln_lora_B_T_3D"], torch.Tensor)
        ):
            new_kw = dict(cur_kwargs)
            new_kw["adaln_lora_B_T_3D"] = lora_target.to(cur_kwargs["adaln_lora_B_T_3D"].dtype)
            return cur_args, new_kw
        return res

    def _install_sb_hooks(dm) -> List[Any]:
        info = _get_sb_index(dm)
        fam = info["family"]
        handles: List[Any] = []
        if fam == "unet":
            for mod, weight in info["in_targets"]:
                def _make_in(w):
                    def _hook(m, m_args):
                        if not sb_ctx["active"] or sb_ctx["d_early"] is None:
                            return m_args
                        if len(m_args) >= 2 and isinstance(m_args[1], torch.Tensor):
                            return (m_args[0], m_args[1] + w * sb_ctx["d_early"].to(m_args[1].dtype), *m_args[2:])
                        return m_args
                    return _hook
                handles.append(mod.register_forward_pre_hook(_make_in(weight)))
            for mod, weight in info["out_targets"]:
                def _make_out(w):
                    def _hook(m, m_args):
                        if not sb_ctx["active"] or sb_ctx["d_late"] is None:
                            return m_args
                        if len(m_args) >= 2 and isinstance(m_args[1], torch.Tensor):
                            return (m_args[0], m_args[1] + w * sb_ctx["d_late"].to(m_args[1].dtype), *m_args[2:])
                        return m_args
                    return _hook
                handles.append(mod.register_forward_pre_hook(_make_out(weight)))
        elif fam == "flux":
            for blk, pos_idx, kw_name, alpha in info["targets"]:
                def _make_flux(p_idx, k_name, a):
                    def _hook(m, m_args, m_kwargs):
                        if not sb_ctx["active"]:
                            return None
                        dv = (a * sb_ctx["d_early"]) if a >= 0.0 else ((-a) * sb_ctx["d_late"])
                        if dv is None:
                            return None
                        return _replace_arg_or_kwarg_tensor(m_args, m_kwargs, p_idx, k_name, lambda v: v + dv.to(v.dtype))
                    return _hook
                handles.append(blk.register_forward_pre_hook(_make_flux(pos_idx, kw_name, alpha), with_kwargs=True))
        elif fam == "krea2":
            for blk, alpha in info["targets"]:
                def _make_krea(a):
                    def _hook(m, m_args, m_kwargs):
                        if not sb_ctx["active"]:
                            return None
                        dv = (a * sb_ctx["d_early"]) if a >= 0.0 else ((-a) * sb_ctx["d_late"])
                        if dv is None:
                            return None
                        def _shift_krea(v):
                            bs = dv.shape[0]
                            if v.shape[0] > bs:
                                out = v.clone()
                                out[:bs] = out[:bs] + dv.to(v.dtype)
                                return out
                            return v + dv.to(v.dtype)
                        return _replace_arg_or_kwarg_tensor(m_args, m_kwargs, 1, "vec", _shift_krea)
                    return _hook
                handles.append(blk.register_forward_pre_hook(_make_krea(alpha), with_kwargs=True))
        elif fam == "anima":
            for blk, idx in info["targets"]:
                def _make_anima(i):
                    def _hook(m, m_args, m_kwargs):
                        if not sb_ctx["active"] or sb_ctx["emb_all"] is None:
                            return None
                        return _replace_anima_emb_and_lora(m_args, m_kwargs, sb_ctx["emb_all"][i], sb_ctx["lora_chunks"][i])
                    return _hook
                handles.append(blk.register_forward_pre_hook(_make_anima(idx), with_kwargs=True))
            if info["final_lyr"] is not None:
                def _final_hook(m, m_args, m_kwargs):
                    if not sb_ctx["active"] or sb_ctx["emb_all"] is None:
                        return None
                    return _replace_anima_emb_and_lora(m_args, m_kwargs, sb_ctx["emb_all"][-1], sb_ctx["lora_chunks"][-1])
                handles.append(info["final_lyr"].register_forward_pre_hook(_final_hook, with_kwargs=True))
        elif fam == "ideogram4":
            for lyr, alpha in info["targets"]:
                def _make_ideo(a):
                    def _hook(m, m_args, m_kwargs):
                        if not sb_ctx["active"]:
                            return None
                        dv = (a * sb_ctx["d_early"]) if a >= 0.0 else ((-a) * sb_ctx["d_late"])
                        if dv is None:
                            return None
                        return _replace_arg_or_kwarg_tensor(m_args, m_kwargs, 3, "adaln_input", lambda v: v + dv.to(v.dtype))
                    return _hook
                handles.append(lyr.register_forward_pre_hook(_make_ideo(alpha), with_kwargs=True))
        return handles

    def _clear_sb_ctx():
        sb_ctx["active"] = False
        sb_ctx["d_early"] = None
        sb_ctx["d_late"] = None
        sb_ctx["emb_all"] = None
        sb_ctx["lora_chunks"] = None

    # dm_id -> [refcount, handles_list] so nested/overlapping pre_run/cleanup scopes stay balanced
    installed_handles: Dict[int, List[Any]] = {}

    def _acquire_sb_hooks(dm) -> List[Any]:
        dm_id = id(dm)
        entry = installed_handles.get(dm_id)
        if entry is not None:
            entry[0] += 1
            return entry[1]
        handles = _install_sb_hooks(dm)
        installed_handles[dm_id] = [1, handles]
        return handles

    def _release_sb_hooks(dm) -> None:
        if dm is not None:
            dm_id = id(dm)
            entry = installed_handles.get(dm_id)
            if entry is not None:
                entry[0] -= 1
                if entry[0] <= 0:
                    installed_handles.pop(dm_id, None)
                    for h in entry[1]:
                        h.remove()
        else:
            for entry in list(installed_handles.values()):
                for h in entry[1]:
                    h.remove()
            installed_handles.clear()

    def _pre_run_split_brain(mp):
        dm = _unwrap_diffusion_model(getattr(getattr(mp, "model", None), "diffusion_model", None))
        if dm is None:
            return
        _acquire_sb_hooks(dm)
        _clear_sb_ctx()

    def _cleanup_split_brain(mp):
        _clear_sb_ctx()
        dm = _unwrap_diffusion_model(getattr(getattr(mp, "model", None), "diffusion_model", None))
        _release_sb_hooks(dm)

    def _outer_sample_split_brain(executor, *args, **kwargs):
        m_obj = model_ref()
        dm = getattr(getattr(m_obj, "model", None), "diffusion_model", None) if m_obj is not None else None
        if dm is None:
            guider = getattr(executor, "class_obj", None)
            dm = getattr(getattr(getattr(guider, "model_patcher", None), "model", None), "diffusion_model", None)
        dm = _unwrap_diffusion_model(dm)
        if dm is None:
            return executor(*args, **kwargs)
        _acquire_sb_hooks(dm)
        _clear_sb_ctx()
        try:
            return executor(*args, **kwargs)
        finally:
            _clear_sb_ctx()
            _release_sb_hooks(dm)

    def _run_split_brain_step(executor, dm, x_dtype, t_in, to, args, kwargs):
        if to.get("_ur_in_tiled_upscaler", False) or to.get("_ur_fast_guidance_pass", False):
            _clear_sb_ctx()
            return executor(*args, **kwargs)

        t_prog, is_partial, _ = _compute_wrapper_step_state(
            None, t_in, to, is_flow_matching=is_flow_matching, s_max=s_max, s_min=s_min
        )
        if is_partial:
            _clear_sb_ctx()
            return executor(*args, **kwargs)

        use_fd = bool(fd) and (not is_partial)
        cur_en = fd_enabled if use_fd else bool(enabled)
        if not cur_en:
            _clear_sb_ctx()
            return executor(*args, **kwargs)

        cur_start = fd_start if use_fd else float(start_pct)
        cur_end = fd_end if use_fd else float(end_pct)
        cur_tilt = fd_tilt if use_fd else float(tilt)
        if abs(cur_tilt) < 1e-4 or cur_end <= cur_start + 1e-4 or t_prog < cur_start or t_prog > cur_end:
            _clear_sb_ctx()
            return executor(*args, **kwargs)

        u = max(0.0, min(1.0, (t_prog - cur_start) / (cur_end - cur_start)))
        envelope = math.sin(math.pi * u) ** 0.85
        eff_tilt = max(-0.35, min(0.35, cur_tilt * envelope))
        if abs(eff_tilt) < 1e-4:
            _clear_sb_ctx()
            return executor(*args, **kwargs)

        info = _get_sb_index(dm)
        fam = info["family"]
        if fam == "none":
            _clear_sb_ctx()
            return executor(*args, **kwargs)

        t_f32 = t_in.float()
        if fam == "ideogram4":
            t_bound = 1.0
        elif ms_multiplier is not None:
            t_bound = max(1.0, ms_multiplier)
        else:
            t_bound = 1.0 if (is_flow_matching and s_max <= 2.0) else 999.0
        t_early = (t_f32 * (1.0 - eff_tilt)).clamp(0.0, t_bound).to(t_in.dtype)
        t_late = (t_f32 * (1.0 + eff_tilt)).clamp(0.0, t_bound).to(t_in.dtype)

        temp_handles: Optional[List[Any]] = None
        try:
            # Batch 3 timestep-embedding forwards into 1 kernel launch!
            if fam == "unet":
                mc = info["mc"]
                t_cat = torch.cat([t_in, t_early, t_late], dim=0)
                emb_base, emb_early, emb_late = dm.time_embed(
                    _get_unet_timestep_embedding(t_cat, mc).to(x_dtype)
                ).detach().chunk(3, dim=0)
                sb_ctx["d_early"] = emb_early - emb_base
                sb_ctx["d_late"] = emb_late - emb_base
                sb_ctx["active"] = True
            elif fam == "flux":
                t_cat = torch.cat([t_in, t_early, t_late], dim=0)
                v_base, v_early, v_late = dm.time_in(
                    _get_flux_timestep_embedding(t_cat, 256).to(x_dtype)
                ).detach().chunk(3, dim=0)
                sb_ctx["d_early"] = v_early - v_base
                sb_ctx["d_late"] = v_late - v_base
                sb_ctx["active"] = True
            elif fam == "krea2":
                tdim = info["tdim"]
                t_cat = torch.cat([t_in, t_early, t_late], dim=0)
                t_b, t_e, t_l = dm.tproj(
                    dm.tmlp(_get_flux_timestep_embedding(t_cat, tdim).unsqueeze(1).to(x_dtype))
                ).detach().chunk(3, dim=0)
                sb_ctx["d_early"] = t_e - t_b
                sb_ctx["d_late"] = t_l - t_b
                sb_ctx["active"] = True
            elif fam == "anima":
                t_2d_b = t_f32.unsqueeze(1) if t_f32.ndim == 1 else t_f32
                n_tot = info["n_tot"]
                alphas = info["alphas"]
                t_stack = torch.cat(
                    [(t_2d_b * (1.0 - a * eff_tilt)).clamp(0.0, t_bound) for a in alphas],
                    dim=0,
                ).to(t_in.dtype)
                raw_all, lora_all = dm.t_embedder[1](dm.t_embedder[0](t_stack).to(x_dtype))
                sb_ctx["emb_all"] = dm.t_embedding_norm(raw_all).detach().chunk(n_tot, dim=0)
                sb_ctx["lora_chunks"] = (
                    lora_all.detach().chunk(n_tot, dim=0)
                    if isinstance(lora_all, torch.Tensor)
                    else [None] * n_tot
                )
                sb_ctx["active"] = True
            elif fam == "ideogram4":
                t_cat = torch.cat([t_in, t_early, t_late], dim=0)
                tc = dm.t_embedding(1.0 - t_cat, dtype=x_dtype)
                if tc.ndim == 2:
                    tc = tc.unsqueeze(1)
                a_b, a_e, a_l = F.silu(dm.adaln_proj(tc)).detach().chunk(3, dim=0)
                sb_ctx["d_early"] = a_e - a_b
                sb_ctx["d_late"] = a_l - a_b
                sb_ctx["active"] = True

            if id(dm) not in installed_handles:
                # Standalone direct wrapper call fallback (outside pre_run / outer_sample)
                temp_handles = _install_sb_hooks(dm)
            return executor(*args, **kwargs)
        finally:
            _clear_sb_ctx()
            if temp_handles is not None:
                for h in temp_handles:
                    h.remove()

    def split_brain_wrapper(executor, *args, **kwargs):
        m_obj = model_ref()
        dm = getattr(executor, "class_obj", None) or (
            getattr(getattr(m_obj, "model", None), "diffusion_model", None) if m_obj is not None else None
        )
        dm = _unwrap_diffusion_model(dm)
        if dm is None or len(args) < 2:
            _clear_sb_ctx()
            return executor(*args, **kwargs)

        x_in = args[0]
        t_in = args[1]
        if not isinstance(t_in, torch.Tensor):
            _clear_sb_ctx()
            return executor(*args, **kwargs)

        to = _find_transformer_options(args, kwargs)
        return _run_split_brain_step(executor, dm, x_in.dtype, t_in, to, args, kwargs)

    def split_brain_apply_wrapper(executor, *args, **kwargs):
        """
        `WrappersMP.APPLY_MODEL` entry point (runs OUTSIDE `torch.compile(diffusion_model)`):
        prevents Dynamo `WrapperExecutor.execute` reconstruction failures / silent eager fallbacks
        under both `SmartLoader` Inductor and ComfyUI's `TorchCompileModel` while keeping exact
        `model_sampling.timestep` + `process_timestep` + `get_dtype_inference` parity with `BaseModel._apply_model`.
        """
        base_model = getattr(executor, "class_obj", None)
        if base_model is None:
            m_obj = model_ref()
            base_model = getattr(m_obj, "model", None) if m_obj is not None else None
        dm = _unwrap_diffusion_model(getattr(base_model, "diffusion_model", None))
        if dm is None or len(args) < 2:
            _clear_sb_ctx()
            return executor(*args, **kwargs)

        x_in = args[0]
        sigma_in = args[1]
        if not isinstance(sigma_in, torch.Tensor):
            _clear_sb_ctx()
            return executor(*args, **kwargs)

        to = _find_transformer_options(args, kwargs)
        if to.get("_ur_in_tiled_upscaler", False) or to.get("_ur_fast_guidance_pass", False):
            _clear_sb_ctx()
            return executor(*args, **kwargs)

        ms = getattr(base_model, "model_sampling", None)
        if ms is None or not callable(getattr(ms, "timestep", None)):
            _clear_sb_ctx()
            return executor(*args, **kwargs)

        x_dtype = base_model.get_dtype_inference() if callable(getattr(base_model, "get_dtype_inference", None)) else x_in.dtype
        t_in = ms.timestep(sigma_in).float()
        if callable(getattr(base_model, "process_timestep", None)):
            dm_arg = kwargs.get("denoise_mask", None)
            if dm_arg is not None and hasattr(dm_arg, "to"):
                dm_arg = dm_arg.to(device=x_in.device, dtype=x_dtype)
            try:
                t_in = base_model.process_timestep(t_in, x=x_in, denoise_mask=dm_arg)
            except TypeError:
                t_in = base_model.process_timestep(t_in)

        return _run_split_brain_step(executor, dm, x_dtype, t_in, to, args, kwargs)

    split_brain_wrapper._ur_skip_on_fast_guidance = True  # type: ignore[attr-defined]
    split_brain_apply_wrapper._ur_skip_on_fast_guidance = True  # type: ignore[attr-defined]
    if hasattr(model, "add_callback"):
        model.add_callback("on_pre_run", _pre_run_split_brain)
        model.add_callback("on_cleanup", _cleanup_split_brain)
    elif hasattr(model, "add_wrapper"):
        model.add_wrapper("outer_sample", _outer_sample_split_brain)

    base_model_obj = getattr(model, "model", None)
    use_apply_model_wrapper = (
        hasattr(model, "add_wrapper")
        and callable(getattr(base_model_obj, "apply_model", None))
        and hasattr(base_model_obj, "model_sampling")
        and callable(getattr(base_model_obj, "get_dtype_inference", None))
    )
    if use_apply_model_wrapper:
        model.add_wrapper("apply_model", split_brain_apply_wrapper)
        return model
    return _attach_diffusion_model_wrapper(model, split_brain_wrapper)


def clear_patcher_caches() -> None:
    """Clears all cached GPU frequency masks, Gaussian kernels, latent bases, and Fourier bases on VRAM free."""
    _FOURIER_MASK_CACHE.clear()
    _GAUSSIAN_KERNEL_CACHE.clear()
    _LATENT_BASIS_CACHE.clear()
    _SPECTRAL_CFG_MASK_CACHE.clear()
    _DIT_FOURIER_BASIS_CACHE.clear()


try:
    from ..nodes.smart_loader_node import register_unload_cleanup_callback as _register_patcher_cleanup
except Exception:
    try:
        from nodes.smart_loader_node import register_unload_cleanup_callback as _register_patcher_cleanup
    except Exception:
        _register_patcher_cleanup = None

if _register_patcher_cleanup is not None:
    _register_patcher_cleanup(clear_patcher_caches)
    from .detail_daemon import clear_detail_daemon_caches as _clear_dd_caches
    _register_patcher_cleanup(_clear_dd_caches)
