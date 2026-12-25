"""
Hybrid Whole-Canvas Highres Fix Engine (`core/hybrid_hires.py`) for SDXL & Flow-Matching DiTs:
Replaces pixel-space tiled alpha-pasting (which causes double-exposure ghosting on hands,
eyes, and small objects) with two mathematically seam-free & ghost-free high-res modes:

1. Single-Pass Native Highres Fix (Zero Tiling / Zero Seams / Zero Ghosting — ideal for 1.25x–2.1x):
   - Runs a single unified whole-canvas pass at the full target resolution (faster than multi-crop pixel tiling).
   - Scale-Aware Attention Entropy Scaling (`sqrt(log(N) / log(N0))`): restores native 1MP
     self-attention softmax sharpness at 2MP–4MP so SDXL doesn't lose global focus or spawn clones.
   - Frequency-Decoupled Low-Pass Structure Anchor: locks low-frequency macro layout toward the
     base upscaled latent `z_ref` during early/mid steps while passing 100% of high-frequency
     synthesized detail through untouched (zero pose drift, zero extra limbs/background clutter).
   - Macro-Protected Initial Noise: suppresses >64px low-frequency noise blotches while preserving
     exact per-channel unit variance, preventing new objects from spawning in smooth walls/skies.

2. Step-Synchronized Latent MultiDiffusion (Per-Step Synchronized Latent Tiles — ideal for >2.1x–4x or low VRAM):
   - Outer KSampler evolves a SINGLE unified full-canvas latent `x_t` with one global noise field.
   - At EVERY denoising step inside `model_function_wrapper`, overlapping latent tiles (with
     per-step grid shift so boundaries never stay static) are denoised and merged directly in
     latent space via raised-cosine Partition-of-Unity weights (`sum(w_i) == 1`).
   - Because all tiles stay synchronized at every step `t`, objects straddling tile borders
     (hands, faces, accessories) can NEVER diverge into two shifted ghost copies!
   - Combined with Whole-Canvas Frequency-Decoupled Structure Anchor on the merged latent so
     global lighting, tone, and structure stay 100% seamless across 4K–8K canvases.
"""

import math
import weakref
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F

from .patchers import (
    _extract_sigma_float_fast,
    _gaussian_blur_2d,
    _get_model_sigma_bounds,
)


_COSINE_TILE_WEIGHT_CACHE: Dict[Tuple[Any, ...], torch.Tensor] = {}


def clear_hybrid_hires_caches() -> None:
    """Clears cached MultiDiffusion cosine weights (invoked on ComfyUI model unload / memory free)."""
    _COSINE_TILE_WEIGHT_CACHE.clear()


def _get_hires_processing_device(fallback_device: torch.device) -> torch.device:
    if fallback_device.type != "cpu":
        return fallback_device
    try:
        import comfy.model_management as mm  # type: ignore

        dev = mm.get_torch_device()
        if dev is not None and dev.type != "cpu":
            return dev
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    return fallback_device


HIGHRES_MODES: List[str] = [
    "Auto (Single-Pass <= 2.1x, MultiDiffusion > 2.1x)",
    "Single-Pass Native (Zero Tiling / Zero Ghosting)",
    "Latent MultiDiffusion (Per-Step Synchronized Tiles)",
]

PRE_UPSCALE_MODES: List[str] = [
    "Pixel Upscale -> VAE Encode (Sharpest — Recommended)",
    "Hybrid Latent + Pixel Blend (Ultra-Stable Structure)",
]

ITERATION_MODES: List[str] = [
    "1x (Single Pass)",
    "2x (Double Pass — Recommended for >= 1.75x)",
]

# Backward-compatible alias for legacy scripts/tests
PROGRESSIVE_MODES: List[str] = ITERATION_MODES

DETAIL_ENHANCE_MODES: List[str] = [
    "Balanced (Recommended)",
    "Subtle (Natural Polish)",
    "Crisp (High Micro-Detail)",
    "Color Lock Only (Raw Texture)",
    "Off (Raw Diffusion)",
]

STRUCTURE_PROTECTION_MODES: List[str] = [
    "Balanced (Recommended)",
    "Light (More Creative Freedom)",
    "Strong (Strict Pose & Detail Lock)",
    "Off (Unconstrained)",
]

VRAM_MODES: List[str] = [
    "Auto (Recommended)",
    "Low VRAM (Tiled Decode, Batch 1)",
    "High VRAM (Fastest Batch)",
]


def resolve_detail_enhance_preset(mode: str, is_dit: bool = False) -> Dict[str, float]:
    """Maps a clean `detail_enhance` dropdown preset to calibrated internal enhancer strengths."""
    m = str(mode or "").strip()
    if is_dit:
        if m.startswith("Subtle"):
            return {"dit_detail_boost": 0.15, "detail_polish": 0.06, "pre_sharpen": 0.15, "cfg_decay": 0.10, "wavelet_color_lock": 0.45}
        if m.startswith("Crisp"):
            return {"dit_detail_boost": 0.45, "detail_polish": 0.14, "pre_sharpen": 0.35, "cfg_decay": 0.15, "wavelet_color_lock": 0.65}
        if m.startswith("Color Lock"):
            return {"dit_detail_boost": 0.0, "detail_polish": 0.0, "pre_sharpen": 0.0, "cfg_decay": 0.10, "wavelet_color_lock": 0.65}
        if m.startswith("Off"):
            return {"dit_detail_boost": 0.0, "detail_polish": 0.0, "pre_sharpen": 0.0, "cfg_decay": 0.0, "wavelet_color_lock": 0.0}
        return {"dit_detail_boost": 0.30, "detail_polish": 0.10, "pre_sharpen": 0.25, "cfg_decay": 0.15, "wavelet_color_lock": 0.60}

    if m.startswith("Subtle"):
        return {"detail_polish": 0.08, "pre_sharpen": 0.15, "cfg_decay": 0.10, "wavelet_color_lock": 0.45}
    if m.startswith("Crisp"):
        return {"detail_polish": 0.22, "pre_sharpen": 0.35, "cfg_decay": 0.20, "wavelet_color_lock": 0.65}
    if m.startswith("Color Lock"):
        return {"detail_polish": 0.0, "pre_sharpen": 0.0, "cfg_decay": 0.10, "wavelet_color_lock": 0.65}
    if m.startswith("Off"):
        return {"detail_polish": 0.0, "pre_sharpen": 0.0, "cfg_decay": 0.0, "wavelet_color_lock": 0.0}
    return {"detail_polish": 0.16, "pre_sharpen": 0.25, "cfg_decay": 0.20, "wavelet_color_lock": 0.60}


def resolve_structure_protection_preset(mode: str, is_dit: bool = False) -> Dict[str, float]:
    """Maps a clean `structure_protection` dropdown preset to calibrated anti-drift & coherence strengths."""
    m = str(mode or "").strip()
    if is_dit:
        if m.startswith("Light"):
            return {"attention_entropy_scale": 0.0, "structure_anchor_strength": 0.20, "macro_noise_suppression": 0.20}
        if m.startswith("Strong"):
            return {"attention_entropy_scale": 0.0, "structure_anchor_strength": 0.60, "macro_noise_suppression": 0.50}
        if m.startswith("Off"):
            return {"attention_entropy_scale": 0.0, "structure_anchor_strength": 0.0, "macro_noise_suppression": 0.0}
        return {"attention_entropy_scale": 0.0, "structure_anchor_strength": 0.40, "macro_noise_suppression": 0.35}

    if m.startswith("Light"):
        return {"attention_entropy_scale": 0.80, "structure_anchor_strength": 0.25, "macro_noise_suppression": 0.20}
    if m.startswith("Strong"):
        return {"attention_entropy_scale": 1.10, "structure_anchor_strength": 0.65, "macro_noise_suppression": 0.50}
    if m.startswith("Off"):
        return {"attention_entropy_scale": 0.0, "structure_anchor_strength": 0.0, "macro_noise_suppression": 0.0}
    return {"attention_entropy_scale": 1.00, "structure_anchor_strength": 0.50, "macro_noise_suppression": 0.35}


def get_true_gpu_vram_gb() -> Tuple[Optional[float], Optional[float]]:
    """
    Returns `(total_vram_gb, true_free_vram_gb)` accurately inside ComfyUI (including PyTorch's
    caching-allocator free pool `reserved - active` via `comfy.model_management.get_free_memory()`),
    avoiding false low-VRAM triggers when `torch.cuda.mem_get_info()[0]` looks low under ComfyUI's
    dynamic VRAM allocator.
    """
    if not torch.cuda.is_available():
        return (None, None)
    gb = float(1024 ** 3)
    tot_gb: Optional[float] = None
    fre_gb: Optional[float] = None
    try:
        import comfy.model_management as mm  # type: ignore

        dev = mm.get_torch_device()
        tot_gb = float(mm.get_total_memory(dev)) / gb
        fre_gb = float(mm.get_free_memory(dev)) / gb
        return (tot_gb, fre_gb)
    except Exception:
        pass
    try:
        free_b, total_b = torch.cuda.mem_get_info()
        reserved_free = max(0, int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()))
        tot_gb = float(total_b) / gb
        fre_gb = float(free_b + reserved_free) / gb
    except Exception:
        pass
    return (tot_gb, fre_gb)


def resolve_vram_preset(
    mode: str = "Auto (Recommended)",
    is_dit: bool = False,
    total_vram_gb: Optional[float] = None,
    free_vram_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Dynamically probes GPU total & true free VRAM (allocator-aware, Windows WDDM-safe) to pick
    optimal MultiDiffusion tile batching and tiled VAE decode thresholds automatically:
    - <= 12.5 GB total: batch 1 + tiled VAE decode (8–12 GB safe)
    - 13–21 GB total: batch 2 (SDXL) / 1 (DiT), tiled decode above 3.5 MP
    - >= 22 GB total (24–32 GB GPUs): batch 4 (SDXL) / 2 (DiT), tiled decode only above 4.6 MP
      (so 1.5x and 2.0x decode cleanly in one fast untiled pass without false tiled-VAE triggers)
    """
    m = str(mode or "Auto").strip()
    if m.startswith("Low VRAM"):
        return {"tile_size": 1024, "tile_overlap": 256, "tile_batch_size": 1, "tiled_decode": True, "tiled_decode_mp": 1.5}
    if m.startswith("High VRAM"):
        return {"tile_size": 1024, "tile_overlap": 256, "tile_batch_size": (2 if is_dit else 4), "tiled_decode": False, "tiled_decode_mp": 4.6}

    tot_gb = total_vram_gb
    fre_gb = free_vram_gb
    if tot_gb is None or fre_gb is None:
        det_tot, det_fre = get_true_gpu_vram_gb()
        if tot_gb is None:
            tot_gb = det_tot
        if fre_gb is None:
            fre_gb = det_fre

    if tot_gb is None:
        return {"tile_size": 1024, "tile_overlap": 256, "tile_batch_size": (1 if is_dit else 2), "tiled_decode": False, "tiled_decode_mp": 3.5}

    if tot_gb <= 12.5:
        return {"tile_size": 1024, "tile_overlap": 256, "tile_batch_size": 1, "tiled_decode": True, "tiled_decode_mp": 1.8}
    if tot_gb < 22.0:
        low_now = (fre_gb is not None) and (fre_gb < 3.5)
        return {"tile_size": 1024, "tile_overlap": 256, "tile_batch_size": (1 if (is_dit or low_now) else 2), "tiled_decode": low_now, "tiled_decode_mp": 3.5}

    # 24–32 GB GPUs (RTX 3090 / 4090 / 5090): never falsely trigger tiled decode just because
    # ComfyUI has models cached in VRAM; only drop down if true allocator-aware free VRAM < 2.0 GB!
    crit_low = (fre_gb is not None) and (fre_gb < 2.0)
    return {
        "tile_size": 1024,
        "tile_overlap": 256,
        "tile_batch_size": (1 if crit_low else (2 if is_dit else 4)),
        "tiled_decode": crit_low,
        "tiled_decode_mp": 4.6,
    }


def apply_halo_free_pre_sharpen(
    image_4d: torch.Tensor,
    strength: float = 0.25,
    has_upscale_model: bool = False,
) -> torch.Tensor:
    """
    Halo-free, luminance-only pre-upscale edge conditioning before VAE encoding.
    Uses soft-clipped (`tanh`) unsharp detail strictly on luminance `Y` with a smooth
    shadow/highlight luma-guard rolloff near 0.0 and 1.0 so high-contrast ink outlines
    never develop ringing halos, dark shadows/fur never crush, and bright highlights
    never clip. Auto-tapers when an external neural `upscale_model` is already active.
    """
    s = float(max(0.0, min(1.0, strength)))
    if s <= 1e-4 or image_4d.ndim != 4 or image_4d.shape[-1] < 3:
        return image_4d
    if has_upscale_model:
        s *= 0.35
    orig_dtype = image_4d.dtype
    orig_device = image_4d.device
    proc_device = _get_hires_processing_device(orig_device)
    with torch.inference_mode():
        rgb = image_4d[..., :3].to(device=proc_device, dtype=torch.float32).permute(0, 3, 1, 2)  # [B, 3, H, W]
        y = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        y_blur = _gaussian_blur_2d(y, sigma=1.15)
        detail = y - y_blur
        # Soft-clip strong edges at +/-0.055 so ink outlines NEVER ring/halo!
        detail_safe = torch.tanh(detail / 0.055) * 0.055
        # Smooth luma-extreme guard: full 1.0 in midtones [0.14, 0.86], smoothstep rolloff to 0.0 at 0.0 / 1.0
        lo_g = (y / 0.14).clamp(0.0, 1.0)
        hi_g = ((1.0 - y) / 0.14).clamp(0.0, 1.0)
        luma_guard = (lo_g * lo_g * (3.0 - 2.0 * lo_g)) * (hi_g * hi_g * (3.0 - 2.0 * hi_g))
        delta = detail_safe * (s * 0.60) * luma_guard
        rgb_out = (rgb + delta).clamp_(0.0, 1.0).permute(0, 2, 3, 1).to(device=orig_device, dtype=orig_dtype)
    if image_4d.shape[-1] > 3:
        rgb_out = torch.cat([rgb_out, image_4d[..., 3:].to(device=orig_device, dtype=orig_dtype)], dim=-1)
    return rgb_out


def align_sdxl_conditioning_size(
    cond: Any,
    target_w: int,
    target_h: int,
) -> Any:
    """
    Non-destructively updates SDXL micro-conditioning (`width`, `height`, `target_width`,
    `target_height`) on a conditioning list to match the Highres Fix target resolution.
    Tells SDXL's time-embedding layer to synthesize native high-res detail instead of
    soft low-res strokes. Leaves non-SDXL or plain conditionings untouched.
    """
    if not isinstance(cond, list):
        return cond
    tw = int(max(64, target_w))
    th = int(max(64, target_h))
    out_list = []
    for item in cond:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict):
            meta = dict(item[1])
            has_sdxl_dims = any(k in meta for k in ("width", "height", "target_width", "target_height"))
            if has_sdxl_dims:
                meta["width"] = tw
                meta["height"] = th
                meta["target_width"] = tw
                meta["target_height"] = th
                if "crop_w" in meta:
                    meta["crop_w"] = 0
                if "crop_h" in meta:
                    meta["crop_h"] = 0
            out_list.append([item[0], meta] + list(item[2:]))
        else:
            out_list.append(item)
    return out_list


def attach_highres_cfg_decay(
    model,
    cfg_decay: float = 0.20,
):
    """
    Smooth cosine CFG decay over the Highres Fix schedule (`cond_scale -> cond_scale * (1 - cfg_decay)`).
    Strong semantic alignment in early Highres Fix steps, gentle natural shading & micro-texture
    polish in late steps with zero contrast burn. Wraps cleanly around any existing
    `sampler_cfg_function` (such as V-Pred `RescaleCFG` or `Spectral 3-Band CFG`).
    """
    decay = float(max(0.0, min(0.60, cfg_decay)))
    if decay <= 1e-4:
        return model

    existing_cfg_fn = model.model_options.get("sampler_cfg_function", None)
    model_ref = weakref.ref(model)

    def decayed_cfg_fn(args: dict):
        sigma = args.get("sigma", None)
        mo = args.get("model_options", {})
        sample_sigmas = mo.get("transformer_options", {}).get("sample_sigmas", None)
        if sample_sigmas is None:
            m_obj = model_ref()
            if m_obj is not None and hasattr(m_obj, "model_options"):
                sample_sigmas = m_obj.model_options.get("transformer_options", {}).get("sample_sigmas", None)

        local_prog = 0.0
        if sigma is not None and isinstance(sample_sigmas, torch.Tensor) and len(sample_sigmas) > 2:
            try:
                sv = _extract_sigma_float_fast(sigma)
                active = sample_sigmas[:-1].detach().float().cpu()
                idx = int((active - sv).abs().argmin())
                local_prog = float(idx) / float(max(1, len(active) - 1))
            except Exception:
                local_prog = 0.5

        # Cosine ramp from 1.0 at step 0 -> (1.0 - decay) at final step
        scale_mult = 1.0 - decay * 0.5 * (1.0 - math.cos(math.pi * local_prog))
        eff_scale = max(1.0, float(args.get("cond_scale", 5.0)) * scale_mult)

        if existing_cfg_fn is not None:
            new_args = dict(args)
            new_args["cond_scale"] = eff_scale
            return existing_cfg_fn(new_args)

        # Native ComfyUI CFG fallback (`cfg_result = x - sampler_cfg_function(args)`)
        cond_d = args.get("cond_denoised", None)
        uncond_d = args.get("uncond_denoised", None)
        x_in = args["input"]
        if cond_d is not None and uncond_d is not None:
            x0_cfg = uncond_d + eff_scale * (cond_d - uncond_d)
            return x_in - x0_cfg
        cond = args["cond"]
        uncond = args["uncond"]
        return uncond + eff_scale * (cond - uncond)

    model.set_model_sampler_cfg_function(decayed_cfg_fn)
    return model


def apply_wavelet_color_match(
    target_img: torch.Tensor,
    ref_img: torch.Tensor,
    strength: float = 0.60,
    chroma_midfreq_ratio: float = 0.80,
) -> torch.Tensor:
    """
    Dual-Scale YCbCr Wavelet/Gaussian color & exposure lock:
    - Luminance (`Y`): locks wide low-frequency illumination & gamma (`sigma ~20px`) with a gentle
      black/white soft-knee guard near 0.0 and 1.0 so exposure stays dead-on without crushing shadows
      or clipping speculars, while keeping 100.0% of fine 1–16px fur/eye/lineart detail untouched.
    - Chroma (`Cb, Cr`): locks tighter mid-frequency hue/saturation (`sigma ~6px`, `chroma_midfreq_ratio`)
      so small 20–40px colored details (eyes, accessories, small accents) never desaturate
      or drift to grey, with zero loss of luminance sharpness.
    """
    s = float(max(0.0, min(1.0, strength)))
    if s <= 1e-4 or target_img.ndim != 4 or ref_img.ndim != 4:
        return target_img
    orig_dtype = target_img.dtype
    orig_device = target_img.device
    proc_device = _get_hires_processing_device(orig_device)
    B, H, W, C = target_img.shape
    c_rgb = min(3, C)
    if c_rgb < 3:
        return target_img

    # BT.601 RGB -> YCbCr
    def _rgb_to_ycbcr(x: torch.Tensor):
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        return y, torch.cat([cb, cr], dim=1)

    with torch.inference_mode():
        tgt = target_img[..., :3].to(device=proc_device, dtype=torch.float32).permute(0, 3, 1, 2)  # [B, 3, H, W]
        ref = ref_img[..., :3].to(device=proc_device, dtype=torch.float32).permute(0, 3, 1, 2)
        if ref.shape[0] != B:
            ref = ref[:1].expand(B, -1, -1, -1)

        h2, w2 = max(8, H // 2), max(8, W // 2)
        h4, w4 = max(8, H // 4), max(8, W // 4)

        tgt_y, tgt_c = _rgb_to_ycbcr(tgt)
        del tgt

        # Resize reference directly to `(h2, w2)` (avoids upscaling `ref` to full `(H, W)` only to downsample!)
        if ref.shape[-2:] == (h2, w2):
            ref_2 = ref
        elif ref.shape[-2] >= h2 and ref.shape[-1] >= w2:
            ref_2 = F.interpolate(ref, size=(h2, w2), mode="area")
        else:
            ref_2 = F.interpolate(ref, size=(h2, w2), mode="bilinear", align_corners=False)
        del ref
        ref_y_2, ref_c_2 = _rgb_to_ycbcr(ref_2)
        del ref_2

        # 1. Wide low-frequency luminance lock (~20px full-res) — single blur on `(ref - tgt)` by linearity!
        tgt_y_4 = F.interpolate(tgt_y, size=(h4, w4), mode="area")
        ref_y_4 = F.interpolate(ref_y_2, size=(h4, w4), mode="area")
        del ref_y_2
        delta_y_lo = _gaussian_blur_2d(ref_y_4 - tgt_y_4, sigma=5.0)
        del ref_y_4, tgt_y_4
        delta_y = F.interpolate(delta_y_lo, size=(H, W), mode="bilinear", align_corners=False)
        del delta_y_lo
        # Prevent low-freq exposure shifts from clipping near-black shadows or near-white highlights
        y_lo_guard = (tgt_y / 0.08).clamp(0.0, 1.0)
        y_hi_guard = ((1.0 - tgt_y) / 0.08).clamp(0.0, 1.0)
        y_guard = torch.where(delta_y < 0.0, y_lo_guard, y_hi_guard)
        out_y = (tgt_y + delta_y * s * y_guard).clamp_(0.0, 1.0)
        del tgt_y, delta_y, y_lo_guard, y_hi_guard, y_guard

        # 2. Tighter mid-frequency chroma lock (~6px full-res) — single blur on `(ref - tgt)` + gamut guard!
        tgt_c_2 = F.interpolate(tgt_c, size=(h2, w2), mode="area")
        delta_c_mid = _gaussian_blur_2d(ref_c_2 - tgt_c_2, sigma=3.0)
        del ref_c_2, tgt_c_2
        delta_c = F.interpolate(delta_c_mid, size=(H, W), mode="bilinear", align_corners=False)
        del delta_c_mid
        # Chroma gamut guard: attenuate chroma shifts near extreme black/white where YCbCr -> RGB clips
        c_raw_g = torch.minimum((out_y / 0.12).clamp(0.0, 1.0), ((1.0 - out_y) / 0.12).clamp(0.0, 1.0))
        c_guard = (c_raw_g * c_raw_g * (3.0 - 2.0 * c_raw_g)).clamp(min=0.10)
        s_c = min(1.0, s * float(max(0.0, chroma_midfreq_ratio)))
        out_c = tgt_c + delta_c * (s_c * c_guard)
        del tgt_c, delta_c, c_raw_g, c_guard

        # BT.601 YCbCr -> RGB
        cb_o, cr_o = out_c[:, 0:1], out_c[:, 1:2]
        r_o = out_y + 1.402 * cr_o
        g_o = out_y - 0.344136 * cb_o - 0.714136 * cr_o
        b_o = out_y + 1.772 * cb_o
        out_rgb = torch.cat([r_o, g_o, b_o], dim=1).clamp_(0.0, 1.0).permute(0, 2, 3, 1).to(
            device=orig_device, dtype=orig_dtype
        )
    if C > 3:
        out_rgb = torch.cat([out_rgb, target_img[..., 3:].to(device=orig_device, dtype=orig_dtype)], dim=-1)
    return out_rgb


def is_model_v_prediction(model) -> bool:
    """Detects whether a ComfyUI `ModelPatcher` uses V-Prediction (`V_PREDICTION`)."""
    if model is None:
        return False
    ms = None
    try:
        if hasattr(model, "get_model_object"):
            ms = model.get_model_object("model_sampling")
    except Exception:
        ms = None
    if ms is None:
        ms = getattr(getattr(model, "model", None), "model_sampling", None)
    if ms is None:
        return False
    try:
        import comfy.model_sampling  # type: ignore

        if isinstance(ms, comfy.model_sampling.V_PREDICTION):
            return True
    except Exception:
        pass
    cls_name = type(ms).__name__.lower()
    return ("v_pred" in cls_name) or ("vpred" in cls_name)


def build_zsnr_safe_partial_sigmas(
    model_sampling,
    scheduler: str,
    steps: int,
    denoise: float,
    standard_sdxl_sigma_max: float = 14.614642,
) -> Optional[torch.Tensor]:
    """
    Guards partial-denoise Highres Fix / Tiled Upscaling against the notorious ComfyUI
    `V-Prediction (zsnr=True) + karras/exponential` sigma explosion bug:
    - With `zsnr=True`, `model_sampling.sigma_max` jumps from `14.61` to `~4518.76`.
    - Because `karras` and `exponential` interpolate directly from `sigma_max`, even a gentle
      `denoise=0.38` starts at `sigma[0] = 28.08` (nearly 2x full-denoise noise!), obliterating
      the base image and spawning duplicate characters in every tile!
    - Returns a safe sliced sigma schedule clamped to `standard_sdxl_sigma_max` whenever this
      trap is detected, or `None` when standard ComfyUI scheduling is already safe.
    """
    d = float(denoise)
    sched = str(scheduler or "").lower()
    if model_sampling is None or d >= 0.999 or d <= 1e-4:
        return None
    if sched not in ("karras", "exponential", "polyexponential"):
        return None
    try:
        s_max = float(getattr(model_sampling, "sigma_max", 14.614642))
        s_min = float(getattr(model_sampling, "sigma_min", 0.0291675))
    except Exception:
        return None
    if math.isnan(s_max) or (math.isfinite(s_max) and s_max <= 100.0):
        return None

    safe_s_max = float(standard_sdxl_sigma_max) if not math.isfinite(s_max) else min(s_max, float(standard_sdxl_sigma_max))
    safe_s_min = max(1e-4, min(s_min if math.isfinite(s_min) else 0.0291675, safe_s_max * 0.1))
    st = max(1, int(steps))
    total_steps = max(st, int(st / max(1e-4, d)))

    if sched == "karras":
        rho = 7.0
        ramp = torch.linspace(0.0, 1.0, total_steps, dtype=torch.float32)
        min_inv_rho = safe_s_min ** (1.0 / rho)
        max_inv_rho = safe_s_max ** (1.0 / rho)
        sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
        sigmas = torch.cat([sigmas, torch.zeros(1, dtype=torch.float32)], dim=0)
    else:
        # Both `exponential` and `polyexponential` (rho=1.0) follow log-linear decay
        sigmas = torch.linspace(math.log(safe_s_max), math.log(safe_s_min), total_steps, dtype=torch.float32).exp()
        sigmas = torch.cat([sigmas, torch.zeros(1, dtype=torch.float32)], dim=0)

    return sigmas[-(st + 1) :]


def resolve_highres_mode(
    highres_mode: str,
    target_w: int,
    target_h: int,
    base_w: int,
    base_h: int,
    auto_mp_threshold: float = 4.45,
) -> str:
    """
    Resolves `"single_pass"` vs `"multidiffusion"` from user selection and target dimensions.
    In Auto mode, uses Single-Pass Native whenever `target_mp <= auto_mp_threshold` (~2.05x on 1MP,
    covering `1664x2432 = 4.05MP` and `2048x2048 = 4.19MP`) and switches seamlessly to
    Step-Synchronized Latent MultiDiffusion above that threshold.
    """
    mode_s = str(highres_mode or "").strip()
    if mode_s.startswith("Single-Pass"):
        return "single_pass"
    if mode_s.startswith("Latent MultiDiffusion"):
        return "multidiffusion"

    target_mp = (float(target_w) * float(target_h)) / (1024.0 * 1024.0)
    scale_ratio = math.sqrt(max(1.0, (float(target_w) * float(target_h)) / max(1.0, float(base_w) * float(base_h))))
    if target_mp <= float(auto_mp_threshold) and scale_ratio <= 2.15:
        return "single_pass"
    return "multidiffusion"


@torch.no_grad()
def shape_macro_protected_noise(
    noise: torch.Tensor,
    suppression: float = 0.35,
    blur_sigma: float = 3.2,
) -> torch.Tensor:
    """
    Attenuates >64px low-frequency blotches in initial Gaussian noise while strictly preserving
    exact per-channel mean and unit standard deviation (`std == orig_std`).
    Supports both 4D `[B, C, H, W]` (SDXL / Flux / Kromoss) and 5D `[B, C, T, H, W]` (Anima / Qwen / Wan)
    latents. Prevents partial-denoise Highres Fix from seeding brand-new objects/frames/heads in
    smooth areas while keeping 100% high-frequency texture energy!
    """
    sup = float(max(0.0, min(0.95, suppression)))
    if sup <= 1e-4 or not isinstance(noise, torch.Tensor) or noise.ndim not in (4, 5) or min(noise.shape[-2:]) <= 8:
        return noise

    orig_dtype = noise.dtype
    is_5d = noise.ndim == 5
    if is_5d:
        B5, C5, T5, H5, W5 = noise.shape
        n_f32 = noise.float().permute(0, 2, 1, 3, 4).reshape(B5 * T5, C5, H5, W5)
    else:
        n_f32 = noise.float()

    orig_mean = n_f32.mean(dim=(-2, -1), keepdim=True)
    orig_std = n_f32.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)

    low_freq = _gaussian_blur_2d(n_f32, sigma=float(blur_sigma))
    shaped = n_f32 - sup * low_freq

    s_mean = shaped.mean(dim=(-2, -1), keepdim=True)
    s_std = shaped.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    shaped = ((shaped - s_mean) / s_std) * orig_std + orig_mean

    if is_5d:
        shaped = shaped.reshape(B5, T5, C5, H5, W5).permute(0, 2, 1, 3, 4).contiguous()
    return shaped.to(dtype=orig_dtype)


def attach_attention_entropy_scaling(
    model,
    strength: float = 1.0,
    target_w: int = 1536,
    target_h: int = 1536,
    base_ref_mp: float = 1.0,
):
    """
    Attaches Scale-Aware Self-Attention Entropy Scaling via `set_model_attn1_patch` (0% extra passes).
    At resolutions above SDXL's 1MP training regime, attention sequence length `N` grows proportionally
    to area, flattening softmax attention entropy. Scaling Q & K by `(log(N) / log(N0)) ** 0.25`
    (so `Q @ K^T` scales by `sqrt(log(N) / log(N0))`) restores native 1MP global coherence and
    prevents single-pass 2x high-res double-heads and receptive-field drift!
    """
    s_val = float(max(0.0, min(1.5, strength)))
    target_mp = (float(target_w) * float(target_h)) / (1024.0 * 1024.0)
    if s_val <= 1e-4 or target_mp <= base_ref_mp * 1.12:
        return model

    # Exact ratio for SDXL's 32x32 (1024 tokens) and 64x64 (4096 tokens) self-attention levels:
    # Using average reference N0 = 1024 (middle / deep semantic layers where clones originate).
    area_ratio = max(1.0, target_mp / max(0.25, float(base_ref_mp)))
    n0 = 1024.0
    n_cur = n0 * area_ratio
    raw_temp = math.sqrt(math.log(max(2.0, n_cur)) / math.log(n0))
    # Interpolate by user strength and clamp safely to [1.0, 1.25] so attention never saturates
    eff_temp = max(1.0, min(1.25, 1.0 + (raw_temp - 1.0) * s_val))
    if abs(eff_temp - 1.0) <= 1e-4:
        return model

    qk_mult = math.sqrt(eff_temp)

    def entropy_attn1_patch(
        n: torch.Tensor,
        context_attn1: torch.Tensor,
        value_attn1: torch.Tensor,
        extra_options: Optional[dict] = None,
        **kwargs,
    ):
        is_dict_api = extra_options is None or ("pe" in kwargs) or ("attn_mask" in kwargs)

        def _ret(q_t, k_t, v_t):
            if is_dict_api:
                out = {"q": q_t, "k": k_t, "v": v_t}
                if "pe" in kwargs:
                    out["pe"] = kwargs["pe"]
                if "attn_mask" in kwargs:
                    out["attn_mask"] = kwargs["attn_mask"]
                return out
            return q_t, k_t, v_t

        # Only sharpen high-token self-attention layers (`N > 1024`, i.e., above native 32x32)
        seq_len = int(n.shape[1]) if n.ndim >= 2 else 0
        if seq_len <= 1024:
            return _ret(n, context_attn1, value_attn1)

        q_scaled = (n * qk_mult).contiguous()
        k_scaled = q_scaled if (context_attn1 is n) else (context_attn1 * qk_mult).contiguous()
        return _ret(q_scaled, k_scaled, value_attn1.contiguous())

    if hasattr(model, "set_model_attn1_patch"):
        model.set_model_attn1_patch(entropy_attn1_patch)
    return model


def attach_frequency_structure_anchor(
    model,
    z_ref: torch.Tensor,
    anchor_strength: float = 0.45,
    scale_ratio: float = 1.5,
    end_progress: float = 0.65,
    dc_lock_ratio: float = 0.28,
    anti_hallucination_midband: bool = False,
    dit_detail_boost: float = 0.0,
):
    """
    Attaches a Whole-Canvas Frequency-Decoupled Structure Anchor via `set_model_sampler_post_cfg_function`
    (supports both 4D `[B, C, H, W]` and 5D `[B, C, T, H, W]` latents):
    1. Low-Freq Macro Lock (`sigma = 2.0 * clamp(scale_ratio, 1.0, 2.5)`): locks macro pose, room layout,
       and silhouettes to `z_ref` during the first `end_progress` fraction of steps while passing 100% of
       high-frequency detail untouched.
    2. Creation-Gated Mid-Band Anti-Hallucination Lock (especially critical in `Latent MultiDiffusion` where
       background tiles cannot see the subject): measures local mid-band edge creation (`edge_out > edge_ref`)
       so empty wall/sky tiles NEVER hallucinate floating mid-air props, while existing subject edges pass
       through 100% crisp.
    3. Gentle Small-Prop Preservation (`sigma = 0.85..2.0`): prevents tiny 16–32px objects from fading
       out at moderate denoise, plus subtle DC luminance mean lock.
    4. Optional Organic Mid-Schedule Flow-Matching HF Detail Boost (`dit_detail_boost > 0`): counters
       Rectified Flow ODE high-frequency smoothing strictly during `0.25 <= prog <= 0.82` with a smooth
       `sin(pi * u)` envelope, `tanh`-clamped against ringing halos, and masked off smooth skies/walls.
    """
    strength = float(max(0.0, min(1.0, anchor_strength)))
    boost = float(max(0.0, min(1.0, dit_detail_boost)))
    if strength <= 1e-4 and boost <= 1e-4:
        return model

    z_ref_scaled = z_ref.detach().float()
    z_ref_raw_holder: List[Optional[torch.Tensor]] = [z_ref_scaled]
    scaled_done = False
    try:
        inner_m = model.get_model_object("model")
        if inner_m is not None and hasattr(inner_m, "process_latent_in"):
            z_ref_scaled = inner_m.process_latent_in(z_ref_scaled).float()
            scaled_done = True
        else:
            lf = model.get_model_object("latent_format")
            if lf is not None and hasattr(lf, "process_in"):
                z_ref_scaled = lf.process_in(z_ref_scaled).float()
                scaled_done = True
    except Exception:
        pass

    if scaled_done:
        z_ref_raw_holder[0] = None

    blur_sigma = 2.0 * max(1.0, min(2.5, float(scale_ratio)))
    mid_sigma = 0.85
    ref_cache: List[Any] = [z_ref_scaled.cpu(), scaled_done]
    precomp_cache: Dict[Tuple[Any, ...], Dict[str, torch.Tensor]] = {}
    model_ref = weakref.ref(model)

    def structure_anchor_post_cfg(args: dict):
        denoised = args["denoised"]
        sigma = args.get("sigma", None)
        model_options = args.get("model_options", {})

        if not ref_cache[1]:
            raw_ref = z_ref_raw_holder[0]
            inner_m = args.get("model", None)
            if raw_ref is not None and inner_m is not None and hasattr(inner_m, "process_latent_in"):
                try:
                    ref_cache[0] = inner_m.process_latent_in(raw_ref.to(denoised.device)).float().cpu()
                    precomp_cache.clear()
                except Exception:
                    pass
            z_ref_raw_holder[0] = None
            ref_cache[1] = True

        # Measure exact local progress [0.0 -> 1.0] along the Highres Fix schedule
        local_prog = 0.0
        sample_sigmas = model_options.get("transformer_options", {}).get("sample_sigmas", None)
        if sample_sigmas is None:
            m_obj = model_ref()
            if m_obj is not None and hasattr(m_obj, "model_options"):
                sample_sigmas = m_obj.model_options.get("transformer_options", {}).get("sample_sigmas", None)
        if (
            sigma is not None
            and isinstance(sample_sigmas, torch.Tensor)
            and len(sample_sigmas) > 2
        ):
            try:
                sig_val = _extract_sigma_float_fast(sigma)
                active_sigs = sample_sigmas[:-1].detach().float().cpu()
                idx = int((active_sigs - sig_val).abs().argmin())
                local_prog = float(idx) / float(max(1, len(active_sigs) - 1))
            except Exception:
                local_prog = 0.25

        eff_anchor_end = float(max(end_progress, 0.78)) if anti_hallucination_midband else float(end_progress)
        anchor_active = (strength > 1e-4) and (local_prog < eff_anchor_end)
        boost_active = (boost > 1e-4) and (0.25 <= local_prog <= 0.82)

        if (not anchor_active and not boost_active) or denoised.ndim not in (4, 5) or min(denoised.shape[-2:]) <= 6:
            if local_prog >= max(eff_anchor_end, 0.82 if boost > 1e-4 else 0.0):
                precomp_cache.clear()
            return denoised

        orig_dtype = denoised.dtype
        is_5d = denoised.ndim == 5
        if is_5d:
            B5, C5, T5, H5, W5 = denoised.shape
            out_f32 = denoised.float().permute(0, 2, 1, 3, 4).reshape(B5 * T5, C5, H5, W5)
        else:
            out_f32 = denoised.float()

        cache_key = (tuple(out_f32.shape), out_f32.device)
        ref_pre = precomp_cache.get(cache_key)
        if ref_pre is None:
            precomp_cache.clear()
            ref_t = ref_cache[0].to(device=out_f32.device, dtype=torch.float32)
            if ref_t.ndim == 5:
                Br, Cr, Tr, Hr, Wr = ref_t.shape
                ref_t = ref_t.permute(0, 2, 1, 3, 4).reshape(Br * Tr, Cr, Hr, Wr)
            if ref_t.shape[-2:] != out_f32.shape[-2:]:
                ref_t = F.interpolate(ref_t, size=out_f32.shape[-2:], mode="bilinear", align_corners=False)
            if ref_t.shape[0] != out_f32.shape[0]:
                ref_t = ref_t[:1].expand(out_f32.shape[0], -1, -1, -1)

            ref_low = _gaussian_blur_2d(ref_t, sigma=blur_sigma)
            ref_lp_mid = _gaussian_blur_2d(ref_t, sigma=mid_sigma)
            ref_mid = ref_lp_mid - ref_low
            edge_ref = _gaussian_blur_2d(ref_mid.abs().mean(dim=1, keepdim=True), sigma=1.4)
            med_edge = torch.quantile(edge_ref.flatten(1), 0.60, dim=1, keepdim=True).view(-1, 1, 1, 1).clamp(min=1e-4)
            smooth_bg = (1.0 - (edge_ref / (med_edge * 1.15)).clamp(0.0, 1.0)) ** 1.5
            ref_dc = ref_t.mean(dim=(-2, -1), keepdim=True)
            ref_pre = {
                "ref_low": ref_low,
                "ref_lp_mid": ref_lp_mid,
                "ref_mid": ref_mid,
                "edge_ref": edge_ref,
                "smooth_bg": smooth_bg,
                "ref_dc": ref_dc,
            }
            if anti_hallucination_midband:
                ref_very_low = _gaussian_blur_2d(ref_t, sigma=blur_sigma * 2.0)
                ref_struct = _gaussian_blur_2d((ref_lp_mid - ref_very_low).abs().mean(dim=1, keepdim=True), sigma=1.6)
                med_struct = torch.quantile(ref_struct.flatten(1), 0.65, dim=1, keepdim=True).view(-1, 1, 1, 1).clamp(min=1e-4)
                smooth_region = (1.0 - (ref_struct / (med_struct * 1.25 + 0.02)).clamp(0.0, 1.0)) ** 1.5
                ref_pre["ref_struct"] = ref_struct
                ref_pre["smooth_region"] = smooth_region
            precomp_cache[cache_key] = ref_pre

        ref_low = ref_pre["ref_low"]
        ref_lp_mid = ref_pre["ref_lp_mid"]
        ref_mid = ref_pre["ref_mid"]
        edge_ref = ref_pre["edge_ref"]
        smooth_bg = ref_pre["smooth_bg"]

        out_low = _gaussian_blur_2d(out_f32, sigma=blur_sigma)
        out_lp_mid = _gaussian_blur_2d(out_f32, sigma=mid_sigma)
        out_mid = out_lp_mid - out_low
        out_high = out_f32 - out_lp_mid
        hallucination_mask = torch.zeros_like(smooth_bg)

        if anchor_active:
            # Smooth cosine decay from 1.0 at step 0 -> 0.0 at eff_anchor_end
            u = max(0.0, min(1.0, local_prog / max(1e-4, eff_anchor_end)))
            env = 0.5 * (1.0 + math.cos(math.pi * u))

            # 1. Low-frequency macro anchor (active up to end_progress)
            u_mac = max(0.0, min(1.0, local_prog / max(1e-4, float(end_progress))))
            env_mac = 0.5 * (1.0 + math.cos(math.pi * u_mac)) if local_prog < float(end_progress) else 0.0
            w_macro = min(0.55, strength * 0.60 * env_mac)
            anchored_low = torch.lerp(out_low, ref_low, w_macro)

            # 2. Creation-gated low+mid anti-hallucination lock:
            edge_out = _gaussian_blur_2d(out_mid.abs().mean(dim=1, keepdim=True), sigma=1.4)
            creation_gate = ((edge_out - edge_ref * 1.12) / (edge_ref * 0.25 + 0.015)).clamp(0.0, 1.0)

            if anti_hallucination_midband:
                ref_struct = ref_pre["ref_struct"]
                smooth_region = ref_pre["smooth_region"]

                delta_low_mid = _gaussian_blur_2d((out_lp_mid - ref_lp_mid).abs().mean(dim=1, keepdim=True), sigma=1.2)
                blob_gate = ((delta_low_mid - ref_struct * 0.85) / (ref_struct * 0.30 + 0.03)).clamp(0.0, 1.0)
                hallucination_mask = torch.maximum(creation_gate * smooth_bg, blob_gate * smooth_region)

                w_low_eff = torch.maximum(
                    torch.full_like(hallucination_mask, w_macro),
                    (strength * 1.15 * env * hallucination_mask).clamp(0.0, 0.85),
                )
                anchored_low = torch.lerp(out_low, ref_low, w_low_eff)
                w_mid_create = (strength * 1.15 * env * hallucination_mask).clamp(0.0, 0.85)
            else:
                w_mid_create = (strength * 0.55 * env * creation_gate * (0.30 + 0.70 * smooth_bg)).clamp(0.0, 0.72)
                hallucination_mask = creation_gate * smooth_bg

            # Gently protect small existing props (`edge_ref` present) early on so tiny 16px objects don't vanish
            w_mid_keep = min(0.28, strength * 0.32 * env_mac) * (1.0 - smooth_bg)
            w_mid = torch.maximum(w_mid_create, w_mid_keep)
            anchored_mid = torch.lerp(out_mid, ref_mid, w_mid)

            # For MultiDiffusion, suppress high-freq edges strictly inside newly hallucinated floating blobs!
            if anti_hallucination_midband:
                w_hf_suppress = (w_mid_create * 0.85).clamp(0.0, 0.75)
                out_high = out_high * (1.0 - w_hf_suppress)
        else:
            env_mac = 0.0
            anchored_low = out_low
            anchored_mid = out_mid

        # 4. Optional Organic Mid-Schedule Flow-Matching HF Detail Boost (`0.25 <= local_prog <= 0.82`)
        if boost_active:
            u_b = max(0.0, min(1.0, (local_prog - 0.25) / (0.82 - 0.25)))
            env_b = math.sin(math.pi * u_b)
            boost_gain = min(0.28, boost * 0.35 * env_b)
            if boost_gain > 1e-4:
                hf_rms = out_high.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt().clamp(min=1e-4)
                hf_safe = (hf_rms * 2.2) * torch.tanh(out_high / (hf_rms * 2.2))
                detail_mask = (1.0 - smooth_bg).clamp(0.12, 1.0) * (1.0 - hallucination_mask).clamp(0.0, 1.0)
                out_high = out_high + hf_safe * (boost_gain * detail_mask)

        out_new = anchored_low + anchored_mid + out_high

        # 3. Gentle DC luminance/color mean lock
        if anchor_active:
            w_dc = min(0.30, strength * float(dc_lock_ratio) * env_mac)
            if w_dc > 1e-4:
                ref_dc = ref_pre["ref_dc"]
                out_dc = out_new.mean(dim=(-2, -1), keepdim=True)
                out_new = out_new + (ref_dc - out_dc) * w_dc

        if is_5d:
            out_new = out_new.reshape(B5, T5, C5, H5, W5).permute(0, 2, 1, 3, 4).contiguous()
        return out_new.to(dtype=orig_dtype)

    model.set_model_sampler_post_cfg_function(structure_anchor_post_cfg)
    return model


def _build_1d_tile_starts(total: int, tile: int, overlap: int, shift: int = 0) -> List[int]:
    """
    Computes 1D tile start coordinates covering `[0, total]` with guaranteed >= `overlap`
    between adjacent tiles and optional per-step cyclic shift `shift` so tile boundaries move
    every denoising step without ever leaving uncovered margins or near-duplicate edge tiles!
    """
    if total <= tile:
        return [0]
    stride = max(8, tile - max(4, min(overlap, tile // 2)))
    min_gap = max(4, stride // 3)
    starts: List[int] = [0]
    # Add shifted interior anchor if shift > 0
    s_off = int(shift) % stride
    cur = max(min_gap, s_off) if (s_off > 0 and s_off < stride) else stride
    while cur + tile < total:
        if cur != starts[-1]:
            starts.append(cur)
        cur += stride
    last = total - tile
    if last != starts[-1]:
        if len(starts) >= 2 and (last - starts[-1]) < min_gap:
            if (last - starts[-2]) <= stride:
                # Previous tile is redundant — dropping it saves a full tile pass while keeping >= overlap
                starts[-1] = last
            else:
                # Re-center the penultimate tile between starts[-2] and last so both overlaps exceed `overlap`
                starts[-1] = (starts[-2] + last) // 2
                starts.append(last)
        else:
            starts.append(last)
    return sorted(set(starts))


def _make_cosine_tile_weight(
    h: int,
    w: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    total_h: int,
    total_w: int,
    feather: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Builds (and caches) a smooth raised-cosine (`sin^2`) feather weight `[1, 1, h, w]` that tapers
    smoothly to `1e-3` ONLY along interior boundaries (where another overlapping tile exists), while
    staying strictly `1.0` along outer canvas edges so borders never dim or drop weight!
    """
    has_top = y0 > 0
    has_bot = y1 < total_h
    has_left = x0 > 0
    has_right = x1 < total_w
    key = (int(h), int(w), has_top, has_bot, has_left, has_right, int(feather), device)
    cached = _COSINE_TILE_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached

    wy = torch.ones(h, device=device, dtype=torch.float32)
    wx = torch.ones(w, device=device, dtype=torch.float32)
    f_y = max(2, min(int(feather), h // 2))
    f_x = max(2, min(int(feather), w // 2))

    ramp_y = torch.sin(torch.linspace(0.0, 0.5 * math.pi, f_y, device=device, dtype=torch.float32)) ** 2
    ramp_y = ramp_y.clamp(min=1e-3)
    ramp_x = torch.sin(torch.linspace(0.0, 0.5 * math.pi, f_x, device=device, dtype=torch.float32)) ** 2
    ramp_x = ramp_x.clamp(min=1e-3)

    if has_top:
        wy[:f_y] = wy[:f_y] * ramp_y
    if has_bot:
        wy[-f_y:] = wy[-f_y:] * ramp_y.flip(0)
    if has_left:
        wx[:f_x] = wx[:f_x] * ramp_x
    if has_right:
        wx[-f_x:] = wx[-f_x:] * ramp_x.flip(0)

    mask = (wy[:, None] * wx[None, :]).view(1, 1, h, w)
    if len(_COSINE_TILE_WEIGHT_CACHE) > 64:
        _COSINE_TILE_WEIGHT_CACHE.clear()
    _COSINE_TILE_WEIGHT_CACHE[key] = mask
    return mask


def _slice_conditioning_dict_for_tile(
    c_dict: dict,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    H_lat: int,
    W_lat: int,
    tile_adm_tail: Optional[torch.Tensor] = None,
) -> dict:
    """Safely slices any spatial tensors (`c_concat`) and aligns SDXL tile-size `c_adm` (`y`) for a tile."""
    if not isinstance(c_dict, dict):
        return c_dict
    c_tile = dict(c_dict)
    # Handle spatial `c_concat` (e.g. inpaint/depth) if present
    c_concat = c_tile.get("c_concat", None)
    if isinstance(c_concat, torch.Tensor) and c_concat.ndim in (4, 5) and c_concat.shape[-2:] == (H_lat, W_lat):
        c_tile["c_concat"] = c_concat[..., y0:y1, x0:x1]
    if tile_adm_tail is not None:
        y_val = c_tile.get("y", None)
        if isinstance(y_val, torch.Tensor) and y_val.ndim == 2 and y_val.shape[1] == 2816:
            tail = tile_adm_tail.to(device=y_val.device, dtype=y_val.dtype).expand(y_val.shape[0], -1)
            c_tile["y"] = torch.cat([y_val[:, :1280], tail], dim=1)
    return c_tile


def attach_latent_multidiffusion_wrapper(
    model,
    tile_w_px: int = 1024,
    tile_h_px: int = 1024,
    overlap_px: int = 256,
    tile_batch_size: int = 4,
    per_step_jitter: bool = True,
    vae_downscale: int = 8,
    frequency_split_blend: bool = True,
):
    """
    Attaches Step-Synchronized Latent MultiDiffusion via `set_model_unet_function_wrapper`
    (supports both 4D `[B, C, H, W]` and 5D `[B, C, T, H, W]` latents and dynamic 8x/16x VAEs).
    At every denoising step:
    - If `input_x` fits inside one tile (`H_lat <= tile_h_lat and W_lat <= tile_w_lat`), runs
      directly with zero overhead.
    - Otherwise, partitions `input_x` into overlapping `(tile_h_lat, tile_w_lat)` latent tiles
      (shifted on alternating steps when `per_step_jitter=True`), evaluates them in fast GPU
      mini-batches, and blends their predictions in latent space using Partition-of-Unity
      raised-cosine weights (`accum / weight_sum`).
    - Because every tile merges back into the SAME `denoised` canvas before the sampler advances
      to the next sigma step, objects crossing tile boundaries NEVER diverge or ghost!
    """
    k = max(1, int(vae_downscale))
    tile_w_lat = max(16, int(round(tile_w_px / float(k))))
    tile_h_lat = max(16, int(round(tile_h_px / float(k))))
    ovlp_lat = max(8, min(min(tile_w_lat, tile_h_lat) // 2, int(round(overlap_px / float(k)))))
    max_tile_batch = max(1, int(tile_batch_size))

    existing_wrapper = model.model_options.get("model_function_wrapper", None)
    step_state: Dict[str, Any] = {"last_sigma": None, "step_idx": 0}
    model_ref = weakref.ref(model)
    adm_tail_cache: Dict[Tuple[int, int], Optional[torch.Tensor]] = {}

    def _get_tile_adm_tail(th_lat: int, tw_lat: int) -> Optional[torch.Tensor]:
        t_h_px = int(th_lat * k)
        t_w_px = int(tw_lat * k)
        key = (t_h_px, t_w_px)
        if key in adm_tail_cache:
            return adm_tail_cache[key]
        tail: Optional[torch.Tensor] = None
        try:
            m_obj = model_ref()
            inner_m = getattr(m_obj, "model", None) if m_obj is not None else None
            embedder = getattr(inner_m, "embedder", None)
            if embedder is not None and callable(embedder) and int(getattr(inner_m, "adm_channels", 0) or 0) == 2816:
                with torch.no_grad():
                    parts = [
                        embedder(torch.tensor([float(t_h_px)])),
                        embedder(torch.tensor([float(t_w_px)])),
                        embedder(torch.tensor([0.0])),
                        embedder(torch.tensor([0.0])),
                        embedder(torch.tensor([float(t_h_px)])),
                        embedder(torch.tensor([float(t_w_px)])),
                    ]
                    flat = torch.flatten(torch.cat(parts)).unsqueeze(0)
                    if flat.shape[1] == 1536:
                        tail = flat.detach().cpu()
        except Exception:
            tail = None
        adm_tail_cache[key] = tail
        return tail

    def multidiffusion_unet_wrapper(apply_model_fn, args_dict):
        input_x = args_dict["input"]
        timestep = args_dict["timestep"]
        c = args_dict["c"]

        if not isinstance(input_x, torch.Tensor) or input_x.ndim not in (4, 5):
            if existing_wrapper is not None:
                return existing_wrapper(apply_model_fn, args_dict)
            return apply_model_fn(input_x, timestep, **c)

        is_5d = input_x.ndim == 5
        if is_5d:
            B, C, T, H_lat, W_lat = input_x.shape
        else:
            B, C, H_lat, W_lat = input_x.shape
            T = 1

        tw = min(W_lat, tile_w_lat)
        th = min(H_lat, tile_h_lat)

        # Fits in a single tile -> zero-overhead direct call
        if H_lat <= th and W_lat <= tw:
            if existing_wrapper is not None:
                return existing_wrapper(apply_model_fn, args_dict)
            return apply_model_fn(input_x, timestep, **c)

        # Advance per-step jitter counter whenever outer sigma changes (keeps cond & uncond aligned!)
        sig_val = round(_extract_sigma_float_fast(timestep), 5)
        if step_state["last_sigma"] != sig_val:
            step_state["last_sigma"] = sig_val
            step_state["step_idx"] += 1

        stride_y = max(4, th - ovlp_lat)
        stride_x = max(4, tw - ovlp_lat)
        if per_step_jitter:
            # 4-phase half-stride shift cycle: (0,0) -> (sy/2, sx/2) -> (0, sx/2) -> (sy/2, 0)
            phase = step_state["step_idx"] % 4
            shift_y = (stride_y // 2) if (phase in (1, 3)) else 0
            shift_x = (stride_x // 2) if (phase in (1, 2)) else 0
        else:
            shift_y = 0
            shift_x = 0

        ys = _build_1d_tile_starts(H_lat, th, ovlp_lat, shift=shift_y)
        xs = _build_1d_tile_starts(W_lat, tw, ovlp_lat, shift=shift_x)
        coords = [(y0, y0 + th, x0, x0 + tw) for y0 in ys for x0 in xs]

        w_shape = (1, 1, 1, H_lat, W_lat) if is_5d else (1, 1, H_lat, W_lat)
        accum_low = torch.zeros(input_x.shape, device=input_x.device, dtype=torch.float32)
        wsum_low = torch.zeros(w_shape, device=input_x.device, dtype=torch.float32)
        if frequency_split_blend:
            accum_sharp = torch.zeros(input_x.shape, device=input_x.device, dtype=torch.float32)
            wsum_sharp = torch.zeros(w_shape, device=input_x.device, dtype=torch.float32)
        else:
            accum_sharp = None
            wsum_sharp = None
        feather = max(4, ovlp_lat // 2)

        def _accumulate_tile(out_t: torch.Tensor, y0: int, y1: int, x0: int, x1: int):
            w_mask = _make_cosine_tile_weight(
                y1 - y0, x1 - x0, y0, y1, x0, x1, H_lat, W_lat, feather, input_x.device
            )
            if is_5d:
                w_mask = w_mask.unsqueeze(2)
            out_f = out_t.float()
            accum_low[..., y0:y1, x0:x1] += out_f * w_mask
            wsum_low[..., y0:y1, x0:x1] += w_mask
            if frequency_split_blend and accum_sharp is not None and wsum_sharp is not None:
                # Winner-take-most cubic Partition-of-Unity accumulation for zero overlap texture blur
                w_sharp = w_mask * w_mask * w_mask
                accum_sharp[..., y0:y1, x0:x1] += out_f * w_sharp
                wsum_sharp[..., y0:y1, x0:x1] += w_sharp

        # Check if we can batch multiple uniform-sized tiles together (fast on A100/H100/5090!)
        # Divide `max_tile_batch` by outer `B` so `B > 1` (or CFG-batched inputs) never multiplies VRAM!
        # Note: if `c` contains a ControlNet (`control`), run 1 tile at a time for safety.
        has_spatial_ctrl = isinstance(c, dict) and (c.get("control", None) is not None)
        eff_batch = 1 if has_spatial_ctrl else max(1, max_tile_batch // max(1, B))
        tile_adm_tail = _get_tile_adm_tail(th, tw) if (isinstance(c, dict) and isinstance(c.get("y", None), torch.Tensor)) else None

        for start_i in range(0, len(coords), eff_batch):
            chunk = coords[start_i : start_i + eff_batch]
            n_tiles = len(chunk)

            if n_tiles == 1:
                y0, y1, x0, x1 = chunk[0]
                x_tile = input_x[..., y0:y1, x0:x1].contiguous()
                c_tile = _slice_conditioning_dict_for_tile(
                    c, y0, y1, x0, x1, H_lat, W_lat, tile_adm_tail=tile_adm_tail
                )
                tile_args = {"input": x_tile, "timestep": timestep, "c": c_tile, "cond_or_uncond": args_dict.get("cond_or_uncond", [0])}
                if existing_wrapper is not None:
                    out_tile = existing_wrapper(apply_model_fn, tile_args)
                else:
                    out_tile = apply_model_fn(x_tile, timestep, **c_tile)
                _accumulate_tile(out_tile, y0, y1, x0, x1)
            else:
                # Batch `n_tiles` along batch dimension: [n_tiles * B, C, (T,) th, tw]
                x_batch = torch.cat(
                    [input_x[..., y0:y1, x0:x1] for (y0, y1, x0, x1) in chunk], dim=0
                ).contiguous()
                if isinstance(timestep, torch.Tensor):
                    if timestep.ndim == 0:
                        t_batch = timestep
                    elif timestep.shape[0] == 1 and B > 1:
                        t_batch = timestep.expand((B,) + timestep.shape[1:]).repeat(
                            (n_tiles,) + (1,) * (timestep.ndim - 1)
                        )
                    else:
                        t_batch = timestep.repeat((n_tiles,) + (1,) * (timestep.ndim - 1))
                else:
                    t_batch = timestep

                c_batch: Dict[str, Any] = {}
                for ck, cv in (c.items() if isinstance(c, dict) else []):
                    if ck == "c_concat" and isinstance(cv, torch.Tensor) and cv.ndim in (4, 5) and cv.shape[-2:] == (H_lat, W_lat):
                        c_batch[ck] = torch.cat([cv[..., y0:y1, x0:x1] for (y0, y1, x0, x1) in chunk], dim=0)
                    elif ck == "y" and tile_adm_tail is not None and isinstance(cv, torch.Tensor) and cv.ndim == 2 and cv.shape[1] == 2816:
                        tail = tile_adm_tail.to(device=cv.device, dtype=cv.dtype).expand(cv.shape[0], -1)
                        y_tile = torch.cat([cv[:, :1280], tail], dim=1)
                        c_batch[ck] = y_tile.repeat(n_tiles, 1) if cv.shape[0] == B else y_tile
                    elif isinstance(cv, torch.Tensor) and cv.ndim >= 1 and cv.shape[0] == B:
                        c_batch[ck] = cv.repeat((n_tiles,) + (1,) * (cv.ndim - 1))
                    elif ck == "transformer_options" and isinstance(cv, dict):
                        to_copy = dict(cv)
                        if "cond_or_uncond" in to_copy and isinstance(to_copy["cond_or_uncond"], list):
                            to_copy["cond_or_uncond"] = to_copy["cond_or_uncond"] * n_tiles
                        c_batch[ck] = to_copy
                    else:
                        c_batch[ck] = cv

                tile_args = {
                    "input": x_batch,
                    "timestep": t_batch,
                    "c": c_batch,
                    "cond_or_uncond": (args_dict.get("cond_or_uncond", [0]) * n_tiles)
                    if isinstance(args_dict.get("cond_or_uncond", None), list)
                    else args_dict.get("cond_or_uncond", [0]),
                }
                if existing_wrapper is not None:
                    out_batch = existing_wrapper(apply_model_fn, tile_args)
                else:
                    out_batch = apply_model_fn(x_batch, t_batch, **c_batch)

                for idx_t, (y0, y1, x0, x1) in enumerate(chunk):
                    out_tile = out_batch[idx_t * B : (idx_t + 1) * B]
                    _accumulate_tile(out_tile, y0, y1, x0, x1)

        merged_smooth = accum_low / wsum_low.clamp(min=1e-6)
        if frequency_split_blend and accum_sharp is not None and wsum_sharp is not None:
            # Whole-canvas frequency-split Partition-of-Unity merge using 1 linear blur:
            # G(merged_smooth) + (merged_sharp - G(merged_sharp)) == merged_sharp + G(merged_smooth - merged_sharp)
            merged_sharp = accum_sharp / wsum_sharp.clamp(min=1e-6)
            if is_5d:
                ms_4d = merged_smooth.permute(0, 2, 1, 3, 4).reshape(B * T, C, H_lat, W_lat)
                mh_4d = merged_sharp.permute(0, 2, 1, 3, 4).reshape(B * T, C, H_lat, W_lat)
                merged_4d = mh_4d + _gaussian_blur_2d(ms_4d - mh_4d, sigma=1.5)
                merged_f = merged_4d.reshape(B, T, C, H_lat, W_lat).permute(0, 2, 1, 3, 4).contiguous()
            else:
                merged_f = merged_sharp + _gaussian_blur_2d(merged_smooth - merged_sharp, sigma=1.5)
        else:
            merged_f = merged_smooth
        return merged_f.to(dtype=input_x.dtype)

    model.set_model_unet_function_wrapper(multidiffusion_unet_wrapper)
    return model


try:
    from ..nodes.smart_loader_node import register_unload_cleanup_callback as _register_hires_cleanup
except Exception:
    try:
        from nodes.smart_loader_node import register_unload_cleanup_callback as _register_hires_cleanup
    except Exception:
        _register_hires_cleanup = None

if _register_hires_cleanup is not None:
    _register_hires_cleanup(clear_hybrid_hires_caches)
