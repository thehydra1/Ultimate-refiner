"""
Ultimate Refiner - Inpaint Studio Backend Engine & PromptServer Routes (`core/inpaint_studio.py`).

Lightweight, zero-bloat Krita-style inpainting & touch-up backend that runs directly inside
ComfyUI's existing Python process:
- Zero folder bloat: all intermediate inpaint passes & variations stay strictly in memory until
  the user explicitly clicks "Save to Output" or "Download PNG".
- Zero concept-LoRA leakage: reuses `Ultimate Refiner - Smart Loader`'s clean pre-LoRA base
  checkpoint cache (`_get_cached_checkpoint`) in 0.00s with zero duplicate VRAM, then applies
  ONLY the Studio's own independent LoRA stack (with 1-slot post-LoRA caching and automatic
  cleanup on ComfyUI `unload_all_models`).
- Full SDXL (EPS & V-Prediction + ZSNR) Crop & Stitch + Differential Diffusion + Wavelet Color
  Lock pipeline, plus <25ms zero-VRAM OpenCV/harmonic Spot Healing.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import io
import json
import logging
import math
import os
import random
import re
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from .patchers import _gaussian_blur_2d
    from .hybrid_hires import (
        align_sdxl_conditioning_size,
        apply_wavelet_color_match,
        build_zsnr_safe_partial_sigmas,
    )
    from .regional_engine import _load_lora_file_cached
    from .upscale_utils import (
        SAMPLER_LIST,
        SCHEDULER_LIST,
        _normalize_image_tensor_4d,
        _vae_decode_batch,
        _vae_encode_batch,
    )
    from ..nodes.lora_stacker_node import (
        _resolve_lora_full_path,
        extract_safetensors_trigger_words,
    )
    from ..nodes.smart_loader_node import (
        CLIP_SKIP_MODES,
        SAMPLING_TYPES,
        _clone_if_possible,
        _get_cached_checkpoint,
        _get_cached_vae,
        normalize_lora_stack_entries,
        register_model_switch_callback,
        register_unload_cleanup_callback,
        resolve_smart_clip_skip,
    )
except ImportError:
    from core.patchers import _gaussian_blur_2d
    from core.hybrid_hires import (
        align_sdxl_conditioning_size,
        apply_wavelet_color_match,
        build_zsnr_safe_partial_sigmas,
    )
    from core.regional_engine import _load_lora_file_cached
    from core.upscale_utils import (
        SAMPLER_LIST,
        SCHEDULER_LIST,
        _normalize_image_tensor_4d,
        _vae_decode_batch,
        _vae_encode_batch,
    )
    from nodes.lora_stacker_node import (
        _resolve_lora_full_path,
        extract_safetensors_trigger_words,
    )
    from nodes.smart_loader_node import (
        CLIP_SKIP_MODES,
        SAMPLING_TYPES,
        _clone_if_possible,
        _get_cached_checkpoint,
        _get_cached_vae,
        normalize_lora_stack_entries,
        register_model_switch_callback,
        register_unload_cleanup_callback,
        resolve_smart_clip_skip,
    )


INPAINT_MODES: List[str] = [
    "Differential Diffusion (Recommended)",
    "Standard Latent Mask",
    "Inpaint Model Conditioning",
]

SPOT_HEAL_METHODS: List[str] = ["telea", "ns", "harmonic"]

# 1-slot cache for Studio's own post-LoRA patched (model, clip), automatically cleared on
# ComfyUI `unload_all_models()` so switching LoRAs or unloading models leaks 0 bytes of VRAM.
_STUDIO_PATCHED_CACHE: Dict[str, Tuple[Any, Tuple[Any, Any]]] = {}
_GENERATION_LOCK = threading.Lock()
_SAFE_SUBPATH_RE = re.compile(r"[^a-zA-Z0-9._/-]+")
_SAFE_PREFIX_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def clear_inpaint_studio_caches() -> None:
    _STUDIO_PATCHED_CACHE.clear()


register_unload_cleanup_callback(clear_inpaint_studio_caches)
register_model_switch_callback(clear_inpaint_studio_caches)


# ---------------------------------------------------------------------------
# Base64 PNG <-> Tensor / NumPy Conversion Helpers
# ---------------------------------------------------------------------------

def _strip_data_url_prefix(raw: str) -> str:
    s = str(raw or "").strip()
    if "," in s and s[:64].lower().startswith("data:"):
        return s.split(",", 1)[1]
    return s


def decode_base64_image_to_rgb_u8(raw_b64: str) -> np.ndarray:
    """Decodes a base64 PNG/JPEG/WEBP (or data URL) into an `[H, W, 3]` uint8 RGB array."""
    payload = base64.b64decode(_strip_data_url_prefix(raw_b64))
    with Image.open(io.BytesIO(payload)) as pil_img:
        rgb = pil_img.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8).copy()


def decode_base64_image_to_tensor(raw_b64: str) -> torch.Tensor:
    """Decodes a base64 PNG/JPEG/WEBP into a `[H, W, 3]` float32 tensor in `[0, 1]`."""
    arr = decode_base64_image_to_rgb_u8(raw_b64)
    return torch.from_numpy(arr.astype(np.float32) / 255.0)


def decode_base64_mask_to_u8(
    raw_b64: str,
    target_hw: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Decodes a base64 mask PNG into `[H, W]` uint8 in `[0, 255]`.
    Supports both grayscale masks (white = masked) and RGBA masks where either luminance
    or alpha encodes the painted mask.
    """
    payload = base64.b64decode(_strip_data_url_prefix(raw_b64))
    with Image.open(io.BytesIO(payload)) as pil_img:
        if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
            rgba = np.asarray(pil_img.convert("RGBA"), dtype=np.uint8)
            alpha = rgba[..., 3]
            lum = rgba[..., :3].max(axis=-1)
            # If alpha varies (e.g. painted on transparent canvas or 1-ch palette+tRNS Smart Mask), use alpha
            if int(alpha.min()) < 250 and int(alpha.max()) > 0:
                mask_u8 = alpha.copy()
            else:
                mask_u8 = lum.copy()
        else:
            mask_u8 = np.asarray(pil_img.convert("L"), dtype=np.uint8).copy()

    if target_hw is not None:
        th, tw = int(target_hw[0]), int(target_hw[1])
        if mask_u8.shape != (th, tw):
            pil_m = Image.fromarray(mask_u8, mode="L").resize((tw, th), Image.BILINEAR)
            mask_u8 = np.asarray(pil_m, dtype=np.uint8).copy()
    return mask_u8


def decode_base64_mask_to_tensor(
    raw_b64: str,
    target_hw: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Decodes a base64 mask PNG into `[H, W]` float32 in `[0, 1]`."""
    u8 = decode_base64_mask_to_u8(raw_b64, target_hw=target_hw)
    return torch.from_numpy(u8.astype(np.float32) / 255.0)


_ALPHA_MASK_PALETTE_WHITE = [255] * 768
_ALPHA_MASK_TRNS = bytes(range(256))


def encode_alpha_mask_1ch_png_b64(mask_u8: np.ndarray, with_data_url: bool = True) -> str:
    """
    Encodes a `[H, W]` uint8 mask as a compact 1-channel indexed PNG (`mode="P"`) with a
    256-entry white palette + `tRNS` alpha ramp (1 byte/pixel — 4x smaller than RGBA while
    compositing natively as white-with-alpha in HTML5 Canvas `drawImage`).
    """
    arr = np.ascontiguousarray(mask_u8, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D uint8 mask [H, W], got {arr.shape}")
    pil_p = Image.fromarray(arr, mode="P")
    pil_p.putpalette(_ALPHA_MASK_PALETTE_WHITE)
    buf = io.BytesIO()
    pil_p.save(buf, format="PNG", compress_level=1, transparency=_ALPHA_MASK_TRNS)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}" if with_data_url else b64


def encode_u8_to_png_b64(arr_u8: np.ndarray, with_data_url: bool = True) -> str:
    """Encodes an `[H, W, 3]` RGB, `[H, W, 4]` RGBA, or `[H, W]` L uint8 array to PNG base64."""
    arr = np.ascontiguousarray(arr_u8, dtype=np.uint8)
    if arr.ndim == 2:
        mode = "L"
    elif arr.ndim == 3 and arr.shape[2] == 4:
        mode = "RGBA"
    elif arr.ndim == 3 and arr.shape[2] == 3:
        mode = "RGB"
    else:
        raise ValueError(f"Unsupported image shape for PNG encoding: {arr.shape}")
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG", compress_level=1)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}" if with_data_url else b64


def encode_tensor_to_png_b64(
    img_hwc: torch.Tensor,
    alpha_hw: Optional[torch.Tensor] = None,
    with_data_url: bool = True,
) -> str:
    """Encodes `[H, W, 3]` float `[0, 1]` (plus optional `[H, W]` alpha) into base64 PNG."""
    rgb = (img_hwc[..., :3].detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    if alpha_hw is not None:
        a = (alpha_hw.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
        if a.shape != rgb.shape[:2]:
            pil_a = Image.fromarray(a, mode="L").resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR)
            a = np.asarray(pil_a, dtype=np.uint8)
        rgba = np.concatenate([rgb, a[..., None]], axis=-1)
        return encode_u8_to_png_b64(rgba, with_data_url=with_data_url)
    return encode_u8_to_png_b64(rgb, with_data_url=with_data_url)


# ---------------------------------------------------------------------------
# Mask Processing, Crop & Stitch Math, and Zero-Seam Alpha Blending
# ---------------------------------------------------------------------------

def process_inpaint_mask(
    mask_hw: torch.Tensor,
    grow_px: int = 2,
    feather_px: float = 10.0,
) -> torch.Tensor:
    """
    Krita AI-style outward-feathered solid-core mask with small-feature spill protection:
    1. Applies optional morphological grow/shrink (`grow_px > 0` dilates, `< 0` erodes).
    2. Preserves the painted interior core at full `1.0` strength while feathering *outward*
       by `feather_px`, so Differential Diffusion NEVER starves thin/medium strokes of early
       high-noise steps and final stitch-back NEVER leaves ghosted paint-over strokes behind.
    3. Automatically caps outward expansion proportionally to the mask's own minor bounding
       dimension so small features (50px eyes, 80px hands next to jacket cuffs) never suffer
       excessive mask bleed onto adjacent cheeks or clothing.
    """
    m = mask_hw.detach().float().cpu().clamp(0.0, 1.0)
    if m.ndim == 3:
        m = m[0]
    m4 = m.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

    # Measure painted mask bounding box to prevent oversized outward spill on tiny features
    nz = torch.nonzero(m > 0.15, as_tuple=False)
    mask_min_side = 256.0
    if nz.numel() > 0:
        mh = float(nz[:, 0].max().item() - nz[:, 0].min().item() + 1)
        mw = float(nz[:, 1].max().item() - nz[:, 1].min().item() + 1)
        mask_min_side = max(8.0, min(mh, mw))

    g = int(grow_px)
    if g != 0:
        max_grow = max(1, min(64, int(round(mask_min_side * 0.25)))) if g > 0 else 64
        rad = min(max_grow, abs(g))
        k = 2 * rad + 1
        if g > 0:
            m4 = F.max_pool2d(m4, kernel_size=k, stride=1, padding=rad)
        else:
            m4 = 1.0 - F.max_pool2d(1.0 - m4, kernel_size=k, stride=1, padding=rad)

    # Preserve solid core from every pixel the user actually painted (alpha >= 0.45 -> 1.0)
    solid_core = ((m4 - 0.10) / 0.40).clamp(0.0, 1.0)

    f_px = float(feather_px)
    if f_px > 0.25:
        # Cap outward feather radius proportionally on tiny masks (e.g. 50px eye -> <= 6px spill)
        eff_feather = min(f_px, max(4.0, mask_min_side * 0.22))
        out_rad = max(1, min(48, int(round(eff_feather * 0.50))))
        k_out = 2 * out_rad + 1
        expanded = F.max_pool2d(solid_core, kernel_size=k_out, stride=1, padding=out_rad)
        sigma = max(0.75, min(64.0, eff_feather * 0.42))
        blurred = _gaussian_blur_2d(expanded, sigma=sigma).clamp(0.0, 1.0)
        # Guarantee painted core stays at full 1.0 while outer edge tapers smoothly 1.0 -> 0.0
        m4 = torch.maximum(solid_core, blurred)
    else:
        m4 = solid_core

    return m4[0, 0].clamp(0.0, 1.0).contiguous()


def compute_effective_inpaint_steps(base_steps: int, strength: float) -> int:
    """
    Krita AI-style step-based strength: computes the actual number of denoising steps
    (`1..base_steps`) proportional to `strength` (e.g. 35% of 24 steps -> 8 steps).
    """
    b = max(1, min(120, int(base_steps)))
    s = max(0.02, min(1.0, float(strength)))
    if s >= 0.999:
        return b
    return max(1, min(b, int(round(b * s))))


def build_step_based_inpaint_sigmas(
    model_sampling: Any,
    scheduler: str,
    base_steps: int,
    strength: float,
    _calc_sigmas_fn: Optional[Callable] = None,
) -> Optional[torch.Tensor]:
    """
    Builds a true step-based partial-denoise sigma tensor of length `actual_steps + 1`:
    - On V-Pred ZSNR (`sigma_max > 100`) with `karras`/`exponential`, delegates to
      `build_zsnr_safe_partial_sigmas(..., steps=actual_steps, denoise=strength)` so
      the schedule stays both step-proportional AND free of ZSNR sigma explosion.
    - Otherwise computes the full `base_steps` schedule and slices the final
      `actual_steps + 1` sigmas (so 35% strength on 24 base steps executes 8 steps, not 24).
    """
    if model_sampling is None:
        return None
    eff_base = max(1, min(120, int(base_steps)))
    eff_strength = max(0.02, min(1.0, float(strength)))
    actual_steps = compute_effective_inpaint_steps(eff_base, eff_strength)

    # V-Pred ZSNR partial-denoise safety guard (already returns length `actual_steps + 1`)
    zsnr_sigs = build_zsnr_safe_partial_sigmas(model_sampling, str(scheduler), actual_steps, eff_strength)
    if zsnr_sigs is not None:
        return zsnr_sigs

    if _calc_sigmas_fn is not None:
        full_sigs = _calc_sigmas_fn(model_sampling, str(scheduler), eff_base)
    else:
        import comfy.samplers  # type: ignore

        full_sigs = comfy.samplers.calculate_sigmas(model_sampling, str(scheduler), eff_base)

    if full_sigs is None or len(full_sigs) < 2:
        return None
    if eff_strength >= 0.999 or actual_steps >= len(full_sigs) - 1:
        return full_sigs.clone().detach().float()
    return full_sigs[-(actual_steps + 1) :].clone().detach().float()


def compute_inpaint_crop_box(
    mask_hw: torch.Tensor,
    explicit_box: Optional[Sequence[float]] = None,
    context_padding: float = 1.65,
    target_size: Any = "auto",
    align_multiple: int = 64,
    min_crop_px: int = 128,
) -> Tuple[int, int, int, int, int, int]:
    """
    Computes `(x1, y1, x2, y2, work_w, work_h)` for Crop & Stitch inpainting.
    - `target_size="auto"` (default, Krita AI-style smart region sizing):
      * Ensures small masks (e.g. a 60x60 eye) get a healthy context crop (`>= 448px` when
        the image allows) so SDXL sees surrounding facial/scene structure.
      * Scales `(work_w, work_h)` to match the crop's native pixel density (~1.0x-1.15x,
        clamped cleanly to `[512..1024]` aligned to 64px) instead of blowing up tiny crops
        to 1024x1024 and creating mismatched over-detailed patches.
    - `target_size="native"` preserves exact crop size (aligned to 64px, clamped `[256..1280]`).
    - Explicit integer `target_size` (e.g. `768`, `896`, `1024`, `1152`) locks the long side
      to that exact bucket.
    """
    H, W = int(mask_hw.shape[0]), int(mask_hw.shape[1])
    ts_str = str(target_size if target_size is not None else "auto").strip().lower()
    is_auto_res = ts_str in ("", "auto", "0", "smart")
    is_native_res = ts_str == "native"
    fixed_target = 0
    if not is_auto_res and not is_native_res:
        try:
            fixed_target = int(float(ts_str))
        except (TypeError, ValueError):
            is_auto_res = True

    if explicit_box is not None and len(explicit_box) == 4:
        bx1, by1, bx2, by2 = [float(v) for v in explicit_box]
        if bx2 < bx1:
            bx1, bx2 = bx2, bx1
        if by2 < by1:
            by1, by2 = by2, by1
        x1 = max(0, min(W - 16, int(math.floor(bx1))))
        y1 = max(0, min(H - 16, int(math.floor(by1))))
        x2 = min(W, max(x1 + 16, int(math.ceil(bx2))))
        y2 = min(H, max(y1 + 16, int(math.ceil(by2))))
    else:
        nz = torch.nonzero(mask_hw > 0.02, as_tuple=False)
        if nz.numel() == 0:
            x1, y1, x2, y2 = 0, 0, W, H
        else:
            my1 = float(nz[:, 0].min().item())
            my2 = float(nz[:, 0].max().item()) + 1.0
            mx1 = float(nz[:, 1].min().item())
            mx2 = float(nz[:, 1].max().item()) + 1.0
            mw = max(1.0, mx2 - mx1)
            mh = max(1.0, my2 - my1)
            cx = 0.5 * (mx1 + mx2)
            cy = 0.5 * (my1 + my2)

            pad = max(1.10, min(3.5, float(context_padding)))
            # In Auto mode, guarantee enough surrounding context (up to 448px) so tiny masks
            # like a 60x60 eye see the surrounding face/lighting instead of zooming 8x into a pupil.
            eff_min_crop = min(float(min(H, W)), 448.0) if is_auto_res else float(min_crop_px)
            raw_w = max(eff_min_crop, mw * pad)
            raw_h = max(eff_min_crop, mh * pad)

            # Gently square-bias moderate aspect ratios (<= 1.65) so SDXL has rich surrounding context
            if max(raw_w, raw_h) / max(1.0, min(raw_w, raw_h)) <= 1.65:
                sq = max(raw_w, raw_h)
                raw_w = min(float(W), sq)
                raw_h = min(float(H), sq)
            else:
                raw_w = min(float(W), raw_w)
                raw_h = min(float(H), raw_h)

            fx1 = cx - 0.5 * raw_w
            fy1 = cy - 0.5 * raw_h
            fx2 = fx1 + raw_w
            fy2 = fy1 + raw_h

            # Shift back into image bounds without shrinking the crop
            if fx1 < 0.0:
                fx2 = min(float(W), fx2 - fx1)
                fx1 = 0.0
            if fy1 < 0.0:
                fy2 = min(float(H), fy2 - fy1)
                fy1 = 0.0
            if fx2 > float(W):
                fx1 = max(0.0, fx1 - (fx2 - float(W)))
                fx2 = float(W)
            if fy2 > float(H):
                fy1 = max(0.0, fy1 - (fy2 - float(H)))
                fy2 = float(H)

            x1 = max(0, int(math.floor(fx1)))
            y1 = max(0, int(math.floor(fy1)))
            x2 = min(W, max(x1 + 16, int(math.ceil(fx2))))
            y2 = min(H, max(y1 + 16, int(math.ceil(fy2))))

    cw = max(16, x2 - x1)
    ch = max(16, y2 - y1)
    native_long = float(max(cw, ch))

    if is_auto_res:
        # Match native pixel density gently (capped <= 1.45x) inside SDXL's crisp [640..1024] sweet spot:
        # 640x640 (80x80 latents) gives +56% finer finger/iris detail than 512x512 without 4-8x blow-up!
        desired_long = max(640.0, min(1024.0, native_long * 1.25))
        target_aligned = max(
            640,
            min(1024, int(round(desired_long / align_multiple)) * align_multiple),
        )
    elif is_native_res:
        desired_long = max(256.0, min(1280.0, native_long))
        target_aligned = max(
            align_multiple * 4,
            int(round(desired_long / align_multiple)) * align_multiple,
        )
    else:
        target_aligned = max(
            align_multiple * 4,
            int(round(float(fixed_target) / align_multiple)) * align_multiple,
        )

    aspect = float(max(cw, ch)) / float(max(1, min(cw, ch)))
    # Avoid >3% square stretching that subtly distorts circular eyes/faces
    if aspect <= 1.03:
        work_w = target_aligned
        work_h = target_aligned
    else:
        scale = float(target_aligned) / float(max(cw, ch))
        work_w = max(align_multiple * 4, int(round((cw * scale) / align_multiple)) * align_multiple)
        work_h = max(align_multiple * 4, int(round((ch * scale) / align_multiple)) * align_multiple)

    return int(x1), int(y1), int(x2), int(y2), int(work_w), int(work_h)


def build_stitch_alpha_mask(
    crop_mask_hw: torch.Tensor,
    crop_box: Tuple[int, int, int, int],
    full_hw: Tuple[int, int],
    feather_px: float = 12.0,
) -> torch.Tensor:
    """
    Builds a border-safe `[crop_h, crop_w]` float32 alpha mask in `[0, 1]` for stitching a
    generated crop back onto the full canvas.
    - Softly fades to `0.0` near any crop edge that lies *strictly inside* the full image so
      rectangular crop boundaries can never show as seams.
    - Preserves full mask strength along any edge that touches the actual image boundary (`0`,
      `W`, or `H`) so edge-of-canvas inpainting still reaches the border cleanly.
    """
    x1, y1, x2, y2 = [int(v) for v in crop_box]
    full_h, full_w = int(full_hw[0]), int(full_hw[1])
    ch = max(1, y2 - y1)
    cw = max(1, x2 - x1)

    m = crop_mask_hw.detach().float().cpu().clamp(0.0, 1.0)
    if m.shape != (ch, cw):
        m = F.interpolate(
            m.unsqueeze(0).unsqueeze(0),
            size=(ch, cw),
            mode="bilinear",
            align_corners=False,
        )[0, 0].clamp(0.0, 1.0)

    border = max(3, min(min(ch, cw) // 4, int(round(max(4.0, float(feather_px) * 0.75)))))
    ramp_x = torch.ones(cw, dtype=torch.float32)
    ramp_y = torch.ones(ch, dtype=torch.float32)

    if border >= 2:
        t = torch.linspace(0.0, 1.0, steps=border, dtype=torch.float32)
        t_smooth = 0.5 * (1.0 - torch.cos(math.pi * t))
        if x1 > 0:
            ramp_x[:border] = t_smooth
        if x2 < full_w:
            ramp_x[-border:] = t_smooth.flip(0)
        if y1 > 0:
            ramp_y[:border] = t_smooth
        if y2 < full_h:
            ramp_y[-border:] = t_smooth.flip(0)

    env = (ramp_y.view(ch, 1) * ramp_x.view(1, cw)).clamp(0.0, 1.0)
    return (m * env).clamp(0.0, 1.0).contiguous()


def apply_boundary_wavelet_color_match(
    gen_crop_4d: torch.Tensor,
    orig_crop_4d: torch.Tensor,
    strength: float = 0.35,
    mask_hw: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Matches crop exposure & color cast via Dual-Scale YCbCr Wavelet Color Lock.
    When `mask_hw` is provided and unmasked boundary pixels (`mask < 0.10`) cover >= 5% of the
    crop, computes the color/exposure offset strictly over the UNMASKED boundary ring so newly
    painted/replaced objects keep their intended hue while borders blend seamlessly!
    """
    s = max(0.0, min(1.0, float(strength)))
    if s <= 1e-4:
        return gen_crop_4d.clamp(0.0, 1.0)

    if mask_hw is not None:
        H, W = int(gen_crop_4d.shape[1]), int(gen_crop_4d.shape[2])
        m = mask_hw.detach().float().to(device=gen_crop_4d.device)
        if m.ndim == 3:
            m = m[0]
        if tuple(m.shape) != (H, W):
            m = F.interpolate(m.unsqueeze(0).unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        ring = (m < 0.10).float()
        ring_frac = float(ring.mean().item())
        if ring_frac >= 0.05:
            # Measure DC/exposure/chroma drift strictly on unmasked boundary ring (mask < 0.10)
            w_ring = ring.view(1, H, W, 1)
            denom = w_ring.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
            orig_f = orig_crop_4d.float().to(device=gen_crop_4d.device)
            gen_f = gen_crop_4d.float()
            # YCbCr Rec.709 transform
            def _to_ycc(x: torch.Tensor) -> torch.Tensor:
                r, g, b = x[..., 0], x[..., 1], x[..., 2]
                y = 0.2126 * r + 0.7152 * g + 0.0722 * b
                cb = (b - y) * 0.5389
                cr = (r - y) * 0.6350
                return torch.stack([y, cb, cr], dim=-1)

            def _from_ycc(ycc: torch.Tensor) -> torch.Tensor:
                y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
                r = y + cr / 0.6350
                b = y + cb / 0.5389
                g = (y - 0.2126 * r - 0.0722 * b) / 0.7152
                return torch.stack([r, g, b], dim=-1)

            ycc_ref = _to_ycc(orig_f)
            ycc_gen = _to_ycc(gen_f)
            mu_ref = (ycc_ref * w_ring).sum(dim=(1, 2), keepdim=True) / denom
            mu_gen = (ycc_gen * w_ring).sum(dim=(1, 2), keepdim=True) / denom
            delta = (mu_ref - mu_gen).clamp(-0.25, 0.25)
            # Apply ring-calibrated shift cleanly across the crop with gentle highlight protection
            ycc_corr = ycc_gen + delta * s
            return _from_ycc(ycc_corr).clamp(0.0, 1.0).to(dtype=gen_crop_4d.dtype)

    return apply_wavelet_color_match(
        target_img=gen_crop_4d,
        ref_img=orig_crop_4d,
        strength=s,
    ).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Instant Zero-VRAM Spot Healing Engine (<25 ms via OpenCV or Harmonic Fallback)
# ---------------------------------------------------------------------------

def _harmonic_inpaint_fallback(rgb_u8: np.ndarray, mask_u8: np.ndarray, radius: int = 7) -> np.ndarray:
    """
    Pure-PyTorch 3-level coarse-to-fine Gaussian pyramid harmonic diffusion fallback when
    OpenCV is unavailable. Propagates surrounding valid color cleanly across wide holes
    3-4x faster than flat full-resolution iterations.
    """
    img = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    m = (torch.from_numpy(mask_u8.astype(np.float32) / 255.0) > 0.15).float().unsqueeze(0).unsqueeze(0)
    if float(m.sum()) <= 0.0:
        return rgb_u8.copy()

    H, W = int(img.shape[2]), int(img.shape[3])
    scales = [0.25, 0.5, 1.0] if min(H, W) >= 48 else ([0.5, 1.0] if min(H, W) >= 24 else [1.0])
    cur: Optional[torch.Tensor] = None

    for lvl_idx, sc in enumerate(scales):
        lh = max(8, int(round(H * sc)))
        lw = max(8, int(round(W * sc)))
        if sc < 1.0:
            img_l = F.interpolate(img, size=(lh, lw), mode="area")
            m_l = (F.interpolate(m, size=(lh, lw), mode="bilinear", align_corners=False) > 0.15).float()
        else:
            img_l = img
            m_l = m
        valid_l = 1.0 - m_l

        if cur is None:
            sigma_init = max(1.5, float(radius) * sc)
            num = _gaussian_blur_2d(img_l * valid_l, sigma=sigma_init)
            den = _gaussian_blur_2d(valid_l, sigma=sigma_init).clamp(min=1e-4)
            cur = img_l * valid_l + (num / den) * m_l
        else:
            up = F.interpolate(cur, size=(lh, lw), mode="bilinear", align_corners=False)
            cur = img_l * valid_l + up * m_l

        n_iters = 8 if lvl_idx < len(scales) - 1 else max(6, min(12, int(radius)))
        for i in range(n_iters):
            sig = max(1.0, (2.2 if sc < 1.0 else max(1.2, float(radius) * 0.30)) * (1.0 - 0.5 * (i / float(max(1, n_iters - 1)))))
            blurred = _gaussian_blur_2d(cur, sigma=sig)
            cur = img_l * valid_l + blurred * m_l

    assert cur is not None
    out = (cur[0].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    return out


def run_spot_heal_patch(
    patch_rgb_u8: np.ndarray,
    mask_u8: np.ndarray,
    method: str = "telea",
    radius: int = 7,
    feather_px: float = 3.0,
) -> np.ndarray:
    """
    Instant zero-VRAM spot healing on a small cropped region `[H, W, 3]` + `[H, W]` mask.
    Returns an `[H, W, 4]` RGBA uint8 patch whose alpha is softly feathered around the healed
    region so it composites seamlessly onto the Studio's Touch-Up Layer.
    """
    if patch_rgb_u8.ndim != 3 or patch_rgb_u8.shape[2] < 3:
        raise ValueError(f"Expected RGB patch [H, W, 3], got {patch_rgb_u8.shape}")
    rgb = np.ascontiguousarray(patch_rgb_u8[..., :3], dtype=np.uint8)
    H, W = rgb.shape[:2]

    if mask_u8.shape != (H, W):
        mask_u8 = np.asarray(
            Image.fromarray(mask_u8, mode="L").resize((W, H), Image.BILINEAR),
            dtype=np.uint8,
        )
    bin_mask = ((mask_u8 > 20).astype(np.uint8)) * 255
    if int(bin_mask.max()) == 0:
        alpha_zero = np.zeros((H, W, 1), dtype=np.uint8)
        return np.concatenate([rgb, alpha_zero], axis=-1)

    eff_radius = max(1, min(32, int(radius)))
    meth = str(method or "telea").strip().lower()

    healed_rgb: Optional[np.ndarray] = None
    if meth != "harmonic":
        try:
            import cv2  # type: ignore

            # Slightly dilate the hole by 1px so dark/fringed blemish edges are fully replaced
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            work_mask = cv2.dilate(bin_mask, k, iterations=1)
            flag = cv2.INPAINT_NS if meth == "ns" else cv2.INPAINT_TELEA
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            healed_bgr = cv2.inpaint(bgr, work_mask, float(eff_radius), flag)
            healed_rgb = cv2.cvtColor(healed_bgr, cv2.COLOR_BGR2RGB)
        except Exception:
            healed_rgb = None

    if healed_rgb is None:
        healed_rgb = _harmonic_inpaint_fallback(rgb, bin_mask, radius=eff_radius)

    # Soft feathered alpha so the healed spot blends invisibly into surrounding texture
    alpha_t = process_inpaint_mask(
        torch.from_numpy(mask_u8.astype(np.float32) / 255.0),
        grow_px=1,
        feather_px=max(0.0, float(feather_px)),
    )
    alpha_u8 = (alpha_t.numpy() * 255.0).round().astype(np.uint8)[..., None]
    return np.concatenate([healed_rgb, alpha_u8], axis=-1)


# ---------------------------------------------------------------------------
# Differential Diffusion Patch (Zero-Circular-Ref Safe)
# ---------------------------------------------------------------------------

def _differential_diffusion_denoise_mask_fn(
    sigma: torch.Tensor,
    denoise_mask: torch.Tensor,
    extra_options: Dict[str, Any],
) -> torch.Tensor:
    """
    Pure-tensor (zero GPU-to-CPU sync!) ComfyUI Differential Diffusion mask-thresholding schedule:
    pixels with higher mask value begin denoising earlier (higher sigma), while feathered
    boundary pixels (lower mask value) only join in later steps, eliminating hard inpaint seams.
    """
    model = extra_options["model"]
    step_sigmas = extra_options["sigmas"]
    ms = model.inner_model.model_sampling
    sigma_min_t = ms.sigma_min
    if isinstance(sigma_min_t, torch.Tensor):
        sigma_min_t = sigma_min_t.to(device=step_sigmas.device, dtype=step_sigmas.dtype)
    else:
        sigma_min_t = torch.tensor(float(sigma_min_t), device=step_sigmas.device, dtype=step_sigmas.dtype)

    sigma_to = torch.maximum(sigma_min_t, step_sigmas[-1])
    sigma_from = step_sigmas[0]
    ts_from = ms.timestep(sigma_from)
    ts_to = ms.timestep(sigma_to)
    current_ts = ms.timestep(sigma[0])
    denom = ts_from - ts_to
    is_degen = denom.abs() < 1e-8
    safe_denom = torch.where(is_degen, torch.ones_like(denom), denom)
    threshold = ((current_ts - ts_to) / safe_denom).to(device=denoise_mask.device, dtype=denoise_mask.dtype)
    mask_degen = denoise_mask > 0.0
    mask_normal = denoise_mask >= (threshold - 1e-4)
    return torch.where(is_degen.to(device=denoise_mask.device), mask_degen, mask_normal).to(denoise_mask.dtype)


def apply_differential_diffusion_patch(model: Any) -> Any:
    """
    Clones `model` and attaches Differential Diffusion's `denoise_mask_function` safely
    without creating circular references.
    """
    patched = _clone_if_possible(model)
    if hasattr(patched, "set_model_denoise_mask_function"):
        patched.set_model_denoise_mask_function(_differential_diffusion_denoise_mask_fn)
    elif hasattr(patched, "model_options") and isinstance(patched.model_options, dict):
        patched.model_options["denoise_mask_function"] = _differential_diffusion_denoise_mask_fn
    return patched


# ---------------------------------------------------------------------------
# Clean Model / LoRA Resolution (Zero Concept-LoRA Leakage)
# ---------------------------------------------------------------------------

def _load_clean_studio_model_clip_vae(
    ckpt_name: str,
    sampling_type: str = SAMPLING_TYPES[0],
    clip_skip: Any = CLIP_SKIP_MODES[0],
    vae_name: str = "Baked VAE",
    loras: Optional[Sequence[Dict[str, Any]]] = None,
    _ckpt_loader_fn: Optional[Callable] = None,
    _vae_loader_fn: Optional[Callable] = None,
    _sampling_patch_fn: Optional[Callable] = None,
    _clip_skip_fn: Optional[Callable] = None,
    _lora_loader_fn: Optional[Callable] = None,
) -> Tuple[Any, Any, Any]:
    """
    Loads the clean pre-LoRA base checkpoint (0.00s cache hit if Smart Loader already loaded it!),
    applies optional V-Prediction + ZSNR / EPS & Clip Skip, and applies ONLY the Studio's own
    independent LoRA stack (cached in a 1-slot Studio cache cleared on `unload_all_models`).
    """
    if not ckpt_name or str(ckpt_name).strip() in ("", "None"):
        raise ValueError("Please select a base checkpoint in the Inpaint Studio panel.")

    if _ckpt_loader_fn is not None:
        model, clip, vae = _ckpt_loader_fn(ckpt_name)
    else:
        import nodes as comfy_nodes  # type: ignore

        model, clip, vae = _get_cached_checkpoint(
            ckpt_name,
            lambda name: comfy_nodes.CheckpointLoaderSimple().load_checkpoint(name),
        )

    # Optional external VAE override
    if vae_name and str(vae_name) not in ("Baked VAE", "None"):
        if _vae_loader_fn is not None:
            vae = _vae_loader_fn(vae_name)
        else:
            import nodes as comfy_nodes  # type: ignore

            vae = _get_cached_vae(
                vae_name,
                lambda name: comfy_nodes.VAELoader().load_vae(name)[0],
            )

    # Optional V-Prediction + ZSNR or EPS override
    st = str(sampling_type or "Auto")
    if model is not None and not st.startswith("Auto"):
        want_vpred = st.startswith("V-Pred")
        samp_arg = "v_prediction" if want_vpred else "eps"
        zsnr_arg = bool(want_vpred)
        if _sampling_patch_fn is not None:
            model = _sampling_patch_fn(model, samp_arg, zsnr_arg)
        else:
            from comfy_extras.nodes_model_advanced import ModelSamplingDiscrete  # type: ignore

            model = ModelSamplingDiscrete().patch(model, samp_arg, zsnr_arg)[0]

    # Automatic or manual Clip Skip (-2 for SDXL/NoobAI/3wolf/Illustrious/Pony)
    eff_clip_skip = resolve_smart_clip_skip(clip_skip, model=model, clip=clip, ckpt_name=ckpt_name)
    if clip is not None and eff_clip_skip < -1:
        if _clip_skip_fn is not None:
            clip = _clip_skip_fn(clip, eff_clip_skip)
        else:
            import nodes as comfy_nodes  # type: ignore

            clip = comfy_nodes.CLIPSetLastLayer().set_last_layer(clip, eff_clip_skip)[0]

    # Apply ONLY Studio's own LoRAs (never inheriting upstream graph concept LoRAs)
    norm_loras = normalize_lora_stack_entries(loras or [])
    active_sig = tuple(
        (
            entry["name"],
            round(float(entry["strength_model"]), 6),
            round(float(entry["strength_clip"]) if clip is not None else 0.0, 6),
        )
        for entry in norm_loras
        if abs(float(entry["strength_model"])) >= 1e-6
        or (clip is not None and abs(float(entry["strength_clip"])) >= 1e-6)
    )

    if active_sig and model is not None:
        cache_key = (str(ckpt_name), str(vae_name), st, int(eff_clip_skip), active_sig)

        can_cache = _ckpt_loader_fn is None and _lora_loader_fn is None
        cached = _STUDIO_PATCHED_CACHE.get("studio_patched") if can_cache else None
        if cached is not None and cached[0] == cache_key:
            pm, pc = cached[1]
            model = _clone_if_possible(pm)
            clip = _clone_if_possible(pc)
        else:
            if can_cache and "studio_patched" in _STUDIO_PATCHED_CACHE:
                _STUDIO_PATCHED_CACHE.pop("studio_patched", None)
                gc.collect()
            cur_m, cur_c = model, clip
            for entry in norm_loras:
                lname = entry["name"]
                sm = float(entry["strength_model"])
                sc = float(entry["strength_clip"]) if cur_c is not None else 0.0
                if abs(sm) < 1e-6 and abs(sc) < 1e-6:
                    continue
                if _lora_loader_fn is not None:
                    cur_m, cur_c = _lora_loader_fn(cur_m, cur_c, lname, sm, sc)
                    continue
                lora_data = _load_lora_file_cached(lname)
                if lora_data is None:
                    logging.warning("[Ultimate Refiner Inpaint Studio] Could not load LoRA '%s'; skipping.", lname)
                    continue
                import comfy.sd  # type: ignore

                cur_m, cur_c = comfy.sd.load_lora_for_models(cur_m, cur_c, lora_data, sm, sc)
            if can_cache:
                _STUDIO_PATCHED_CACHE["studio_patched"] = (cache_key, (cur_m, cur_c))
            model = _clone_if_possible(cur_m)
            clip = _clone_if_possible(cur_c)

    return model, clip, vae


def _encode_prompt_clip(clip: Any, text: str) -> Any:
    tokens = clip.tokenize(str(text or ""))
    if hasattr(clip, "encode_from_tokens_scheduled"):
        return clip.encode_from_tokens_scheduled(tokens)
    cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
    return [[cond, {"pooled_output": pooled}]]


def _send_ws_progress(event_name: str, payload: Dict[str, Any]) -> None:
    try:
        import server  # type: ignore

        ps = getattr(server.PromptServer, "instance", None)
        if ps is not None and hasattr(ps, "send_sync"):
            ps.send_sync(event_name, payload)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Main Crop & Stitch + Differential Diffusion Inpainting Engine
# ---------------------------------------------------------------------------

def run_inpaint_generation(
    image_hwc: torch.Tensor,
    mask_hw: torch.Tensor,
    ckpt_name: str,
    positive_prompt: str = "",
    negative_prompt: str = "",
    sampling_type: str = SAMPLING_TYPES[0],
    clip_skip: Any = CLIP_SKIP_MODES[0],
    vae_name: str = "Baked VAE",
    loras: Optional[Sequence[Dict[str, Any]]] = None,
    inpaint_mode: str = INPAINT_MODES[0],
    explicit_box: Optional[Sequence[float]] = None,
    context_padding: float = 1.65,
    target_size: Any = "auto",
    mask_grow_px: int = 4,
    mask_feather_px: float = 14.0,
    denoise: float = 0.60,
    steps: int = 24,
    cfg: float = 5.5,
    sampler_name: str = "euler_ancestral",
    scheduler: str = "normal",
    seed: int = -1,
    batch_count: int = 2,
    color_match_strength: float = 0.0,
    step_based_strength: bool = True,
    fill_mode: str = "keep",
    job_id: str = "",
    # Test dependency injection hooks
    _ckpt_loader_fn: Optional[Callable] = None,
    _vae_loader_fn: Optional[Callable] = None,
    _sampling_patch_fn: Optional[Callable] = None,
    _clip_skip_fn: Optional[Callable] = None,
    _lora_loader_fn: Optional[Callable] = None,
    _encode_fn: Optional[Callable] = None,
    _sample_override_fn: Optional[Callable] = None,
) -> Dict[str, Any]:
    """
    Runs Crop & Stitch + Differential Diffusion SDXL inpainting strictly in memory and returns
    1–4 cropped RGBA candidate patches (`patch_rgba_b64`) ready to drop onto the Studio canvas.
    """
    t0 = time.perf_counter()
    img = image_hwc.detach().float().cpu().clamp(0.0, 1.0)
    if img.ndim == 4:
        img = img[0]
    img = img[..., :3].contiguous()
    H, W = int(img.shape[0]), int(img.shape[1])

    raw_mask = mask_hw.detach().float().cpu().clamp(0.0, 1.0)
    if raw_mask.ndim == 3:
        raw_mask = raw_mask[0]
    if raw_mask.shape != (H, W):
        raw_mask = F.interpolate(
            raw_mask.unsqueeze(0).unsqueeze(0),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )[0, 0].clamp(0.0, 1.0)

    if float(raw_mask.max()) <= 0.01:
        raise ValueError("Mask is empty. Paint an area with the Mask Brush (M) or Lasso (L) before inpainting.")

    # 1. Grow & feather mask
    proc_mask = process_inpaint_mask(raw_mask, grow_px=int(mask_grow_px), feather_px=float(mask_feather_px))

    # 2. Compute Crop & Stitch box + SDXL-aligned work dimensions (supports "auto" smart scaling!)
    x1, y1, x2, y2, work_w, work_h = compute_inpaint_crop_box(
        mask_hw=proc_mask,
        explicit_box=explicit_box,
        context_padding=float(context_padding),
        target_size=target_size,
        align_multiple=64,
    )
    crop_h = y2 - y1
    crop_w = x2 - x1

    orig_crop = img[y1:y2, x1:x2, :3].unsqueeze(0)  # [1, crop_h, crop_w, 3]
    crop_mask = proc_mask[y1:y2, x1:x2]  # [crop_h, crop_w]
    raw_crop_mask = raw_mask[y1:y2, x1:x2]  # [crop_h, crop_w] (un-grown/un-feathered for fill_mode)
    if float(crop_mask.max()) <= 0.01:
        raise ValueError("The active Crop Box contains no painted mask pixels. Move the box over your mask or enable Auto-Fit Box.")

    # Optional Krita AI "Fill / Replace" mode: pre-fill strictly `raw_mask` (NOT outward-feathered context!)
    # with surrounding Telea context before VAE encode so old artifacts don't ghost while valid edges stay intact.
    crop_for_encode = orig_crop
    if str(fill_mode or "keep").strip().lower() in ("fill", "context_fill", "erase"):
        crop_u8 = (orig_crop[0].numpy() * 255.0).round().astype(np.uint8)
        m_u8 = (raw_crop_mask.numpy() * 255.0).round().astype(np.uint8)
        healed_rgba = run_spot_heal_patch(crop_u8, m_u8, method="telea", radius=9, feather_px=3.0)
        h_rgb = torch.from_numpy(healed_rgba[..., :3].astype(np.float32) / 255.0).unsqueeze(0)
        h_a = torch.from_numpy(healed_rgba[..., 3:4].astype(np.float32) / 255.0).unsqueeze(0)
        crop_for_encode = (orig_crop * (1.0 - h_a) + h_rgb * h_a).clamp(0.0, 1.0).contiguous()

    # Build border-safe stitch alpha on crop_mask FIRST, then apply to BOTH pixel paste-back & latent work_mask
    # so the diffusion sampler's noise_mask tapers cleanly to 0.0 at interior crop borders (zero border halo!).
    stitch_alpha = build_stitch_alpha_mask(
        crop_mask_hw=crop_mask,
        crop_box=(x1, y1, x2, y2),
        full_hw=(H, W),
        feather_px=float(mask_feather_px),
    )

    # Resize crop & border-safe mask cleanly to diffusion working resolution
    if (crop_h, crop_w) != (work_h, work_w):
        work_crop = (
            F.interpolate(
                crop_for_encode.permute(0, 3, 1, 2),
                size=(work_h, work_w),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            .clamp(0.0, 1.0)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        m_mode = "area" if (work_h <= crop_h and work_w <= crop_w) else "bilinear"
        m_kw = {} if m_mode == "area" else {"align_corners": False}
        work_mask = F.interpolate(
            stitch_alpha.unsqueeze(0).unsqueeze(0),
            size=(work_h, work_w),
            mode=m_mode,
            **m_kw,
        ).clamp(0.0, 1.0)  # [1, 1, work_h, work_w]
    else:
        work_crop = crop_for_encode.contiguous()
        work_mask = stitch_alpha.unsqueeze(0).unsqueeze(0).contiguous()

    # 3. Load clean base checkpoint + apply ONLY Studio LoRAs
    _send_ws_progress("ur_inpaint_progress", {
        "job_id": job_id, "stage": "loading", "step": 0, "total_steps": int(steps), "variation": 0, "total_variations": int(batch_count),
    })
    model, clip, vae = _load_clean_studio_model_clip_vae(
        ckpt_name=ckpt_name,
        sampling_type=sampling_type,
        clip_skip=clip_skip,
        vae_name=vae_name,
        loras=loras,
        _ckpt_loader_fn=_ckpt_loader_fn,
        _vae_loader_fn=_vae_loader_fn,
        _sampling_patch_fn=_sampling_patch_fn,
        _clip_skip_fn=_clip_skip_fn,
        _lora_loader_fn=_lora_loader_fn,
    )

    # 4. Encode prompts (aligned to work_w x work_h for SDXL micro-conditioning!)
    if _encode_fn is not None:
        pos_cond = _encode_fn(clip, positive_prompt)
        neg_cond = _encode_fn(clip, negative_prompt)
    else:
        pos_cond = _encode_prompt_clip(clip, positive_prompt)
        neg_cond = _encode_prompt_clip(clip, negative_prompt)

    pos_cond = align_sdxl_conditioning_size(pos_cond, work_w, work_h)
    neg_cond = align_sdxl_conditioning_size(neg_cond, work_w, work_h)

    # 5. Prepare sampling mode (Differential Diffusion vs Standard vs InpaintModelConditioning)
    mode_str = str(inpaint_mode or INPAINT_MODES[0])
    use_diff_diff = mode_str.lower().startswith("differential")
    use_inpaint_cond = mode_str.lower().startswith("inpaint model")

    work_model = apply_differential_diffusion_patch(model) if use_diff_diff else _clone_if_possible(model)

    n_vars = max(1, min(4, int(batch_count)))
    base_seed = int(seed) if int(seed) >= 0 else random.randint(0, 2**31 - 1)
    eff_denoise = max(0.02, min(1.0, float(denoise)))
    eff_steps = max(1, min(120, int(steps)))
    actual_steps = compute_effective_inpaint_steps(eff_steps, eff_denoise) if step_based_strength else eff_steps
    eff_cfg = max(1.0, min(30.0, float(cfg)))

    # Pre-encode work crop latent once for all variations in the batch
    z_in = None
    noise_mask_for_sample = work_mask  # [1, 1, work_h, work_w]
    if _sample_override_fn is None:
        if use_inpaint_cond:
            try:
                import nodes as comfy_nodes  # type: ignore

                imc = comfy_nodes.InpaintModelConditioning()
                pos_cond, neg_cond, latent_dict = imc.encode(
                    pos_cond, neg_cond, work_crop, vae, work_mask[0], noise_mask=True
                )
                z_in = latent_dict["samples"]
                noise_mask_for_sample = latent_dict.get("noise_mask", work_mask)
            except Exception as exc:
                logging.warning(
                    "[Ultimate Refiner Inpaint Studio] InpaintModelConditioning fallback to standard latent mask: %s",
                    exc,
                )
                z_in = _vae_encode_batch(vae, work_crop)
        else:
            z_in = _vae_encode_batch(vae, work_crop)

    def _finalize_candidate(gen_single_4d: torch.Tensor, var_idx_c: int, var_seed_c: int, elapsed_val: float) -> Dict[str, Any]:
        gen_w = _normalize_image_tensor_4d(gen_single_4d).detach().float().cpu().clamp(0.0, 1.0)
        if gen_w.shape[1:3] != (crop_h, crop_w):
            gen_crop = (
                F.interpolate(
                    gen_w.permute(0, 3, 1, 2),
                    size=(crop_h, crop_w),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                )
                .clamp(0.0, 1.0)
                .permute(0, 2, 3, 1)
                .contiguous()
            )
        else:
            gen_crop = gen_w.contiguous()

        # Boundary-ring Wavelet Color Lock (`mask < 0.10`): preserves newly painted hue while matching borders!
        if float(color_match_strength) > 1e-4:
            gen_crop = apply_boundary_wavelet_color_match(
                gen_crop_4d=gen_crop,
                orig_crop_4d=orig_crop,
                strength=float(color_match_strength),
                mask_hw=crop_mask,
            )

        patch_b64 = encode_tensor_to_png_b64(gen_crop[0], alpha_hw=stitch_alpha, with_data_url=True)
        return {
            "index": var_idx_c,
            "seed": var_seed_c,
            "crop_box": [x1, y1, x2, y2],
            "work_size": [work_w, work_h],
            "patch_rgba_b64": patch_b64,
            "elapsed_s": round(elapsed_val, 2),
        }

    candidates: List[Dict[str, Any]] = []
    if _sample_override_fn is not None:
        for var_idx in range(n_vars):
            var_seed = base_seed + var_idx
            t_var = time.perf_counter()
            gen_work = _sample_override_fn(
                work_crop=work_crop,
                work_mask=work_mask,
                model=work_model,
                positive=pos_cond,
                negative=neg_cond,
                vae=vae,
                seed=var_seed,
                steps=actual_steps,
                base_steps=eff_steps,
                cfg=eff_cfg,
                sampler_name=str(sampler_name),
                scheduler=str(scheduler),
                denoise=eff_denoise,
                differential_diffusion=use_diff_diff,
            )
            candidates.append(_finalize_candidate(gen_work, var_idx, var_seed, time.perf_counter() - t_var))
    else:
        import comfy.model_management as mm  # type: ignore
        import comfy.sample  # type: ignore
        import comfy.samplers  # type: ignore

        # VRAM-gated batched variations (B=2..4 on >=8-14 GB free VRAM -> ~1.6-2.4x faster multi-variations!)
        try:
            free_gb = float(mm.get_free_memory(mm.get_torch_device())) / (1024.0 ** 3)
        except Exception:
            free_gb = 6.0
        work_mp = (float(work_w) * float(work_h)) / (1024.0 * 1024.0)
        max_micro_b = (
            4 if (free_gb >= 14.0 and work_mp <= 1.05)
            else (2 if (free_gb >= 8.0 and work_mp <= 1.50) else 1)
        )
        micro_b = max(1, min(n_vars, max_micro_b))

        # Cache previewer once across all micro-batches
        previewer = None
        try:
            import latent_preview  # type: ignore

            previewer = latent_preview.get_previewer(
                mm.get_torch_device(),
                work_model.model.latent_format,
            )
        except Exception:
            previewer = None

        ms = None
        try:
            ms = work_model.get_model_object("model_sampling")
        except Exception:
            ms = None

        custom_sigs = (
            build_step_based_inpaint_sigmas(ms, str(scheduler), eff_steps, eff_denoise)
            if step_based_strength
            else build_zsnr_safe_partial_sigmas(ms, str(scheduler), eff_steps, eff_denoise)
        )

        z_base = z_in
        try:
            z_base = comfy.sample.fix_empty_latent_channels(work_model, z_base)
        except Exception:
            pass

        for chunk_start in range(0, n_vars, micro_b):
            chunk_indices = list(range(chunk_start, min(n_vars, chunk_start + micro_b)))
            mb = len(chunk_indices)
            t_chunk = time.perf_counter()
            mm.throw_exception_if_processing_interrupted()

            z_start = z_base.repeat(mb, *([1] * (z_base.ndim - 1))).clone()
            noise_list = [comfy.sample.prepare_noise(z_base, base_seed + vi, None) for vi in chunk_indices]
            noise = torch.cat(noise_list, dim=0)
            nm_batch = (
                noise_mask_for_sample.repeat(mb, *([1] * (noise_mask_for_sample.ndim - 1)))
                if isinstance(noise_mask_for_sample, torch.Tensor) and noise_mask_for_sample.shape[0] == 1 and mb > 1
                else noise_mask_for_sample
            )

            def _step_cb(step_i: int, x0_lat: Any, x_lat: Any, total_i: int, _c_end: int = chunk_indices[-1]):
                preview_b64 = None
                if previewer is not None and x0_lat is not None and (step_i % 3 == 0 or step_i + 1 >= total_i):
                    try:
                        prev_img = previewer.decode_latent_to_preview_image("JPEG", x0_lat[0:1])
                        if prev_img is not None and len(prev_img) >= 2 and prev_img[1] is not None:
                            buf = io.BytesIO()
                            prev_img[1].save(buf, format="JPEG", quality=70)
                            preview_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                    except Exception:
                        preview_b64 = None
                _send_ws_progress("ur_inpaint_progress", {
                    "job_id": job_id,
                    "stage": "sampling",
                    "step": int(step_i) + 1,
                    "total_steps": int(total_i),
                    "variation": _c_end + 1,
                    "total_variations": n_vars,
                    "crop_box": [x1, y1, x2, y2],
                    "preview_b64": preview_b64,
                })

            if custom_sigs is not None:
                sampler_obj = comfy.samplers.sampler_object(str(sampler_name))
                z_out = comfy.sample.sample_custom(
                    work_model,
                    noise,
                    eff_cfg,
                    sampler_obj,
                    custom_sigs,
                    pos_cond,
                    neg_cond,
                    z_start,
                    noise_mask=nm_batch,
                    callback=_step_cb,
                    disable_pbar=False,
                    seed=base_seed + chunk_indices[0],
                )
            else:
                z_out = comfy.sample.sample(
                    work_model,
                    noise,
                    actual_steps,
                    eff_cfg,
                    str(sampler_name),
                    str(scheduler),
                    pos_cond,
                    neg_cond,
                    z_start,
                    denoise=eff_denoise,
                    noise_mask=nm_batch,
                    callback=_step_cb,
                    disable_pbar=False,
                    seed=base_seed + chunk_indices[0],
                )

            gen_batch = _vae_decode_batch(vae, z_out, tiled_decode=False)
            gen_batch = _normalize_image_tensor_4d(gen_batch).detach().float().cpu().clamp(0.0, 1.0)
            per_var_s = (time.perf_counter() - t_chunk) / float(max(1, mb))
            for local_i, vi in enumerate(chunk_indices):
                candidates.append(_finalize_candidate(gen_batch[local_i : local_i + 1], vi, base_seed + vi, per_var_s))

    _send_ws_progress("ur_inpaint_progress", {
        "job_id": job_id,
        "stage": "done",
        "step": actual_steps,
        "total_steps": actual_steps,
        "variation": n_vars,
        "total_variations": n_vars,
    })

    return {
        "ok": True,
        "job_id": job_id,
        "crop_box": [x1, y1, x2, y2],
        "work_size": [work_w, work_h],
        "actual_steps": actual_steps,
        "base_steps": eff_steps,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "candidates": candidates,
    }


# ---------------------------------------------------------------------------
# Explicit Save to Output (Zero Auto-Bloat)
# ---------------------------------------------------------------------------

def save_image_to_comfy_output(
    img_rgb_u8: np.ndarray,
    filename_prefix: str = "InpaintStudio",
    subfolder: str = "",
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Saves ONE clean full-resolution PNG to ComfyUI's output directory ONLY when explicitly
    requested by the user (zero temporary/intermediate folder bloat).
    """
    if output_dir is None:
        import folder_paths  # type: ignore

        output_dir = folder_paths.get_output_directory()
    base_dir = os.path.realpath(output_dir)

    clean_sub = _SAFE_SUBPATH_RE.sub("_", str(subfolder or "").replace("\\", "/")).strip("/")
    parts = [p for p in clean_sub.split("/") if p and p not in (".", "..")]
    target_dir = os.path.realpath(os.path.join(base_dir, *parts)) if parts else base_dir
    if target_dir != base_dir and not target_dir.startswith(base_dir + os.sep):
        raise ValueError("Invalid subfolder path.")
    os.makedirs(target_dir, exist_ok=True)

    clean_prefix = _SAFE_PREFIX_RE.sub("_", str(filename_prefix or "InpaintStudio").strip()).strip("._-")
    if not clean_prefix:
        clean_prefix = "InpaintStudio"
    clean_prefix = clean_prefix[:64]

    # Auto-increment counter without overwriting existing saved images
    existing = set(os.listdir(target_dir))
    counter = 1
    while True:
        fname = f"{clean_prefix}_{counter:05d}_.png"
        if fname not in existing:
            break
        counter += 1

    full_path = os.path.realpath(os.path.join(target_dir, fname))
    if not full_path.startswith(target_dir + os.sep):
        raise ValueError("Invalid output filename.")

    arr = np.ascontiguousarray(img_rgb_u8[..., :3], dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(full_path, format="PNG")
    rel_sub = "/".join(parts)
    return {
        "ok": True,
        "filename": fname,
        "subfolder": rel_sub,
        "type": "output",
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
    }


# ---------------------------------------------------------------------------
# Persistent User Custom Styles Storage (`user_data/inpaint_studio_styles.json`)
# ---------------------------------------------------------------------------

def get_custom_styles_path(pack_root: Optional[str] = None) -> str:
    root = pack_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.realpath(os.path.join(root, "user_data", "inpaint_studio_styles.json"))


def _sanitize_style_entry(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    sid = str(raw.get("id") or "").strip()[:64]
    name = str(raw.get("name") or "").strip()[:80]
    if not sid or not name:
        return None
    loras_out: List[Dict[str, Any]] = []
    raw_loras = raw.get("loras")
    if isinstance(raw_loras, list):
        for entry in raw_loras[:16]:
            if not isinstance(entry, dict):
                continue
            lname = str(entry.get("name") or "").strip()
            if not lname:
                continue
            try:
                sm = max(-2.0, min(2.5, float(entry.get("strength_model", 0.85))))
                sc = max(-2.0, min(2.5, float(entry.get("strength_clip", sm))))
            except (TypeError, ValueError):
                sm, sc = 0.85, 0.85
            loras_out.append({
                "name": lname,
                "strength_model": round(sm, 4),
                "strength_clip": round(sc, 4),
                "enabled": bool(entry.get("enabled", True)),
            })
    return {
        "id": sid,
        "name": name,
        "prefix": str(raw.get("prefix") or "")[:4000],
        "suffix": str(raw.get("suffix") or "")[:4000],
        "negative": str(raw.get("negative") or "")[:4000],
        "loras": loras_out,
        "builtin": False,
    }


def load_custom_styles_file(styles_path: str) -> Dict[str, Any]:
    """Loads persisted custom Inpaint Studio styles from `user_data/inpaint_studio_styles.json`."""
    if not styles_path or not os.path.isfile(styles_path):
        return {"styles": [], "active_style_id": ""}
    try:
        with open(styles_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"styles": [], "active_style_id": ""}
        clean_styles: List[Dict[str, Any]] = []
        seen = set()
        for item in data.get("styles") or []:
            st = _sanitize_style_entry(item)
            if st and st["id"] not in seen:
                seen.add(st["id"])
                clean_styles.append(st)
        return {
            "styles": clean_styles,
            "active_style_id": str(data.get("active_style_id") or "")[:64],
        }
    except Exception as exc:
        logging.warning("[Ultimate Refiner Inpaint Studio] Failed reading custom styles: %s", exc)
        return {"styles": [], "active_style_id": ""}


def save_custom_styles_file(
    styles_path: str,
    styles: Sequence[Dict[str, Any]],
    active_style_id: str = "",
) -> Dict[str, Any]:
    """Atomically persists custom Inpaint Studio styles to `user_data/inpaint_studio_styles.json`."""
    clean_styles: List[Dict[str, Any]] = []
    seen = set()
    for item in (styles or [])[:64]:
        st = _sanitize_style_entry(item)
        if st and st["id"] not in seen:
            seen.add(st["id"])
            clean_styles.append(st)
    payload = {
        "version": 1,
        "active_style_id": str(active_style_id or "")[:64],
        "styles": clean_styles,
    }
    parent = os.path.dirname(os.path.abspath(styles_path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=parent, prefix=".inpaint_styles.", suffix=".tmp", delete=False
        ) as f:
            tmp_path = f.name
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, styles_path)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return {"ok": True, "styles": clean_styles, "active_style_id": payload["active_style_id"]}


# ---------------------------------------------------------------------------
# Catalog & PromptServer HTTP Routes
# ---------------------------------------------------------------------------

def get_inpaint_studio_catalog() -> Dict[str, Any]:
    """Returns checkpoints, LoRAs, VAEs, samplers, schedulers, and currently cached base ckpt."""
    checkpoints: List[str] = []
    loras: List[str] = []
    vaes: List[str] = ["Baked VAE"]
    try:
        import folder_paths  # type: ignore

        checkpoints = sorted(folder_paths.get_filename_list("checkpoints"))
        loras = sorted(folder_paths.get_filename_list("loras"))
        vaes = ["Baked VAE"] + sorted(folder_paths.get_filename_list("vae"))
    except Exception:
        pass

    cached_ckpt = ""
    try:
        try:
            from ..nodes.smart_loader_node import _SMART_LOADER_CACHE
        except ImportError:
            from nodes.smart_loader_node import _SMART_LOADER_CACHE

        entry = _SMART_LOADER_CACHE.get("ckpt")
        if entry is not None and isinstance(entry[0], tuple) and len(entry[0]) >= 2:
            cached_ckpt = str(entry[0][1])
    except Exception:
        pass

    sam3_models: List[str] = []
    sam3_loras: List[str] = []
    sam3_lora_tags: Dict[str, Dict[str, Any]] = {}
    try:
        try:
            from .smart_detailer import (
                SAM3_NONE_CHOICE,
                discover_sam3_checkpoints,
                discover_sam3_loras,
                get_all_sam3_lora_tags_map,
            )
        except ImportError:
            from core.smart_detailer import (
                SAM3_NONE_CHOICE,
                discover_sam3_checkpoints,
                discover_sam3_loras,
                get_all_sam3_lora_tags_map,
            )

        sam3_models = [m for m in discover_sam3_checkpoints() if m != SAM3_NONE_CHOICE]
        sam3_loras = list(discover_sam3_loras())
        sam3_lora_tags = get_all_sam3_lora_tags_map()
    except Exception:
        pass

    return {
        "checkpoints": checkpoints,
        "loras": loras,
        "vaes": vaes,
        "samplers": list(SAMPLER_LIST),
        "schedulers": list(SCHEDULER_LIST),
        "sampling_types": list(SAMPLING_TYPES),
        "clip_skip_modes": list(CLIP_SKIP_MODES),
        "inpaint_modes": list(INPAINT_MODES),
        "sam3_models": sam3_models,
        "sam3_loras": sam3_loras,
        "sam3_lora_tags": sam3_lora_tags,
        "cached_checkpoint": cached_ckpt,
    }


def run_inpaint_studio_smart_mask(
    image_hwc: torch.Tensor,
    mode: str = "text",
    prompt: str = "",
    prompts: Optional[Sequence[str]] = None,
    subtract_prompt: str = "",
    point_xy: Optional[Sequence[float]] = None,
    box_xyxy: Optional[Sequence[float]] = None,
    sam3_model: str = "",
    sam3_lora: str = "",
    sam3_lora_strength: float = 0.75,
    confidence: float = 0.38,
    grow_px: int = 0,
    refine_masks: bool = True,
    _override_fn: Optional[Callable] = None,
) -> Dict[str, Any]:
    """
    Runs SAM 3.1 (+ optional Furry/Fantasy LoRA) Smart Mask segmentation and returns a
    white-with-alpha RGBA PNG data URL ready for direct compositing onto Inpaint Studio's `maskCanvas`.
    """
    try:
        from .smart_detailer import (
            SAM3_AUTO_DOWNLOAD_CHOICE,
            SAM3_LORA_NONE_CHOICE,
            SAM3_NONE_CHOICE,
            discover_sam3_checkpoints,
            generate_smart_mask_sam3,
        )
    except ImportError:
        from core.smart_detailer import (
            SAM3_AUTO_DOWNLOAD_CHOICE,
            SAM3_LORA_NONE_CHOICE,
            SAM3_NONE_CHOICE,
            discover_sam3_checkpoints,
            generate_smart_mask_sam3,
        )

    t0 = time.perf_counter()
    eff_sam3 = str(sam3_model or "").strip()
    if not eff_sam3 or eff_sam3 == SAM3_NONE_CHOICE:
        avail = [m for m in discover_sam3_checkpoints() if m != SAM3_NONE_CHOICE]
        eff_sam3 = avail[0] if avail else SAM3_AUTO_DOWNLOAD_CHOICE

    eff_lora = str(sam3_lora or "").strip() or SAM3_LORA_NONE_CHOICE

    mask_hw, regions_meta = generate_smart_mask_sam3(
        image_hwc=image_hwc,
        sam3_name=eff_sam3,
        mode=str(mode or "text"),
        prompt=str(prompt or ""),
        prompts=prompts if isinstance(prompts, (list, tuple)) else None,
        subtract_prompt=str(subtract_prompt or ""),
        point_xy=point_xy,
        box_xyxy=box_xyxy,
        confidence=float(confidence),
        sam3_lora_name=eff_lora,
        sam3_lora_strength=float(sam3_lora_strength),
        refine_masks=bool(refine_masks),
        grow_px=int(grow_px),
        _override_fn=_override_fn,
    )

    m_u8 = (mask_hw.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    coverage_pct = round(float((m_u8 > 64).mean()) * 100.0, 2)
    return {
        "ok": True,
        "mask_rgba_b64": encode_alpha_mask_1ch_png_b64(m_u8, with_data_url=True),
        "count": len(regions_meta),
        "regions": regions_meta,
        "coverage_pct": coverage_pct,
        "elapsed_ms": elapsed_ms,
        "sam3_model": eff_sam3,
        "sam3_lora": eff_lora,
    }


def _is_comfy_prompt_queue_busy() -> bool:
    """Returns True when ComfyUI's main PromptQueue is actively running a workflow on GPU."""
    try:
        import server  # type: ignore

        ps = getattr(server.PromptServer, "instance", None)
        pq = getattr(ps, "prompt_queue", None) if ps is not None else None
        if pq is not None and hasattr(pq, "get_current_queue"):
            running, _pending = pq.get_current_queue()
            return bool(running)
    except Exception:
        pass
    return False


def attach_inpaint_studio_routes(routes: Any, app: Any, pack_root: Optional[str] = None) -> bool:
    """Attaches `/ultimate_refiner/inpaint_studio/*` routes onto ComfyUI's `PromptServer`."""
    if routes is None or app is None:
        return False
    if getattr(app, "_ur_inpaint_studio_routes_registered", False):
        return False
    setattr(app, "_ur_inpaint_studio_routes_registered", True)

    from aiohttp import web  # type: ignore

    styles_path = get_custom_styles_path(pack_root)

    @routes.get("/ultimate_refiner/inpaint_studio/catalog")
    async def _ur_inpaint_catalog(request: Any):
        try:
            return web.json_response(await asyncio.to_thread(get_inpaint_studio_catalog))
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    @routes.get("/ultimate_refiner/inpaint_studio/styles")
    async def _ur_inpaint_get_styles(request: Any):
        try:
            return web.json_response(await asyncio.to_thread(load_custom_styles_file, styles_path))
        except Exception as exc:
            return web.json_response({"styles": [], "active_style_id": "", "error": str(exc)}, status=500)

    @routes.post("/ultimate_refiner/inpaint_studio/styles")
    async def _ur_inpaint_save_styles(request: Any):
        try:
            body = await request.json()
            res = await asyncio.to_thread(
                save_custom_styles_file,
                styles_path,
                body.get("styles") or [],
                str(body.get("active_style_id") or ""),
            )
            return web.json_response(res)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @routes.post("/ultimate_refiner/inpaint_studio/lora_triggers")
    async def _ur_inpaint_lora_triggers(request: Any):
        try:
            body = await request.json()
            name = str(body.get("name") or "").strip()

            def _lookup_triggers():
                path = _resolve_lora_full_path(name)
                return extract_safetensors_trigger_words(path, max_tags=5) if path else []

            triggers = await asyncio.to_thread(_lookup_triggers)
            return web.json_response({"name": name, "triggers": triggers})
        except Exception as exc:
            return web.json_response({"error": str(exc), "triggers": []}, status=400)

    def _lookup_sam3_lora_tags(name: str) -> Dict[str, Any]:
        try:
            from .smart_detailer import get_sam3_lora_tags_info
        except ImportError:
            from core.smart_detailer import get_sam3_lora_tags_info
        info = get_sam3_lora_tags_info(name)
        return {"ok": True, **info}

    @routes.get("/ultimate_refiner/sam3_lora_tags")
    async def _ur_sam3_lora_tags_get(request: Any):
        try:
            name = str(request.rel_url.query.get("name") or "").strip()
            return web.json_response(await asyncio.to_thread(_lookup_sam3_lora_tags, name))
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc), "concepts": []}, status=400)

    @routes.post("/ultimate_refiner/sam3_lora_tags")
    async def _ur_sam3_lora_tags_post(request: Any):
        try:
            body = await request.json()
            name = str(body.get("name") or "").strip()
            return web.json_response(await asyncio.to_thread(_lookup_sam3_lora_tags, name))
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc), "concepts": []}, status=400)

    @routes.post("/ultimate_refiner/inpaint_studio/spot_heal")
    async def _ur_inpaint_spot_heal(request: Any):
        try:
            body = await request.json()
            patch_b64 = body.get("patch_b64", "")
            mask_b64 = body.get("mask_b64", "")
            method = str(body.get("method", "telea"))
            radius = int(body.get("radius", 7))
            feather_px = float(body.get("feather_px", 3.0))

            def _do_heal():
                rgb_u8 = decode_base64_image_to_rgb_u8(patch_b64)
                mask_u8 = decode_base64_mask_to_u8(mask_b64, target_hw=rgb_u8.shape[:2])
                healed_rgba = run_spot_heal_patch(rgb_u8, mask_u8, method, radius, feather_px)
                return encode_u8_to_png_b64(healed_rgba, with_data_url=True)

            b64_out = await asyncio.to_thread(_do_heal)
            return web.json_response({"ok": True, "healed_rgba_b64": b64_out})
        except Exception as exc:
            logging.exception("[Ultimate Refiner Inpaint Studio] Spot heal error: %s", exc)
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @routes.post("/ultimate_refiner/inpaint_studio/smart_mask")
    async def _ur_inpaint_smart_mask(request: Any):
        try:
            body = await request.json()
            image_b64 = body.get("image_b64", "")
            if not image_b64:
                return web.json_response({"ok": False, "error": "Missing image_b64."}, status=400)
            if _is_comfy_prompt_queue_busy():
                return web.json_response(
                    {"ok": False, "busy": True, "error": "ComfyUI workflow queue is currently running on GPU."},
                    status=409,
                )
            if not _GENERATION_LOCK.acquire(blocking=False):
                return web.json_response(
                    {"ok": False, "busy": True, "error": "Another Inpaint Studio GPU job is already running."},
                    status=409,
                )

            def _run_sm():
                try:
                    img_t = decode_base64_image_to_tensor(image_b64)
                    return run_inpaint_studio_smart_mask(
                        image_hwc=img_t,
                        mode=str(body.get("mode") or "text"),
                        prompt=str(body.get("prompt") or ""),
                        prompts=body.get("prompts") if isinstance(body.get("prompts"), list) else None,
                        subtract_prompt=str(body.get("subtract_prompt") or ""),
                        point_xy=body.get("point"),
                        box_xyxy=body.get("box"),
                        sam3_model=str(body.get("sam3_model") or ""),
                        sam3_lora=str(body.get("sam3_lora") or ""),
                        sam3_lora_strength=float(body.get("sam3_lora_strength", 0.75)),
                        confidence=float(body.get("confidence", 0.38)),
                        grow_px=int(body.get("grow_px", 0)),
                        refine_masks=bool(body.get("refine_masks", True)),
                    )
                finally:
                    _GENERATION_LOCK.release()

            res = await asyncio.to_thread(_run_sm)
            return web.json_response(res)
        except Exception as exc:
            logging.exception("[Ultimate Refiner Inpaint Studio] Smart mask error: %s", exc)
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @routes.post("/ultimate_refiner/inpaint_studio/generate")
    async def _ur_inpaint_generate(request: Any):
        try:
            body = await request.json()
            image_b64 = body.get("image_b64", "")
            mask_b64 = body.get("mask_b64", "")
            if not image_b64 or not mask_b64:
                return web.json_response({"ok": False, "error": "Missing image_b64 or mask_b64."}, status=400)
            if _is_comfy_prompt_queue_busy():
                return web.json_response(
                    {"ok": False, "busy": True, "error": "ComfyUI workflow queue is currently running on GPU."},
                    status=409,
                )
            if not _GENERATION_LOCK.acquire(blocking=False):
                return web.json_response(
                    {"ok": False, "busy": True, "error": "Another Inpaint Studio generation is already running."},
                    status=409,
                )

            def _run_locked():
                try:
                    img_t = decode_base64_image_to_tensor(image_b64)
                    mask_t = decode_base64_mask_to_tensor(mask_b64, target_hw=(int(img_t.shape[0]), int(img_t.shape[1])))
                    try:
                        import comfy.model_management as mm  # type: ignore

                        mm.interrupt_current_processing(False)
                    except Exception:
                        pass
                    return run_inpaint_generation(
                        image_hwc=img_t,
                        mask_hw=mask_t,
                        ckpt_name=str(body.get("ckpt_name") or ""),
                        positive_prompt=str(body.get("positive_prompt") or ""),
                        negative_prompt=str(body.get("negative_prompt") or ""),
                        sampling_type=str(body.get("sampling_type") or SAMPLING_TYPES[0]),
                        clip_skip=body.get("clip_skip", CLIP_SKIP_MODES[0]),
                        vae_name=str(body.get("vae_name") or "Baked VAE"),
                        loras=body.get("loras") or [],
                        inpaint_mode=str(body.get("inpaint_mode") or INPAINT_MODES[0]),
                        explicit_box=body.get("crop_box"),
                        context_padding=float(body.get("context_padding", 1.65)),
                        target_size=body.get("target_size", "auto"),
                        mask_grow_px=int(body.get("mask_grow_px", 4)),
                        mask_feather_px=float(body.get("mask_feather_px", 14.0)),
                        denoise=float(body.get("denoise", 0.60)),
                        steps=int(body.get("steps", 24)),
                        cfg=float(body.get("cfg", 5.5)),
                        sampler_name=str(body.get("sampler_name") or "euler_ancestral"),
                        scheduler=str(body.get("scheduler") or "normal"),
                        seed=int(body.get("seed", -1)),
                        batch_count=int(body.get("batch_count", 2)),
                        color_match_strength=float(body.get("color_match_strength", 0.0)),
                        step_based_strength=bool(body.get("step_based_strength", True)),
                        fill_mode=str(body.get("fill_mode") or "keep"),
                        job_id=str(body.get("job_id") or ""),
                    )
                finally:
                    _GENERATION_LOCK.release()

            result = await asyncio.to_thread(_run_locked)
            return web.json_response(result)
        except Exception as exc:
            if type(exc).__name__ == "InterruptProcessingException":
                return web.json_response({"ok": False, "interrupted": True, "error": "Generation interrupted."}, status=200)
            logging.exception("[Ultimate Refiner Inpaint Studio] Generation error: %s", exc)
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @routes.post("/ultimate_refiner/inpaint_studio/interrupt")
    async def _ur_inpaint_interrupt(request: Any):
        try:
            import comfy.model_management as mm  # type: ignore

            mm.interrupt_current_processing(True)
            return web.json_response({"ok": True})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @routes.post("/ultimate_refiner/inpaint_studio/save_output")
    async def _ur_inpaint_save_output(request: Any):
        try:
            body = await request.json()
            image_b64 = body.get("image_b64", "")
            if not image_b64:
                return web.json_response({"ok": False, "error": "Missing image_b64."}, status=400)

            def _do_save():
                rgb_u8 = decode_base64_image_to_rgb_u8(image_b64)
                return save_image_to_comfy_output(
                    rgb_u8,
                    str(body.get("filename_prefix") or "InpaintStudio"),
                    str(body.get("subfolder") or ""),
                )

            res = await asyncio.to_thread(_do_save)
            return web.json_response(res)
        except Exception as exc:
            logging.exception("[Ultimate Refiner Inpaint Studio] Save output error: %s", exc)
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    return True


def register_inpaint_studio_routes(pack_root: Optional[str] = None) -> bool:
    """Registers Inpaint Studio HTTP routes on ComfyUI's `PromptServer` (no-op in CLI/pytest)."""
    try:
        import server  # type: ignore

        ps = getattr(server.PromptServer, "instance", None)
        if ps is None:
            return False
        return attach_inpaint_studio_routes(
            routes=getattr(ps, "routes", None),
            app=getattr(ps, "app", None),
            pack_root=pack_root,
        )
    except Exception:
        return False
