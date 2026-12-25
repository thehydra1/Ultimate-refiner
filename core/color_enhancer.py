"""
GPU-Accelerated Color, Lighting & Micro-Clarity Post-Processing Engine for Ultimate Refiner.
Upgraded with:
- Edge-Preserving Intrinsic Base-Illumination vs. Surface-Detail Decomposition (Fast Guided Filter Retinex)
- Scene-Adaptive Quantile Guard (`p2`, `p50`, `p98`) so dark portraits/scenes never have their dark hair or clothing
  folds crushed into flat `(0,0,0)` black blobs, and bright presets anchor the `p2` black point so shadows never
  turn into milky grey fog
- Cached separable 1D Gaussian blurs on GPU
- Per-pixel local frequency Texture Mask (`compute_texture_mask`) to protect smooth skies/gradients/skin
- Multi-scale `tanh` luminance micro-contrast (Clarity) with halo protection
- Emissive Glow / Bloom extraction for glowing screens, magic, neon, and rim lighting
- Per-pixel Smart Vibrance (boosts muted tones while protecting saturated colors), Temperature, Tint & Split-Toning
- Instant Side-by-Side (`Before | After`) and Multi-Preset XY Contact Sheet renderer
"""

from typing import Dict, Any, Tuple, List, Optional
import math
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont


_COLOR_BLUR_KERNEL_CACHE: Dict[Tuple[Any, ...], torch.Tensor] = {}


def clear_color_enhancer_caches() -> None:
    """Clears cached Gaussian blur kernels (invoked on ComfyUI model unload / memory free)."""
    _COLOR_BLUR_KERNEL_CACHE.clear()


def _get_processing_device(fallback_device: torch.device) -> torch.device:
    """
    Returns the active GPU / accelerator device when available, even when ComfyUI passes
    CPU `IMAGE` tensors (`torch.device('cpu')`). This ensures convolutions, Retinex guided
    filtering, and color matching run on the GPU (~5-15ms on RTX 5090) instead of CPU (~500-900ms).
    """
    if fallback_device.type != "cpu":
        return fallback_device
    try:
        import comfy.model_management as mm
        dev = mm.get_torch_device()
        if dev is not None and dev.type != "cpu":
            return dev
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    return fallback_device


def _get_1d_gaussian_kernel(
    device: torch.device,
    dtype: torch.dtype,
    channels: int,
    radius: int,
    sigma: float,
    horizontal: bool,
) -> torch.Tensor:
    ksize = 2 * radius + 1
    key = (device, dtype, channels, ksize, round(float(sigma), 4), horizontal)
    cached = _COLOR_BLUR_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    coords = torch.arange(ksize, dtype=torch.float32, device=device) - float(radius)
    g_1d = torch.exp(-(coords ** 2) / (2.0 * (float(sigma) ** 2)))
    g_1d = (g_1d / g_1d.sum()).to(dtype=dtype)
    if horizontal:
        k = g_1d.view(1, 1, 1, ksize).expand(channels, 1, 1, ksize).contiguous()
    else:
        k = g_1d.view(1, 1, ksize, 1).expand(channels, 1, ksize, 1).contiguous()
    if len(_COLOR_BLUR_KERNEL_CACHE) > 128:
        _COLOR_BLUR_KERNEL_CACHE.clear()
    _COLOR_BLUR_KERNEL_CACHE[key] = k
    return k


def _separable_gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Fast separable 2D Gaussian blur on `[B, C, H, W]` tensors using cached 1D kernels
    with independent H/V padding (avoids redundant border row convolutions and supports thin strips).
    """
    if sigma <= 0.05 or min(x.shape[2], x.shape[3]) <= 1:
        return x
    base_radius = max(1, int(math.ceil(3.0 * float(sigma))))
    rad_w = min(base_radius, int(x.shape[3]) - 1)
    rad_h = min(base_radius, int(x.shape[2]) - 1)
    if rad_w < 1 and rad_h < 1:
        return x

    C = int(x.shape[1])
    out = x
    if rad_w >= 1:
        k_h = _get_1d_gaussian_kernel(x.device, x.dtype, C, rad_w, sigma, horizontal=True)
        out = F.conv2d(F.pad(out, (rad_w, rad_w, 0, 0), mode="reflect"), k_h, groups=C)
    if rad_h >= 1:
        k_v = _get_1d_gaussian_kernel(x.device, x.dtype, C, rad_h, sigma, horizontal=False)
        out = F.conv2d(F.pad(out, (0, 0, rad_h, rad_h), mode="reflect"), k_v, groups=C)
    return out


def _edge_preserving_guided_base(lum: torch.Tensor, sigma_spatial: float, eps: float = 0.0035) -> torch.Tensor:
    """
    Computes an edge-preserving Base Ambient Illumination map `L_base` using the Fast Guided Filter
    (He & Sun, 2015) on GPU with 2-channel batched blurs (`[I, I^2]` and `[a, b]`):
    - Uses `0.25x` coefficient grid at `>= 1536px` (`sigma >= 8`) and `0.5x` at `>= 512px` (`sigma >= 4`),
      always evaluating `mean_a * lum + mean_b` against the full-resolution guide for 100% sharp edges.
    """
    _, _, H, W = lum.shape
    min_dim = min(H, W)
    if min_dim >= 1536 and sigma_spatial >= 8.0:
        sub_scale = 0.25
    elif min_dim >= 512 and sigma_spatial >= 4.0:
        sub_scale = 0.5
    else:
        sub_scale = 1.0

    if sub_scale < 1.0:
        sub_h = max(16, int(round(H * sub_scale)))
        sub_w = max(16, int(round(W * sub_scale)))
        lum_sub = F.interpolate(lum, size=(sub_h, sub_w), mode="area")
        sig_sub = sigma_spatial * sub_scale
    else:
        lum_sub = lum
        sig_sub = sigma_spatial

    # 2-channel batched blur for `[I, I^2]` in a single separable pass
    stats = _separable_gaussian_blur(torch.cat([lum_sub, lum_sub * lum_sub], dim=1), sigma=sig_sub)
    mean_I = stats[:, 0:1]
    corr_II = stats[:, 1:2]
    var_I = (corr_II - mean_I * mean_I).clamp(min=0.0)

    a = var_I / (var_I + float(eps))
    b = mean_I - a * mean_I

    # 2-channel batched blur for `[a, b]` in a single separable pass
    ab_mean = _separable_gaussian_blur(torch.cat([a, b], dim=1), sigma=sig_sub * 0.65)
    if sub_scale < 1.0:
        ab_mean = F.interpolate(ab_mean, size=(H, W), mode="bilinear", align_corners=False)
    mean_a = ab_mean[:, 0:1]
    mean_b = ab_mean[:, 1:2]
    return (mean_a * lum + mean_b).clamp(0.0, 1.0)


def compute_texture_mask(lum: torch.Tensor, scale_factor: float = 1.0) -> torch.Tensor:
    """
    Auto-detects smooth gradients (sky, walls, skin, dark ambient backgrounds) vs. textured areas
    (fur, hair, rocks, fabric, foliage, architecture) per-pixel using local frequency energy.
    Returns a `0.0 -> 1.0` mask tensor `[B, 1, H, W]`.
    """
    lum_blur = _separable_gaussian_blur(lum, sigma=1.5 * scale_factor)
    local_dev = torch.abs(lum - lum_blur)
    _, _, H, W = local_dev.shape
    sig_tex = 6.0 * scale_factor
    if min(H, W) >= 512 and sig_tex >= 4.0:
        dev_sub = F.interpolate(local_dev, scale_factor=0.5, mode="bilinear", align_corners=False)
        energy_sub = _separable_gaussian_blur(dev_sub, sigma=sig_tex * 0.5)
        texture_energy = F.interpolate(energy_sub, size=(H, W), mode="bilinear", align_corners=False)
    else:
        texture_energy = _separable_gaussian_blur(local_dev, sigma=sig_tex)
    return torch.clamp((texture_energy - 0.006) / 0.032, 0.0, 1.0)


def _make_color_preset(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "exposure": 0.0,              # -1.0 to +1.0 EV (applied to L_base with scene-adaptive guard)
        "shadow_lift": 0.0,           # -1.0 (deepen ambient room shadows) to +1.0 (lift dark shadows)
        "midtone_gamma": 1.0,         # 0.50 (darker midtones) to 1.80 (brighter midtones)
        "highlight_recovery": 0.0,    # -0.50 (boost brights) to +1.0 (compress/recover highlights)
        "black_point": 0.0,           # -0.15 (soft shadow floor) to +0.15 (anchor deep blacks)
        "contrast_s_curve": 0.0,      # -0.50 to +1.00 (manual S-curve contrast on base illumination)
        "auto_adaptive_tonal": False, # Quantile dynamic-span auto-curve (1%-99% luminance)
        "clarity_micro_contrast": 0.0,# -0.50 (soften) to +1.50 (multi-scale tanh texture clarity)
        "emissive_glow_bloom": 0.0,   # 0.0 to 1.0 (soft bloom on glowing screens/lights/magic)
        "vibrance": 0.0,              # -1.0 to +1.50 (per-pixel smart vibrance protecting high-sat)
        "saturation": 0.0,            # -1.0 (monochrome) to +1.0 (global chroma boost)
        "temperature": 0.0,           # -1.0 (Cool Blue) to +1.0 (Warm Golden Amber)
        "tint": 0.0,                  # -1.0 (Green/Teal) to +1.0 (Magenta/Violet)
        "shadow_tint_r": 0.0,         # -1.0 to +1.0 split-tone R in shadows
        "shadow_tint_g": 0.0,         # -1.0 to +1.0 split-tone G in shadows
        "shadow_tint_b": 0.0,         # -1.0 to +1.0 split-tone B in shadows
        "highlight_tint_r": 0.0,      # -1.0 to +1.0 split-tone R in highlights
        "highlight_tint_g": 0.0,      # -1.0 to +1.0 split-tone G in highlights
        "highlight_tint_b": 0.0,      # -1.0 to +1.0 split-tone B in highlights
    }
    base.update(overrides)
    return base


COLOR_ENHANCER_PRESETS: Dict[str, Dict[str, Any]] = {
    "Auto-Adaptive Clarity & Vibrance (Color Enhancer Default)": {
        "description": (
            "Measures image dynamic span (1%-99% luminance quantiles), applies texture-masked "
            "multi-scale tanh micro-contrast (1.0x), adaptive tonal S-curve, and saturation-protected vibrance."
        ),
        "values": _make_color_preset(
            auto_adaptive_tonal=True,
            clarity_micro_contrast=1.00,
            vibrance=0.50,
        ),
    },
    "Counter FreeU Brightness (Restore Base Shadows)": {
        "description": (
            "Specifically calibrated to reverse FreeU V2's low-frequency ambient brightness lift. "
            "Uses Retinex base-illumination dimming to pull washed-out mid-shadows back down while preserving 100% of dark hair and dress detail."
        ),
        "values": _make_color_preset(
            exposure=-0.10,
            shadow_lift=-0.30,
            midtone_gamma=0.88,
            highlight_recovery=0.06,
            black_point=0.012,
            contrast_s_curve=0.18,
            clarity_micro_contrast=0.50,
            vibrance=0.28,
        ),
    },
    "Dark & Moody (Deep Shadows / Low-Key)": {
        "description": (
            "Deepens ambient room lighting and lower-midtone bounce for atmospheric low-key scenes while "
            "preserving 100% of surface detail in dark clothing, hair, and fur."
        ),
        "values": _make_color_preset(
            exposure=-0.15,
            shadow_lift=-0.38,
            midtone_gamma=0.84,
            highlight_recovery=0.04,
            black_point=0.016,
            contrast_s_curve=0.22,
            clarity_micro_contrast=0.60,
            emissive_glow_bloom=0.18,
            vibrance=0.25,
            shadow_tint_b=0.10,
        ),
    },
    "Midnight Sci-Fi / Neon Glow": {
        "description": (
            "Tailored for space interiors, hologram monitors, cyberpunk, and night magic. Dims ambient room walls, "
            "shifts shadows toward cosmic navy-blue, and adds soft emissive bloom to glowing screens and rim lights."
        ),
        "values": _make_color_preset(
            exposure=-0.12,
            shadow_lift=-0.34,
            midtone_gamma=0.86,
            highlight_recovery=-0.06,
            black_point=0.014,
            contrast_s_curve=0.24,
            clarity_micro_contrast=0.65,
            emissive_glow_bloom=0.40,
            vibrance=0.45,
            temperature=-0.12,
            shadow_tint_r=-0.10,
            shadow_tint_g=0.04,
            shadow_tint_b=0.22,
            highlight_tint_g=0.06,
            highlight_tint_b=0.14,
        ),
    },
    "Bright & Airy (High-Key / Soft Lift)": {
        "description": (
            "Opens up dark shadows and lifts midtone illumination for bright, airy scenes while anchoring the "
            "true black point so dark hair and outlines never turn into milky grey fog."
        ),
        "values": _make_color_preset(
            exposure=0.18,
            shadow_lift=0.38,
            midtone_gamma=1.15,
            highlight_recovery=0.26,
            black_point=0.0,
            contrast_s_curve=0.14,
            clarity_micro_contrast=0.40,
            emissive_glow_bloom=0.16,
            vibrance=0.38,
            temperature=0.06,
        ),
    },
    "Golden Hour / Warm Sunlight": {
        "description": (
            "Infuses warm golden-amber sunlight into highlights and midtones with rich contrast, soft sunset bloom, "
            "and subtle cool-violet shadow depth."
        ),
        "values": _make_color_preset(
            exposure=0.06,
            shadow_lift=0.12,
            midtone_gamma=1.04,
            highlight_recovery=0.14,
            contrast_s_curve=0.22,
            clarity_micro_contrast=0.50,
            emissive_glow_bloom=0.28,
            vibrance=0.45,
            temperature=0.32,
            tint=0.05,
            shadow_tint_r=0.04,
            shadow_tint_b=0.12,
            highlight_tint_r=0.26,
            highlight_tint_g=0.12,
            highlight_tint_b=-0.15,
        ),
    },
    "Cinematic Teal & Orange (Blockbuster)": {
        "description": (
            "Classic cinema color grade: cool teal-cyan shadows paired with warm amber skin/subject highlights, "
            "an S-curve contrast punch, and crisp micro-clarity."
        ),
        "values": _make_color_preset(
            exposure=-0.03,
            shadow_lift=-0.14,
            midtone_gamma=0.96,
            highlight_recovery=0.10,
            black_point=0.010,
            contrast_s_curve=0.26,
            clarity_micro_contrast=0.68,
            emissive_glow_bloom=0.14,
            vibrance=0.38,
            saturation=-0.04,
            shadow_tint_r=-0.20,
            shadow_tint_g=0.08,
            shadow_tint_b=0.22,
            highlight_tint_r=0.24,
            highlight_tint_g=0.08,
            highlight_tint_b=-0.16,
        ),
    },
    "Crisp Anime / Cel-Shade Pop": {
        "description": (
            "Designed for Illustrious/NoobAI/Anime and Hardline art: keeps flat cel fills 100% smooth while "
            "sharpening line contrast, deepening ink outlines, and boosting smart color vibrance."
        ),
        "values": _make_color_preset(
            exposure=0.0,
            shadow_lift=-0.10,
            midtone_gamma=0.98,
            highlight_recovery=0.08,
            black_point=0.012,
            contrast_s_curve=0.22,
            clarity_micro_contrast=0.42,
            emissive_glow_bloom=0.12,
            vibrance=0.62,
            saturation=0.08,
        ),
    },
    "Vibrant HDR & Micro-Texture": {
        "description": (
            "Maximum surface detail and dynamic range: combines strong multi-scale tanh clarity (1.25x) with "
            "shadow recovery, highlight protection, and rich vibrance for fur, armor, foliage, and architecture."
        ),
        "values": _make_color_preset(
            exposure=0.04,
            shadow_lift=0.24,
            midtone_gamma=1.03,
            highlight_recovery=0.32,
            contrast_s_curve=0.24,
            auto_adaptive_tonal=True,
            clarity_micro_contrast=1.25,
            vibrance=0.65,
            saturation=0.06,
        ),
    },
    "Gothic / Noir High-Contrast": {
        "description": (
            "Deep ink shadows, desaturated steely-cool midtones, and sharp silver rim highlights for dark fantasy "
            "and noir scenes — with full Retinex shadow-detail preservation so dark cloth and hair stay crisp."
        ),
        "values": _make_color_preset(
            exposure=-0.14,
            shadow_lift=-0.36,
            midtone_gamma=0.83,
            highlight_recovery=-0.06,
            black_point=0.018,
            contrast_s_curve=0.32,
            clarity_micro_contrast=0.85,
            vibrance=-0.18,
            saturation=-0.28,
            temperature=-0.16,
            shadow_tint_b=0.14,
        ),
    },
    "Cold Moonlight / Overcast": {
        "description": (
            "Cool silver-blue nocturnal lighting with subdued ambient midtones, crisp specular highlights, "
            "and subtle lunar glow."
        ),
        "values": _make_color_preset(
            exposure=-0.08,
            shadow_lift=-0.18,
            midtone_gamma=0.91,
            highlight_recovery=0.08,
            contrast_s_curve=0.18,
            clarity_micro_contrast=0.48,
            emissive_glow_bloom=0.20,
            vibrance=0.18,
            saturation=-0.08,
            temperature=-0.30,
            tint=-0.04,
            shadow_tint_b=0.18,
            highlight_tint_b=0.14,
        ),
    },
    "Soft Pastel / Dreamy Matte": {
        "description": (
            "Gently opens dark shadows with a clean filmic toe, softens harsh midtone contrast, and adds "
            "ethereal highlight bloom without washing the image into grey fog."
        ),
        "values": _make_color_preset(
            exposure=0.08,
            shadow_lift=0.26,
            midtone_gamma=1.08,
            highlight_recovery=0.22,
            black_point=-0.015,
            contrast_s_curve=-0.06,
            clarity_micro_contrast=0.10,
            emissive_glow_bloom=0.30,
            vibrance=0.32,
            saturation=-0.04,
            tint=0.06,
        ),
    },
    "Neutral / Custom Sliders Only": {
        "description": "Zero preset offsets so your manual sliders have 100% direct control.",
        "values": _make_color_preset(),
    },
    "Bypass (Unchanged)": {
        "description": "Passes the input image through 100% unchanged.",
        "values": _make_color_preset(),
    },
}

COLOR_PRESET_NAMES: List[str] = list(COLOR_ENHANCER_PRESETS.keys())

COLOR_COMPARISON_MODES: List[str] = [
    "Single (Fastest — Skip Preview Sheet)",
    "Side-by-Side (Before | After)",
    "All Lighting Presets XY Grid",
    "Single (Enhanced Image Only)",
]

COLOR_MATCH_METHODS: List[str] = [
    "Disabled (Off)",
    "hm-mvgd-hm",
    "hm-mkl-hm",
    "mvgd",
    "mkl",
    "hm",
    "reinhard",
]


def _compute_channel_cdfs(flat_3n: torch.Tensor, bins: int = 2048) -> List[torch.Tensor]:
    """Computes O(N) exact normalized CDF edge arrays `[bins + 1]` per RGB channel via `torch.histc` + `cumsum`."""
    device = flat_3n.device
    cdfs: List[torch.Tensor] = []
    for c in range(3):
        ch = flat_3n[c].clamp(0.0, 1.0)
        hist = torch.histc(ch, bins=bins, min=0.0, max=1.0)
        cdf = torch.cumsum(hist, dim=0)
        total = cdf[-1].clamp(min=1.0)
        cdf_edges = torch.empty(bins + 1, device=device, dtype=torch.float32)
        cdf_edges[0] = 0.0
        cdf_edges[1:] = cdf / total
        cdfs.append(cdf_edges)
    return cdfs


def _gpu_hist_match(
    src_flat: torch.Tensor,
    ref_flat: torch.Tensor,
    ref_cdfs: Optional[List[torch.Tensor]] = None,
) -> torch.Tensor:
    """
    O(N) GPU channel-wise cumulative histogram matching (`hm`) on `[3, N]` tensors using
    `torch.histc` + `cumsum` and a 2049-entry piecewise-linear inverse-CDF LUT (eliminates O(N log N)
    sorting and per-pixel binary search over millions of pixels).
    """
    bins = 2048
    src_cdfs = _compute_channel_cdfs(src_flat, bins=bins)
    r_cdfs = ref_cdfs if ref_cdfs is not None else _compute_channel_cdfs(ref_flat, bins=bins)
    out = torch.empty_like(src_flat)

    for c in range(3):
        s_cdf = src_cdfs[c]
        r_cdf = r_cdfs[c]
        r_idx_left = torch.searchsorted(r_cdf, s_cdf, right=False)
        r_idx_right = torch.searchsorted(r_cdf, s_cdf, right=True)
        r_idx = torch.where(s_cdf <= 1e-7, r_idx_right, r_idx_left).clamp(1, bins)
        c0 = r_cdf[r_idx - 1]
        c1 = r_cdf[r_idx]
        w = ((s_cdf - c0) / (c1 - c0).clamp(min=1e-7)).clamp(0.0, 1.0)
        lut = ((r_idx - 1).float() + w) / float(bins)

        s_c = src_flat[c].clamp(0.0, 1.0)
        pos = (s_c * float(bins)).clamp(0.0, float(bins) - 1e-4)
        lo = pos.long()
        frac = pos - lo.float()
        out[c] = lut[lo] + frac * (lut[lo + 1] - lut[lo])
    return out


def _gpu_mkl_or_mvgd_transfer(
    src_flat: torch.Tensor,
    ref_flat: torch.Tensor,
    ref_stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """
    GPU float32 Monge-Kantorovich / Multi-Variate Gaussian Distribution (`mkl` / `mvgd`)
    3x3 color covariance transfer on `[3, N]` tensors. Performs the tiny 3x3 `eigh` decompositions
    on CPU float64 to eliminate cuSOLVER GPU launch/sync overhead while improving numerical accuracy.
    """
    device = src_flat.device
    mu_s = src_flat.mean(dim=1, keepdim=True)
    s_centered = src_flat - mu_s
    cov_s_cpu = ((s_centered @ s_centered.T) / max(1, src_flat.shape[1] - 1)).detach().to(
        device="cpu", dtype=torch.float64
    )

    if ref_stats is not None:
        mu_r, cov_r_cpu = ref_stats
    else:
        mu_r = ref_flat.mean(dim=1, keepdim=True)
        r_centered = ref_flat - mu_r
        cov_r_cpu = ((r_centered @ r_centered.T) / max(1, ref_flat.shape[1] - 1)).detach().to(
            device="cpu", dtype=torch.float64
        )

    eig_val_s, eig_vec_s = torch.linalg.eigh(cov_s_cpu)
    eig_val_s = eig_val_s.clamp(min=1e-7)
    val_s = torch.diag(torch.sqrt(eig_val_s))
    inv_s = torch.diag(1.0 / torch.sqrt(eig_val_s))

    mat_c = val_s @ eig_vec_s.T @ cov_r_cpu @ eig_vec_s @ val_s
    eig_val_c, eig_vec_c = torch.linalg.eigh(mat_c)
    eig_val_c = eig_val_c.clamp(min=0.0)
    val_c = torch.diag(torch.sqrt(eig_val_c))

    transfer_mat_cpu = eig_vec_s @ inv_s @ eig_vec_c @ val_c @ eig_vec_c.T @ inv_s @ eig_vec_s.T
    transfer_mat = transfer_mat_cpu.to(device=device, dtype=torch.float32)
    return (transfer_mat @ s_centered + mu_r).clamp(0.0, 1.0)


def _gpu_reinhard_transfer(src_flat: torch.Tensor, ref_flat: torch.Tensor) -> torch.Tensor:
    """
    GPU float32 Reinhard et al. logarithmic LMS -> Ruderman l-alpha-beta color transfer on `[3, N]` tensors.
    """
    device = src_flat.device
    lms_mat = torch.tensor(
        [[0.3811, 0.5783, 0.0402], [0.1967, 0.7244, 0.0782], [0.0241, 0.1288, 0.8444]],
        dtype=torch.float32,
        device=device,
    )
    lms_inv = torch.tensor(
        [[4.4679, -3.5873, 0.1193], [-1.2186, 2.3809, -0.1624], [0.0497, -0.2439, 1.2045]],
        dtype=torch.float32,
        device=device,
    )
    b_mat = torch.diag(torch.tensor([1.0 / math.sqrt(3.0), 1.0 / math.sqrt(6.0), 1.0 / math.sqrt(2.0)], device=device))
    c_mat = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, -2.0], [1.0, -1.0, 0.0]], dtype=torch.float32, device=device)
    bc = b_mat @ c_mat
    cb_inv = c_mat.T @ b_mat

    eps = 1.0 / 255.0
    s_safe = src_flat.clamp(min=eps)
    r_safe = ref_flat.clamp(min=eps)

    lab_s = bc @ torch.log10((lms_mat @ s_safe).clamp(min=1e-6))
    lab_r = bc @ torch.log10((lms_mat @ r_safe).clamp(min=1e-6))

    mu_s = lab_s.mean(dim=1, keepdim=True)
    std_s = lab_s.std(dim=1, keepdim=True).clamp(min=1e-6)
    mu_r = lab_r.mean(dim=1, keepdim=True)
    std_r = lab_r.std(dim=1, keepdim=True)

    res_lab = (lab_s - mu_s) * (std_r / std_s) + mu_r
    lms_res = torch.pow(10.0, cb_inv @ res_lab)
    return (lms_inv @ lms_res).clamp(0.0, 1.0)


def apply_reference_color_match(
    images: torch.Tensor,
    reference_image: Optional[torch.Tensor],
    method: str = "hm-mvgd-hm",
    strength: float = 1.0,
    keep_on_device: bool = False,
) -> torch.Tensor:
    """
    Matches the color palette and gamma distribution of `images` (e.g. after Ultimate SD Upscale)
    to `reference_image` (e.g. the 1MP base KSampler image) BEFORE applying the lighting/clarity grade.
    - Supports all 6 KJNodes / `color-matcher` methods: `hm-mvgd-hm`, `hm-mkl-hm`, `mvgd`, `mkl`, `hm`, `reinhard`.
    - Caches reference CDFs and covariance stats across batch frames and across both `hm` stages of `hm-mvgd-hm`.
    - When `keep_on_device=True`, keeps the returned tensor on the active GPU to eliminate a GPU->CPU->GPU
      round-trip when immediately followed by `apply_color_and_lighting_grade`.
    """
    if (
        reference_image is None
        or images is None
        or images.numel() == 0
        or reference_image.numel() == 0
    ):
        return images

    m = str(method or "Disabled (Off)").strip().lower()
    str_val = float(max(0.0, min(1.0, strength)))
    if m.startswith("disabled") or m.startswith("off") or str_val <= 1e-4:
        return images

    orig_dtype = images.dtype
    orig_device = images.device
    device = _get_processing_device(orig_device)
    out_device = device if keep_on_device else orig_device

    squeeze_b = False
    if images.ndim == 3:
        images = images.unsqueeze(0)
        squeeze_b = True
    if reference_image.ndim == 3:
        reference_image = reference_image.unsqueeze(0)

    B, H, W, C = images.shape
    ref_B = reference_image.shape[0]
    out_frames: List[torch.Tensor] = []

    is_reinhard = m.startswith("reinhard")
    needs_cdfs = (m == "hm") or (not is_reinhard and m not in ("mkl", "mvgd"))
    needs_cov = (m in ("mkl", "mvgd")) or (not is_reinhard and m != "hm")
    cached_ref_idx: int = -1
    cached_r_flat: Optional[torch.Tensor] = None
    cached_ref_cdfs: Optional[List[torch.Tensor]] = None
    cached_ref_stats: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    with torch.inference_mode():
        for b in range(B):
            src_rgb = images[b, ..., :3].to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
            ref_idx = min(b, ref_B - 1)
            if ref_idx != cached_ref_idx or cached_r_flat is None:
                ref_rgb = reference_image[ref_idx, ..., :3].to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
                cached_r_flat = ref_rgb.reshape(-1, 3).T.contiguous()
                del ref_rgb
                cached_ref_cdfs = _compute_channel_cdfs(cached_r_flat) if needs_cdfs else None
                if needs_cov:
                    mu_r = cached_r_flat.mean(dim=1, keepdim=True)
                    r_centered = cached_r_flat - mu_r
                    cov_r_cpu = ((r_centered @ r_centered.T) / max(1, cached_r_flat.shape[1] - 1)).detach().to(
                        device="cpu", dtype=torch.float64
                    )
                    del r_centered
                    cached_ref_stats = (mu_r, cov_r_cpu)
                else:
                    cached_ref_stats = None
                cached_ref_idx = ref_idx

            s_flat = src_rgb.reshape(-1, 3).T.contiguous()
            r_flat = cached_r_flat

            if m == "hm":
                matched_flat = _gpu_hist_match(s_flat, r_flat, ref_cdfs=cached_ref_cdfs)
            elif is_reinhard:
                matched_flat = _gpu_reinhard_transfer(s_flat, r_flat)
            elif m in ("mkl", "mvgd"):
                matched_flat = _gpu_mkl_or_mvgd_transfer(s_flat, r_flat, ref_stats=cached_ref_stats)
            else:
                # Default 'hm-mvgd-hm' / 'hm-mkl-hm': 3-stage Histogram -> Covariance -> Histogram transfer
                s1 = _gpu_hist_match(s_flat, r_flat, ref_cdfs=cached_ref_cdfs)
                s2 = _gpu_mkl_or_mvgd_transfer(s1, r_flat, ref_stats=cached_ref_stats)
                del s1
                matched_flat = _gpu_hist_match(s2, r_flat, ref_cdfs=cached_ref_cdfs)
                del s2
            del s_flat

            matched_rgb = matched_flat.T.reshape(H, W, 3).clamp_(0.0, 1.0)
            del matched_flat
            if str_val < 0.9999:
                matched_rgb = (src_rgb + str_val * (matched_rgb - src_rgb)).clamp_(0.0, 1.0)
            del src_rgb

            matched_out = matched_rgb.to(device=out_device, dtype=orig_dtype)
            del matched_rgb
            if C == 4:
                matched_full = torch.cat(
                    [matched_out, images[b, ..., 3:4].to(device=out_device, dtype=orig_dtype)], dim=-1
                )
            else:
                matched_full = matched_out
            out_frames.append(matched_full.unsqueeze(0))

    res = out_frames[0] if len(out_frames) == 1 else torch.cat(out_frames, dim=0)
    if squeeze_b:
        res = res.squeeze(0)
    return res


def _apply_color_grade_chunk(
    images: torch.Tensor,
    params: Dict[str, Any],
    strength: float,
    device: torch.device,
    out_device: torch.device,
    orig_dtype: torch.dtype,
) -> torch.Tensor:
    has_alpha = images.shape[-1] == 4
    rgb = images[..., :3].to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    alpha = images[..., 3:4] if has_alpha else None

    t_img = rgb.permute(0, 3, 1, 2).contiguous()
    del rgb
    B, _, H, W = t_img.shape
    scale_factor = max(0.5, min(3.0, math.sqrt(float(H * W) / (1024.0 * 1024.0))))

    exposure = float(params.get("exposure", 0.0))
    shadow_lift = float(params.get("shadow_lift", 0.0))
    midtone_gamma = float(params.get("midtone_gamma", 1.0))
    highlight_recovery = float(params.get("highlight_recovery", 0.0))
    black_point = float(params.get("black_point", 0.0))
    contrast_s_curve = float(params.get("contrast_s_curve", 0.0))
    auto_adaptive_tonal = bool(params.get("auto_adaptive_tonal", False))
    clarity = float(params.get("clarity_micro_contrast", 0.0))
    bloom = float(params.get("emissive_glow_bloom", 0.0))
    vibrance = float(params.get("vibrance", 0.0))
    saturation = float(params.get("saturation", 0.0))
    temperature = float(params.get("temperature", 0.0))
    tint = float(params.get("tint", 0.0))

    sh_r = float(params.get("shadow_tint_r", 0.0))
    sh_g = float(params.get("shadow_tint_g", 0.0))
    sh_b = float(params.get("shadow_tint_b", 0.0))
    hi_r = float(params.get("highlight_tint_r", 0.0))
    hi_g = float(params.get("highlight_tint_g", 0.0))
    hi_b = float(params.get("highlight_tint_b", 0.0))

    # Rec.709 perceptual luma weights (accurate for sRGB / HD digital art)
    lum_weights = torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    t_work = t_img

    # -------------------------------------------------------------------------
    # 1. Measure Scene Quantiles (`p2`, `p50`, `p98`) in 1 fused quantile call
    #    with odd-stride (`step |= 1`) anti-aliasing
    # -------------------------------------------------------------------------
    lum = (t_work * lum_weights).sum(dim=1, keepdim=True)
    flat_lum = lum.reshape(B, -1)
    step = max(1, flat_lum.shape[1] // 65536) | 1
    sampled_lum = flat_lum[:, ::step]
    q_probs = torch.tensor([0.02, 0.50, 0.98], dtype=torch.float32, device=device)
    qs = torch.quantile(sampled_lum, q_probs, dim=1)
    p2 = qs[0].view(B, 1, 1, 1)
    p50 = qs[1].view(B, 1, 1, 1)
    p98 = qs[2].view(B, 1, 1, 1)

    dark_scene_guard = ((p50 - 0.06) / 0.26).clamp(0.32, 1.0)

    # -------------------------------------------------------------------------
    # 2. Gated Edge-Preserving Retinex Decomposition (`L_base` + `D_surface`)
    # -------------------------------------------------------------------------
    needs_base_decomp = (
        abs(exposure) > 1e-4
        or abs(shadow_lift) > 1e-4
        or abs(midtone_gamma - 1.0) > 1e-4
        or abs(black_point) > 1e-4
        or abs(highlight_recovery) > 1e-4
        or abs(contrast_s_curve) > 1e-4
        or auto_adaptive_tonal
    )

    if needs_base_decomp:
        lum_base = _edge_preserving_guided_base(lum, sigma_spatial=12.0 * scale_factor, eps=0.004)
        detail_surface = lum - lum_base
        base_mod = lum_base

        # 2a. Scene-Adaptive Exposure on Base Illumination (with Rational Soft-Knee Toe & Shoulder)
        if abs(exposure) > 1e-4:
            eff_exp = exposure * dark_scene_guard if exposure < 0.0 else exposure
            ev_gain = torch.pow(torch.tensor(2.0, device=device, dtype=torch.float32), eff_exp * 0.65)
            base_mod = (base_mod * ev_gain) / (1.0 + base_mod * (ev_gain - 1.0) * 0.45).clamp(min=0.25)
            base_mod = base_mod.clamp(0.0, 1.0)

        # 2b. Shadow Deepening / Lifting on Base Illumination (Strictly Anchored Above True Black)
        if abs(shadow_lift) > 1e-4:
            if shadow_lift < 0.0:
                eff_sh = shadow_lift * dark_scene_guard
                ambient_zone = (
                    ((base_mod - p2 * 0.5).clamp(min=0.0) * 5.5).clamp(0.0, 1.0)
                    * torch.pow((1.0 - base_mod).clamp(0.0, 1.0), 1.65)
                )
                darken_mult = (1.0 + eff_sh * 0.68 * ambient_zone).clamp(0.42, 1.0)
                base_mod = (base_mod * darken_mult).clamp(0.0, 1.0)
            else:
                toe_anchor = ((base_mod - p2 * 0.65).clamp(min=0.0) / (0.04 + base_mod)).clamp(0.15, 1.0)
                lift_zone = torch.pow((1.0 - base_mod).clamp(0.0, 1.0), 1.85) * toe_anchor
                base_mod = (base_mod + shadow_lift * 0.42 * lift_zone).clamp(0.0, 1.0)

        # 2c. Midtone Gamma on Base Illumination (Protected in deep shadows `L < 0.12`)
        if abs(midtone_gamma - 1.0) > 1e-4:
            raw_exp = 1.0 / max(0.45, min(2.20, midtone_gamma))
            if raw_exp > 1.0:
                shadow_shield = ((base_mod - 0.04) / 0.18).clamp(0.25, 1.0)
                eff_gamma_exp = 1.0 + (raw_exp - 1.0) * dark_scene_guard * shadow_shield
            else:
                black_anchor = ((base_mod - p2 * 0.5) / 0.10).clamp(0.20, 1.0)
                eff_gamma_exp = 1.0 + (raw_exp - 1.0) * black_anchor
            base_mod = torch.pow(base_mod.clamp(min=1e-6), eff_gamma_exp).clamp(0.0, 1.0)

        # 2d. Black Point Toe Adjustment (Soft-knee rather than hard linear subtraction)
        if abs(black_point) > 1e-4:
            if black_point > 0.0:
                bp = min(0.08, black_point) * dark_scene_guard
                toe_curve = base_mod * (1.0 - bp * 2.2 * torch.exp(-base_mod * 7.0))
                base_mod = toe_curve.clamp(0.0, 1.0)
            else:
                lift_bp = min(0.045, -black_point * 0.55)
                base_mod = (base_mod + lift_bp * torch.pow(1.0 - base_mod, 2.4)).clamp(0.0, 1.0)

        # 2e. Highlight Recovery / Specular Boost on Base Illumination
        if abs(highlight_recovery) > 1e-4:
            hi_mask = torch.pow(base_mod.clamp(0.0, 1.0), 2.0)
            base_mod = (base_mod - highlight_recovery * 0.26 * hi_mask * (1.0 - base_mod * 0.45)).clamp(0.0, 1.0)

        # 2f. Auto-Adaptive & Manual Tonal S-Curve on Base Illumination
        if auto_adaptive_tonal:
            dynamic_span = (p98 - p2).clamp(min=0.10)
            auto_weight = ((0.92 - dynamic_span) / 0.22).clamp(0.18, 0.58)
            lum_curved = base_mod - 0.045 * torch.sin(2.0 * math.pi * base_mod)
            base_mod = (auto_weight * lum_curved + (1.0 - auto_weight) * base_mod).clamp(0.0, 1.0)

        if abs(contrast_s_curve) > 1e-4:
            s_amp = 0.058 * contrast_s_curve
            sin_wave = torch.sin(2.0 * math.pi * base_mod)
            shadow_s_guard = torch.where(
                base_mod < 0.45, dark_scene_guard * ((base_mod / 0.25).clamp(0.35, 1.0)), torch.ones_like(base_mod)
            )
            base_mod = (base_mod - s_amp * sin_wave * shadow_s_guard).clamp(0.0, 1.0)

        # ---------------------------------------------------------------------
        # 3. Re-Inject 100%+ Surface Detail (`D_surface`)
        # ---------------------------------------------------------------------
        shadow_detail_boost = 1.0 + 0.18 * (1.0 - base_mod) * (1.0 if (exposure < 0.0 or shadow_lift < 0.0) else 0.0)
        lum_enhanced = (base_mod + detail_surface * shadow_detail_boost).clamp(0.0, 1.0)
    else:
        lum_enhanced = lum

    if abs(clarity) > 1e-4:
        tex_mask = compute_texture_mask(lum, scale_factor=scale_factor)
        lum_fine_blur = _separable_gaussian_blur(lum, sigma=0.9 * scale_factor)
        lum_med_blur = _separable_gaussian_blur(lum, sigma=3.8 * scale_factor)

        detail_fine = lum - lum_fine_blur
        detail_med = lum_fine_blur - lum_med_blur

        detail_fine_boost = 0.032 * torch.tanh(detail_fine / 0.032) * (0.46 * clarity)
        detail_med_boost = 0.055 * torch.tanh(detail_med / 0.055) * (0.26 * clarity)

        sky_protect = (0.30 + 0.70 * tex_mask) if clarity > 0.0 else 1.0
        lum_enhanced = (lum_enhanced + sky_protect * (detail_fine_boost + detail_med_boost)).clamp(0.0, 1.0)

    # -------------------------------------------------------------------------
    # 4. Chromaticity-Preserving RGB Reconstruction + Highlight Roll-Off
    # -------------------------------------------------------------------------
    if needs_base_decomp or abs(clarity) > 1e-4:
        ratio = (lum_enhanced + 0.015) / (lum + 0.015)
        rgb_ratio = t_work * ratio
        rgb_delta = t_work + (lum_enhanced - lum)
        ratio_blend = ((lum - 0.02) / 0.14).clamp(0.15, 0.92)
        t_raw = ratio_blend * rgb_ratio + (1.0 - ratio_blend) * rgb_delta
        # Chroma-preserving highlight roll-off: when any RGB channel pushes > 1.0, smoothly
        # desaturate excess energy toward `lum_enhanced` instead of hard-clipping hue!
        max_ch = t_raw.max(dim=1, keepdim=True).values
        over = (max_ch - 1.0).clamp(min=0.0)
        denom = (max_ch - lum_enhanced).clamp(min=1e-4)
        desat_t = (over / denom).clamp(0.0, 1.0)
        t_out = torch.where(max_ch > 1.0, lum_enhanced + (t_raw - lum_enhanced) * (1.0 - desat_t), t_raw).clamp(0.0, 1.0)
    else:
        t_out = t_work.clone()

    # -------------------------------------------------------------------------
    # 5. Temperature, Tint & Shadow/Highlight Split-Toning
    # -------------------------------------------------------------------------
    lum_cur = (t_out * lum_weights).sum(dim=1, keepdim=True)

    if abs(temperature) > 1e-4 or abs(tint) > 1e-4:
        wb_mask = (4.0 * lum_cur * (1.0 - lum_cur) + 0.20 * (lum_cur * 5.0).clamp(0.0, 1.0)).clamp(0.0, 1.0)
        r_shift = (temperature * 0.058 + tint * 0.022) * wb_mask
        g_shift = (-tint * 0.040) * wb_mask
        b_shift = (-temperature * 0.058 + tint * 0.022) * wb_mask
        wb_delta = torch.cat([r_shift, g_shift, b_shift], dim=1)
        t_out = (t_out + wb_delta).clamp(0.0, 1.0)

    has_split_tone = (
        abs(sh_r) > 1e-4 or abs(sh_g) > 1e-4 or abs(sh_b) > 1e-4
        or abs(hi_r) > 1e-4 or abs(hi_g) > 1e-4 or abs(hi_b) > 1e-4
    )
    if has_split_tone:
        lum_cur = (t_out * lum_weights).sum(dim=1, keepdim=True)
        sh_mask = ((lum_cur - p2 * 0.5).clamp(min=0.0) * 5.0).clamp(0.0, 1.0) * torch.pow((1.0 - lum_cur).clamp(0.0, 1.0), 2.2)
        hi_mask = torch.pow(lum_cur.clamp(0.0, 1.0), 1.8) * (1.0 - torch.pow(lum_cur.clamp(0.0, 1.0), 6.0))
        sh_vec = torch.tensor([sh_r, sh_g, sh_b], dtype=torch.float32, device=device).view(1, 3, 1, 1) * 0.11
        hi_vec = torch.tensor([hi_r, hi_g, hi_b], dtype=torch.float32, device=device).view(1, 3, 1, 1) * 0.12
        t_out = (t_out + sh_mask * sh_vec + hi_mask * hi_vec).clamp(0.0, 1.0)

    # -------------------------------------------------------------------------
    # 6. Per-Pixel Smart Vibrance (with Shadow, Highlight & Skin Guards) + Saturation
    # -------------------------------------------------------------------------
    if abs(vibrance) > 1e-4 or abs(saturation) > 1e-4:
        lum_out = (t_out * lum_weights).sum(dim=1, keepdim=True)
        chroma = t_out - lum_out
        sat = torch.sqrt((chroma * chroma).sum(dim=1, keepdim=True) + 1e-6)
        shadow_sat_guard = ((lum_out - 0.015) / 0.06).clamp(0.25, 1.0)
        highlight_sat_guard = ((1.0 - lum_out) / 0.22).clamp(0.25, 1.0)
        tone_guard = shadow_sat_guard * highlight_sat_guard
        if vibrance > 0.0:
            # Soft warm skin-tone protection (`R > G > B` in natural midtones) to avoid orange portraits
            r_c, g_c, b_c = t_out[:, 0:1], t_out[:, 1:2], t_out[:, 2:3]
            skin_rg = ((r_c - g_c) / 0.10).clamp(0.0, 1.0)
            skin_gb = ((g_c - b_c) / 0.10).clamp(0.0, 1.0)
            skin_lum = (4.0 * lum_out * (1.0 - lum_out)).clamp(0.0, 1.0)
            skin_sat = (1.0 - ((sat - 0.55) / 0.35).clamp(0.0, 1.0))
            skin_guard = 1.0 - 0.45 * (skin_rg * skin_gb * skin_lum * skin_sat)
            tone_guard = tone_guard * skin_guard
        vib_gain = 1.0 + (0.20 * vibrance * tone_guard) * (1.0 - (sat * 1.75).clamp(0.0, 1.0))
        sat_gain = max(0.0, 1.0 + saturation)
        total_chroma_gain = (vib_gain * sat_gain).clamp(min=0.0)
        t_out = (lum_out + chroma * total_chroma_gain).clamp(0.0, 1.0)

    # -------------------------------------------------------------------------
    # 7. Linear-Light Emissive Glow / Soft Bloom (Hologram Screens, Neon, Rim Lights)
    # -------------------------------------------------------------------------
    if bloom > 1e-4:
        lum_b = (t_out * lum_weights).sum(dim=1, keepdim=True)
        max_c = t_out.max(dim=1, keepdim=True).values
        emissive_energy = (0.55 * lum_b + 0.45 * max_c)
        thresh = torch.clamp(p98 * 0.72, 0.48, 0.72)
        bright_pass = ((emissive_energy - thresh) / (1.0 - thresh + 1e-4)).clamp(0.0, 1.0)
        t_lin = torch.pow(t_out.clamp(0.0, 1.0), 2.2)
        emissive_lin = t_lin * (bright_pass * bright_pass)
        if min(H, W) >= 512:
            emissive_sub = F.interpolate(emissive_lin, scale_factor=0.5, mode="area")
            glow_mid_sub = _separable_gaussian_blur(emissive_sub, sigma=2.75 * scale_factor)
            glow_wide_sub = _separable_gaussian_blur(emissive_sub, sigma=8.0 * scale_factor)
            glow_sub = (0.55 * glow_mid_sub + 0.45 * glow_wide_sub) * (bloom * 0.65)
            glow_lin = F.interpolate(glow_sub, size=(H, W), mode="bilinear", align_corners=False)
        else:
            glow_mid = _separable_gaussian_blur(emissive_lin, sigma=5.5 * scale_factor)
            glow_wide = _separable_gaussian_blur(emissive_lin, sigma=16.0 * scale_factor)
            glow_lin = (0.55 * glow_mid + 0.45 * glow_wide) * (bloom * 0.65)
        # Linear-light additive halation with smooth asymptotic shoulder -> back to sRGB
        lin_out = (1.0 - (1.0 - t_lin) * torch.exp(-glow_lin.clamp(min=0.0) * 1.45)).clamp(0.0, 1.0)
        t_out = torch.pow(lin_out.clamp(min=1e-7), 1.0 / 2.2).clamp(0.0, 1.0)

    # -------------------------------------------------------------------------
    # 8. Blend with Original by `effect_strength`
    # -------------------------------------------------------------------------
    if abs(strength - 1.0) > 1e-4:
        t_out = (t_img + strength * (t_out - t_img)).clamp(0.0, 1.0)

    out_rgb = t_out.permute(0, 2, 3, 1).to(device=out_device, dtype=orig_dtype).contiguous()
    if has_alpha and alpha is not None:
        return torch.cat([out_rgb, alpha.to(device=out_device, dtype=orig_dtype)], dim=-1)
    return out_rgb


def apply_color_and_lighting_grade(
    images: torch.Tensor,
    params: Dict[str, Any],
    effect_strength: float = 1.0,
    output_device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Applies the GPU Edge-Preserving Retinex Color, Lighting & Clarity pipeline to a ComfyUI `IMAGE`
    batch `[B, H, W, C]` in `float32` `[0.0, 1.0]` RGB space, with automatic frame chunking on
    high-res 4K batches (`B > 1`) to keep peak GPU VRAM bounded.
    """
    if images is None or images.numel() == 0:
        return images

    strength = float(max(0.0, min(2.0, effect_strength)))
    out_dev = output_device if output_device is not None else images.device
    if strength <= 1e-4:
        return images.clamp(0.0, 1.0).to(device=out_dev)

    orig_dtype = images.dtype
    device = _get_processing_device(images.device)

    squeeze_batch = False
    if images.ndim == 3:
        images = images.unsqueeze(0)
        squeeze_batch = True

    B, H, W, _ = images.shape
    pixels_per_frame = int(H) * int(W)
    if B > 1 and pixels_per_frame >= 2560 * 1440:
        chunk_sz = 1 if pixels_per_frame >= 3000 * 1800 else 2
    else:
        chunk_sz = B

    with torch.inference_mode():
        if chunk_sz >= B:
            out_full = _apply_color_grade_chunk(images, params, strength, device, out_dev, orig_dtype)
        else:
            chunks = [
                _apply_color_grade_chunk(images[i : i + chunk_sz], params, strength, device, out_dev, orig_dtype)
                for i in range(0, B, chunk_sz)
            ]
            out_full = torch.cat(chunks, dim=0)

    if squeeze_batch:
        out_full = out_full.squeeze(0)

    return out_full


def _load_label_font(size: int) -> Any:
    for candidate in ("segoeui.ttf", "arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_color_comparison_sheet(
    orig_image: torch.Tensor,
    enhanced_image: torch.Tensor,
    preset_name: str,
    params: Dict[str, Any],
    effect_strength: float = 1.0,
    comparison_mode: str = "Single (Fastest — Skip Preview Sheet)",
    grid_cell_scale: float = 0.45,
    grid_source: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Renders either:
    - `Side-by-Side (Before | After)`: 2-column labeled comparison of Original vs. Graded
    - `All Lighting Presets XY Grid`: Labeled contact sheet of Original + all curated presets graded on `grid_source` (post-Color-Match)
    - `Single (Fastest — Skip Preview Sheet)` / `Single (Enhanced Image Only)`: Returns `enhanced_image` directly
    """
    mode = str(comparison_mode or "Single (Fastest — Skip Preview Sheet)")
    if mode.startswith("Single"):
        return enhanced_image

    device = _get_processing_device(orig_image.device)
    first_orig = orig_image[0:1, ..., :3].detach().to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    raw_h, raw_w = int(first_orig.shape[1]), int(first_orig.shape[2])

    cells: List[Tuple[str, str, torch.Tensor]] = []
    if "All Lighting Presets" in mode:
        cols = 4
        scale = float(max(0.20, min(1.0, grid_cell_scale)))
        cell_w = max(220, int(round(raw_w * scale)))
        cell_h = max(220, int(round(raw_h * scale)))

        src_for_grid = (
            grid_source[0:1, ..., :3].detach().to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
            if grid_source is not None
            else first_orig
        )

        # Downsample once on GPU to `(cell_h, cell_w)` before running the 12 preview presets!
        if (raw_h, raw_w) != (cell_h, cell_w):
            orig_cell_t = F.interpolate(
                first_orig.permute(0, 3, 1, 2),
                size=(cell_h, cell_w),
                mode="area" if cell_w < raw_w else "bilinear",
            ).permute(0, 2, 3, 1).contiguous()
            if grid_source is not None and grid_source is not orig_image:
                grid_cell_t = F.interpolate(
                    src_for_grid.permute(0, 3, 1, 2),
                    size=(cell_h, cell_w),
                    mode="area" if cell_w < raw_w else "bilinear",
                ).permute(0, 2, 3, 1).contiguous()
            else:
                grid_cell_t = orig_cell_t
        else:
            orig_cell_t = first_orig
            grid_cell_t = src_for_grid

        cells.append(("Original (Unchanged)", "Baseline Input Image", orig_cell_t))
        for p_name, p_entry in COLOR_ENHANCER_PRESETS.items():
            if p_name in ("Neutral / Custom Sliders Only", "Bypass (Unchanged)"):
                continue
            p_vals = dict(p_entry["values"])
            graded_t = apply_color_and_lighting_grade(
                grid_cell_t, p_vals, effect_strength=effect_strength, output_device=device
            )
            sub_parts = [
                f"ev={p_vals['exposure']:+.2f}",
                f"sh={p_vals['shadow_lift']:+.2f}",
                f"clar={p_vals['clarity_micro_contrast']:+.2f}",
                f"vib={p_vals['vibrance']:+.2f}",
            ]
            if abs(p_vals.get("emissive_glow_bloom", 0.0)) > 1e-3:
                sub_parts.append(f"glow={p_vals['emissive_glow_bloom']:.2f}")
            cells.append((p_name, " | ".join(sub_parts), graded_t))
    else:
        cols = 2
        scale = 1.0 if raw_w <= 1600 else 0.65
        cell_w = max(220, int(round(raw_w * scale)))
        cell_h = max(220, int(round(raw_h * scale)))
        first_enh = enhanced_image[0:1, ..., :3].detach().to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

        if (raw_h, raw_w) != (cell_h, cell_w):
            pair_bchw = torch.cat([first_orig.permute(0, 3, 1, 2), first_enh.permute(0, 3, 1, 2)], dim=0)
            pair_resized = F.interpolate(
                pair_bchw,
                size=(cell_h, cell_w),
                mode="area" if cell_w < raw_w else "bilinear",
            ).permute(0, 2, 3, 1).contiguous()
            orig_cell_t = pair_resized[0:1]
            enh_cell_t = pair_resized[1:2]
        else:
            orig_cell_t = first_orig
            enh_cell_t = first_enh

        sub_summary = (
            f"str={effect_strength:.2f} | ev={float(params.get('exposure', 0.0)):+.2f} | "
            f"sh={float(params.get('shadow_lift', 0.0)):+.2f} | "
            f"clar={float(params.get('clarity_micro_contrast', 0.0)):+.2f} | "
            f"vib={float(params.get('vibrance', 0.0)):+.2f}"
        )
        cells.append(("Before (Original Input)", "Unmodified Reference", orig_cell_t))
        cells.append((f"After: {preset_name}", sub_summary, enh_cell_t))

    n_cells = len(cells)
    rows = (n_cells + cols - 1) // cols

    pad = 14
    header_h = max(48, int(round(cell_h * 0.11)))
    total_w = cols * cell_w + (cols + 1) * pad
    total_h = rows * (cell_h + header_h) + (rows + 1) * pad

    sheet = Image.new("RGB", (total_w, total_h), (15, 18, 24))
    draw = ImageDraw.Draw(sheet)

    title_font = _load_label_font(max(13, int(round(header_h * 0.34))))
    sub_font = _load_label_font(max(11, int(round(header_h * 0.25))))

    # Batch-transfer all cell images from GPU to uint8 CPU numpy in a single copy
    batch_cells_u8 = (
        (torch.cat([c[2] for c in cells], dim=0) * 255.0 + 0.5)
        .clamp(0.0, 255.0)
        .to(dtype=torch.uint8, device="cpu")
        .numpy()
    )

    for idx, (title, subtitle, _) in enumerate(cells):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + header_h + pad)

        draw.rectangle([x0, y0, x0 + cell_w, y0 + header_h], fill=(26, 31, 42), outline=(56, 68, 92), width=1)
        max_title_chars = max(18, int((cell_w - 20) / max(6.0, header_h * 0.19)))
        max_sub_chars = max(24, int((cell_w - 20) / max(5.0, header_h * 0.14)))
        t_txt = title if len(title) <= max_title_chars else (title[: max_title_chars - 1] + "…")
        s_txt = subtitle if len(subtitle) <= max_sub_chars else (subtitle[: max_sub_chars - 1] + "…")
        draw.text((x0 + 10, y0 + 5), t_txt, fill=(110, 215, 255), font=title_font)
        draw.text((x0 + 10, y0 + int(header_h * 0.54)), s_txt, fill=(175, 186, 205), font=sub_font)

        pil_cell = Image.fromarray(batch_cells_u8[idx])
        if pil_cell.size != (cell_w, cell_h):
            pil_cell = pil_cell.resize((cell_w, cell_h), Image.Resampling.BILINEAR)
        sheet.paste(pil_cell, (x0, y0 + header_h))
        draw.rectangle([x0, y0 + header_h, x0 + cell_w, y0 + header_h + cell_h], outline=(56, 68, 92), width=1)

    sheet_np = np.asarray(sheet, dtype=np.float32) / 255.0
    return torch.from_numpy(sheet_np).unsqueeze(0)


try:
    from ..nodes.smart_loader_node import register_unload_cleanup_callback as _register_color_cleanup
except Exception:
    try:
        from nodes.smart_loader_node import register_unload_cleanup_callback as _register_color_cleanup
    except Exception:
        _register_color_cleanup = None

if _register_color_cleanup is not None:
    _register_color_cleanup(clear_color_enhancer_caches)
