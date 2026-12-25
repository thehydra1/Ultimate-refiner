"""
Presets, Architecture Profiles, Compatibility Rules, Highres/BBox Reduction Clamps,
and Setting Overviews for ComfyUI Ultimate Refiner.

Covers:
- SDXL (UNet — EPS & V-Pred: Illustrious, NoobAI, Photoreal, Pony)
- Flow-Matching DiT models:
  - Anima (~2B Cosmos DiT)
  - Krea 2 RAW & Krea 2 Turbo (12B Single-Stream MMDiT)
  - Ideogram 4 FP8 (`ideogram-ai/ideogram-4-fp8` 34-layer Single-Stream DiT)
"""

from typing import Dict, Any, List

ARCHITECTURES: List[str] = [
    "SDXL",
    "Anima",
    "Krea 2 RAW",
    "Krea 2 Turbo",
    "Ideogram 4 FP8",
    "Auto-Detect",
]

DIT_ARCHITECTURES: List[str] = [
    "Anima",
    "Krea 2 RAW",
    "Krea 2 Turbo",
    "Ideogram 4 FP8",
    "Auto-Detect",
]

GUIDANCE_MODES: List[str] = [
    "APG + Rescale Hybrid",
    "APG Only",
    "Standard Rescale CFG",
    "Disabled",
    "Spectral 3-Band CFG",
    "Spectral 3-Band + APG Hybrid",
]

UPSCALE_REDUCTION_MODES: List[str] = [
    "None (Full Effect on Upscale)",
    "Medium (Gentle Tile Protection)",
    "High (Strong Tile Protection — Recommended)",
    "Full Bypass (Pure Upscale / No Extra Effects)",
]

CADS_MODES: List[str] = [
    "Preset Default",
    "Off (Strict Prompt Match)",
    "Subtle Variation",
    "Medium Variation",
    "High Variation",
]

WEIRDNESS_MODES: List[str] = [
    "Off (Standard)",
    "Subtle Creative Flair",
    "Bold Scene Re-Mix",
    "Wild / Chaos Mode",
]

ATTENTION_GUIDANCE_MODES: List[str] = [
    "Preset Default",
    "Off (Fastest Speed)",
    "Enhanced Clarity (PAG — Recommended)",
    "Detail Focus (SAG — Slower)",
    "Maximum Coherence (PAG + SAG — Slowest)",
]

RESCALE_CFG_MODES: List[str] = [
    "Preset Default",
    "Off (Vibrant / Native Contrast)",
    "Mild Anti-Burn (Soft Highlights)",
    "Vibrant Anti-Burn (Rich Colors)",
    "Strong Anti-Burn (High CFG Fix — Recommended for CFG 6+)",
    "Spectral 3-Band (Crisp Anatomy + Anti-Burn)",
    "Spectral 3-Band Strong (V-Pred / High CFG 7+)",
]

LIGHTING_MODES: List[str] = [
    "Preset Default (Standard)",
    "Natural (Original Colors)",
    "Rich Shadows (De-Wash Ambient)",
    "Moody & Cinematic (Darker Backgrounds)",
    "Midnight Noir (High Contrast & Rim Light)",
    "Bright & Airy (Fill Light)",
    "Dramatic Rim Light & Pop",
]

FREEU_MODES: List[str] = [
    "Preset Default",
    "Off (Best for Clean Hands & Limbs)",
    "Subtle Depth (Safe for Hands)",
    "Balanced Pop (Standard — Recommended)",
    "Punchy Contrast (Strong)",
    "Legacy Aggressive (High Risk)",
]

DIT_FREEU_MODES: List[str] = [
    "Preset Default (Off)",
    "Off (Pure Native DiT)",
    "Subtle Structure (Safe Hands)",
    "Balanced 3D Pop (Recommended)",
    "Crisp Realism & Micro-Texture",
    "Anime / 2.5D Smooth Gradients",
    "Punchy Contrast (Strong)",
]

SPLIT_BRAIN_MODES: List[str] = [
    "Preset Default (Off)",
    "Off (Standard Uniform Timestep)",
    "Subtle Depth & Polish (+0.08)",
    "Crisp Anatomy + Rich Texture (+0.14 — Recommended)",
    "Deep Sculpt + Painterly Surface (+0.22)",
    "Reverse: Fluid Pose + Early Surface Lock (-0.12)",
]

# Legacy alias mapping for backward compatibility with older saved workflows
ARCH_ALIASES: Dict[str, str] = {
    "SDXL (UNet)": "SDXL",
    "Anima (Cosmos DiT)": "Anima",
    "Krea 2 RAW (MMDiT)": "Krea 2 RAW",
    "Krea 2 Turbo (Distilled 8-Step)": "Krea 2 Turbo",
    "Ideogram 4 FP8 (Single-Stream DiT)": "Ideogram 4 FP8",
}

# Explicit capability matrix per model architecture.
MODEL_CAPABILITIES: Dict[str, Dict[str, Any]] = {
    "SDXL": {
        "supports_detail_daemon": True,
        "supports_hf_noise": True,
        "supports_cads": True,
        "supports_pag": True,
        "supports_sag": True,
        "supports_freeu": True,
        "supports_dit_freeu": False,
        "supports_split_brain": True,
        "supports_rescale_apg": True,
        "supports_smart_balance": True,
        "disabled_widgets": [
            "dit_freeu_enabled", "dit_attn_boost", "dit_mlp_dampen",
            "dit_mlp_hf_boost", "dit_freeu_start", "dit_freeu_end",
        ],
    },
    "Anima": {
        "supports_detail_daemon": True,
        "supports_hf_noise": True,
        "supports_cads": True,
        "supports_pag": True,
        "supports_sag": False,
        "supports_freeu": False,
        "supports_dit_freeu": True,
        "supports_split_brain": True,
        "supports_rescale_apg": True,
        "supports_smart_balance": True,
        "disabled_widgets": [
            "sag_enabled", "sag_scale", "sag_blur_sigma", "sag_start", "sag_end",
            "freeu_enabled", "freeu_b1", "freeu_b2", "freeu_s1", "freeu_s2", "freeu_start", "freeu_end",
        ],
    },
    "Krea 2 RAW": {
        "supports_detail_daemon": True,
        "supports_hf_noise": True,
        "supports_cads": True,
        "supports_pag": True,
        "supports_sag": False,
        "supports_freeu": False,
        "supports_dit_freeu": True,
        "supports_split_brain": True,
        "supports_rescale_apg": True,
        "supports_smart_balance": True,
        "disabled_widgets": [
            "sag_enabled", "sag_scale", "sag_blur_sigma", "sag_start", "sag_end",
            "freeu_enabled", "freeu_b1", "freeu_b2", "freeu_s1", "freeu_s2", "freeu_start", "freeu_end",
        ],
    },
    "Krea 2 Turbo": {
        "supports_detail_daemon": True,
        "supports_hf_noise": True,
        "supports_cads": False,
        "supports_pag": False,
        "supports_sag": False,
        "supports_freeu": False,
        "supports_dit_freeu": False,
        "supports_split_brain": False,
        "supports_rescale_apg": False,
        "supports_smart_balance": False,
        "disabled_widgets": [
            "cads_enabled", "cads_creativity", "cads_end",
            "pag_enabled", "pag_scale", "pag_start", "pag_end",
            "sag_enabled", "sag_scale", "sag_blur_sigma", "sag_start", "sag_end",
            "freeu_enabled", "freeu_b1", "freeu_b2", "freeu_s1", "freeu_s2", "freeu_start", "freeu_end",
            "dit_freeu_enabled", "dit_attn_boost", "dit_mlp_dampen", "dit_mlp_hf_boost", "dit_freeu_start", "dit_freeu_end",
            "split_brain_enabled", "split_brain_tilt", "split_brain_start", "split_brain_end",
            "rescale_cfg_enabled", "guidance_mode", "rescale_cfg_multiplier", "apg_eta", "smart_auto_balance",
            "spectral_dc_scale", "spectral_mid_scale", "spectral_high_early", "spectral_high_late",
        ],
    },
    "Ideogram 4 FP8": {
        "supports_detail_daemon": True,
        "supports_hf_noise": True,
        "supports_cads": True,
        "supports_pag": True,
        "supports_sag": False,
        "supports_freeu": False,
        "supports_dit_freeu": True,
        "supports_split_brain": True,
        "supports_rescale_apg": True,
        "supports_smart_balance": True,
        "disabled_widgets": [
            "sag_enabled", "sag_scale", "sag_blur_sigma", "sag_start", "sag_end",
            "freeu_enabled", "freeu_b1", "freeu_b2", "freeu_s1", "freeu_s2", "freeu_start", "freeu_end",
        ],
    },
    "Auto-Detect": {
        "supports_detail_daemon": True,
        "supports_hf_noise": True,
        "supports_cads": True,
        "supports_pag": True,
        "supports_sag": True,
        "supports_freeu": True,
        "supports_dit_freeu": True,
        "supports_split_brain": True,
        "supports_rescale_apg": True,
        "supports_smart_balance": True,
        "disabled_widgets": [],
    },
}

# Populate legacy architecture keys so any external caller using old names works
for _legacy_k, _canonical_k in ARCH_ALIASES.items():
    MODEL_CAPABILITIES[_legacy_k] = MODEL_CAPABILITIES[_canonical_k]


def normalize_architecture_name(arch: str) -> str:
    """Normalizes legacy architecture names to clean canonical identifiers."""
    return ARCH_ALIASES.get(arch, arch)


def _make_preset_vals(**overrides) -> Dict[str, Any]:
    """Helper to construct a complete preset dictionary with safe defaults."""
    base = {
        "target_architecture": "SDXL",
        "detail_daemon_enabled": True,
        "detail_amount": 0.12,
        "dd_start": 0.35,
        "dd_end": 0.80,
        "dd_bias": 0.58,
        "dd_exponent": 1.0,
        "dd_start_offset": 0.0,
        "dd_end_offset": 0.0,
        "dd_fade": 0.10,
        "dd_smooth": True,
        "dd_cfg_scale_override": 0.0,
        # High-Frequency Micro-Noise
        "hf_noise_enabled": True,
        "hf_noise_amount": 0.06,
        "hf_noise_seed_offset": 0,
        # CADS Early-Step Conditioning & Mid-Band Pose Annealing
        "cads_enabled": False,
        "cads_creativity": 0.12,
        "cads_end": 0.25,
        # Weirdness / Unique Spectral 1/f Noise + Orthogonal Concept Drift
        "weirdness_enabled": False,
        "weirdness_amount": 0.0,
        "weirdness_end": 0.22,
        # Step-Gated Attention Temperature Focus (Disabled by default to preserve native 10+ it/s speed)
        "attn_focus_enabled": False,
        "attn_focus_scale": 1.10,
        "attn_focus_start": 0.35,
        "attn_focus_end": 0.85,
        # PAG (Tamed to 0.50 and step >= 0.35 to preserve character silhouettes and background geometry)
        "pag_enabled": True,
        "pag_scale": 0.50,
        "pag_start": 0.35,
        "pag_end": 0.60,
        # SAG (Disabled by default to avoid ~60% inference speed penalty)
        "sag_enabled": False,
        "sag_scale": 0.0,
        "sag_blur_sigma": 2.0,
        "sag_start": 0.35,
        "sag_end": 0.60,
        # FreeU V2 (Disabled in default baseline for 100% clean native anatomy; safe start >= 0.35 when enabled)
        "freeu_enabled": False,
        "freeu_b1": 1.03,
        "freeu_b2": 1.02,
        "freeu_s1": 0.98,
        "freeu_s2": 0.85,
        "freeu_start": 0.35,
        "freeu_end": 0.50,
        # APG / Rescale CFG & Anti-Burn Guidance (Disabled by default to preserve 100% native dynamic range & color)
        "rescale_cfg_enabled": False,
        "guidance_mode": "Disabled",
        "rescale_cfg_multiplier": 0.0,
        "apg_eta": 0.85,
        "smart_auto_balance": False,
        # Spectral 3-Band CFG (Radial 2D frequency guidance parameters)
        "spectral_dc_scale": 0.55,
        "spectral_mid_scale": 1.10,
        "spectral_high_early": 0.72,
        "spectral_high_late": 1.06,
        # DiT FreeU (Attention vs MLP Residual Spectral Balancer — DiT Only, off by default)
        "dit_freeu_enabled": False,
        "dit_attn_boost": 1.07,
        "dit_mlp_dampen": 0.85,
        "dit_mlp_hf_boost": 1.05,
        "dit_freeu_start": 0.35,
        "dit_freeu_end": 0.62,
        # Split-Brain Timestep (Depth-Wise Sigma / AdaLN Decoupler — SDXL + DiT, off by default)
        "split_brain_enabled": False,
        "split_brain_tilt": 0.0,
        "split_brain_start": 0.35,
        "split_brain_end": 0.82,
    }
    base.update(overrides)
    return base


# =============================================================================
# 1. SDXL PRESETS (3 Core Styles x 4 Tiers + 1 Backgrounds + Base Default)
# =============================================================================
SDXL_PRESETS: Dict[str, Dict[str, Any]] = {
    "Custom": {
        "description": "Manual control mode — uses the exact slider values configured on the node.",
        "values": None,
    },
    "SDXL Base Default": {
        "description": (
            "Balanced everyday starting point for SDXL (Illustrious, NoobAI, Pony, Photoreal; EPS & V-Pred). "
            "Enables Detail Daemon (0.12) and tamed PAG (0.50) at safe post-silhouette values."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.12,
            dd_start=0.35,
            dd_end=0.78,
            dd_bias=0.58,
            hf_noise_enabled=True,
            hf_noise_amount=0.05,
            pag_enabled=True,
            pag_scale=0.50,
            pag_start=0.35,
            pag_end=0.60,
            sag_enabled=False,
            freeu_enabled=False,
            freeu_b1=1.03,
            freeu_b2=1.02,
            freeu_s1=0.98,
            freeu_s2=0.85,
            freeu_start=0.35,
            freeu_end=0.50,
            rescale_cfg_enabled=False,
            guidance_mode="Disabled",
            rescale_cfg_multiplier=0.0,
            apg_eta=0.85,
            smart_auto_balance=False,
        ),
    },
    # -------------------------------------------------------------------------
    # ANIME (Smooth / Borderless / 2.5D Volumetric & Soft Shading) — 4 Tiers
    # -------------------------------------------------------------------------
    "Anime - Low": {
        "description": (
            "Smooth, borderless/soft-lined anime and 2.5D shading. Zero HF micro-noise for silky gradients, "
            "tamed clarity PAG (0.40) starting post-silhouette (0.35), clean anatomy, and zero SAG overhead."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.10,
            dd_start=0.35,
            dd_end=0.75,
            dd_bias=0.46,
            dd_exponent=0.85,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            pag_enabled=True,
            pag_scale=0.40,
            pag_start=0.35,
            pag_end=0.60,
            sag_enabled=False,
            sag_scale=0.0,
            sag_blur_sigma=2.2,
            sag_start=0.35,
            sag_end=0.60,
            freeu_enabled=False,
            freeu_b1=1.02,
            freeu_b2=1.01,
            freeu_s1=0.99,
            freeu_s2=0.90,
            freeu_start=0.35,
            freeu_end=0.48,
            rescale_cfg_multiplier=0.68,
            apg_eta=0.24,
        ),
    },
    "Anime - Medium": {
        "description": (
            "Balanced profile for smooth anime and 2.5D illustration. "
            "Combines zero-grain Detail Daemon (0.14) with post-silhouette PAG (0.50) "
            "to preserve clean anatomy and smooth background gradients."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.14,
            dd_start=0.35,
            dd_end=0.78,
            dd_bias=0.48,
            dd_exponent=0.85,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            pag_enabled=True,
            pag_scale=0.50,
            pag_start=0.35,
            pag_end=0.60,
            sag_enabled=False,
            sag_scale=0.0,
            sag_blur_sigma=2.2,
            sag_start=0.35,
            sag_end=0.60,
            freeu_enabled=False,
            freeu_b1=1.03,
            freeu_b2=1.02,
            freeu_s1=0.98,
            freeu_s2=0.85,
            freeu_start=0.35,
            freeu_end=0.50,
            rescale_cfg_multiplier=0.70,
            apg_eta=0.22,
        ),
    },
    "Anime - High": {
        "description": (
            "High-detail volumetric anime profile. Enhances surface shading, specular highlights, "
            "and rim lighting (dd=0.19, pag=0.58) without adding grain."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.19,
            dd_start=0.35,
            dd_end=0.82,
            dd_bias=0.64,
            dd_exponent=1.05,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            cads_enabled=True,
            cads_creativity=0.05,
            cads_end=0.18,
            pag_enabled=True,
            pag_scale=0.58,
            pag_start=0.35,
            pag_end=0.62,
            sag_enabled=False,
            sag_scale=0.0,
            sag_blur_sigma=2.2,
            sag_start=0.35,
            sag_end=0.60,
            freeu_enabled=False,
            freeu_b1=1.02,
            freeu_b2=1.01,
            freeu_s1=0.99,
            freeu_s2=0.88,
            freeu_start=0.35,
            freeu_end=0.48,
            rescale_cfg_multiplier=0.65,
            apg_eta=0.20,
        ),
    },
    "Anime - Ultra": {
        "description": (
            "Maximum detail intensity for 2.5D anime. Combines late-biased Detail Daemon (0.24), "
            "PAG (0.68), and gentle CADS (0.08) for deep volumetric shading."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.24,
            dd_start=0.35,
            dd_end=0.84,
            dd_bias=0.68,
            dd_exponent=1.10,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            cads_enabled=True,
            cads_creativity=0.08,
            cads_end=0.20,
            pag_enabled=True,
            pag_scale=0.68,
            pag_start=0.35,
            pag_end=0.64,
            sag_enabled=False,
            sag_scale=0.0,
            sag_blur_sigma=2.4,
            sag_start=0.35,
            sag_end=0.60,
            freeu_enabled=False,
            freeu_b1=1.03,
            freeu_b2=1.02,
            freeu_s1=0.98,
            freeu_s2=0.86,
            freeu_start=0.35,
            freeu_end=0.48,
            rescale_cfg_multiplier=0.65,
            apg_eta=0.18,
        ),
    },
    # -------------------------------------------------------------------------
    # REALISM (Photorealistic Skin, Pores, Fur Fibers, Fabric & Lighting) — 4 Tiers
    # -------------------------------------------------------------------------
    "Realism - Low": {
        "description": (
            "Natural photorealistic micro-texture. Seeds residual-safe High-Frequency Fourier Micro-Noise (0.06) "
            "with late-biased Detail Daemon (0.12) and tamed PAG (0.40) for clean fur fibers, pores, and fabric weave."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.12,
            dd_start=0.35,
            dd_end=0.82,
            dd_bias=0.66,
            dd_exponent=1.05,
            hf_noise_enabled=True,
            hf_noise_amount=0.06,
            pag_enabled=True,
            pag_scale=0.40,
            pag_start=0.35,
            pag_end=0.60,
            sag_enabled=False,
            freeu_enabled=False,
            freeu_b1=1.02,
            freeu_b2=1.01,
            freeu_s1=0.99,
            freeu_s2=0.90,
            freeu_start=0.35,
            freeu_end=0.48,
            rescale_cfg_multiplier=0.65,
            apg_eta=0.14,
        ),
    },
    "Realism - Medium": {
        "description": (
            "Balanced photorealistic skin pores, individual fur strands, iris fibers, and fabric weave without background clutter. "
            "Pairs late-step Detail Daemon (0.18) with residual-safe HF Micro-Noise (0.10) and tamed highpass PAG (0.55)."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.18,
            dd_start=0.35,
            dd_end=0.84,
            dd_bias=0.68,
            dd_exponent=1.10,
            hf_noise_enabled=True,
            hf_noise_amount=0.10,
            pag_enabled=True,
            pag_scale=0.55,
            pag_start=0.35,
            pag_end=0.62,
            sag_enabled=False,
            freeu_enabled=True,
            freeu_b1=1.02,
            freeu_b2=1.02,
            freeu_s1=0.98,
            freeu_s2=0.88,
            freeu_start=0.35,
            freeu_end=0.50,
            rescale_cfg_multiplier=0.65,
            apg_eta=0.12,
        ),
    },
    "Realism - High": {
        "description": (
            "High-resolution micro-texture extraction for portraits, fur, and materials. "
            "Combines late-step Detail Daemon (0.24), HF Micro-Noise (0.14), highpass PAG (0.70), and safe FreeU (s2=0.86)."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.24,
            dd_start=0.35,
            dd_end=0.86,
            dd_bias=0.70,
            dd_exponent=1.15,
            hf_noise_enabled=True,
            hf_noise_amount=0.14,
            cads_enabled=True,
            cads_creativity=0.05,
            cads_end=0.18,
            pag_enabled=True,
            pag_scale=0.70,
            pag_start=0.35,
            pag_end=0.64,
            sag_enabled=False,
            sag_scale=0.0,
            sag_blur_sigma=1.6,
            sag_start=0.35,
            sag_end=0.60,
            freeu_enabled=True,
            freeu_b1=1.03,
            freeu_b2=1.03,
            freeu_s1=0.97,
            freeu_s2=0.86,
            freeu_start=0.35,
            freeu_end=0.50,
            rescale_cfg_multiplier=0.65,
            apg_eta=0.10,
        ),
    },
    "Realism - Ultra": {
        "description": (
            "Maximum photorealistic surface density profile. Combines late-step Detail Daemon (0.30), "
            "HF Micro-Noise (0.18), highpass PAG (0.85), and FreeU (s2=0.84)."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.30,
            dd_start=0.35,
            dd_end=0.88,
            dd_bias=0.72,
            dd_exponent=1.20,
            hf_noise_enabled=True,
            hf_noise_amount=0.18,
            cads_enabled=True,
            cads_creativity=0.08,
            cads_end=0.20,
            pag_enabled=True,
            pag_scale=0.85,
            pag_start=0.35,
            pag_end=0.65,
            sag_enabled=False,
            sag_scale=0.0,
            sag_blur_sigma=1.6,
            sag_start=0.35,
            sag_end=0.60,
            freeu_enabled=True,
            freeu_b1=1.04,
            freeu_b2=1.04,
            freeu_s1=0.96,
            freeu_s2=0.84,
            freeu_start=0.35,
            freeu_end=0.52,
            rescale_cfg_multiplier=0.68,
            apg_eta=0.08,
        ),
    },
    # -------------------------------------------------------------------------
    # HARDLINE (Bold Black Outlines + Clean Flat/Cel Fills — Prop-Safe Window) — 4 Tiers
    # -------------------------------------------------------------------------
    "Hardline - Low": {
        "description": (
            "Crisp black ink outlines with smooth, grain-free cel/flat color fills. "
            "Starts post-silhouette (0.35) so props/poses stay locked while sharpening contours."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.12,
            dd_start=0.35,
            dd_end=0.80,
            dd_bias=0.66,
            dd_exponent=1.35,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            pag_enabled=True,
            pag_scale=0.45,
            pag_start=0.35,
            pag_end=0.60,
            sag_enabled=False,
            freeu_enabled=True,
            freeu_b1=1.02,
            freeu_b2=1.02,
            freeu_s1=0.98,
            freeu_s2=0.90,
            freeu_start=0.35,
            freeu_end=0.48,
            rescale_cfg_multiplier=0.65,
            apg_eta=0.20,
        ),
    },
    "Hardline - Medium": {
        "description": (
            "Bold, sharp black outlines and solid cel-shaded color blocks. "
            "Combines prop-safe FreeU (s2=0.88), highpass PAG (0.60), and Detail Daemon (0.18) with zero grain."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.18,
            dd_start=0.35,
            dd_end=0.82,
            dd_bias=0.68,
            dd_exponent=1.40,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            pag_enabled=True,
            pag_scale=0.60,
            pag_start=0.35,
            pag_end=0.62,
            sag_enabled=False,
            freeu_enabled=True,
            freeu_b1=1.03,
            freeu_b2=1.03,
            freeu_s1=0.97,
            freeu_s2=0.88,
            freeu_start=0.35,
            freeu_end=0.50,
            rescale_cfg_multiplier=0.65,
            apg_eta=0.18,
        ),
    },
    "Hardline - High": {
        "description": (
            "Heavy black ink contour lock and crisp cel shading without morphing props. "
            "Drives Detail Daemon (0.24, exp=1.45), highpass PAG (0.75), and safe FreeU (s2=0.86) with zero interior noise."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.24,
            dd_start=0.35,
            dd_end=0.84,
            dd_bias=0.70,
            dd_exponent=1.45,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            pag_enabled=True,
            pag_scale=0.75,
            pag_start=0.35,
            pag_end=0.64,
            sag_enabled=False,
            freeu_enabled=True,
            freeu_b1=1.04,
            freeu_b2=1.04,
            freeu_s1=0.96,
            freeu_s2=0.86,
            freeu_start=0.35,
            freeu_end=0.50,
            rescale_cfg_multiplier=0.65,
            apg_eta=0.16,
        ),
    },
    "Hardline - Ultra": {
        "description": (
            "Maximum ink-line and bold contour preset. "
            "Applies Detail Daemon (0.30, exp=1.50), highpass PAG (0.90), and FreeU (s2=0.84) while keeping flat cel fills clean."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.30,
            dd_start=0.35,
            dd_end=0.86,
            dd_bias=0.72,
            dd_exponent=1.50,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            pag_enabled=True,
            pag_scale=0.90,
            pag_start=0.35,
            pag_end=0.65,
            sag_enabled=False,
            freeu_enabled=True,
            freeu_b1=1.05,
            freeu_b2=1.05,
            freeu_s1=0.95,
            freeu_s2=0.84,
            freeu_start=0.35,
            freeu_end=0.52,
            rescale_cfg_multiplier=0.68,
            apg_eta=0.15,
        ),
    },
    # -------------------------------------------------------------------------
    # BACKGROUNDS (Single Dedicated Preset)
    # -------------------------------------------------------------------------
    "Backgrounds": {
        "description": (
            "Dedicated preset for dense architecture, foliage, cityscapes, and environmental scenery. "
            "Combines highpass PAG (0.65) + CADS (0.12) + safe FreeU V2 with Detail Daemon (0.22) and zero SAG overhead."
        ),
        "values": _make_preset_vals(
            target_architecture="SDXL",
            detail_amount=0.22,
            dd_start=0.35,
            dd_end=0.84,
            dd_bias=0.58,
            hf_noise_enabled=True,
            hf_noise_amount=0.08,
            cads_enabled=True,
            cads_creativity=0.12,
            cads_end=0.22,
            pag_enabled=True,
            pag_scale=0.65,
            pag_start=0.35,
            pag_end=0.62,
            sag_enabled=False,
            sag_scale=0.0,
            sag_blur_sigma=2.2,
            sag_start=0.35,
            sag_end=0.60,
            freeu_enabled=True,
            freeu_b1=1.03,
            freeu_b2=1.03,
            freeu_s1=0.97,
            freeu_s2=0.85,
            freeu_end=0.50,
            rescale_cfg_multiplier=0.65,
            apg_eta=0.18,
        ),
    },
}


# =============================================================================
# 2. DiT PRESETS (Krea 2 / Anima / Ideogram 4 FP8 — 3 Styles x 4 Tiers + BG)
# =============================================================================
DIT_PRESETS: Dict[str, Dict[str, Any]] = {
    "Custom": {
        "description": "Manual control mode — uses the exact slider values configured on the node.",
        "values": None,
    },
    "Anima Base Default": {
        "description": (
            "Clean starting profile for Anima (~2B Cosmos DiT). Configures Flow-Matching "
            "Detail Daemon (0.20) and HF Micro-Noise (0.05) with opt-in DiT PAG disabled by default for maximum speed."
        ),
        "values": _make_preset_vals(
            target_architecture="Anima",
            detail_amount=0.20,
            dd_start=0.18,
            dd_end=0.85,
            dd_bias=0.56,
            hf_noise_enabled=True,
            hf_noise_amount=0.05,
            pag_enabled=False,
            pag_scale=1.00,
            pag_start=0.12,
            pag_end=0.72,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_enabled=False,
            guidance_mode="Disabled",
            rescale_cfg_multiplier=0.0,
            apg_eta=0.85,
            smart_auto_balance=False,
        ),
    },
    "Krea 2 RAW Base Default": {
        "description": (
            "Clean starting profile for Krea 2 RAW (12B MMDiT). Configures Flow-Matching "
            "Detail Daemon (0.24) and HF Micro-Noise (0.06) with opt-in DiT PAG disabled by default for maximum speed."
        ),
        "values": _make_preset_vals(
            target_architecture="Krea 2 RAW",
            detail_amount=0.24,
            dd_start=0.18,
            dd_end=0.85,
            dd_bias=0.58,
            hf_noise_enabled=True,
            hf_noise_amount=0.06,
            pag_enabled=False,
            pag_scale=1.10,
            pag_start=0.10,
            pag_end=0.72,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_enabled=False,
            guidance_mode="Disabled",
            rescale_cfg_multiplier=0.0,
            apg_eta=0.85,
            smart_auto_balance=False,
        ),
    },
    "Krea 2 Turbo Base Default": {
        "description": (
            "Clean starting profile for 8-step distilled Krea 2 Turbo. Disables multi-pass "
            "guidance (PAG, CADS, Rescale CFG) and uses gentle Detail Daemon (0.10)."
        ),
        "values": _make_preset_vals(
            target_architecture="Krea 2 Turbo",
            detail_amount=0.10,
            dd_start=0.25,
            dd_end=0.75,
            dd_bias=0.55,
            dd_exponent=1.2,
            dd_fade=0.15,
            hf_noise_enabled=True,
            hf_noise_amount=0.04,
            cads_enabled=False,
            pag_enabled=False,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_enabled=False,
            guidance_mode="Disabled",
            smart_auto_balance=False,
        ),
    },
    "Ideogram 4 Base Default": {
        "description": (
            "Clean starting profile for Ideogram 4 FP8 (`ideogram-ai/ideogram-4-fp8`). "
            "Delays Detail Daemon until step 28% (dd_start=0.28) to keep typography and layout crisp, "
            "with opt-in DiT PAG disabled by default."
        ),
        "values": _make_preset_vals(
            target_architecture="Ideogram 4 FP8",
            detail_amount=0.20,
            dd_start=0.28,
            dd_end=0.86,
            dd_bias=0.65,
            dd_exponent=1.05,
            dd_fade=0.12,
            hf_noise_enabled=True,
            hf_noise_amount=0.05,
            pag_enabled=False,
            pag_scale=1.00,
            pag_start=0.18,
            pag_end=0.72,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_enabled=False,
            guidance_mode="Disabled",
            rescale_cfg_multiplier=0.0,
            apg_eta=0.85,
            smart_auto_balance=False,
        ),
    },
    # -------------------------------------------------------------------------
    # DiT ANIME — 4 Tiers
    # -------------------------------------------------------------------------
    "Anime - Low": {
        "description": "Gentle Flow-Matching DiT polish for anime/illustration with smooth, grain-free gradients.",
        "values": _make_preset_vals(
            target_architecture="Anima",
            detail_amount=0.14,
            dd_start=0.22,
            dd_end=0.78,
            dd_bias=0.48,
            dd_exponent=0.85,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            pag_enabled=True,
            pag_scale=0.85,
            pag_start=0.15,
            pag_end=0.70,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.68,
            apg_eta=0.24,
        ),
    },
    "Anime - Medium": {
        "description": "Balanced Flow-Matching DiT anime enhancement for Anima, Krea 2, and Ideogram 4 (zero grain).",
        "values": _make_preset_vals(
            target_architecture="Anima",
            detail_amount=0.24,
            dd_start=0.20,
            dd_end=0.82,
            dd_bias=0.50,
            dd_exponent=0.85,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            pag_enabled=True,
            pag_scale=1.15,
            pag_start=0.12,
            pag_end=0.74,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.70,
            apg_eta=0.22,
        ),
    },
    "Anime - High": {
        "description": "High-detail DiT anime profile. Smooth sigma modulation (0.36), PAG (1.45), and CADS (0.08) with zero grain.",
        "values": _make_preset_vals(
            target_architecture="Anima",
            detail_amount=0.36,
            dd_start=0.18,
            dd_end=0.85,
            dd_bias=0.52,
            dd_exponent=0.90,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            cads_enabled=True,
            cads_creativity=0.08,
            cads_end=0.20,
            pag_enabled=True,
            pag_scale=1.45,
            pag_start=0.10,
            pag_end=0.78,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.72,
            apg_eta=0.20,
        ),
    },
    "Anime - Ultra": {
        "description": "Maximum-intensity DiT anime profile. Combines Detail Daemon (0.50), PAG (1.80), and CADS (0.12) while keeping gradients smooth.",
        "values": _make_preset_vals(
            target_architecture="Anima",
            detail_amount=0.50,
            dd_start=0.16,
            dd_end=0.88,
            dd_bias=0.54,
            dd_exponent=0.95,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            cads_enabled=True,
            cads_creativity=0.12,
            cads_end=0.24,
            pag_enabled=True,
            pag_scale=1.80,
            pag_start=0.10,
            pag_end=0.82,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.74,
            apg_eta=0.18,
        ),
    },
    # -------------------------------------------------------------------------
    # DiT REALISM — 4 Tiers
    # -------------------------------------------------------------------------
    "Realism - Low": {
        "description": "Subtle organic micro-texture boost for Krea 2, Ideogram 4, and Anima photorealism.",
        "values": _make_preset_vals(
            target_architecture="Krea 2 RAW",
            detail_amount=0.16,
            dd_start=0.26,
            dd_end=0.84,
            dd_bias=0.68,
            dd_exponent=1.10,
            hf_noise_enabled=True,
            hf_noise_amount=0.08,
            pag_enabled=True,
            pag_scale=0.95,
            pag_start=0.16,
            pag_end=0.74,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.74,
            apg_eta=0.14,
        ),
    },
    "Realism - Medium": {
        "description": "Balanced photorealistic skin pores, fur strands, and lighting for Flow-Matching DiT models.",
        "values": _make_preset_vals(
            target_architecture="Krea 2 RAW",
            detail_amount=0.28,
            dd_start=0.24,
            dd_end=0.86,
            dd_bias=0.70,
            dd_exponent=1.15,
            hf_noise_enabled=True,
            hf_noise_amount=0.14,
            pag_enabled=True,
            pag_scale=1.25,
            pag_start=0.14,
            pag_end=0.78,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.78,
            apg_eta=0.12,
        ),
    },
    "Realism - High": {
        "description": "Heavy micro-detail extraction for DiT photorealism. Detail Daemon (0.42), HF Noise (0.20), and CADS (0.08).",
        "values": _make_preset_vals(
            target_architecture="Krea 2 RAW",
            detail_amount=0.42,
            dd_start=0.22,
            dd_end=0.88,
            dd_bias=0.72,
            dd_exponent=1.20,
            hf_noise_enabled=True,
            hf_noise_amount=0.20,
            cads_enabled=True,
            cads_creativity=0.08,
            cads_end=0.20,
            pag_enabled=True,
            pag_scale=1.55,
            pag_start=0.12,
            pag_end=0.82,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.80,
            apg_eta=0.10,
        ),
    },
    "Realism - Ultra": {
        "description": "Maximum-intensity DiT photorealism profile. Detail Daemon (0.58), HF Noise (0.26), PAG (1.90), and CADS (0.12).",
        "values": _make_preset_vals(
            target_architecture="Krea 2 RAW",
            detail_amount=0.58,
            dd_start=0.20,
            dd_end=0.90,
            dd_bias=0.74,
            dd_exponent=1.25,
            hf_noise_enabled=True,
            hf_noise_amount=0.26,
            cads_enabled=True,
            cads_creativity=0.12,
            cads_end=0.24,
            pag_enabled=True,
            pag_scale=1.90,
            pag_start=0.12,
            pag_end=0.85,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.84,
            apg_eta=0.08,
        ),
    },
    # -------------------------------------------------------------------------
    # DiT HARDLINE — 4 Tiers
    # -------------------------------------------------------------------------
    "Hardline - Low": {
        "description": "Crisp black outlines and clean flat/cel fills for DiT models (HF noise off).",
        "values": _make_preset_vals(
            target_architecture="Ideogram 4 FP8",
            detail_amount=0.16,
            dd_start=0.26,
            dd_end=0.82,
            dd_bias=0.68,
            dd_exponent=1.35,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            pag_enabled=True,
            pag_scale=1.00,
            pag_start=0.15,
            pag_end=0.72,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.70,
            apg_eta=0.20,
        ),
    },
    "Hardline - Medium": {
        "description": "Bold black ink contours and smooth cel-shaded fills for DiT models.",
        "values": _make_preset_vals(
            target_architecture="Ideogram 4 FP8",
            detail_amount=0.28,
            dd_start=0.24,
            dd_end=0.85,
            dd_bias=0.70,
            dd_exponent=1.40,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            pag_enabled=True,
            pag_scale=1.35,
            pag_start=0.14,
            pag_end=0.76,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.72,
            apg_eta=0.18,
        ),
    },
    "Hardline - High": {
        "description": "Aggressive black border lock and razor-sharp cel edges for DiT models.",
        "values": _make_preset_vals(
            target_architecture="Ideogram 4 FP8",
            detail_amount=0.42,
            dd_start=0.22,
            dd_end=0.87,
            dd_bias=0.72,
            dd_exponent=1.45,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            pag_enabled=True,
            pag_scale=1.70,
            pag_start=0.12,
            pag_end=0.80,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.75,
            apg_eta=0.16,
        ),
    },
    "Hardline - Ultra": {
        "description": "Maximum-intensity DiT hardline profile. Detail Daemon (0.58) and PAG (2.10) with zero grain.",
        "values": _make_preset_vals(
            target_architecture="Ideogram 4 FP8",
            detail_amount=0.58,
            dd_start=0.20,
            dd_end=0.89,
            dd_bias=0.74,
            dd_exponent=1.50,
            hf_noise_enabled=False,
            hf_noise_amount=0.0,
            pag_enabled=True,
            pag_scale=2.10,
            pag_start=0.10,
            pag_end=0.84,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.78,
            apg_eta=0.15,
        ),
    },
    # -------------------------------------------------------------------------
    # DiT BACKGROUNDS (Single Dedicated Preset)
    # -------------------------------------------------------------------------
    "Backgrounds": {
        "description": (
            "Dense architectural, environmental, and foliage detail profile for Krea 2, Anima, and Ideogram 4 (with CADS 0.14)."
        ),
        "values": _make_preset_vals(
            target_architecture="Krea 2 RAW",
            detail_amount=0.34,
            dd_start=0.22,
            dd_end=0.86,
            dd_bias=0.60,
            hf_noise_enabled=True,
            hf_noise_amount=0.10,
            cads_enabled=True,
            cads_creativity=0.14,
            cads_end=0.25,
            pag_enabled=True,
            pag_scale=1.40,
            pag_start=0.12,
            pag_end=0.78,
            sag_enabled=False,
            freeu_enabled=False,
            rescale_cfg_multiplier=0.74,
            apg_eta=0.18,
        ),
    },
}

# Unified PRESETS dictionary for Universal node & lookup
for _cat in (SDXL_PRESETS, DIT_PRESETS):
    _is_dit_cat = _cat is DIT_PRESETS
    for _pname, _pentry in _cat.items():
        _vals = _pentry.get("values")
        if not _vals:
            continue
        # Disable PAG by default on all DiT presets (standard UNet middle-block attn1 replace is not
        # invoked on DiTs; opt-in single-block DiT identity-V PAG can be explicitly enabled via
        # attention_guidance or Advanced pag_enabled). Keeps calibrated pag_scale for opt-in tiers.
        if _is_dit_cat:
            _vals["pag_enabled"] = False
        # Protect early multi-character & silhouette genesis steps (0% -> 35%) across presets while
        # preserving architecture-tuned dd_start on Ideogram 4 (0.28) and 8-step Krea 2 Turbo (0.25).
        _vals["freeu_start"] = round(max(float(_vals.get("freeu_start", 0.0)), 0.35), 2)
        _vals["pag_start"] = round(max(float(_vals.get("pag_start", 0.35)), 0.35), 2)
        _vals["pag_end"] = round(min(float(_vals.get("pag_end", 0.60)), 0.65), 2)
        if not (_is_dit_cat and ("Ideogram 4" in _pname or "Turbo" in _pname)):
            _vals["dd_start"] = round(max(float(_vals.get("dd_start", 0.20)), 0.35), 2)
        if "Low" in _pname:
            _vals["attn_focus_scale"] = 1.06
        elif "Medium" in _pname:
            _vals["attn_focus_scale"] = 1.10
        elif "High" in _pname:
            _vals["attn_focus_scale"] = 1.14
        elif "Ultra" in _pname:
            _vals["attn_focus_scale"] = 1.18
        elif "Backgrounds" in _pname:
            _vals["attn_focus_scale"] = 1.12
        elif "Turbo" in _pname:
            _vals["attn_focus_scale"] = 1.04

if "Anime - Ultra" in SDXL_PRESETS and SDXL_PRESETS["Anime - Ultra"].get("values"):
    SDXL_PRESETS["Anime - Ultra"]["values"]["sag_enabled"] = False
    SDXL_PRESETS["Anime - Ultra"]["values"]["sag_scale"] = 0.0

PRESETS: Dict[str, Dict[str, Any]] = {}
PRESETS.update(SDXL_PRESETS)
for _k, _v in DIT_PRESETS.items():
    if _k not in PRESETS:
        PRESETS[_k] = _v


def apply_cads_mode_override(params: Dict[str, Any], cads_mode: str = "Preset Default") -> Dict[str, Any]:
    """
    Applies a simplified CADS mode override (`Preset Default`, `Off`, `Subtle Variety (0.10)`,
    `Medium Variety (0.16)`, `High Variety (0.24)`) for the Simple nodes.
    """
    out = dict(params)
    mode = str(cads_mode or "Preset Default").strip()
    if mode.startswith("Preset"):
        return out
    if mode.startswith("Off"):
        out["cads_enabled"] = False
        out["cads_creativity"] = 0.0
    elif mode.startswith("Subtle"):
        out["cads_enabled"] = True
        out["cads_creativity"] = 0.10
        out["cads_end"] = 0.22
    elif mode.startswith("Medium"):
        out["cads_enabled"] = True
        out["cads_creativity"] = 0.16
        out["cads_end"] = 0.25
    elif mode.startswith("High"):
        out["cads_enabled"] = True
        out["cads_creativity"] = 0.24
        out["cads_end"] = 0.28
    return out


def apply_weirdness_mode_override(params: Dict[str, Any], weirdness_mode: str = "Off") -> Dict[str, Any]:
    """
    Applies the Weirdness / Scene Mutation override
    (`Off (Standard)`, `Subtle Creative Flair`, `Bold Scene Re-Mix`, `Wild / Chaos Mode`).
    Also supports legacy keys `Quirky`, `Weird`, `Chaos`.
    """
    out = dict(params)
    mode = str(weirdness_mode or "Off").strip()
    if mode.startswith("Off"):
        out["weirdness_enabled"] = False
        out["weirdness_amount"] = 0.0
    elif mode.startswith("Subtle") or mode.startswith("Quirky"):
        out["weirdness_enabled"] = True
        out["weirdness_amount"] = 0.20
        out["weirdness_end"] = 0.20
    elif mode.startswith("Bold") or mode.startswith("Weird"):
        out["weirdness_enabled"] = True
        out["weirdness_amount"] = 0.45
        out["weirdness_end"] = 0.22
    elif mode.startswith("Wild") or mode.startswith("Chaos"):
        out["weirdness_enabled"] = True
        out["weirdness_amount"] = 0.80
        out["weirdness_end"] = 0.25
    return out


def apply_attention_guidance_override(params: Dict[str, Any], attention_guidance: str = "Preset Default") -> Dict[str, Any]:
    """
    Applies the attention guidance override on Simple and XY benchmark nodes.
    - Preset Default: uses preset settings.
    - Off (Fastest Speed): disables both PAG and SAG for maximum generation speed.
    - Enhanced Clarity (PAG — Recommended): forces PAG on (preset scale or default 1.40) and forces SAG off.
    - Detail Focus (SAG — Slower): forces SAG on (preset scale or default 0.45) and forces PAG off.
    - Maximum Coherence (PAG + SAG — Slowest): forces both PAG and SAG on.
    Also supports legacy options `PAG Only`, `SAG Only`, `Both PAG + SAG`.
    """
    out = dict(params)
    mode = str(attention_guidance or "Preset Default").strip()
    if mode.startswith("Preset"):
        return out
    if mode.startswith("Off"):
        out["pag_enabled"] = False
        out["sag_enabled"] = False
    elif mode.startswith("Enhanced") or mode.startswith("PAG"):
        out["pag_enabled"] = True
        if float(out.get("pag_scale", 0.0)) <= 1e-4:
            out["pag_scale"] = 0.50
        out["pag_start"] = max(0.35, float(out.get("pag_start", 0.35)))
        out["pag_end"] = min(0.65, float(out.get("pag_end", 0.60)))
        out["sag_enabled"] = False
        out["sag_scale"] = 0.0
    elif mode.startswith("Detail") or mode.startswith("SAG"):
        out["pag_enabled"] = False
        out["sag_enabled"] = True
        if float(out.get("sag_scale", 0.0)) <= 1e-4:
            out["sag_scale"] = 0.35
        out["sag_start"] = max(0.35, float(out.get("sag_start", 0.35)))
        out["sag_end"] = min(0.65, float(out.get("sag_end", 0.60)))
    elif "Maximum" in mode or "Both" in mode or ("PAG" in mode and "SAG" in mode):
        out["pag_enabled"] = True
        if float(out.get("pag_scale", 0.0)) <= 1e-4:
            out["pag_scale"] = 0.50
        out["pag_start"] = max(0.35, float(out.get("pag_start", 0.35)))
        out["pag_end"] = min(0.65, float(out.get("pag_end", 0.60)))
        out["sag_enabled"] = True
        if float(out.get("sag_scale", 0.0)) <= 1e-4:
            out["sag_scale"] = 0.35
        out["sag_start"] = max(0.35, float(out.get("sag_start", 0.35)))
        out["sag_end"] = min(0.65, float(out.get("sag_end", 0.60)))
    return out


def apply_rescale_cfg_override(
    params: Dict[str, Any],
    rescale_cfg_mode: str = "Preset Default",
) -> Dict[str, Any]:
    """
    Applies the Rescale CFG / Anti-Burn guidance override on Simple and XY benchmark nodes.
    - Preset Default: uses preset setting.
    - Off (Vibrant / Native Contrast): forces Rescale CFG completely off.
    - Mild Anti-Burn (Soft Highlights): standard Rescale CFG at 0.35 to tame highlights without dulling colors.
    - Vibrant Anti-Burn (Rich Colors): APG vector guidance at 0.50 retaining 85% prompt momentum.
    - Strong Anti-Burn (High CFG Fix — Recommended for CFG 6+): heavy 0.70 rescale for higher CFG generations.
    Also supports legacy options `Disabled`, `Mild Rescale CFG`, `APG Vibrant`, `Aggressive Rescale`.
    """
    out = dict(params)
    mode = str(rescale_cfg_mode or "Preset Default").strip()
    if mode.startswith("Preset"):
        return out
    if mode.startswith("Off") or mode.startswith("Disabled"):
        out["rescale_cfg_enabled"] = False
        out["guidance_mode"] = "Disabled"
        out["rescale_cfg_multiplier"] = 0.0
        out["smart_auto_balance"] = False
    elif mode.startswith("Mild"):
        out["rescale_cfg_enabled"] = True
        out["guidance_mode"] = "Standard Rescale CFG"
        out["rescale_cfg_multiplier"] = 0.35
        out["apg_eta"] = 0.85
        out["smart_auto_balance"] = False
    elif mode.startswith("Vibrant") or mode.startswith("APG"):
        out["rescale_cfg_enabled"] = True
        out["guidance_mode"] = "APG Only"
        out["rescale_cfg_multiplier"] = 0.50
        out["apg_eta"] = 0.85
        out["smart_auto_balance"] = False
    elif mode.startswith("Strong") or mode.startswith("Aggressive"):
        out["rescale_cfg_enabled"] = True
        out["guidance_mode"] = "Standard Rescale CFG"
        out["rescale_cfg_multiplier"] = 0.70
        out["apg_eta"] = 0.85
        out["smart_auto_balance"] = False
    elif "Spectral 3-Band Strong" in mode:
        out["rescale_cfg_enabled"] = True
        out["guidance_mode"] = "Spectral 3-Band + APG Hybrid"
        out["rescale_cfg_multiplier"] = 1.0
        out["apg_eta"] = 0.85
        out["spectral_dc_scale"] = 0.62
        out["spectral_mid_scale"] = 1.06
        out["spectral_high_early"] = 0.72
        out["spectral_high_late"] = 1.06
        out["smart_auto_balance"] = False
    elif mode.startswith("Spectral 3-Band"):
        out["rescale_cfg_enabled"] = True
        out["guidance_mode"] = "Spectral 3-Band CFG"
        out["rescale_cfg_multiplier"] = 1.0
        out["apg_eta"] = 0.85
        out["spectral_dc_scale"] = 0.74
        out["spectral_mid_scale"] = 1.04
        out["spectral_high_early"] = 0.78
        out["spectral_high_late"] = 1.05
        out["smart_auto_balance"] = False
    return out


def apply_lighting_mode_override(
    params: Dict[str, Any],
    lighting_mode: str = "Preset Default (Standard)",
) -> Dict[str, Any]:
    """
    Applies the opt-in 3D Latent Relighting override on Simple and XY benchmark nodes.
    - Preset Default (Standard): leaves all lighting and latent sampling untouched.
    - Natural (Original Colors): subtle shadow deepening while maintaining exact colors.
    - Rich Shadows (De-Wash Ambient): cleans up washed-out ambient tones, boosts contrast.
    - Moody & Cinematic (Darker Backgrounds): low-key atmospheric lighting.
    - Midnight Noir (High Contrast & Rim Light): deep blacks and prominent rim highlights.
    - Bright & Airy (Fill Light): soft ambient fill lighting.
    - Dramatic Rim Light & Pop: strong directional rim highlights with punchy contrast.
    Also supports legacy strings: `True Base`, `Counter FreeU`, `Lock Base`, `Darker`, `Midnight`, `Brighter`, `Dramatic`.
    """
    out = dict(params)
    mode = str(lighting_mode or "Preset Default (Standard)").strip()
    out["lighting_mode"] = mode
    out["freeu_preserve_luminance"] = False
    out["latent_exposure_bias"] = 0.0
    out["latent_contrast_gain"] = 1.0
    out["latent_ambient_shift"] = 0.0
    out["latent_emissive_boost"] = 0.0
    out["latent_temp_shift"] = 0.0

    if mode.startswith("Preset"):
        out["pag_highpass_color_lock"] = False
        return out
    if mode.startswith("Natural") or mode.startswith("True Base"):
        out["pag_highpass_color_lock"] = True
        out["latent_exposure_bias"] = -0.12
        out["latent_ambient_shift"] = -0.14
        out["latent_emissive_boost"] = 0.04
        out["latent_contrast_gain"] = 1.02
    elif mode.startswith("Rich") or mode.startswith("Counter FreeU") or mode.startswith("Lock Base"):
        out["pag_highpass_color_lock"] = True
        out["latent_exposure_bias"] = -0.22
        out["latent_ambient_shift"] = -0.24
        out["latent_emissive_boost"] = 0.08
        out["latent_contrast_gain"] = 1.05
    elif mode.startswith("Moody") or mode.startswith("Darker"):
        out["pag_highpass_color_lock"] = True
        out["latent_exposure_bias"] = -0.38
        out["latent_ambient_shift"] = -0.40
        out["latent_emissive_boost"] = 0.14
        out["latent_contrast_gain"] = 1.08
    elif mode.startswith("Midnight"):
        out["pag_highpass_color_lock"] = True
        out["latent_exposure_bias"] = -0.54
        out["latent_ambient_shift"] = -0.56
        out["latent_emissive_boost"] = 0.24
        out["latent_temp_shift"] = -0.22
        out["latent_contrast_gain"] = 1.12
    elif mode.startswith("Bright"):
        out["pag_highpass_color_lock"] = False
        out["latent_exposure_bias"] = 0.34
        out["latent_ambient_shift"] = 0.36
        out["latent_emissive_boost"] = 0.05
        out["latent_temp_shift"] = 0.08
        out["latent_contrast_gain"] = 1.03
    elif mode.startswith("Dramatic"):
        out["pag_highpass_color_lock"] = True
        out["latent_exposure_bias"] = -0.18
        out["latent_ambient_shift"] = -0.26
        out["latent_emissive_boost"] = 0.28
        out["latent_contrast_gain"] = 1.16
    return out


def apply_freeu_mode_override(
    params: Dict[str, Any],
    freeu_mode: str = "Preset Default",
) -> Dict[str, Any]:
    """
    Applies the FreeU V2 override on Simple and XY benchmark nodes.
    - Preset Default: uses the tuned safe preset values (e.g. s2=0.85 for Anime).
    - Off (Best for Clean Hands & Limbs): completely disables FreeU hooks for pure native model anatomy.
    - Subtle Depth (Safe for Hands): very light depth touch (b1=1.02, b2=1.01, s1=0.99, s2=0.88).
    - Balanced Pop (Standard — Recommended): safe 3D depth pop with high limb protection (b1=1.03, b2=1.02, s1=0.98, s2=0.85).
    - Punchy Contrast (Strong): stronger stylization with protected skips (b1=1.05, b2=1.03, s1=0.96, s2=0.80).
    - Legacy Aggressive (High Risk): original aggressive FreeU (b1=1.08, b2=1.12, s1=0.94, s2=0.50). High risk of phantom limbs.
    Also supports legacy options `Gentle 2.5D`, `Balanced`, `Classic Aggressive`.
    """
    out = dict(params)
    mode = str(freeu_mode or "Preset Default").strip()
    if mode.isdigit() or not mode or mode.startswith("Preset"):
        return out
    if mode.startswith("Off"):
        out["freeu_enabled"] = False
        out["freeu_b1"] = 1.0
        out["freeu_b2"] = 1.0
        out["freeu_s1"] = 1.0
        out["freeu_s2"] = 1.0
        out["dit_freeu_enabled"] = False
        out["dit_attn_boost"] = 1.0
        out["dit_mlp_dampen"] = 1.0
        out["dit_mlp_hf_boost"] = 1.0
    elif mode.startswith("Subtle"):
        out["freeu_enabled"] = True
        out["freeu_b1"] = 1.02
        out["freeu_b2"] = 1.01
        out["freeu_s1"] = 0.99
        out["freeu_s2"] = 0.88
        out["freeu_start"] = 0.35
        out["freeu_end"] = 0.50
        out["dit_freeu_enabled"] = True
        out["dit_attn_boost"] = 1.04
        out["dit_mlp_dampen"] = 0.90
        out["dit_mlp_hf_boost"] = 1.02
        out["dit_freeu_start"] = 0.35
        out["dit_freeu_end"] = 0.58
    elif mode.startswith("Balanced") or mode.startswith("Gentle"):
        out["freeu_enabled"] = True
        out["freeu_b1"] = 1.03
        out["freeu_b2"] = 1.02
        out["freeu_s1"] = 0.98
        out["freeu_s2"] = 0.85
        out["freeu_start"] = 0.35
        out["freeu_end"] = 0.50
        out["dit_freeu_enabled"] = True
        out["dit_attn_boost"] = 1.07
        out["dit_mlp_dampen"] = 0.85
        out["dit_mlp_hf_boost"] = 1.05
        out["dit_freeu_start"] = 0.35
        out["dit_freeu_end"] = 0.62
    elif mode.startswith("Punchy"):
        out["freeu_enabled"] = True
        out["freeu_b1"] = 1.05
        out["freeu_b2"] = 1.03
        out["freeu_s1"] = 0.96
        out["freeu_s2"] = 0.80
        out["freeu_start"] = 0.35
        out["freeu_end"] = 0.52
        out["dit_freeu_enabled"] = True
        out["dit_attn_boost"] = 1.11
        out["dit_mlp_dampen"] = 0.78
        out["dit_mlp_hf_boost"] = 1.08
        out["dit_freeu_start"] = 0.35
        out["dit_freeu_end"] = 0.66
    elif mode.startswith("Legacy") or mode.startswith("Classic"):
        out["freeu_enabled"] = True
        out["freeu_b1"] = 1.08
        out["freeu_b2"] = 1.12
        out["freeu_s1"] = 0.94
        out["freeu_s2"] = 0.50
        out["freeu_start"] = 0.24
        out["freeu_end"] = 0.48
        out["dit_freeu_enabled"] = True
        out["dit_attn_boost"] = 1.15
        out["dit_mlp_dampen"] = 0.72
        out["dit_mlp_hf_boost"] = 1.10
        out["dit_freeu_start"] = 0.28
        out["dit_freeu_end"] = 0.68
    return out


def apply_dit_freeu_mode_override(
    params: Dict[str, Any],
    dit_freeu_mode: str = "Preset Default (Off)",
) -> Dict[str, Any]:
    """
    Applies the DiT FreeU (Attention vs. MLP Residual Spectral Balancer) override on DiT Simple nodes.
    """
    out = dict(params)
    mode = str(dit_freeu_mode or "Preset Default (Off)").strip()
    if not mode or mode.startswith("Preset"):
        return out
    if mode.startswith("Off"):
        out["dit_freeu_enabled"] = False
        out["dit_attn_boost"] = 1.0
        out["dit_mlp_dampen"] = 1.0
        out["dit_mlp_hf_boost"] = 1.0
    elif mode.startswith("Subtle"):
        out["dit_freeu_enabled"] = True
        out["dit_attn_boost"] = 1.04
        out["dit_mlp_dampen"] = 0.90
        out["dit_mlp_hf_boost"] = 1.02
        out["dit_freeu_start"] = 0.35
        out["dit_freeu_end"] = 0.58
    elif mode.startswith("Balanced"):
        out["dit_freeu_enabled"] = True
        out["dit_attn_boost"] = 1.07
        out["dit_mlp_dampen"] = 0.85
        out["dit_mlp_hf_boost"] = 1.05
        out["dit_freeu_start"] = 0.35
        out["dit_freeu_end"] = 0.62
    elif mode.startswith("Crisp Realism"):
        out["dit_freeu_enabled"] = True
        out["dit_attn_boost"] = 1.06
        out["dit_mlp_dampen"] = 0.82
        out["dit_mlp_hf_boost"] = 1.10
        out["dit_freeu_start"] = 0.35
        out["dit_freeu_end"] = 0.68
    elif mode.startswith("Anime"):
        out["dit_freeu_enabled"] = True
        out["dit_attn_boost"] = 1.08
        out["dit_mlp_dampen"] = 0.84
        out["dit_mlp_hf_boost"] = 1.01
        out["dit_freeu_start"] = 0.35
        out["dit_freeu_end"] = 0.60
    elif mode.startswith("Punchy"):
        out["dit_freeu_enabled"] = True
        out["dit_attn_boost"] = 1.11
        out["dit_mlp_dampen"] = 0.78
        out["dit_mlp_hf_boost"] = 1.08
        out["dit_freeu_start"] = 0.35
        out["dit_freeu_end"] = 0.66
    return out


def apply_split_brain_mode_override(
    params: Dict[str, Any],
    split_brain_mode: str = "Preset Default (Off)",
) -> Dict[str, Any]:
    """
    Applies the Split-Brain Timestep (Depth-Wise Sigma / AdaLN Decoupler) override for Simple & XY nodes.
    """
    out = dict(params)
    mode = str(split_brain_mode or "Preset Default (Off)").strip()
    if not mode or mode.startswith("Preset"):
        return out
    if mode.startswith("Off"):
        out["split_brain_enabled"] = False
        out["split_brain_tilt"] = 0.0
    elif mode.startswith("Subtle"):
        out["split_brain_enabled"] = True
        out["split_brain_tilt"] = 0.08
        out["split_brain_start"] = 0.35
        out["split_brain_end"] = 0.80
    elif mode.startswith("Crisp"):
        out["split_brain_enabled"] = True
        out["split_brain_tilt"] = 0.14
        out["split_brain_start"] = 0.35
        out["split_brain_end"] = 0.82
    elif mode.startswith("Deep"):
        out["split_brain_enabled"] = True
        out["split_brain_tilt"] = 0.22
        out["split_brain_start"] = 0.30
        out["split_brain_end"] = 0.85
    elif mode.startswith("Reverse"):
        out["split_brain_enabled"] = True
        out["split_brain_tilt"] = -0.12
        out["split_brain_start"] = 0.30
        out["split_brain_end"] = 0.78
    return out


def apply_upscale_reduction(params: Dict[str, Any], reduction_mode: str) -> Dict[str, Any]:
    """
    Applies the 4-level Highres / BBox / SEGS / USDU Reduction to `params`.
    Crucially keeps PAG + FreeU V2 + Detail Daemon + Rescale CFG active together
    so close-ups and large-context BBox passes retain their sharpness, while
    progressively shortening start/end windows and scaling down multipliers to prevent
    tile hallucinations or background character spawning.
    """
    out = dict(params)
    mode = str(reduction_mode or "None").strip()
    if mode.startswith("None") or mode.startswith("Off"):
        return out

    if mode.startswith("Medium"):
        # ~50% reduction for large-context / mild highres passes
        out["detail_amount"] = round(float(out.get("detail_amount", 0.14)) * 0.50, 3)
        out["dd_start"] = round(max(float(out.get("dd_start", 0.20)), 0.38), 2)
        out["dd_end"] = round(min(float(out.get("dd_end", 0.80)), 0.80), 2)
        out["dd_fade"] = round(max(float(out.get("dd_fade", 0.10)), 0.18), 2)

        out["hf_noise_amount"] = round(float(out.get("hf_noise_amount", 0.06)) * 0.50, 3)

        out["pag_scale"] = round(float(out.get("pag_scale", 1.25)) * 0.35, 2)
        out["pag_start"] = round(max(float(out.get("pag_start", 0.10)), 0.38), 2)
        out["pag_end"] = round(min(float(out.get("pag_end", 0.75)), 0.72), 2)

        out["sag_enabled"] = False
        out["sag_scale"] = 0.0

        out["freeu_enabled"] = False
        out["freeu_b1"] = 1.0
        out["freeu_b2"] = 1.0
        out["freeu_s1"] = 1.0
        out["freeu_s2"] = 1.0
        out["dit_freeu_enabled"] = False
        out["dit_attn_boost"] = 1.0
        out["dit_mlp_dampen"] = 1.0
        out["dit_mlp_hf_boost"] = 1.0
        out["split_brain_tilt"] = round(float(out.get("split_brain_tilt", 0.0)) * 0.40, 3)
        out["split_brain_start"] = round(max(float(out.get("split_brain_start", 0.35)), 0.42), 2)

        out["cads_enabled"] = False
        out["cads_creativity"] = 0.0
        out["weirdness_enabled"] = False
        out["weirdness_amount"] = 0.0

        out["attn_focus_enabled"] = False
        out["attn_focus_scale"] = 1.0

        # Standard Rescale CFG is model-level CFG variance calibration (essential on V-Pred checkpoints
        # at consistent 0.65-0.70 across base & highres passes), NOT a spatial hallucination hook.
        # Only scale down APG/Spectral multipliers on Medium/High tile protection.
        if str(out.get("guidance_mode", "")) != "Standard Rescale CFG":
            out["rescale_cfg_multiplier"] = round(float(out.get("rescale_cfg_multiplier", 0.0)) * 0.50, 3)

    elif mode.startswith("High"):
        # ~75% reduction: completely disables all spatial distortion hooks (PAG, SAG, FreeU, CADS, Weirdness, Attn Focus)
        # leaving only a gentle late-step Detail Daemon polish and mild rescale so tiles never hallucinate limbs
        out["detail_amount"] = round(float(out.get("detail_amount", 0.14)) * 0.25, 3)
        out["dd_start"] = round(max(float(out.get("dd_start", 0.20)), 0.45), 2)
        out["dd_end"] = round(min(float(out.get("dd_end", 0.80)), 0.78), 2)
        out["dd_fade"] = round(max(float(out.get("dd_fade", 0.10)), 0.22), 2)

        out["hf_noise_enabled"] = False
        out["hf_noise_amount"] = 0.0

        out["pag_enabled"] = False
        out["pag_scale"] = 0.0

        out["sag_enabled"] = False
        out["sag_scale"] = 0.0

        out["freeu_enabled"] = False
        out["freeu_b1"] = 1.0
        out["freeu_b2"] = 1.0
        out["freeu_s1"] = 1.0
        out["freeu_s2"] = 1.0
        out["dit_freeu_enabled"] = False
        out["dit_attn_boost"] = 1.0
        out["dit_mlp_dampen"] = 1.0
        out["dit_mlp_hf_boost"] = 1.0
        out["split_brain_enabled"] = False
        out["split_brain_tilt"] = 0.0

        out["cads_enabled"] = False
        out["cads_creativity"] = 0.0
        out["weirdness_enabled"] = False
        out["weirdness_amount"] = 0.0

        out["attn_focus_enabled"] = False
        out["attn_focus_scale"] = 1.0

        if str(out.get("guidance_mode", "")) != "Standard Rescale CFG":
            out["rescale_cfg_multiplier"] = round(float(out.get("rescale_cfg_multiplier", 0.0)) * 0.25, 3)

    elif mode.startswith("Full"):
        # 100% true bypass on partial-denoise schedules:
        # Turn off ALL Refiner hooks during upscaling/tiling passes while preserving full-denoise base snapshot!
        out["detail_amount"] = 0.0
        out["hf_noise_enabled"] = False
        out["hf_noise_amount"] = 0.0
        out["pag_enabled"] = False
        out["pag_scale"] = 0.0
        out["sag_enabled"] = False
        out["sag_scale"] = 0.0
        out["freeu_enabled"] = False
        out["freeu_b1"] = 1.0
        out["freeu_b2"] = 1.0
        out["freeu_s1"] = 1.0
        out["freeu_s2"] = 1.0
        out["dit_freeu_enabled"] = False
        out["dit_attn_boost"] = 1.0
        out["dit_mlp_dampen"] = 1.0
        out["dit_mlp_hf_boost"] = 1.0
        out["split_brain_enabled"] = False
        out["split_brain_tilt"] = 0.0
        out["cads_enabled"] = False
        out["cads_creativity"] = 0.0
        out["weirdness_enabled"] = False
        out["weirdness_amount"] = 0.0
        out["attn_focus_enabled"] = False
        out["attn_focus_scale"] = 1.0
        out["rescale_cfg_enabled"] = False
        out["rescale_cfg_multiplier"] = 0.0
        out["guidance_mode"] = "Disabled"
        out["cfg_schedule_enabled"] = False

    return out


# Plain-English practical advice tooltips for Simple nodes
SIMPLE_SETTING_OVERVIEWS: Dict[str, str] = {
    "target_architecture": (
        "Pick which DiT model family you're using (Anima, Krea 2 RAW/Turbo, Ideogram 4 FP8) or leave on Auto-Detect. "
        "It automatically hides or disables anything incompatible with your model."
    ),
    "preset": (
        "Quick-start style & strength picker. Anime = smooth skin/gradients + sharp eyes; Hardline = bold cel-shaded ink lines; "
        "Realism = skin pores & fabric weave; Backgrounds = deep scenery & foliage. Start on Medium or High."
    ),
    "cads_mode": (
        "Pose & framing variety on the same seed. Leave on Preset Default or Off for exact seed locking; "
        "pick Subtle or Medium if characters look stiff or repetitive across seeds."
    ),
    "weirdness_mode": (
        "Creative camera & scene shake-up. Adds coherent early waves without ruining your prompt tags. "
        "Leave Off for predictable outputs, or try Subtle Creative Flair / Bold Scene Re-Mix for fresh compositions."
    ),
    "attention_guidance": (
        "Controls extra structure passes. 'Enhanced Clarity (PAG — Recommended)' cleans up hands, eyes, and line intersections. "
        "Pick 'Off (Fastest Speed)' if you want maximum it/s speed."
    ),
    "rescale_cfg_mode": (
        "Color & highlight anti-burn saver. Leave on Preset Default / Off for 100% punchy native colors. "
        "If CFG 6+ looks fried or neon, pick 'Spectral 3-Band' (best balance of crisp anatomy + clean lighting) or 'Vibrant Anti-Burn'."
    ),
    "lighting_mode": (
        "Non-destructive scene relighting (shifts shadows & rim light without changing pose or seed). "
        "Leave on Preset Default for base model lighting, or pick Rich Shadows / Moody & Cinematic for darker atmospheres."
    ),
    "freeu_mode": (
        "(SDXL only) Adds 3D depth and contrast pop. 'Balanced Pop' is safe for hands; "
        "set to 'Off' if multi-character scenes ever show extra fingers or limb quirks."
    ),
    "dit_freeu_mode": (
        "(DiT only — 0% speed penalty) Cleans up muddy 'plastic DiT skin' and sharpens subject focus on Anima, Krea 2, Ideogram 4, and Flux. "
        "Try 'Balanced 3D Pop (Recommended)' or 'Crisp Realism & Micro-Texture'."
    ),
    "split_brain_mode": (
        "(SDXL & DiT — 0% speed penalty) Makes early layers lock cleaner anatomy while keeping late layers softer longer for richer textures. "
        "Try 'Crisp Anatomy + Rich Texture (+0.14 — Recommended)' for an effortless quality lift."
    ),
    "highres_bbox_reduction": (
        "CRITICAL when upscaling: Use 'None' on your 1MP base KSampler. Use 'Medium' or 'High' on a second Refiner node wired into "
        "external tiled upscalers, FaceDetailer, or SEGS detailers so tiles never over-sharpen or spawn miniature background clones."
    ),
    "preview_steps": (
        "Step count used only to draw the preview diagnostic chart and simulated SIGMAS output (match your KSampler steps for accurate previewing)."
    ),
    "sigmas_opt": (
        "Optional: plug in an external SIGMAS schedule if you use custom schedulers, so the node scales Detail Daemon and the preview chart to your exact schedule."
    ),
}

# Detailed technical hover tooltips for Advanced, Universal & Probe nodes
SETTING_OVERVIEWS: Dict[str, str] = {
    "target_architecture": (
        "Target model architecture (SDXL UNet vs. Anima Cosmos DiT, Krea 2 MMDiT, Krea 2 Turbo, Ideogram 4 FP8). "
        "Auto-Detect inspects diffusion_model block structure and model_sampling sigma_max; incompatible subsystems are automatically bypassed."
    ),
    "preset": (
        "Auto-fills all Advanced sliders to a curated baseline (Anime / Hardline / Realism x Low–Ultra, or Backgrounds). "
        "Choose 'Custom' to lock your exact manual slider values without preset overrides."
    ),
    "highres_bbox_reduction": (
        "4-level dampening applied ONLY on partial-denoise schedules (Hires Fix, FaceDetailer, SEGS, tiled upscalers) while preserving 100% base generation "
        "seed consistency: None = 100% strength | Medium = 50% Detail/Rescale, 35% PAG, FreeU/DiT FreeU off, Split-Brain 40% | "
        "High = 25% late-step Detail Daemon only | Full Bypass = 0 hooks on partial passes & base."
    ),
    "attention_guidance": (
        "Overrides PAG / SAG attention guidance passes: Off (native 1x forward speed), PAG Only (1 extra pass perturbing middle_block self-attn to identity), "
        "SAG Only (UNet Gaussian-blurred high-attention pass), or Both (4 passes/step)."
    ),
    "rescale_cfg_mode": (
        "Selects high-CFG protection in v-prediction (SDXL) or x0 (DiT) space: Off (native dynamic range), Mild/Strong Rescale CFG (global std matching), "
        "APG (orthogonal + parallel eta projection), or Spectral 3-Band CFG (independent DC lighting, mid anatomy, and late-ramped HF texture bands)."
    ),
    "lighting_mode": (
        "Opt-in 3D spatially-selective latent relighting active across t=[0.28, 0.96] (0% layout/pose drift): separates denoised x0 into low/high frequencies, "
        "modulates latent luminance/temperature channels (SDXL 4ch & DiT 16ch bases), and restores 100% high-frequency detail."
    ),
    "freeu_mode": (
        "SDXL UNet FreeU V2 preset override controlling backbone amplification (b1/b2) and skip-connection Fourier attenuation (s1/s2). "
        "Safe modes start at t >= 0.35 with s2 >= 0.80 to protect silhouette & hand anatomy."
    ),
    "cads_mode": (
        "Overrides Condition-Annealed Diffusion Sampling (cads_creativity + cads_end) to inject cosine-annealed Gaussian noise into text conditioning "
        "and mid-band (12%–42% Nyquist) latent perturbations during early steps."
    ),
    "weirdness_mode": (
        "Overrides Spectral 1/f Pink Waves + Orthogonal Concept Rotation strength during genesis steps (0%–25%), altering framing/camera without losing prompt tags."
    ),
    "weirdness_enabled": (
        "Enables Spectral 1/f ('Pink / Pyramid') Latent Wave Injection + Orthogonal Prompt Drift (r_perp = r - proj_c(r)) during "
        "genesis steps (0.0 to weirdness_end) to mutate camera angles and staging while preserving prompt vector alignment."
    ),
    "weirdness_amount": (
        "Cosine-annealed intensity of the Weirdness engine (0.0 to 1.0). "
        "0.15–0.25 = subtle framing/prop shift; 0.40–0.55 = scene restaging; 0.75–1.0 = full compositional mutation."
    ),
    "weirdness_end": (
        "Normalized step fraction (0.05 to 0.45) where Weirdness spectral waves and orthogonal concept rotation cosine-anneal to 0.0."
    ),
    "attn_focus_enabled": (
        "Enables Step-Gated Self-Attention QK Temperature Focus via attn1_patch (0% speed penalty, FlashAttention/SDPA compatible). "
        "Scales Q and K by sqrt(eff_scale) while leaving V untouched so fine features lock sharper."
    ),
    "attn_focus_scale": (
        "Self-Attention QK temperature multiplier (1.0 = normal; effective boost = 1 + 0.5*(scale-1)). "
        "1.06–1.18 sharpens irises, buckles, foliage, and line intersections without noise."
    ),
    "attn_focus_start": "Normalized step progress (0.0–1.0) where Attention Temperature Focus activates.",
    "attn_focus_end": "Normalized step progress (0.0–1.0) where Attention Temperature Focus deactivates.",
    "detail_daemon_enabled": (
        "Enables Detail Daemon lying-sigma modulation inside model_function_wrapper: feeds a curved effective sigma to the denoiser "
        "(3.5x calibrated scale on UNet, 2.5x on Flow-Matching) to carve micro-detail without altering sampler step count."
    ),
    "detail_amount": (
        "Peak Detail Daemon curvature (-1.0 to +1.0). Positive values lower effective sigma to sharpen micro-texture; negative values smooth surfaces. "
        "Typical working range: +0.10 to +0.25 on SDXL | +0.15 to +0.40 on DiT."
    ),
    "dd_start": (
        "Normalized step progress (0.0–1.0) where Detail Daemon engages. "
        "Keeping dd_start >= 0.35 protects global anatomy & silhouettes; >= 0.25 protects Ideogram 4 typography."
    ),
    "dd_end": (
        "Normalized step progress (0.0–1.0) where Detail Daemon ends. "
        "Ending at 0.78–0.86 gives the sampler clean final steps to settle residual noise."
    ),
    "dd_bias": (
        "Peak position within [dd_start, dd_end] (0.01 = early peak, 0.50 = symmetric bell, 0.99 = late peak)."
    ),
    "dd_exponent": (
        "Curve power exponent (0.1–5.0). <1.0 widens the active plateau; >1.0 narrows and sharpens the peak."
    ),
    "dd_start_offset": "Baseline sigma multiplier offset held before dd_start (-0.5 to +0.5).",
    "dd_end_offset": "Baseline sigma multiplier offset held after dd_end (-0.5 to +0.5).",
    "dd_fade": "Edge taper ratio (0.0 to 0.95) for smooth cosine ramp-in/out at dd_start and dd_end.",
    "dd_smooth": "Applies half-cosine interpolation across [dd_start, dd_end] for smooth step-to-step sigma transitions.",
    "dd_cfg_scale_override": "Multiplier override for Detail Daemon curvature inside the model wrapper (0.0 = default calibrated 1.0x).",
    "hf_noise_enabled": (
        "Injects deterministic zero-mean 2D FFT high-pass filtered Gaussian micro-noise scaled by sigma * dd_envelope * 0.12 "
        "to seed pores, hair strands, and fabric weave on deterministic samplers (Euler / DPM++ 2M). Off on flat Anime/Hardline presets."
    ),
    "hf_noise_amount": "Amplitude of high-frequency Fourier micro-noise injection (typical: 0.03–0.16; >0.25 risks visible grain).",
    "hf_noise_seed_offset": "Deterministic RNG seed offset shared by HF Micro-Noise, CADS, and Weirdness.",
    "cads_enabled": (
        "Condition-Annealed Diffusion Sampling: adds cosine-annealed noise to prompt embeddings (c_crossattn, y, txt) "
        "plus 12%–42% Nyquist band-pass latent perturbation when creativity > 0.15."
    ),
    "cads_creativity": "Initial CADS conditioning noise amplitude at t=0.0 (typical: 0.08–0.22; >0.35 risks prompt drift).",
    "cads_end": "Normalized step progress (0.05–0.50) where CADS annealing reaches 0.0.",
    "pag_enabled": (
        "Perturbed-Attention Guidance (runs 1 extra conditional pass on middle_block with self-attention replaced by identity V). "
        "Auto-bypassed on partial-denoise/tiled schedules to prevent duplicate limbs."
    ),
    "pag_scale": "PAG guidance strength (0.0–10.0; recommended: 0.40–1.50 on SDXL/DiT, >2.5 risks edge halos).",
    "pag_start": "Normalized step progress where PAG activates (>=0.35 preserves initial silhouette).",
    "pag_end": "Normalized step progress where PAG deactivates.",
    "sag_enabled": (
        "Self-Attention Guidance (SDXL UNet only — adds 1 extra pass on Gaussian-blurred high-attention regions). "
        "Auto-bypassed on DiTs and tiled schedules."
    ),
    "sag_scale": "SAG guidance scale (0.0–5.0; typical: 0.35–0.55).",
    "sag_blur_sigma": "2D separable Gaussian blur sigma applied to high-attention SAG masks (0.1–10.0).",
    "sag_start": "Normalized step progress where SAG activates.",
    "sag_end": "Normalized step progress where SAG deactivates.",
    "freeu_enabled": (
        "FreeU V2 (SDXL UNet only — auto-bypassed on DiTs & partial-denoise tiles): modulates output_blocks backbone (b1/b2) "
        "with saliency focusing (hidden_mean**1.5) and skip connections (s1/s2) via cached 2D FFT masks."
    ),
    "freeu_b1": "Stage 1 (1280ch) UNet backbone multiplier (1.0 = neutral; 1.02–1.10 recommended).",
    "freeu_b2": "Stage 2 (640ch) UNet backbone multiplier (1.0 = neutral; 1.01–1.12 recommended).",
    "freeu_s1": "Stage 1 (1280ch) skip-connection low-frequency scale (1.0 = neutral; 0.92–0.99).",
    "freeu_s2": "Stage 2 (640ch) skip-connection low-frequency scale (>=0.80 protects hands/limbs; lower values stylize).",
    "freeu_start": "Normalized step progress where FreeU V2 activates (>=0.35 protects base anatomy).",
    "freeu_end": "Normalized step progress where FreeU V2 deactivates (keep <=0.55 to avoid plastic skin).",
    "rescale_cfg_enabled": "Enables sampler_cfg_function for APG, Rescale CFG, or Spectral 3-Band CFG.",
    "guidance_mode": (
        "CFG shaping mode in v-prediction (SDXL) or x0 (DiT) space: "
        "APG + Rescale Hybrid | APG Only | Standard Rescale CFG | Disabled | "
        "Spectral 3-Band CFG (radial 2D rfftn 3-band guidance) | Spectral 3-Band + APG Hybrid."
    ),
    "rescale_cfg_multiplier": "Blend weight (0.0 = raw CFG, 1.0 = full selected guidance mode; use 1.0 for pure Spectral 3-Band).",
    "apg_eta": "APG parallel-component retention (0.0 = strictly orthogonal to cond, 0.20–0.85 = balanced saturation, 1.0 = raw CFG).",
    "smart_auto_balance": (
        "Automatically dips effective CFG by up to 15% during overlapping Detail Daemon + PAG peak steps to avoid highlight clipping."
    ),
    "spectral_dc_scale": (
        "Spectral 3-Band CFG: DC / Macro-Lighting radial band gain (0%–6% Nyquist). "
        "0.40–0.65 tames high-CFG highlight burn and neon color cast without washing out midtones."
    ),
    "spectral_mid_scale": (
        "Spectral 3-Band CFG: Mid structural/anatomy radial band gain (6%–36% Nyquist). "
        "1.05–1.20 locks poses, hands, and silhouettes (gently settles after t=0.72)."
    ),
    "spectral_high_early": (
        "Spectral 3-Band CFG: Early high-frequency band gain (>36% Nyquist, t <= 0.42). "
        "0.60–0.80 prevents early lineart ringing and crunchy noise."
    ),
    "spectral_high_late": (
        "Spectral 3-Band CFG: Late high-frequency band gain (>36% Nyquist, smoothly ramped across t=0.42..0.86). "
        "1.02–1.15 sharpens final skin pores, eyelashes, and lineart polish."
    ),
    "dit_freeu_mode": (
        "DiT FreeU preset override (DiT only, 0 extra passes): balances saliency-focused Attention residuals against "
        "orthonormal 2D Fourier MLP low-pass dampening & HF texture boost."
    ),
    "dit_freeu_enabled": (
        "Enables DiT FreeU (Attention vs. MLP Residual Spectral Balancer) across mid-depth transformer blocks "
        "with zero-frequency (0,0) DC shadow locking and automatic hook cleanup (0 extra passes)."
    ),
    "dit_attn_boost": "DiT FreeU: Saliency-focused (energy**1.5) Attention residual gain (1.04–1.12 locks subject structure).",
    "dit_mlp_dampen": "DiT FreeU: Orthonormal 2D Fourier low-frequency MLP attenuation (0.75–0.92 clears muddy blobs; DC preserved).",
    "dit_mlp_hf_boost": "DiT FreeU: High-frequency MLP residual gain (1.00–1.12 sharpens micro-surface texture).",
    "dit_freeu_start": "Normalized step progress where DiT FreeU activates (>=0.35 preserves base composition).",
    "dit_freeu_end": "Normalized step progress where DiT FreeU deactivates (0.58–0.68 recommended).",
    "split_brain_mode": (
        "Split-Brain Timestep preset override (SDXL + DiT, 0 extra passes): decouples sigma/AdaLN conditioning across block depth."
    ),
    "split_brain_enabled": (
        "Enables Split-Brain Timestep (Depth-Wise Sigma / AdaLN Decoupler) across SDXL ResBlocks and Flux/Krea2/Anima/Ideogram4 blocks "
        "modulated by a smooth sin(pi*u)^0.85 envelope inside [split_brain_start, split_brain_end]."
    ),
    "split_brain_tilt": (
        "Depth-wise fractional timestep tilt (-0.30 to +0.30). Positive (+0.08 to +0.22) leads early blocks to lower sigma "
        "(crisp anatomy) and lags late blocks to higher sigma (rich surface detail); negative reverses the gradient."
    ),
    "split_brain_start": "Normalized step progress where Split-Brain depth decoupling activates.",
    "split_brain_end": "Normalized step progress where Split-Brain depth decoupling returns to uniform sigma.",
    "preview_steps": "Number of steps used to simulate the output SIGMAS tensor and render the 1920x1160 DIAGNOSTIC_GRAPH.",
}
