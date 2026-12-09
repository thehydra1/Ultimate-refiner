import { app } from "/scripts/app.js";

/**
 * ComfyUI Ultimate Refiner Frontend UI Extension
 * Auto-synced with `core/presets.py` & `core/color_enhancer.py`.
 * Supports:
 * - Ultimate Refiner - SDXL (Simple)
 * - Ultimate Refiner - SDXL (Advanced)
 * - Ultimate Refiner - DiT (Simple)
 * - Ultimate Refiner - DiT (Advanced)
 * - Ultimate Refiner - Color & Lighting (Advanced)
 */

const DISABLED_BY_ARCH = {
    "SDXL": [
        "dit_freeu_enabled",
        "dit_attn_boost",
        "dit_mlp_dampen",
        "dit_mlp_hf_boost",
        "dit_freeu_start",
        "dit_freeu_end"
    ],
    "Anima": [
        "sag_enabled",
        "sag_scale",
        "sag_blur_sigma",
        "sag_start",
        "sag_end",
        "freeu_enabled",
        "freeu_b1",
        "freeu_b2",
        "freeu_s1",
        "freeu_s2",
        "freeu_start",
        "freeu_end"
    ],
    "Krea 2 RAW": [
        "sag_enabled",
        "sag_scale",
        "sag_blur_sigma",
        "sag_start",
        "sag_end",
        "freeu_enabled",
        "freeu_b1",
        "freeu_b2",
        "freeu_s1",
        "freeu_s2",
        "freeu_start",
        "freeu_end"
    ],
    "Krea 2 Turbo": [
        "cads_enabled",
        "cads_creativity",
        "cads_end",
        "pag_enabled",
        "pag_scale",
        "pag_start",
        "pag_end",
        "sag_enabled",
        "sag_scale",
        "sag_blur_sigma",
        "sag_start",
        "sag_end",
        "freeu_enabled",
        "freeu_b1",
        "freeu_b2",
        "freeu_s1",
        "freeu_s2",
        "freeu_start",
        "freeu_end",
        "dit_freeu_enabled",
        "dit_attn_boost",
        "dit_mlp_dampen",
        "dit_mlp_hf_boost",
        "dit_freeu_start",
        "dit_freeu_end",
        "split_brain_enabled",
        "split_brain_tilt",
        "split_brain_start",
        "split_brain_end",
        "rescale_cfg_enabled",
        "guidance_mode",
        "rescale_cfg_multiplier",
        "apg_eta",
        "smart_auto_balance",
        "spectral_dc_scale",
        "spectral_mid_scale",
        "spectral_high_early",
        "spectral_high_late"
    ],
    "Ideogram 4 FP8": [
        "sag_enabled",
        "sag_scale",
        "sag_blur_sigma",
        "sag_start",
        "sag_end",
        "freeu_enabled",
        "freeu_b1",
        "freeu_b2",
        "freeu_s1",
        "freeu_s2",
        "freeu_start",
        "freeu_end"
    ],
    "Auto-Detect": [],
    "SDXL (UNet)": [
        "dit_freeu_enabled",
        "dit_attn_boost",
        "dit_mlp_dampen",
        "dit_mlp_hf_boost",
        "dit_freeu_start",
        "dit_freeu_end"
    ],
    "Anima (Cosmos DiT)": [
        "sag_enabled",
        "sag_scale",
        "sag_blur_sigma",
        "sag_start",
        "sag_end",
        "freeu_enabled",
        "freeu_b1",
        "freeu_b2",
        "freeu_s1",
        "freeu_s2",
        "freeu_start",
        "freeu_end"
    ],
    "Krea 2 RAW (MMDiT)": [
        "sag_enabled",
        "sag_scale",
        "sag_blur_sigma",
        "sag_start",
        "sag_end",
        "freeu_enabled",
        "freeu_b1",
        "freeu_b2",
        "freeu_s1",
        "freeu_s2",
        "freeu_start",
        "freeu_end"
    ],
    "Krea 2 Turbo (Distilled 8-Step)": [
        "cads_enabled",
        "cads_creativity",
        "cads_end",
        "pag_enabled",
        "pag_scale",
        "pag_start",
        "pag_end",
        "sag_enabled",
        "sag_scale",
        "sag_blur_sigma",
        "sag_start",
        "sag_end",
        "freeu_enabled",
        "freeu_b1",
        "freeu_b2",
        "freeu_s1",
        "freeu_s2",
        "freeu_start",
        "freeu_end",
        "dit_freeu_enabled",
        "dit_attn_boost",
        "dit_mlp_dampen",
        "dit_mlp_hf_boost",
        "dit_freeu_start",
        "dit_freeu_end",
        "split_brain_enabled",
        "split_brain_tilt",
        "split_brain_start",
        "split_brain_end",
        "rescale_cfg_enabled",
        "guidance_mode",
        "rescale_cfg_multiplier",
        "apg_eta",
        "smart_auto_balance",
        "spectral_dc_scale",
        "spectral_mid_scale",
        "spectral_high_early",
        "spectral_high_late"
    ],
    "Ideogram 4 FP8 (Single-Stream DiT)": [
        "sag_enabled",
        "sag_scale",
        "sag_blur_sigma",
        "sag_start",
        "sag_end",
        "freeu_enabled",
        "freeu_b1",
        "freeu_b2",
        "freeu_s1",
        "freeu_s2",
        "freeu_start",
        "freeu_end"
    ]
};
const SDXL_PRESET_DATA = {
    "Custom": {
        "description": "Manual control mode \u2014 uses the exact slider values configured on the node.",
        "values": null
    },
    "SDXL Base Default": {
        "description": "Balanced everyday starting point for SDXL (Illustrious, NoobAI, Pony, Photoreal; EPS & V-Pred). Enables Detail Daemon (0.12) and tamed PAG (0.50) at safe post-silhouette values.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.12,
            "dd_start": 0.35,
            "dd_end": 0.78,
            "dd_bias": 0.58,
            "dd_exponent": 1.0,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.05,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.5,
            "pag_start": 0.35,
            "pag_end": 0.6,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.0,
            "apg_eta": 0.85,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anime - Low": {
        "description": "Smooth, borderless/soft-lined anime and 2.5D shading. Zero HF micro-noise for silky gradients, tamed clarity PAG (0.40) starting post-silhouette (0.35), clean anatomy, and zero SAG overhead.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.1,
            "dd_start": 0.35,
            "dd_end": 0.75,
            "dd_bias": 0.46,
            "dd_exponent": 0.85,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.06,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.4,
            "pag_start": 0.35,
            "pag_end": 0.6,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.2,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.02,
            "freeu_b2": 1.01,
            "freeu_s1": 0.99,
            "freeu_s2": 0.9,
            "freeu_start": 0.35,
            "freeu_end": 0.48,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.68,
            "apg_eta": 0.24,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anime - Medium": {
        "description": "Balanced profile for smooth anime and 2.5D illustration. Combines zero-grain Detail Daemon (0.14) with post-silhouette PAG (0.50) to preserve clean anatomy and smooth background gradients.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.14,
            "dd_start": 0.35,
            "dd_end": 0.78,
            "dd_bias": 0.48,
            "dd_exponent": 0.85,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.5,
            "pag_start": 0.35,
            "pag_end": 0.6,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.2,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.7,
            "apg_eta": 0.22,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anime - High": {
        "description": "High-detail volumetric anime profile. Enhances surface shading, specular highlights, and rim lighting (dd=0.19, pag=0.58) without adding grain.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.19,
            "dd_start": 0.35,
            "dd_end": 0.82,
            "dd_bias": 0.64,
            "dd_exponent": 1.05,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.05,
            "cads_end": 0.18,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.14,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.58,
            "pag_start": 0.35,
            "pag_end": 0.62,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.2,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.02,
            "freeu_b2": 1.01,
            "freeu_s1": 0.99,
            "freeu_s2": 0.88,
            "freeu_start": 0.35,
            "freeu_end": 0.48,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.2,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anime - Ultra": {
        "description": "Maximum detail intensity for 2.5D anime. Combines late-biased Detail Daemon (0.24), PAG (0.68), and gentle CADS (0.08) for deep volumetric shading.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.24,
            "dd_start": 0.35,
            "dd_end": 0.84,
            "dd_bias": 0.68,
            "dd_exponent": 1.1,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.08,
            "cads_end": 0.2,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.18,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.68,
            "pag_start": 0.35,
            "pag_end": 0.64,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.4,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.86,
            "freeu_start": 0.35,
            "freeu_end": 0.48,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.18,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Realism - Low": {
        "description": "Natural photorealistic micro-texture. Seeds residual-safe High-Frequency Fourier Micro-Noise (0.06) with late-biased Detail Daemon (0.12) and tamed PAG (0.40) for clean fur fibers, pores, and fabric weave.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.12,
            "dd_start": 0.35,
            "dd_end": 0.82,
            "dd_bias": 0.66,
            "dd_exponent": 1.05,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.06,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.06,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.4,
            "pag_start": 0.35,
            "pag_end": 0.6,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.02,
            "freeu_b2": 1.01,
            "freeu_s1": 0.99,
            "freeu_s2": 0.9,
            "freeu_start": 0.35,
            "freeu_end": 0.48,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.14,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Realism - Medium": {
        "description": "Balanced photorealistic skin pores, individual fur strands, iris fibers, and fabric weave without background clutter. Pairs late-step Detail Daemon (0.18) with residual-safe HF Micro-Noise (0.10) and tamed highpass PAG (0.55).",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.18,
            "dd_start": 0.35,
            "dd_end": 0.84,
            "dd_bias": 0.68,
            "dd_exponent": 1.1,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.1,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.55,
            "pag_start": 0.35,
            "pag_end": 0.62,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.02,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.88,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.12,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Realism - High": {
        "description": "High-resolution micro-texture extraction for portraits, fur, and materials. Combines late-step Detail Daemon (0.24), HF Micro-Noise (0.14), highpass PAG (0.70), and safe FreeU (s2=0.86).",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.24,
            "dd_start": 0.35,
            "dd_end": 0.86,
            "dd_bias": 0.7,
            "dd_exponent": 1.15,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.14,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.05,
            "cads_end": 0.18,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.14,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.7,
            "pag_start": 0.35,
            "pag_end": 0.64,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 1.6,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.03,
            "freeu_b2": 1.03,
            "freeu_s1": 0.97,
            "freeu_s2": 0.86,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.1,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Realism - Ultra": {
        "description": "Maximum photorealistic surface density profile. Combines late-step Detail Daemon (0.30), HF Micro-Noise (0.18), highpass PAG (0.85), and FreeU (s2=0.84).",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.3,
            "dd_start": 0.35,
            "dd_end": 0.88,
            "dd_bias": 0.72,
            "dd_exponent": 1.2,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.18,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.08,
            "cads_end": 0.2,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.18,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.85,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 1.6,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.04,
            "freeu_b2": 1.04,
            "freeu_s1": 0.96,
            "freeu_s2": 0.84,
            "freeu_start": 0.35,
            "freeu_end": 0.52,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.68,
            "apg_eta": 0.08,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Hardline - Low": {
        "description": "Crisp black ink outlines with smooth, grain-free cel/flat color fills. Starts post-silhouette (0.35) so props/poses stay locked while sharpening contours.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.12,
            "dd_start": 0.35,
            "dd_end": 0.8,
            "dd_bias": 0.66,
            "dd_exponent": 1.35,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.06,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.45,
            "pag_start": 0.35,
            "pag_end": 0.6,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.02,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.9,
            "freeu_start": 0.35,
            "freeu_end": 0.48,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.2,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Hardline - Medium": {
        "description": "Bold, sharp black outlines and solid cel-shaded color blocks. Combines prop-safe FreeU (s2=0.88), highpass PAG (0.60), and Detail Daemon (0.18) with zero grain.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.18,
            "dd_start": 0.35,
            "dd_end": 0.82,
            "dd_bias": 0.68,
            "dd_exponent": 1.4,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.6,
            "pag_start": 0.35,
            "pag_end": 0.62,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.03,
            "freeu_b2": 1.03,
            "freeu_s1": 0.97,
            "freeu_s2": 0.88,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.18,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Hardline - High": {
        "description": "Heavy black ink contour lock and crisp cel shading without morphing props. Drives Detail Daemon (0.24, exp=1.45), highpass PAG (0.75), and safe FreeU (s2=0.86) with zero interior noise.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.24,
            "dd_start": 0.35,
            "dd_end": 0.84,
            "dd_bias": 0.7,
            "dd_exponent": 1.45,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.14,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.75,
            "pag_start": 0.35,
            "pag_end": 0.64,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.04,
            "freeu_b2": 1.04,
            "freeu_s1": 0.96,
            "freeu_s2": 0.86,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.16,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Hardline - Ultra": {
        "description": "Maximum ink-line and bold contour preset. Applies Detail Daemon (0.30, exp=1.50), highpass PAG (0.90), and FreeU (s2=0.84) while keeping flat cel fills clean.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.3,
            "dd_start": 0.35,
            "dd_end": 0.86,
            "dd_bias": 0.72,
            "dd_exponent": 1.5,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.18,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.9,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.05,
            "freeu_b2": 1.05,
            "freeu_s1": 0.95,
            "freeu_s2": 0.84,
            "freeu_start": 0.35,
            "freeu_end": 0.52,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.68,
            "apg_eta": 0.15,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Backgrounds": {
        "description": "Dedicated preset for dense architecture, foliage, cityscapes, and environmental scenery. Combines highpass PAG (0.65) + CADS (0.12) + safe FreeU V2 with Detail Daemon (0.22) and zero SAG overhead.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.22,
            "dd_start": 0.35,
            "dd_end": 0.84,
            "dd_bias": 0.58,
            "dd_exponent": 1.0,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.08,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.12,
            "cads_end": 0.22,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.12,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.65,
            "pag_start": 0.35,
            "pag_end": 0.62,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.2,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.03,
            "freeu_b2": 1.03,
            "freeu_s1": 0.97,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.18,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    }
};
const DIT_PRESET_DATA = {
    "Custom": {
        "description": "Manual control mode \u2014 uses the exact slider values configured on the node.",
        "values": null
    },
    "Anima Base Default": {
        "description": "Clean starting profile for Anima (~2B Cosmos DiT). Configures Flow-Matching Detail Daemon (0.20), PAG (1.0), and APG guidance.",
        "values": {
            "target_architecture": "Anima",
            "detail_daemon_enabled": true,
            "detail_amount": 0.2,
            "dd_start": 0.35,
            "dd_end": 0.85,
            "dd_bias": 0.56,
            "dd_exponent": 1.0,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.05,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.0,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.0,
            "apg_eta": 0.85,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Krea 2 RAW Base Default": {
        "description": "Clean starting profile for Krea 2 RAW (12B MMDiT). Configures Flow-Matching Detail Daemon (0.24), HF Micro-Noise (0.06), and PAG (1.10) with native contrast.",
        "values": {
            "target_architecture": "Krea 2 RAW",
            "detail_daemon_enabled": true,
            "detail_amount": 0.24,
            "dd_start": 0.35,
            "dd_end": 0.85,
            "dd_bias": 0.58,
            "dd_exponent": 1.0,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.06,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.1,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.0,
            "apg_eta": 0.85,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Krea 2 Turbo Base Default": {
        "description": "Clean starting profile for 8-step distilled Krea 2 Turbo. Disables multi-pass guidance (PAG, CADS, Rescale CFG) and uses gentle Detail Daemon (0.10).",
        "values": {
            "target_architecture": "Krea 2 Turbo",
            "detail_daemon_enabled": true,
            "detail_amount": 0.1,
            "dd_start": 0.35,
            "dd_end": 0.75,
            "dd_bias": 0.55,
            "dd_exponent": 1.2,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.15,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.04,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.04,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": false,
            "pag_scale": 0.5,
            "pag_start": 0.35,
            "pag_end": 0.6,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.0,
            "apg_eta": 0.85,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Ideogram 4 Base Default": {
        "description": "Clean starting profile for Ideogram 4 FP8 (`ideogram-ai/ideogram-4-fp8`). Delays Detail Daemon until step 28% (dd_start=0.28) to keep typography and layout crisp.",
        "values": {
            "target_architecture": "Ideogram 4 FP8",
            "detail_daemon_enabled": true,
            "detail_amount": 0.2,
            "dd_start": 0.35,
            "dd_end": 0.86,
            "dd_bias": 0.65,
            "dd_exponent": 1.05,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.12,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.05,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.0,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.0,
            "apg_eta": 0.85,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anime - Low": {
        "description": "Gentle Flow-Matching DiT polish for anime/illustration with smooth, grain-free gradients.",
        "values": {
            "target_architecture": "Anima",
            "detail_daemon_enabled": true,
            "detail_amount": 0.14,
            "dd_start": 0.35,
            "dd_end": 0.78,
            "dd_bias": 0.48,
            "dd_exponent": 0.85,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.06,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.85,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.68,
            "apg_eta": 0.24,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anime - Medium": {
        "description": "Balanced Flow-Matching DiT anime enhancement for Anima, Krea 2, and Ideogram 4 (zero grain).",
        "values": {
            "target_architecture": "Anima",
            "detail_daemon_enabled": true,
            "detail_amount": 0.24,
            "dd_start": 0.35,
            "dd_end": 0.82,
            "dd_bias": 0.5,
            "dd_exponent": 0.85,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.15,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.7,
            "apg_eta": 0.22,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anime - High": {
        "description": "High-detail DiT anime profile. Smooth sigma modulation (0.36), PAG (1.45), and CADS (0.08) with zero grain.",
        "values": {
            "target_architecture": "Anima",
            "detail_daemon_enabled": true,
            "detail_amount": 0.36,
            "dd_start": 0.35,
            "dd_end": 0.85,
            "dd_bias": 0.52,
            "dd_exponent": 0.9,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.08,
            "cads_end": 0.2,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.14,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.45,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.72,
            "apg_eta": 0.2,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anime - Ultra": {
        "description": "Maximum-intensity DiT anime profile. Combines Detail Daemon (0.50), PAG (1.80), and CADS (0.12) while keeping gradients smooth.",
        "values": {
            "target_architecture": "Anima",
            "detail_daemon_enabled": true,
            "detail_amount": 0.5,
            "dd_start": 0.35,
            "dd_end": 0.88,
            "dd_bias": 0.54,
            "dd_exponent": 0.95,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.12,
            "cads_end": 0.24,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.18,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.8,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.74,
            "apg_eta": 0.18,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Realism - Low": {
        "description": "Subtle organic micro-texture boost for Krea 2, Ideogram 4, and Anima photorealism.",
        "values": {
            "target_architecture": "Krea 2 RAW",
            "detail_daemon_enabled": true,
            "detail_amount": 0.16,
            "dd_start": 0.35,
            "dd_end": 0.84,
            "dd_bias": 0.68,
            "dd_exponent": 1.1,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.08,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.06,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.95,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.74,
            "apg_eta": 0.14,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Realism - Medium": {
        "description": "Balanced photorealistic skin pores, fur strands, and lighting for Flow-Matching DiT models.",
        "values": {
            "target_architecture": "Krea 2 RAW",
            "detail_daemon_enabled": true,
            "detail_amount": 0.28,
            "dd_start": 0.35,
            "dd_end": 0.86,
            "dd_bias": 0.7,
            "dd_exponent": 1.15,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.14,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.25,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.78,
            "apg_eta": 0.12,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Realism - High": {
        "description": "Heavy micro-detail extraction for DiT photorealism. Detail Daemon (0.42), HF Noise (0.20), and CADS (0.08).",
        "values": {
            "target_architecture": "Krea 2 RAW",
            "detail_daemon_enabled": true,
            "detail_amount": 0.42,
            "dd_start": 0.35,
            "dd_end": 0.88,
            "dd_bias": 0.72,
            "dd_exponent": 1.2,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.2,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.08,
            "cads_end": 0.2,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.14,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.55,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.8,
            "apg_eta": 0.1,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Realism - Ultra": {
        "description": "Maximum-intensity DiT photorealism profile. Detail Daemon (0.58), HF Noise (0.26), PAG (1.90), and CADS (0.12).",
        "values": {
            "target_architecture": "Krea 2 RAW",
            "detail_daemon_enabled": true,
            "detail_amount": 0.58,
            "dd_start": 0.35,
            "dd_end": 0.9,
            "dd_bias": 0.74,
            "dd_exponent": 1.25,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.26,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.12,
            "cads_end": 0.24,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.18,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.9,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.84,
            "apg_eta": 0.08,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Hardline - Low": {
        "description": "Crisp black outlines and clean flat/cel fills for DiT models (HF noise off).",
        "values": {
            "target_architecture": "Ideogram 4 FP8",
            "detail_daemon_enabled": true,
            "detail_amount": 0.16,
            "dd_start": 0.35,
            "dd_end": 0.82,
            "dd_bias": 0.68,
            "dd_exponent": 1.35,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.06,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.0,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.7,
            "apg_eta": 0.2,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Hardline - Medium": {
        "description": "Bold black ink contours and smooth cel-shaded fills for DiT models.",
        "values": {
            "target_architecture": "Ideogram 4 FP8",
            "detail_daemon_enabled": true,
            "detail_amount": 0.28,
            "dd_start": 0.35,
            "dd_end": 0.85,
            "dd_bias": 0.7,
            "dd_exponent": 1.4,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.35,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.72,
            "apg_eta": 0.18,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Hardline - High": {
        "description": "Aggressive black border lock and razor-sharp cel edges for DiT models.",
        "values": {
            "target_architecture": "Ideogram 4 FP8",
            "detail_daemon_enabled": true,
            "detail_amount": 0.42,
            "dd_start": 0.35,
            "dd_end": 0.87,
            "dd_bias": 0.72,
            "dd_exponent": 1.45,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.14,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.7,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.75,
            "apg_eta": 0.16,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Hardline - Ultra": {
        "description": "Maximum-intensity DiT hardline profile. Detail Daemon (0.58) and PAG (2.10) with zero grain.",
        "values": {
            "target_architecture": "Ideogram 4 FP8",
            "detail_daemon_enabled": true,
            "detail_amount": 0.58,
            "dd_start": 0.35,
            "dd_end": 0.89,
            "dd_bias": 0.74,
            "dd_exponent": 1.5,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.18,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 2.1,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.78,
            "apg_eta": 0.15,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Backgrounds": {
        "description": "Dense architectural, environmental, and foliage detail profile for Krea 2, Anima, and Ideogram 4 (with CADS 0.14).",
        "values": {
            "target_architecture": "Krea 2 RAW",
            "detail_daemon_enabled": true,
            "detail_amount": 0.34,
            "dd_start": 0.35,
            "dd_end": 0.86,
            "dd_bias": 0.6,
            "dd_exponent": 1.0,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.1,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.14,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.12,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.4,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.74,
            "apg_eta": 0.18,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    }
};
const ALL_PRESET_DATA = {
    "Custom": {
        "description": "Manual control mode \u2014 uses the exact slider values configured on the node.",
        "values": null
    },
    "SDXL Base Default": {
        "description": "Balanced everyday starting point for SDXL (Illustrious, NoobAI, Pony, Photoreal; EPS & V-Pred). Enables Detail Daemon (0.12) and tamed PAG (0.50) at safe post-silhouette values.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.12,
            "dd_start": 0.35,
            "dd_end": 0.78,
            "dd_bias": 0.58,
            "dd_exponent": 1.0,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.05,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.5,
            "pag_start": 0.35,
            "pag_end": 0.6,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.0,
            "apg_eta": 0.85,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anime - Low": {
        "description": "Smooth, borderless/soft-lined anime and 2.5D shading. Zero HF micro-noise for silky gradients, tamed clarity PAG (0.40) starting post-silhouette (0.35), clean anatomy, and zero SAG overhead.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.1,
            "dd_start": 0.35,
            "dd_end": 0.75,
            "dd_bias": 0.46,
            "dd_exponent": 0.85,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.06,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.4,
            "pag_start": 0.35,
            "pag_end": 0.6,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.2,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.02,
            "freeu_b2": 1.01,
            "freeu_s1": 0.99,
            "freeu_s2": 0.9,
            "freeu_start": 0.35,
            "freeu_end": 0.48,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.68,
            "apg_eta": 0.24,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anime - Medium": {
        "description": "Balanced profile for smooth anime and 2.5D illustration. Combines zero-grain Detail Daemon (0.14) with post-silhouette PAG (0.50) to preserve clean anatomy and smooth background gradients.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.14,
            "dd_start": 0.35,
            "dd_end": 0.78,
            "dd_bias": 0.48,
            "dd_exponent": 0.85,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.5,
            "pag_start": 0.35,
            "pag_end": 0.6,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.2,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.7,
            "apg_eta": 0.22,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anime - High": {
        "description": "High-detail volumetric anime profile. Enhances surface shading, specular highlights, and rim lighting (dd=0.19, pag=0.58) without adding grain.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.19,
            "dd_start": 0.35,
            "dd_end": 0.82,
            "dd_bias": 0.64,
            "dd_exponent": 1.05,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.05,
            "cads_end": 0.18,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.14,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.58,
            "pag_start": 0.35,
            "pag_end": 0.62,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.2,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.02,
            "freeu_b2": 1.01,
            "freeu_s1": 0.99,
            "freeu_s2": 0.88,
            "freeu_start": 0.35,
            "freeu_end": 0.48,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.2,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anime - Ultra": {
        "description": "Maximum detail intensity for 2.5D anime. Combines late-biased Detail Daemon (0.24), PAG (0.68), and gentle CADS (0.08) for deep volumetric shading.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.24,
            "dd_start": 0.35,
            "dd_end": 0.84,
            "dd_bias": 0.68,
            "dd_exponent": 1.1,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.08,
            "cads_end": 0.2,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.18,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.68,
            "pag_start": 0.35,
            "pag_end": 0.64,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.4,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.86,
            "freeu_start": 0.35,
            "freeu_end": 0.48,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.18,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Realism - Low": {
        "description": "Natural photorealistic micro-texture. Seeds residual-safe High-Frequency Fourier Micro-Noise (0.06) with late-biased Detail Daemon (0.12) and tamed PAG (0.40) for clean fur fibers, pores, and fabric weave.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.12,
            "dd_start": 0.35,
            "dd_end": 0.82,
            "dd_bias": 0.66,
            "dd_exponent": 1.05,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.06,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.06,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.4,
            "pag_start": 0.35,
            "pag_end": 0.6,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.02,
            "freeu_b2": 1.01,
            "freeu_s1": 0.99,
            "freeu_s2": 0.9,
            "freeu_start": 0.35,
            "freeu_end": 0.48,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.14,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Realism - Medium": {
        "description": "Balanced photorealistic skin pores, individual fur strands, iris fibers, and fabric weave without background clutter. Pairs late-step Detail Daemon (0.18) with residual-safe HF Micro-Noise (0.10) and tamed highpass PAG (0.55).",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.18,
            "dd_start": 0.35,
            "dd_end": 0.84,
            "dd_bias": 0.68,
            "dd_exponent": 1.1,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.1,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.55,
            "pag_start": 0.35,
            "pag_end": 0.62,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.02,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.88,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.12,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Realism - High": {
        "description": "High-resolution micro-texture extraction for portraits, fur, and materials. Combines late-step Detail Daemon (0.24), HF Micro-Noise (0.14), highpass PAG (0.70), and safe FreeU (s2=0.86).",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.24,
            "dd_start": 0.35,
            "dd_end": 0.86,
            "dd_bias": 0.7,
            "dd_exponent": 1.15,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.14,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.05,
            "cads_end": 0.18,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.14,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.7,
            "pag_start": 0.35,
            "pag_end": 0.64,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 1.6,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.03,
            "freeu_b2": 1.03,
            "freeu_s1": 0.97,
            "freeu_s2": 0.86,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.1,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Realism - Ultra": {
        "description": "Maximum photorealistic surface density profile. Combines late-step Detail Daemon (0.30), HF Micro-Noise (0.18), highpass PAG (0.85), and FreeU (s2=0.84).",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.3,
            "dd_start": 0.35,
            "dd_end": 0.88,
            "dd_bias": 0.72,
            "dd_exponent": 1.2,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.18,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.08,
            "cads_end": 0.2,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.18,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.85,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 1.6,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.04,
            "freeu_b2": 1.04,
            "freeu_s1": 0.96,
            "freeu_s2": 0.84,
            "freeu_start": 0.35,
            "freeu_end": 0.52,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.68,
            "apg_eta": 0.08,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Hardline - Low": {
        "description": "Crisp black ink outlines with smooth, grain-free cel/flat color fills. Starts post-silhouette (0.35) so props/poses stay locked while sharpening contours.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.12,
            "dd_start": 0.35,
            "dd_end": 0.8,
            "dd_bias": 0.66,
            "dd_exponent": 1.35,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.06,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.45,
            "pag_start": 0.35,
            "pag_end": 0.6,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.02,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.9,
            "freeu_start": 0.35,
            "freeu_end": 0.48,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.2,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Hardline - Medium": {
        "description": "Bold, sharp black outlines and solid cel-shaded color blocks. Combines prop-safe FreeU (s2=0.88), highpass PAG (0.60), and Detail Daemon (0.18) with zero grain.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.18,
            "dd_start": 0.35,
            "dd_end": 0.82,
            "dd_bias": 0.68,
            "dd_exponent": 1.4,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.6,
            "pag_start": 0.35,
            "pag_end": 0.62,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.03,
            "freeu_b2": 1.03,
            "freeu_s1": 0.97,
            "freeu_s2": 0.88,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.18,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Hardline - High": {
        "description": "Heavy black ink contour lock and crisp cel shading without morphing props. Drives Detail Daemon (0.24, exp=1.45), highpass PAG (0.75), and safe FreeU (s2=0.86) with zero interior noise.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.24,
            "dd_start": 0.35,
            "dd_end": 0.84,
            "dd_bias": 0.7,
            "dd_exponent": 1.45,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.14,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.75,
            "pag_start": 0.35,
            "pag_end": 0.64,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.04,
            "freeu_b2": 1.04,
            "freeu_s1": 0.96,
            "freeu_s2": 0.86,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.16,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Hardline - Ultra": {
        "description": "Maximum ink-line and bold contour preset. Applies Detail Daemon (0.30, exp=1.50), highpass PAG (0.90), and FreeU (s2=0.84) while keeping flat cel fills clean.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.3,
            "dd_start": 0.35,
            "dd_end": 0.86,
            "dd_bias": 0.72,
            "dd_exponent": 1.5,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": false,
            "hf_noise_amount": 0.0,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.18,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.9,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.05,
            "freeu_b2": 1.05,
            "freeu_s1": 0.95,
            "freeu_s2": 0.84,
            "freeu_start": 0.35,
            "freeu_end": 0.52,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.68,
            "apg_eta": 0.15,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Backgrounds": {
        "description": "Dedicated preset for dense architecture, foliage, cityscapes, and environmental scenery. Combines highpass PAG (0.65) + CADS (0.12) + safe FreeU V2 with Detail Daemon (0.22) and zero SAG overhead.",
        "values": {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": true,
            "detail_amount": 0.22,
            "dd_start": 0.35,
            "dd_end": 0.84,
            "dd_bias": 0.58,
            "dd_exponent": 1.0,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.08,
            "hf_noise_seed_offset": 0,
            "cads_enabled": true,
            "cads_creativity": 0.12,
            "cads_end": 0.22,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.12,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 0.65,
            "pag_start": 0.35,
            "pag_end": 0.62,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.2,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": true,
            "freeu_b1": 1.03,
            "freeu_b2": 1.03,
            "freeu_s1": 0.97,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.65,
            "apg_eta": 0.18,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Anima Base Default": {
        "description": "Clean starting profile for Anima (~2B Cosmos DiT). Configures Flow-Matching Detail Daemon (0.20), PAG (1.0), and APG guidance.",
        "values": {
            "target_architecture": "Anima",
            "detail_daemon_enabled": true,
            "detail_amount": 0.2,
            "dd_start": 0.35,
            "dd_end": 0.85,
            "dd_bias": 0.56,
            "dd_exponent": 1.0,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.05,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.0,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.0,
            "apg_eta": 0.85,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Krea 2 RAW Base Default": {
        "description": "Clean starting profile for Krea 2 RAW (12B MMDiT). Configures Flow-Matching Detail Daemon (0.24), HF Micro-Noise (0.06), and PAG (1.10) with native contrast.",
        "values": {
            "target_architecture": "Krea 2 RAW",
            "detail_daemon_enabled": true,
            "detail_amount": 0.24,
            "dd_start": 0.35,
            "dd_end": 0.85,
            "dd_bias": 0.58,
            "dd_exponent": 1.0,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.1,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.06,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.1,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.0,
            "apg_eta": 0.85,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Krea 2 Turbo Base Default": {
        "description": "Clean starting profile for 8-step distilled Krea 2 Turbo. Disables multi-pass guidance (PAG, CADS, Rescale CFG) and uses gentle Detail Daemon (0.10).",
        "values": {
            "target_architecture": "Krea 2 Turbo",
            "detail_daemon_enabled": true,
            "detail_amount": 0.1,
            "dd_start": 0.35,
            "dd_end": 0.75,
            "dd_bias": 0.55,
            "dd_exponent": 1.2,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.15,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.04,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.04,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": false,
            "pag_scale": 0.5,
            "pag_start": 0.35,
            "pag_end": 0.6,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.0,
            "apg_eta": 0.85,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    },
    "Ideogram 4 Base Default": {
        "description": "Clean starting profile for Ideogram 4 FP8 (`ideogram-ai/ideogram-4-fp8`). Delays Detail Daemon until step 28% (dd_start=0.28) to keep typography and layout crisp.",
        "values": {
            "target_architecture": "Ideogram 4 FP8",
            "detail_daemon_enabled": true,
            "detail_amount": 0.2,
            "dd_start": 0.35,
            "dd_end": 0.86,
            "dd_bias": 0.65,
            "dd_exponent": 1.05,
            "dd_start_offset": 0.0,
            "dd_end_offset": 0.0,
            "dd_fade": 0.12,
            "dd_smooth": true,
            "dd_cfg_scale_override": 0.0,
            "hf_noise_enabled": true,
            "hf_noise_amount": 0.05,
            "hf_noise_seed_offset": 0,
            "cads_enabled": false,
            "cads_creativity": 0.12,
            "cads_end": 0.25,
            "weirdness_enabled": false,
            "weirdness_amount": 0.0,
            "weirdness_end": 0.22,
            "attn_focus_enabled": false,
            "attn_focus_scale": 1.1,
            "attn_focus_start": 0.35,
            "attn_focus_end": 0.85,
            "pag_enabled": true,
            "pag_scale": 1.0,
            "pag_start": 0.35,
            "pag_end": 0.65,
            "sag_enabled": false,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.35,
            "sag_end": 0.6,
            "freeu_enabled": false,
            "freeu_b1": 1.03,
            "freeu_b2": 1.02,
            "freeu_s1": 0.98,
            "freeu_s2": 0.85,
            "freeu_start": 0.35,
            "freeu_end": 0.5,
            "rescale_cfg_enabled": false,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.0,
            "apg_eta": 0.85,
            "smart_auto_balance": false,
            "spectral_dc_scale": 0.55,
            "spectral_mid_scale": 1.1,
            "spectral_high_early": 0.72,
            "spectral_high_late": 1.06,
            "dit_freeu_enabled": false,
            "dit_attn_boost": 1.07,
            "dit_mlp_dampen": 0.85,
            "dit_mlp_hf_boost": 1.05,
            "dit_freeu_start": 0.35,
            "dit_freeu_end": 0.62,
            "split_brain_enabled": false,
            "split_brain_tilt": 0.0,
            "split_brain_start": 0.35,
            "split_brain_end": 0.82
        }
    }
};
const COLOR_PRESET_DATA = {
    "Auto-Adaptive Clarity & Vibrance (Color Enhancer Default)": {
        "description": "Measures image dynamic span (1%-99% luminance quantiles), applies texture-masked multi-scale tanh micro-contrast (1.0x), adaptive tonal S-curve, and saturation-protected vibrance.",
        "values": {
            "exposure": 0.0,
            "shadow_lift": 0.0,
            "midtone_gamma": 1.0,
            "highlight_recovery": 0.0,
            "black_point": 0.0,
            "contrast_s_curve": 0.0,
            "auto_adaptive_tonal": true,
            "clarity_micro_contrast": 1.0,
            "emissive_glow_bloom": 0.0,
            "vibrance": 0.5,
            "saturation": 0.0,
            "temperature": 0.0,
            "tint": 0.0,
            "shadow_tint_r": 0.0,
            "shadow_tint_g": 0.0,
            "shadow_tint_b": 0.0,
            "highlight_tint_r": 0.0,
            "highlight_tint_g": 0.0,
            "highlight_tint_b": 0.0
        }
    },
    "Counter FreeU Brightness (Restore Base Shadows)": {
        "description": "Specifically calibrated to reverse FreeU V2's low-frequency ambient brightness lift. Uses Retinex base-illumination dimming to pull washed-out mid-shadows back down while preserving 100% of dark hair and dress detail.",
        "values": {
            "exposure": -0.1,
            "shadow_lift": -0.3,
            "midtone_gamma": 0.88,
            "highlight_recovery": 0.06,
            "black_point": 0.012,
            "contrast_s_curve": 0.18,
            "auto_adaptive_tonal": false,
            "clarity_micro_contrast": 0.5,
            "emissive_glow_bloom": 0.0,
            "vibrance": 0.28,
            "saturation": 0.0,
            "temperature": 0.0,
            "tint": 0.0,
            "shadow_tint_r": 0.0,
            "shadow_tint_g": 0.0,
            "shadow_tint_b": 0.0,
            "highlight_tint_r": 0.0,
            "highlight_tint_g": 0.0,
            "highlight_tint_b": 0.0
        }
    },
    "Dark & Moody (Deep Shadows / Low-Key)": {
        "description": "Deepens ambient room lighting and lower-midtone bounce for atmospheric low-key scenes while preserving 100% of surface detail in dark clothing, hair, and fur.",
        "values": {
            "exposure": -0.15,
            "shadow_lift": -0.38,
            "midtone_gamma": 0.84,
            "highlight_recovery": 0.04,
            "black_point": 0.016,
            "contrast_s_curve": 0.22,
            "auto_adaptive_tonal": false,
            "clarity_micro_contrast": 0.6,
            "emissive_glow_bloom": 0.18,
            "vibrance": 0.25,
            "saturation": 0.0,
            "temperature": 0.0,
            "tint": 0.0,
            "shadow_tint_r": 0.0,
            "shadow_tint_g": 0.0,
            "shadow_tint_b": 0.1,
            "highlight_tint_r": 0.0,
            "highlight_tint_g": 0.0,
            "highlight_tint_b": 0.0
        }
    },
    "Midnight Sci-Fi / Neon Glow": {
        "description": "Tailored for space interiors, hologram monitors, cyberpunk, and night magic. Dims ambient room walls, shifts shadows toward cosmic navy-blue, and adds soft emissive bloom to glowing screens and rim lights.",
        "values": {
            "exposure": -0.12,
            "shadow_lift": -0.34,
            "midtone_gamma": 0.86,
            "highlight_recovery": -0.06,
            "black_point": 0.014,
            "contrast_s_curve": 0.24,
            "auto_adaptive_tonal": false,
            "clarity_micro_contrast": 0.65,
            "emissive_glow_bloom": 0.4,
            "vibrance": 0.45,
            "saturation": 0.0,
            "temperature": -0.12,
            "tint": 0.0,
            "shadow_tint_r": -0.1,
            "shadow_tint_g": 0.04,
            "shadow_tint_b": 0.22,
            "highlight_tint_r": 0.0,
            "highlight_tint_g": 0.06,
            "highlight_tint_b": 0.14
        }
    },
    "Bright & Airy (High-Key / Soft Lift)": {
        "description": "Opens up dark shadows and lifts midtone illumination for bright, airy scenes while anchoring the true black point so dark hair and outlines never turn into milky grey fog.",
        "values": {
            "exposure": 0.18,
            "shadow_lift": 0.38,
            "midtone_gamma": 1.15,
            "highlight_recovery": 0.26,
            "black_point": 0.0,
            "contrast_s_curve": 0.14,
            "auto_adaptive_tonal": false,
            "clarity_micro_contrast": 0.4,
            "emissive_glow_bloom": 0.16,
            "vibrance": 0.38,
            "saturation": 0.0,
            "temperature": 0.06,
            "tint": 0.0,
            "shadow_tint_r": 0.0,
            "shadow_tint_g": 0.0,
            "shadow_tint_b": 0.0,
            "highlight_tint_r": 0.0,
            "highlight_tint_g": 0.0,
            "highlight_tint_b": 0.0
        }
    },
    "Golden Hour / Warm Sunlight": {
        "description": "Infuses warm golden-amber sunlight into highlights and midtones with rich contrast, soft sunset bloom, and subtle cool-violet shadow depth.",
        "values": {
            "exposure": 0.06,
            "shadow_lift": 0.12,
            "midtone_gamma": 1.04,
            "highlight_recovery": 0.14,
            "black_point": 0.0,
            "contrast_s_curve": 0.22,
            "auto_adaptive_tonal": false,
            "clarity_micro_contrast": 0.5,
            "emissive_glow_bloom": 0.28,
            "vibrance": 0.45,
            "saturation": 0.0,
            "temperature": 0.32,
            "tint": 0.05,
            "shadow_tint_r": 0.04,
            "shadow_tint_g": 0.0,
            "shadow_tint_b": 0.12,
            "highlight_tint_r": 0.26,
            "highlight_tint_g": 0.12,
            "highlight_tint_b": -0.15
        }
    },
    "Cinematic Teal & Orange (Blockbuster)": {
        "description": "Classic cinema color grade: cool teal-cyan shadows paired with warm amber skin/subject highlights, an S-curve contrast punch, and crisp micro-clarity.",
        "values": {
            "exposure": -0.03,
            "shadow_lift": -0.14,
            "midtone_gamma": 0.96,
            "highlight_recovery": 0.1,
            "black_point": 0.01,
            "contrast_s_curve": 0.26,
            "auto_adaptive_tonal": false,
            "clarity_micro_contrast": 0.68,
            "emissive_glow_bloom": 0.14,
            "vibrance": 0.38,
            "saturation": -0.04,
            "temperature": 0.0,
            "tint": 0.0,
            "shadow_tint_r": -0.2,
            "shadow_tint_g": 0.08,
            "shadow_tint_b": 0.22,
            "highlight_tint_r": 0.24,
            "highlight_tint_g": 0.08,
            "highlight_tint_b": -0.16
        }
    },
    "Crisp Anime / Cel-Shade Pop": {
        "description": "Designed for Illustrious/NoobAI/Anime and Hardline art: keeps flat cel fills 100% smooth while sharpening line contrast, deepening ink outlines, and boosting smart color vibrance.",
        "values": {
            "exposure": 0.0,
            "shadow_lift": -0.1,
            "midtone_gamma": 0.98,
            "highlight_recovery": 0.08,
            "black_point": 0.012,
            "contrast_s_curve": 0.22,
            "auto_adaptive_tonal": false,
            "clarity_micro_contrast": 0.42,
            "emissive_glow_bloom": 0.12,
            "vibrance": 0.62,
            "saturation": 0.08,
            "temperature": 0.0,
            "tint": 0.0,
            "shadow_tint_r": 0.0,
            "shadow_tint_g": 0.0,
            "shadow_tint_b": 0.0,
            "highlight_tint_r": 0.0,
            "highlight_tint_g": 0.0,
            "highlight_tint_b": 0.0
        }
    },
    "Vibrant HDR & Micro-Texture": {
        "description": "Maximum surface detail and dynamic range: combines strong multi-scale tanh clarity (1.25x) with shadow recovery, highlight protection, and rich vibrance for fur, armor, foliage, and architecture.",
        "values": {
            "exposure": 0.04,
            "shadow_lift": 0.24,
            "midtone_gamma": 1.03,
            "highlight_recovery": 0.32,
            "black_point": 0.0,
            "contrast_s_curve": 0.24,
            "auto_adaptive_tonal": true,
            "clarity_micro_contrast": 1.25,
            "emissive_glow_bloom": 0.0,
            "vibrance": 0.65,
            "saturation": 0.06,
            "temperature": 0.0,
            "tint": 0.0,
            "shadow_tint_r": 0.0,
            "shadow_tint_g": 0.0,
            "shadow_tint_b": 0.0,
            "highlight_tint_r": 0.0,
            "highlight_tint_g": 0.0,
            "highlight_tint_b": 0.0
        }
    },
    "Gothic / Noir High-Contrast": {
        "description": "Deep ink shadows, desaturated steely-cool midtones, and sharp silver rim highlights for dark fantasy and noir scenes \u2014 with full Retinex shadow-detail preservation so dark cloth and hair stay crisp.",
        "values": {
            "exposure": -0.14,
            "shadow_lift": -0.36,
            "midtone_gamma": 0.83,
            "highlight_recovery": -0.06,
            "black_point": 0.018,
            "contrast_s_curve": 0.32,
            "auto_adaptive_tonal": false,
            "clarity_micro_contrast": 0.85,
            "emissive_glow_bloom": 0.0,
            "vibrance": -0.18,
            "saturation": -0.28,
            "temperature": -0.16,
            "tint": 0.0,
            "shadow_tint_r": 0.0,
            "shadow_tint_g": 0.0,
            "shadow_tint_b": 0.14,
            "highlight_tint_r": 0.0,
            "highlight_tint_g": 0.0,
            "highlight_tint_b": 0.0
        }
    },
    "Cold Moonlight / Overcast": {
        "description": "Cool silver-blue nocturnal lighting with subdued ambient midtones, crisp specular highlights, and subtle lunar glow.",
        "values": {
            "exposure": -0.08,
            "shadow_lift": -0.18,
            "midtone_gamma": 0.91,
            "highlight_recovery": 0.08,
            "black_point": 0.0,
            "contrast_s_curve": 0.18,
            "auto_adaptive_tonal": false,
            "clarity_micro_contrast": 0.48,
            "emissive_glow_bloom": 0.2,
            "vibrance": 0.18,
            "saturation": -0.08,
            "temperature": -0.3,
            "tint": -0.04,
            "shadow_tint_r": 0.0,
            "shadow_tint_g": 0.0,
            "shadow_tint_b": 0.18,
            "highlight_tint_r": 0.0,
            "highlight_tint_g": 0.0,
            "highlight_tint_b": 0.14
        }
    },
    "Soft Pastel / Dreamy Matte": {
        "description": "Gently opens dark shadows with a clean filmic toe, softens harsh midtone contrast, and adds ethereal highlight bloom without washing the image into grey fog.",
        "values": {
            "exposure": 0.08,
            "shadow_lift": 0.26,
            "midtone_gamma": 1.08,
            "highlight_recovery": 0.22,
            "black_point": -0.015,
            "contrast_s_curve": -0.06,
            "auto_adaptive_tonal": false,
            "clarity_micro_contrast": 0.1,
            "emissive_glow_bloom": 0.3,
            "vibrance": 0.32,
            "saturation": -0.04,
            "temperature": 0.0,
            "tint": 0.06,
            "shadow_tint_r": 0.0,
            "shadow_tint_g": 0.0,
            "shadow_tint_b": 0.0,
            "highlight_tint_r": 0.0,
            "highlight_tint_g": 0.0,
            "highlight_tint_b": 0.0
        }
    },
    "Neutral / Custom Sliders Only": {
        "description": "Zero preset offsets so your manual sliders have 100% direct control.",
        "values": {
            "exposure": 0.0,
            "shadow_lift": 0.0,
            "midtone_gamma": 1.0,
            "highlight_recovery": 0.0,
            "black_point": 0.0,
            "contrast_s_curve": 0.0,
            "auto_adaptive_tonal": false,
            "clarity_micro_contrast": 0.0,
            "emissive_glow_bloom": 0.0,
            "vibrance": 0.0,
            "saturation": 0.0,
            "temperature": 0.0,
            "tint": 0.0,
            "shadow_tint_r": 0.0,
            "shadow_tint_g": 0.0,
            "shadow_tint_b": 0.0,
            "highlight_tint_r": 0.0,
            "highlight_tint_g": 0.0,
            "highlight_tint_b": 0.0
        }
    },
    "Bypass (Unchanged)": {
        "description": "Passes the input image through 100% unchanged.",
        "values": {
            "exposure": 0.0,
            "shadow_lift": 0.0,
            "midtone_gamma": 1.0,
            "highlight_recovery": 0.0,
            "black_point": 0.0,
            "contrast_s_curve": 0.0,
            "auto_adaptive_tonal": false,
            "clarity_micro_contrast": 0.0,
            "emissive_glow_bloom": 0.0,
            "vibrance": 0.0,
            "saturation": 0.0,
            "temperature": 0.0,
            "tint": 0.0,
            "shadow_tint_r": 0.0,
            "shadow_tint_g": 0.0,
            "shadow_tint_b": 0.0,
            "highlight_tint_r": 0.0,
            "highlight_tint_g": 0.0,
            "highlight_tint_b": 0.0
        }
    }
};

const REFINER_NODES = new Set([
    "SDXLMegaEnhancerSimple",
    "SDXLMegaEnhancerAdvanced",
    "DiTMegaEnhancerSimple",
    "DiTMegaEnhancerAdvanced"
]);

function getPresetCatalogForNode(node) {
    const typeName = node?.comfyClass || node?.type || "";
    if (typeName.startsWith("DiT")) {
        return DIT_PRESET_DATA;
    }
    if (typeName.startsWith("SDXL")) {
        return SDXL_PRESET_DATA;
    }
    const archW = node.widgets?.find((w) => w.name === "target_architecture");
    const archVal = archW ? String(archW.value) : "SDXL";
    if (archVal.includes("Anima") || archVal.includes("Krea") || archVal.includes("Ideogram")) {
        return DIT_PRESET_DATA;
    }
    return ALL_PRESET_DATA;
}

function applyArchitectureWidgetLocks(node, arch) {
    if (!node.widgets) return;
    const disabledList = DISABLED_BY_ARCH[arch] || [];
    const disabledSet = new Set(disabledList);

    for (const w of node.widgets) {
        if (!w.name) continue;
        if (w._origLabel === undefined) {
            w._origLabel = w.label || w.name;
        }
        const shouldDisable = disabledSet.has(w.name);
        w.disabled = shouldDisable;
        if (shouldDisable) {
            w.label = "[Locked for " + arch.split(" ")[0] + "] " + w._origLabel;
            if (typeof w.value === "boolean") {
                w.value = false;
            }
        } else {
            w.label = w._origLabel;
        }
    }
}

function applyUpscaleReductionJS(p, modeStr) {
    const out = Object.assign({}, p);
    const mode = String(modeStr || "None").trim();
    if (mode.startsWith("None") || mode.startsWith("Off")) {
        return out;
    }
    if (mode.startsWith("Medium")) {
        out.detail_amount = out.detail_amount * 0.80;
        out.dd_start = Math.max(out.dd_start, 0.28);
        out.dd_end = Math.min(out.dd_end, 0.82);
        out.dd_fade = Math.max(out.dd_fade, 0.16);
        out.hf_noise_amount = out.hf_noise_amount * 0.80;
        out.pag_scale = out.pag_scale * 0.82;
        out.pag_start = Math.max(out.pag_start, 0.22);
        out.pag_end = Math.min(out.pag_end, 0.78);
        out.sag_scale = out.sag_scale * 0.75;
        out.sag_start = Math.max(out.sag_start, 0.22);
        out.sag_end = Math.min(out.sag_end, 0.68);
        out.freeu_b1 = 1.0 + (out.freeu_b1 - 1.0) * 0.75;
        out.freeu_b2 = 1.0 + (out.freeu_b2 - 1.0) * 0.75;
        out.freeu_s1 = 1.0 - (1.0 - out.freeu_s1) * 0.70;
        out.freeu_s2 = 1.0 - (1.0 - out.freeu_s2) * 0.70;
        out.freeu_start = Math.max(out.freeu_start, 0.08);
        out.freeu_end = Math.min(out.freeu_end, 0.36);
        out.cads_creativity = out.cads_creativity * 0.50;
        out.cads_end = Math.min(out.cads_end, 0.18);
    } else if (mode.startsWith("High")) {
        out.detail_amount = out.detail_amount * 0.60;
        out.dd_start = Math.max(out.dd_start, 0.38);
        out.dd_end = Math.min(out.dd_end, 0.78);
        out.dd_fade = Math.max(out.dd_fade, 0.22);
        out.hf_noise_amount = out.hf_noise_amount * 0.60;
        out.pag_scale = out.pag_scale * 0.65;
        out.pag_start = Math.max(out.pag_start, 0.34);
        out.pag_end = Math.min(out.pag_end, 0.74);
        out.sag_scale = out.sag_scale * 0.50;
        out.sag_start = Math.max(out.sag_start, 0.34);
        out.sag_end = Math.min(out.sag_end, 0.62);
        out.freeu_b1 = 1.0 + (out.freeu_b1 - 1.0) * 0.50;
        out.freeu_b2 = 1.0 + (out.freeu_b2 - 1.0) * 0.50;
        out.freeu_s1 = 1.0 - (1.0 - out.freeu_s1) * 0.45;
        out.freeu_s2 = Math.max(0.65, 1.0 - (1.0 - out.freeu_s2) * 0.45);
        out.freeu_start = Math.max(out.freeu_start, 0.12);
        out.freeu_end = Math.min(out.freeu_end, 0.26);
        out.cads_enabled = false;
        out.cads_creativity = 0.0;
    } else if (mode.startsWith("Full")) {
        const sign = out.detail_amount < 0 ? -1.0 : 1.0;
        out.detail_amount = sign * Math.min(0.22, Math.abs(out.detail_amount) * 0.40);
        out.dd_start = Math.max(out.dd_start, 0.46);
        out.dd_end = Math.min(out.dd_end, 0.74);
        out.dd_fade = Math.max(out.dd_fade, 0.28);
        out.hf_noise_amount = out.hf_noise_amount * 0.45;
        out.pag_scale = Math.min(1.0, out.pag_scale * 0.45);
        out.pag_start = Math.max(out.pag_start, 0.44);
        out.pag_end = Math.min(out.pag_end, 0.70);
        out.sag_enabled = false;
        out.sag_scale = 0.0;
        out.freeu_b1 = 1.0 + (out.freeu_b1 - 1.0) * 0.25;
        out.freeu_b2 = 1.0 + (out.freeu_b2 - 1.0) * 0.25;
        out.freeu_s1 = 1.0 - (1.0 - out.freeu_s1) * 0.20;
        out.freeu_s2 = Math.max(0.85, 1.0 - (1.0 - out.freeu_s2) * 0.20);
        out.freeu_start = Math.max(out.freeu_start, 0.14);
        out.freeu_end = Math.min(out.freeu_end, 0.20);
        out.cads_enabled = false;
        out.cads_creativity = 0.0;
    }
    return out;
}

function evaluateDetailDaemonAtT(t, start, end, bias, amount, exponent, startOffset, endOffset, fade, smooth) {
    const s = Math.max(0.0, Math.min(1.0, start));
    const e = Math.max(s, Math.min(1.0, end));
    if (e <= s + 1e-6 || Math.abs(amount) < 1e-7 || t < s || t > e) {
        return 0.0;
    }
    const u = Math.max(0.0, Math.min(1.0, (t - s) / (e - s)));
    const b = Math.max(0.01, Math.min(0.99, bias));
    const expVal = Math.max(0.05, exponent);

    let curve = u <= b ? Math.pow(u / b, expVal) : Math.pow((1.0 - u) / (1.0 - b), expVal);
    if (smooth) {
        curve = 0.5 * (1.0 - Math.cos(Math.PI * curve));
    }
    const offsetBase = startOffset + (endOffset - startOffset) * u;
    let val = curve * amount + offsetBase;

    const fadeClamped = Math.max(0.0, Math.min(0.95, fade));
    if (fadeClamped > 1e-5) {
        const edgeDist = Math.min(u, 1.0 - u) * 2.0;
        if (edgeDist < fadeClamped) {
            let taper = edgeDist / fadeClamped;
            if (smooth) {
                taper = 0.5 * (1.0 - Math.cos(Math.PI * taper));
            }
            val *= taper;
        }
    }
    return Math.max(-0.95, Math.min(0.95, val));
}

function getWidgetValue(node, name, fallback) {
    const w = node.widgets?.find((w) => w.name === name);
    return w !== undefined && w.value !== undefined ? w.value : fallback;
}

function resolveNodeParametersJS(node) {
    const typeName = node?.comfyClass || node?.type || "SDXLMegaEnhancerAdvanced";
    const isDiTNode = typeName.startsWith("DiT");
    const isSimpleNode = typeName.endsWith("Simple");

    const catalog = getPresetCatalogForNode(node);
    const presetName = String(getWidgetValue(node, "preset", isDiTNode ? "Anima Base Default" : "SDXL Base Default"));
    const reductionMode = String(getWidgetValue(node, "highres_bbox_reduction", "None"));
    const steps = Math.max(4, Math.min(120, Number(getWidgetValue(node, "preview_steps", 28))));

    const defaultArch = isDiTNode ? "Anima" : "SDXL";
    const archWidgetVal = String(getWidgetValue(node, "target_architecture", defaultArch));

    let baseParams = {
        target_architecture: archWidgetVal,
        detail_daemon_enabled: true,
        detail_amount: 0.14,
        dd_start: 0.20,
        dd_end: 0.80,
        dd_bias: 0.58,
        dd_exponent: 1.0,
        dd_start_offset: 0.0,
        dd_end_offset: 0.0,
        dd_fade: 0.10,
        dd_smooth: true,
        hf_noise_enabled: true,
        hf_noise_amount: 0.05,
        cads_enabled: false,
        cads_creativity: 0.12,
        cads_end: 0.25,
        pag_enabled: true,
        pag_scale: 1.20,
        pag_start: 0.10,
        pag_end: 0.75,
        sag_enabled: false,
        sag_scale: 0.45,
        sag_start: 0.10,
        sag_end: 0.70,
        freeu_enabled: !isDiTNode,
        freeu_b1: 1.06,
        freeu_b2: 1.12,
        freeu_s1: 0.92,
        freeu_s2: 0.30,
        freeu_start: 0.0,
        freeu_end: 0.45,
        dit_freeu_enabled: false,
        dit_attn_boost: 1.07,
        dit_mlp_dampen: 0.85,
        dit_mlp_hf_boost: 1.05,
        dit_freeu_start: 0.35,
        dit_freeu_end: 0.62,
        split_brain_enabled: false,
        split_brain_tilt: 0.0,
        split_brain_start: 0.35,
        split_brain_end: 0.82,
        rescale_cfg_enabled: true,
        guidance_mode: "APG + Rescale Hybrid",
        rescale_cfg_multiplier: 0.72,
        apg_eta: 0.20,
        smart_auto_balance: true
    };

    const presetEntry = catalog[presetName] || ALL_PRESET_DATA[presetName];
    if (isSimpleNode && presetEntry && presetEntry.values) {
        Object.assign(baseParams, presetEntry.values);
        if (!presetName.includes("Base Default")) {
            baseParams.target_architecture = archWidgetVal;
        }
        const cadsMode = String(getWidgetValue(node, "cads_mode", "Preset Default"));
        if (cadsMode.startsWith("Off")) {
            baseParams.cads_enabled = false;
            baseParams.cads_creativity = 0.0;
        } else if (cadsMode.startsWith("Subtle")) {
            baseParams.cads_enabled = true;
            baseParams.cads_creativity = 0.10;
            baseParams.cads_end = 0.22;
        } else if (cadsMode.startsWith("Medium")) {
            baseParams.cads_enabled = true;
            baseParams.cads_creativity = 0.16;
            baseParams.cads_end = 0.25;
        } else if (cadsMode.startsWith("High")) {
            baseParams.cads_enabled = true;
            baseParams.cads_creativity = 0.24;
            baseParams.cads_end = 0.28;
        }
        const ditFuMode = String(getWidgetValue(node, "dit_freeu_mode", "Preset Default (Off)"));
        if (ditFuMode.startsWith("Off")) {
            baseParams.dit_freeu_enabled = false;
        } else if (!ditFuMode.startsWith("Preset")) {
            baseParams.dit_freeu_enabled = true;
        }
        const sbMode = String(getWidgetValue(node, "split_brain_mode", "Preset Default (Off)"));
        if (sbMode.startsWith("Off")) {
            baseParams.split_brain_enabled = false;
        } else if (!sbMode.startsWith("Preset")) {
            baseParams.split_brain_enabled = true;
        }
        const rcfgMode = String(getWidgetValue(node, "rescale_cfg_mode", "Preset Default"));
        if (rcfgMode.startsWith("Spectral 3-Band")) {
            baseParams.rescale_cfg_enabled = true;
            baseParams.guidance_mode = rcfgMode.includes("Strong") ? "Spectral 3-Band + APG Hybrid" : "Spectral 3-Band CFG";
            baseParams.rescale_cfg_multiplier = 1.0;
        }
    } else {
        for (const k of Object.keys(baseParams)) {
            baseParams[k] = getWidgetValue(node, k, baseParams[k]);
        }
        if (presetName !== "Custom" && presetEntry && presetEntry.values) {
            Object.assign(baseParams, presetEntry.values);
            if (!presetName.includes("Base Default") && archWidgetVal !== "Auto-Detect") {
                baseParams.target_architecture = archWidgetVal;
            }
        }
    }

    if (baseParams.target_architecture.includes("Ideogram") && presetName !== "Custom") {
        const minStart = presetName.includes("Ultra") ? 0.24 : 0.28;
        baseParams.dd_start = Math.max(baseParams.dd_start, minStart);
    } else if (baseParams.target_architecture.includes("Turbo")) {
        if (presetName !== "Custom" && !presetName.includes("Base Default")) {
            baseParams.detail_amount = Math.min(0.18, baseParams.detail_amount * 0.45);
        }
        baseParams.pag_enabled = false;
        baseParams.cads_enabled = false;
        baseParams.rescale_cfg_enabled = false;
        baseParams.smart_auto_balance = false;
    }

    const effective = applyUpscaleReductionJS(baseParams, reductionMode);
    return { effective, presetName, reductionMode, steps, isSimpleNode, catalog };
}

function computeDiagnosticsJS(node) {
    const { effective: p, presetName, reductionMode, steps, isSimpleNode, catalog } = resolveNodeParametersJS(node);
    const arch = String(p.target_architecture || "SDXL");
    const isUnet = arch === "Auto-Detect" || arch.includes("SDXL") || arch.includes("UNet");
    const isIdeogram = arch.includes("Ideogram");
    const isTurbo = arch.includes("Turbo");

    const ddOn = Boolean(p.detail_daemon_enabled);
    const ddAmt = Number(p.detail_amount);
    const ddStart = Number(p.dd_start);
    const ddEnd = Number(p.dd_end);
    const ddBias = Number(p.dd_bias);
    const ddExp = Number(p.dd_exponent);
    const ddStartOff = Number(p.dd_start_offset);
    const ddEndOff = Number(p.dd_end_offset);
    const ddFade = Number(p.dd_fade);
    const ddSmooth = Boolean(p.dd_smooth);

    const hfOn = Boolean(p.hf_noise_enabled);
    const hfAmt = Number(p.hf_noise_amount);

    const cadsOn = Boolean(p.cads_enabled) && !isTurbo;
    const cadsCreativity = Number(p.cads_creativity);
    const cadsEnd = Number(p.cads_end);

    const pagOn = Boolean(p.pag_enabled) && !isTurbo;
    const pagScale = Number(p.pag_scale);
    const pagStart = Number(p.pag_start);
    const pagEnd = Number(p.pag_end);

    const sagOn = Boolean(p.sag_enabled) && isUnet;
    const sagScale = Number(p.sag_scale);
    const sagStart = Number(p.sag_start);
    const sagEnd = Number(p.sag_end);

    const freeuOn = Boolean(p.freeu_enabled) && isUnet;
    const b1 = Number(p.freeu_b1);
    const b2 = Number(p.freeu_b2);
    const freeuStart = Number(p.freeu_start);
    const freeuEnd = Number(p.freeu_end);

    const ditFreeuOn = Boolean(p.dit_freeu_enabled) && !isUnet && !isTurbo;
    const ditFreeuStart = Number(p.dit_freeu_start ?? 0.35);
    const ditFreeuEnd = Number(p.dit_freeu_end ?? 0.62);
    const splitBrainOn = Boolean(p.split_brain_enabled) && !isTurbo;

    const rcfgOn = Boolean(p.rescale_cfg_enabled) && !isTurbo;
    const guidanceMode = String(p.guidance_mode);
    const rcfgMult = Number(p.rescale_cfg_multiplier);
    const smartBalance = Boolean(p.smart_auto_balance) && !isTurbo;

    let risk = 0.0;
    const warnings = [];

    if (isIdeogram && ddOn && Math.abs(ddAmt) > 0.05 && ddStart < 0.22) {
        risk += 26;
        warnings.push("[Ideogram 4] dd_start (" + ddStart.toFixed(2) + ") < 0.22 may distort rendered text.");
    }
    if (isTurbo && ddOn && Math.abs(ddAmt) > 0.18) {
        risk += 32;
        warnings.push("[Krea 2 Turbo] detail_amount (" + ddAmt.toFixed(2) + ") > 0.18 exceeds 8-step distillation threshold.");
    }
    if (ddOn && isUnet && ddAmt > 0.45) {
        risk += 28;
        warnings.push("[Ultra Tier Active] High sigma modulation (" + ddAmt.toFixed(2) + "). Use Highres Reduction if upscaling.");
    } else if (ddOn && isUnet && ddAmt > 0.30) {
        risk += 16;
        warnings.push("[High Detail Tier] (" + ddAmt.toFixed(2) + ") active with APG + Rescale protection.");
    }
    if (pagOn && sagOn && isUnet && Math.min(pagEnd, sagEnd) > Math.max(pagStart, sagStart)) {
        risk += 18;
        warnings.push("[PAG + SAG Active] Multi-pass structural & self-attention guidance enabled.");
    }

    const activeBoosters =
        (ddOn && ddAmt > 0.12 ? 1 : 0) +
        (pagOn && pagScale > 1.2 ? 1 : 0) +
        (sagOn && isUnet && sagScale > 0.3 ? 1 : 0) +
        (freeuOn && isUnet && (b1 > 1.10 || b2 > 1.18) ? 1 : 0);

    const hasProtection = rcfgOn && guidanceMode !== "Disabled";
    if (activeBoosters >= 2 && !hasProtection && !smartBalance) {
        risk += 24;
        warnings.push("[Notice] Multiple enhancers active without APG / Rescale CFG enabled.");
    } else {
        if (hasProtection && activeBoosters >= 2) {
            risk = Math.max(0, risk - (guidanceMode.includes("APG") ? 14 : 11) * rcfgMult);
        }
        if (smartBalance && activeBoosters >= 1) {
            risk = Math.max(0, risk - 6);
        }
    }

    const baseCurve = [];
    const modCurve = [];
    const ddCurve = [];
    const stressCurve = [];
    let peakDeltaPct = 0.0;
    let peakStress = 0.0;

    for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const baseNorm = isUnet ? Math.pow(1.0 - t, 2.2) : (2.5 * (1.0 - t)) / (1.0 + 1.5 * (1.0 - t));
        const ddVal = ddOn && i < steps
            ? evaluateDetailDaemonAtT(t, ddStart, ddEnd, ddBias, ddAmt, ddExp, ddStartOff, ddEndOff, ddFade, ddSmooth)
            : 0.0;
        const factor = Math.max(0.05, 1.0 - ddVal * 0.45);
        const modNorm = baseNorm * factor;

        if (i < steps && Math.abs(ddVal * 100) > Math.abs(peakDeltaPct)) {
            peakDeltaPct = -ddVal * 100.0;
        }

        let st = 0.0;
        if (ddOn) st += Math.abs(ddVal) * (isUnet ? 1.5 : 1.2);
        if (hfOn && ddOn && t >= ddStart && t <= ddEnd) st += hfAmt * 0.40;
        if (cadsOn && t < cadsEnd) st += cadsCreativity * (1.0 - t / Math.max(0.01, cadsEnd)) * 0.45;
        if (pagOn && t >= pagStart && t <= pagEnd) st += (pagScale / 3.0) * 0.30;
        if (sagOn && isUnet && t >= sagStart && t <= sagEnd) st += (sagScale / 1.5) * 0.25;
        if (freeuOn && isUnet && t >= freeuStart && t <= freeuEnd) st += (Math.abs(b1 - 1.0) + Math.abs(b2 - 1.0)) * 0.45;
        if (hasProtection) st *= (1.0 - 0.24 * rcfgMult);
        if (smartBalance) st *= 0.90;
        st = Math.min(1.0, st);
        if (st > peakStress) peakStress = st;

        baseCurve.push(baseNorm);
        modCurve.push(modNorm);
        ddCurve.push(ddVal);
        stressCurve.push(st);
    }

    risk = Math.min(100, Math.max(0, Math.round(risk + peakStress * 28)));
    if (reductionMode !== "None") {
        warnings.unshift("[Upscale Reduction: " + reductionMode + "] Windows & multipliers clamped for tile safety.");
    }
    if (warnings.length === 0) {
        warnings.push("[Ready] " + arch + " | Preset: " + presetName);
    }

    return {
        arch, isUnet, steps, risk, peakDeltaPct,
        presetName, reductionMode, isSimpleNode, catalog,
        baseCurve, modCurve, ddCurve, stressCurve,
        ddOn, ddStart, ddEnd,
        hfOn, hfAmt,
        cadsOn, cadsEnd,
        pagOn, pagStart, pagEnd,
        sagOn, sagStart, sagEnd,
        freeuOn, freeuStart, freeuEnd,
        ditFreeuOn, ditFreeuStart, ditFreeuEnd,
        splitBrainOn,
        warnings
    };
}

app.registerExtension({
    name: "Comfy.UltimateRefinerUI",
    async beforeRegisterNodeDef(nodeType, nodeData, appInstance) {
        if (nodeData.name === "UltimateRefinerColorAdvanced") {
            const origColorCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = origColorCreated ? origColorCreated.apply(this, arguments) : undefined;
                const node = this;
                node._isApplyingColorPreset = false;
                const presetW = node.widgets?.find((w) => w.name === "preset");
                if (presetW) {
                    const origCb = presetW.callback;
                    presetW.callback = function (value) {
                        if (origCb) origCb.apply(this, arguments);
                        const pObj = COLOR_PRESET_DATA[value];
                        if (pObj && pObj.values && value !== "Neutral / Custom Sliders Only") {
                            node._isApplyingColorPreset = true;
                            for (const [k, v] of Object.entries(pObj.values)) {
                                const tw = node.widgets?.find((w) => w.name === k);
                                if (tw) tw.value = v;
                            }
                            node._isApplyingColorPreset = false;
                            node.setDirtyCanvas(true, true);
                        }
                    };
                }
                return r;
            };
            return;
        }

        if (!REFINER_NODES.has(nodeData.name)) {
            return;
        }

        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
            const node = this;
            node._showGuideDrawer = false;
            node._isApplyingPreset = false;

            const isSimpleNode = nodeData.name.endsWith("Simple");
            const isDiTNode = nodeData.name.startsWith("DiT");

            const archWidget = node.widgets?.find((w) => w.name === "target_architecture");
            const presetWidget = node.widgets?.find((w) => w.name === "preset");

            if (archWidget) {
                const origArchCb = archWidget.callback;
                archWidget.callback = function (value) {
                    if (origArchCb) origArchCb.apply(this, arguments);
                    applyArchitectureWidgetLocks(node, value);
                    node.setDirtyCanvas(true, true);
                };
            }

            if (presetWidget) {
                const origCallback = presetWidget.callback;
                presetWidget.callback = function (value) {
                    if (origCallback) origCallback.apply(this, arguments);
                    const catalog = getPresetCatalogForNode(node);
                    const presetObj = catalog[value] || ALL_PRESET_DATA[value];
                    if (!isSimpleNode && presetObj && presetObj.values) {
                        node._isApplyingPreset = true;
                        for (const [k, v] of Object.entries(presetObj.values)) {
                            if (k === "target_architecture" && archWidget && !value.includes("Base Default")) {
                                continue;
                            }
                            const targetW = node.widgets?.find((w) => w.name === k);
                            if (targetW) {
                                targetW.value = v;
                            }
                        }
                        const effectiveArch = archWidget ? archWidget.value : (presetObj.values.target_architecture || "SDXL");
                        applyArchitectureWidgetLocks(node, effectiveArch);
                        node._isApplyingPreset = false;
                    }
                    node.setDirtyCanvas(true, true);
                };
            }

            if (node.widgets) {
                for (const w of node.widgets) {
                    if (w.name === "preset" || w.name === "preview_steps" || w.name === "highres_bbox_reduction" || w.name === "target_architecture") {
                        const origMetaCb = w.callback;
                        w.callback = function () {
                            if (origMetaCb) origMetaCb.apply(this, arguments);
                            node.setDirtyCanvas(true, true);
                        };
                        continue;
                    }
                    const origWCallback = w.callback;
                    w.callback = function (val) {
                        if (origWCallback) origWCallback.apply(this, arguments);
                        if (!isSimpleNode && !node._isApplyingPreset && presetWidget && presetWidget.value !== "Custom") {
                            presetWidget.value = "Custom";
                        }
                        node.setDirtyCanvas(true, true);
                    };
                }
            }

            if (!isSimpleNode) {
                applyArchitectureWidgetLocks(node, archWidget ? archWidget.value : (isDiTNode ? "Anima" : "SDXL"));
            }

            const guideBtn = node.addWidget("button", "Reference Guide", null, () => {
                node._showGuideDrawer = !node._showGuideDrawer;
                const baseH = isSimpleNode ? (isDiTNode ? 700 : 675) : (isDiTNode ? 920 : 1140);
                const targetH = node._showGuideDrawer ? baseH + 215 : baseH;
                node.setSize([Math.max(node.size[0], isDiTNode ? 520 : 480), targetH]);
                node.setDirtyCanvas(true, true);
            });
            guideBtn.serialize = false;

            const canvasWidget = {
                type: "ultimate_refiner_canvas",
                name: "sigma_telemetry_visualizer",
                serialize: false,
                options: { serialize: false },
                draw(ctx, nodeObj, widgetWidth, y, widgetHeight) {
                    const diag = computeDiagnosticsJS(nodeObj);
                    const pad = 12;
                    const x0 = pad;
                    const w = widgetWidth - pad * 2;
                    const panelH = nodeObj._showGuideDrawer ? 450 : 235;

                    ctx.save();
                    ctx.fillStyle = "#10141d";
                    ctx.strokeStyle = "#263044";
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.roundRect(x0, y, w, panelH, 5);
                    ctx.fill();
                    ctx.stroke();

                    let badgeColor = "#34d399";
                    let statusText = "NOMINAL";
                    if (diag.risk >= 58) {
                        badgeColor = "#f87171";
                        statusText = "HIGH INTENSITY";
                    } else if (diag.risk >= 28) {
                        badgeColor = "#fbbf24";
                        statusText = "ACTIVE BOOST";
                    }

                    ctx.fillStyle = "#171d2b";
                    ctx.beginPath();
                    ctx.roundRect(x0 + 6, y + 6, w - 12, 24, 4);
                    ctx.fill();

                    ctx.font = "bold 10px sans-serif";
                    ctx.fillStyle = "#e2e8f0";
                    ctx.fillText(
                        diag.arch + "  |  " + diag.presetName + (diag.reductionMode !== "None" ? "  [" + diag.reductionMode + "]" : ""),
                        x0 + 12,
                        y + 22
                    );

                    ctx.fillStyle = badgeColor;
                    ctx.textAlign = "right";
                    ctx.fillText(statusText + " (" + diag.risk + "/100)", x0 + w - 12, y + 22);
                    ctx.textAlign = "left";

                    const plotY = y + 36;
                    const plotH = 86;
                    const halfW = Math.floor((w - 24) / 2);
                    const p1X = x0 + 8;
                    const p2X = p1X + halfW + 8;

                    ctx.fillStyle = "#0b0e15";
                    ctx.fillRect(p1X, plotY, halfW, plotH);
                    ctx.strokeStyle = "#1e293b";
                    ctx.strokeRect(p1X, plotY, halfW, plotH);

                    ctx.font = "10px sans-serif";
                    ctx.fillStyle = "#94a3b8";
                    ctx.fillText("Sigma Schedule (Base vs Effective)", p1X + 6, plotY + 12);

                    const drawCurve = (pts, boxX, boxY, boxW, boxH, color, dashed = false) => {
                        if (pts.length < 2) return;
                        ctx.save();
                        ctx.strokeStyle = color;
                        ctx.lineWidth = 2;
                        if (dashed) ctx.setLineDash([3, 3]);
                        ctx.beginPath();
                        for (let i = 0; i < pts.length; i++) {
                            const px = boxX + 4 + (boxW - 8) * (i / (pts.length - 1));
                            const py = boxY + boxH - 6 - (boxH - 22) * Math.max(0, Math.min(1.15, pts[i]));
                            if (i === 0) ctx.moveTo(px, py);
                            else ctx.lineTo(px, py);
                        }
                        ctx.stroke();
                        ctx.restore();
                    };

                    drawCurve(diag.baseCurve, p1X, plotY, halfW, plotH, "#38bdf8", true);
                    drawCurve(diag.modCurve, p1X, plotY, halfW, plotH, "#f472b6", false);

                    ctx.fillStyle = "#0b0e15";
                    ctx.fillRect(p2X, plotY, halfW, plotH);
                    ctx.strokeStyle = "#1e293b";
                    ctx.strokeRect(p2X, plotY, halfW, plotH);

                    ctx.fillStyle = "#94a3b8";
                    ctx.fillText("Detail Curve & Perturbation Load", p2X + 6, plotY + 12);

                    const zeroY = plotY + Math.floor(plotH * 0.56);
                    ctx.strokeStyle = "#263248";
                    ctx.beginPath();
                    ctx.moveTo(p2X + 4, zeroY);
                    ctx.lineTo(p2X + halfW - 4, zeroY);
                    ctx.stroke();

                    drawCurve(diag.stressCurve, p2X, plotY, halfW, plotH, "#fbbf24", false);

                    if (diag.ddCurve.length >= 2) {
                        ctx.strokeStyle = "#f472b6";
                        ctx.lineWidth = 2;
                        ctx.beginPath();
                        for (let i = 0; i < diag.ddCurve.length; i++) {
                            const px = p2X + 4 + (halfW - 8) * (i / (diag.ddCurve.length - 1));
                            const norm = Math.max(-1, Math.min(1, diag.ddCurve[i] / 0.55));
                            const py = zeroY - norm * (plotH * 0.36);
                            if (i === 0) ctx.moveTo(px, py);
                            else ctx.lineTo(px, py);
                        }
                        ctx.stroke();
                    }

                    const barStartY = plotY + plotH + 6;
                    const labelW = 92;
                    const barTrackX = x0 + labelW;
                    const barTrackW = w - labelW - 10;

                    const bars = [
                        { name: diag.hfOn ? "Detail + HF" : "DetailDaemon", on: diag.ddOn || diag.hfOn, s: diag.ddStart, e: diag.ddEnd, col: "#f472b6" },
                        { name: "CADS", on: diag.cadsOn, s: 0.0, e: diag.cadsEnd, col: "#fb923c" },
                        { name: "PAG", on: diag.pagOn, s: diag.pagStart, e: diag.pagEnd, col: "#38bdf8" },
                        { name: "SAG", on: diag.sagOn, s: diag.sagStart, e: diag.sagEnd, col: "#a855f7" },
                        {
                            name: diag.isUnet ? "FreeU V2" : "DiT FreeU",
                            on: diag.isUnet ? diag.freeuOn : diag.ditFreeuOn,
                            s: diag.isUnet ? diag.freeuStart : diag.ditFreeuStart,
                            e: diag.isUnet ? diag.freeuEnd : diag.ditFreeuEnd,
                            col: "#34d399"
                        }
                    ];

                    ctx.font = "10px sans-serif";
                    bars.forEach((b, idx) => {
                        const by = barStartY + idx * 12;
                        ctx.fillStyle = b.on ? "#cbd5e1" : "#475569";
                        ctx.fillText(b.name, x0 + 10, by + 8);

                        ctx.fillStyle = "#0b0e15";
                        ctx.fillRect(barTrackX, by + 1, barTrackW, 7);
                        if (b.on && b.e > b.s) {
                            const sx = barTrackX + Math.max(0, Math.min(1, b.s)) * barTrackW;
                            const ew = Math.max(2, (Math.min(1, b.e) - Math.max(0, b.s)) * barTrackW);
                            ctx.fillStyle = b.col;
                            ctx.fillRect(sx, by + 1, ew, 7);
                        }
                    });

                    const warnY = barStartY + 63;
                    ctx.font = "10px sans-serif";
                    ctx.fillStyle = diag.risk >= 58 ? "#fca5a5" : diag.risk >= 28 ? "#fde68a" : "#86efac";
                    const primaryWarn = diag.warnings[0] || "";
                    ctx.fillText(primaryWarn.slice(0, 76), x0 + 10, warnY + 10);

                    const desc = diag.catalog[diag.presetName]?.description || ALL_PRESET_DATA[diag.presetName]?.description || "";
                    if (desc) {
                        ctx.fillStyle = "#94a3b8";
                        ctx.fillText(desc.slice(0, 76), x0 + 10, warnY + 23);
                    }

                    if (nodeObj._showGuideDrawer) {
                        const gy = warnY + 32;
                        ctx.fillStyle = "#090c12";
                        ctx.strokeStyle = "#263044";
                        ctx.fillRect(x0 + 8, gy, w - 16, 200);
                        ctx.strokeRect(x0 + 8, gy, w - 16, 200);

                        const guideLines = [
                            ["ULTIMATE REFINER — PARAMETER & WORKFLOW REFERENCE", "#38bdf8", true],
                            ["• Style Tiers (Low / Medium / High / Ultra): Progressively scales Detail Daemon,", "#cbd5e1", false],
                            ["  PAG, FreeU V2, and High-Frequency Micro-Noise for Anime, Realism & Hardline.", "#94a3b8", false],
                            ["• Highres / BBox Reduction (None / Medium / High / Full): Scales down strengths", "#34d399", false],
                            ["  and tightens start/end windows on partial-denoise passes (Hires Fix / Detailers)", "#94a3b8", false],
                            ["  while keeping base passes (denoise = 1.0) at 100% seed consistency.", "#94a3b8", false],
                            ["• None: Full schedule (recommended for Base Pass generation).", "#cbd5e1", false],
                            ["• Medium / High Reduction: Tightens windows (0.28-0.82 / 0.38-0.78) for upscales.", "#fbbf24", false],
                            ["• Full Bypass: Strict micro-texture window (0.46-0.74) for small cropped tiles.", "#f472b6", false],
                            ["• SDXL (EPS & V-Pred): Compatible with Illustrious, NoobAI, Pony & Photoreal.", "#a855f7", false],
                            ["• DiT Mode: Supports Anima, Krea 2 RAW/Turbo, Ideogram 4 FP8 & Flow-Matching DiTs.", "#94a3b8", false]
                        ];

                        guideLines.forEach(([txt, col, isBold], idx) => {
                            ctx.font = isBold ? "bold 10px sans-serif" : "10px sans-serif";
                            ctx.fillStyle = col;
                            ctx.fillText(txt, x0 + 14, gy + 15 + idx * 16);
                        });
                    }

                    ctx.restore();
                },
                computeSize(width) {
                    return [width, node._showGuideDrawer ? 460 : 245];
                }
            };

            node.addCustomWidget(canvasWidget);
            const initH = isSimpleNode ? (isDiTNode ? 700 : 675) : (isDiTNode ? 920 : 1140);
            const initW = isSimpleNode ? (isDiTNode ? 520 : 480) : 465;
            node.setSize([Math.max(node.size?.[0] || 0, initW), Math.max(node.size?.[1] || 0, initH)]);
            return r;
        };
    }
});
