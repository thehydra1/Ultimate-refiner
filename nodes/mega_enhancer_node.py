"""
ComfyUI Node Definitions for Ultimate Refiner.
Includes:
1. `SDXLMegaEnhancerSimple`: Ultimate Refiner - SDXL (Simple)
2. `SDXLMegaEnhancerAdvanced`: Ultimate Refiner - SDXL (Advanced)
3. `DiTMegaEnhancerSimple`: Ultimate Refiner - DiT (Simple)
4. `DiTMegaEnhancerAdvanced`: Ultimate Refiner - DiT (Advanced)
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import torch

try:
    from ..core.presets import (
        ARCHITECTURES,
        DIT_ARCHITECTURES,
        GUIDANCE_MODES,
        UPSCALE_REDUCTION_MODES,
        CADS_MODES,
        WEIRDNESS_MODES,
        ATTENTION_GUIDANCE_MODES,
        RESCALE_CFG_MODES,
        LIGHTING_MODES,
        FREEU_MODES,
        DIT_FREEU_MODES,
        SPLIT_BRAIN_MODES,
        MODEL_CAPABILITIES,
        SDXL_PRESETS,
        DIT_PRESETS,
        PRESETS,
        SIMPLE_SETTING_OVERVIEWS,
        SETTING_OVERVIEWS,
        apply_upscale_reduction,
        apply_cads_mode_override,
        apply_weirdness_mode_override,
        apply_attention_guidance_override,
        apply_rescale_cfg_override,
        apply_lighting_mode_override,
        apply_freeu_mode_override,
        apply_dit_freeu_mode_override,
        apply_split_brain_mode_override,
        normalize_architecture_name,
    )
    from ..core.detail_daemon import (
        generate_simulated_base_sigmas,
        modify_sigmas_tensor,
        apply_detail_daemon_model_patch,
    )
    from ..core.patchers import (
        detect_model_architecture,
        apply_freeu_v2,
        apply_dit_freeu,
        apply_attention_focus,
        apply_pag_and_sag,
        apply_rescale_cfg,
        apply_latent_lighting_grade,
        apply_split_brain_timestep,
    )
    from ..core.diagnostics import (
        analyze_enhancer_settings,
        format_health_report_string,
        render_diagnostic_graph_tensor,
    )
except ImportError:
    from core.presets import (
        ARCHITECTURES,
        DIT_ARCHITECTURES,
        GUIDANCE_MODES,
        UPSCALE_REDUCTION_MODES,
        CADS_MODES,
        WEIRDNESS_MODES,
        ATTENTION_GUIDANCE_MODES,
        RESCALE_CFG_MODES,
        LIGHTING_MODES,
        FREEU_MODES,
        DIT_FREEU_MODES,
        SPLIT_BRAIN_MODES,
        MODEL_CAPABILITIES,
        SDXL_PRESETS,
        DIT_PRESETS,
        PRESETS,
        SIMPLE_SETTING_OVERVIEWS,
        SETTING_OVERVIEWS,
        apply_upscale_reduction,
        apply_cads_mode_override,
        apply_weirdness_mode_override,
        apply_attention_guidance_override,
        apply_rescale_cfg_override,
        apply_lighting_mode_override,
        apply_freeu_mode_override,
        apply_dit_freeu_mode_override,
        apply_split_brain_mode_override,
        normalize_architecture_name,
    )
    from core.detail_daemon import (
        generate_simulated_base_sigmas,
        modify_sigmas_tensor,
        apply_detail_daemon_model_patch,
    )
    from core.patchers import (
        detect_model_architecture,
        apply_freeu_v2,
        apply_dit_freeu,
        apply_attention_focus,
        apply_pag_and_sag,
        apply_rescale_cfg,
        apply_latent_lighting_grade,
        apply_split_brain_timestep,
    )
    from core.diagnostics import (
        analyze_enhancer_settings,
        format_health_report_string,
        render_diagnostic_graph_tensor,
    )


CATEGORY_NAME = "Hydra's Refiner Nodes"

COMMON_SEARCH_ALIASES = [
    "Hydra's Refiner Nodes",
    "Hydras Refiner Nodes",
    "Hydra's Refiner",
    "Hydra Refiner",
    "Hydra",
    "Ultimate Refiner",
    "Detail Daemon",
    "FreeU V2",
    "PAG",
    "SAG",
    "Rescale CFG",
    "APG",
    "Sigma Refiner",
]


def _sdxl_advanced_inputs(preset_list: List[str], default_preset: str) -> Dict[str, Any]:
    """Shared input widget definitions for SDXL Advanced & Universal nodes."""
    return {
        "preset": (
            preset_list,
            {"default": default_preset, "tooltip": SETTING_OVERVIEWS["preset"]},
        ),
        "highres_bbox_reduction": (
            UPSCALE_REDUCTION_MODES,
            {"default": UPSCALE_REDUCTION_MODES[2], "tooltip": SETTING_OVERVIEWS["highres_bbox_reduction"]},
        ),
        # --- 1. Detail Daemon (Sigma Schedule Modulation) ---
        "detail_daemon_enabled": (
            "BOOLEAN",
            {"default": True, "tooltip": SETTING_OVERVIEWS["detail_daemon_enabled"]},
        ),
        "detail_amount": (
            "FLOAT",
            {
                "default": 0.12,
                "min": -1.0,
                "max": 1.0,
                "step": 0.01,
                "tooltip": SETTING_OVERVIEWS["detail_amount"],
            },
        ),
        "dd_start": (
            "FLOAT",
            {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dd_start"]},
        ),
        "dd_end": (
            "FLOAT",
            {"default": 0.78, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dd_end"]},
        ),
        "dd_bias": (
            "FLOAT",
            {"default": 0.58, "min": 0.01, "max": 0.99, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dd_bias"]},
        ),
        "dd_exponent": (
            "FLOAT",
            {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.05, "tooltip": SETTING_OVERVIEWS["dd_exponent"]},
        ),
        "dd_start_offset": (
            "FLOAT",
            {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dd_start_offset"]},
        ),
        "dd_end_offset": (
            "FLOAT",
            {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dd_end_offset"]},
        ),
        "dd_fade": (
            "FLOAT",
            {"default": 0.10, "min": 0.0, "max": 0.95, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dd_fade"]},
        ),
        "dd_smooth": (
            "BOOLEAN",
            {"default": True, "tooltip": SETTING_OVERVIEWS["dd_smooth"]},
        ),
        "dd_cfg_scale_override": (
            "FLOAT",
            {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.5, "tooltip": SETTING_OVERVIEWS["dd_cfg_scale_override"]},
        ),
        # --- 2. High-Frequency Micro-Noise ---
        "hf_noise_enabled": (
            "BOOLEAN",
            {"default": True, "tooltip": SETTING_OVERVIEWS["hf_noise_enabled"]},
        ),
        "hf_noise_amount": (
            "FLOAT",
            {"default": 0.05, "min": 0.0, "max": 0.50, "step": 0.01, "tooltip": SETTING_OVERVIEWS["hf_noise_amount"]},
        ),
        "hf_noise_seed_offset": (
            "INT",
            {"default": 0, "min": 0, "max": 999999, "step": 1, "tooltip": SETTING_OVERVIEWS["hf_noise_seed_offset"]},
        ),
        # --- 3. CADS Conditioning & Pose Annealing ---
        "cads_enabled": (
            "BOOLEAN",
            {"default": False, "tooltip": SETTING_OVERVIEWS["cads_enabled"]},
        ),
        "cads_creativity": (
            "FLOAT",
            {"default": 0.12, "min": 0.0, "max": 0.50, "step": 0.01, "tooltip": SETTING_OVERVIEWS["cads_creativity"]},
        ),
        "cads_end": (
            "FLOAT",
            {"default": 0.25, "min": 0.05, "max": 0.50, "step": 0.01, "tooltip": SETTING_OVERVIEWS["cads_end"]},
        ),
        # --- 3b. Weirdness / Unique Spectral Noise & Orthogonal Concept Drift ---
        "weirdness_enabled": (
            "BOOLEAN",
            {"default": False, "tooltip": SETTING_OVERVIEWS["weirdness_enabled"]},
        ),
        "weirdness_amount": (
            "FLOAT",
            {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": SETTING_OVERVIEWS["weirdness_amount"]},
        ),
        "weirdness_end": (
            "FLOAT",
            {"default": 0.22, "min": 0.05, "max": 0.45, "step": 0.01, "tooltip": SETTING_OVERVIEWS["weirdness_end"]},
        ),
        # --- 3c. Step-Gated Attention Temperature Focus ---
        "attn_focus_enabled": (
            "BOOLEAN",
            {"default": False, "tooltip": SETTING_OVERVIEWS["attn_focus_enabled"]},
        ),
        "attn_focus_scale": (
            "FLOAT",
            {"default": 1.10, "min": 0.85, "max": 1.35, "step": 0.01, "tooltip": SETTING_OVERVIEWS["attn_focus_scale"]},
        ),
        "attn_focus_start": (
            "FLOAT",
            {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["attn_focus_start"]},
        ),
        "attn_focus_end": (
            "FLOAT",
            {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["attn_focus_end"]},
        ),
        # --- 4. PAG ---
        "pag_enabled": (
            "BOOLEAN",
            {"default": True, "tooltip": SETTING_OVERVIEWS["pag_enabled"]},
        ),
        "pag_scale": (
            "FLOAT",
            {"default": 0.50, "min": 0.0, "max": 10.0, "step": 0.05, "tooltip": SETTING_OVERVIEWS["pag_scale"]},
        ),
        "pag_start": (
            "FLOAT",
            {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["pag_start"]},
        ),
        "pag_end": (
            "FLOAT",
            {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["pag_end"]},
        ),
        # --- 5. SAG (SDXL UNet Only) ---
        "sag_enabled": (
            "BOOLEAN",
            {"default": False, "tooltip": SETTING_OVERVIEWS["sag_enabled"]},
        ),
        "sag_scale": (
            "FLOAT",
            {"default": 0.45, "min": 0.0, "max": 5.0, "step": 0.05, "tooltip": SETTING_OVERVIEWS["sag_scale"]},
        ),
        "sag_blur_sigma": (
            "FLOAT",
            {"default": 2.0, "min": 0.1, "max": 10.0, "step": 0.1, "tooltip": SETTING_OVERVIEWS["sag_blur_sigma"]},
        ),
        "sag_start": (
            "FLOAT",
            {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["sag_start"]},
        ),
        "sag_end": (
            "FLOAT",
            {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["sag_end"]},
        ),
        # --- 6. FreeU V2 (SDXL UNet Only) ---
        "freeu_enabled": (
            "BOOLEAN",
            {"default": False, "tooltip": SETTING_OVERVIEWS["freeu_enabled"]},
        ),
        "freeu_b1": (
            "FLOAT",
            {"default": 1.03, "min": 0.0, "max": 3.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["freeu_b1"]},
        ),
        "freeu_b2": (
            "FLOAT",
            {"default": 1.02, "min": 0.0, "max": 3.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["freeu_b2"]},
        ),
        "freeu_s1": (
            "FLOAT",
            {"default": 0.98, "min": 0.0, "max": 3.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["freeu_s1"]},
        ),
        "freeu_s2": (
            "FLOAT",
            {"default": 0.85, "min": 0.0, "max": 3.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["freeu_s2"]},
        ),
        "freeu_start": (
            "FLOAT",
            {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["freeu_start"]},
        ),
        "freeu_end": (
            "FLOAT",
            {"default": 0.50, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["freeu_end"]},
        ),
        # --- 7. APG, Rescale CFG & Smart Auto-Balance ---
        "rescale_cfg_enabled": (
            "BOOLEAN",
            {"default": False, "tooltip": SETTING_OVERVIEWS["rescale_cfg_enabled"]},
        ),
        "guidance_mode": (
            GUIDANCE_MODES,
            {"default": "Disabled", "tooltip": SETTING_OVERVIEWS["guidance_mode"]},
        ),
        "rescale_cfg_multiplier": (
            "FLOAT",
            {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["rescale_cfg_multiplier"]},
        ),
        "apg_eta": (
            "FLOAT",
            {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["apg_eta"]},
        ),
        "smart_auto_balance": (
            "BOOLEAN",
            {"default": False, "tooltip": SETTING_OVERVIEWS["smart_auto_balance"]},
        ),
        # --- 8. Visualizer Step Count ---
        "preview_steps": (
            "INT",
            {"default": 28, "min": 4, "max": 120, "step": 1, "tooltip": SETTING_OVERVIEWS["preview_steps"]},
        ),
        # --- 9. Spectral 3-Band CFG Tuning ---
        "spectral_dc_scale": (
            "FLOAT",
            {"default": 0.55, "min": 0.10, "max": 1.50, "step": 0.02, "tooltip": SETTING_OVERVIEWS["spectral_dc_scale"]},
        ),
        "spectral_mid_scale": (
            "FLOAT",
            {"default": 1.10, "min": 0.50, "max": 1.60, "step": 0.02, "tooltip": SETTING_OVERVIEWS["spectral_mid_scale"]},
        ),
        "spectral_high_early": (
            "FLOAT",
            {"default": 0.72, "min": 0.20, "max": 1.50, "step": 0.02, "tooltip": SETTING_OVERVIEWS["spectral_high_early"]},
        ),
        "spectral_high_late": (
            "FLOAT",
            {"default": 1.06, "min": 0.50, "max": 1.60, "step": 0.02, "tooltip": SETTING_OVERVIEWS["spectral_high_late"]},
        ),
        # --- 10. Split-Brain Timestep (Depth-Wise Sigma Decoupler) ---
        "split_brain_enabled": (
            "BOOLEAN",
            {"default": False, "tooltip": SETTING_OVERVIEWS["split_brain_enabled"]},
        ),
        "split_brain_tilt": (
            "FLOAT",
            {"default": 0.12, "min": -0.30, "max": 0.30, "step": 0.01, "tooltip": SETTING_OVERVIEWS["split_brain_tilt"]},
        ),
        "split_brain_start": (
            "FLOAT",
            {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["split_brain_start"]},
        ),
        "split_brain_end": (
            "FLOAT",
            {"default": 0.82, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["split_brain_end"]},
        ),
    }


def _execute_refiner_pipeline(
    model,
    params: Dict[str, Any],
    preset_name: str,
    preset_lookup: Dict[str, Dict[str, Any]],
    highres_bbox_reduction: str = "None",
    preview_steps: int = 28,
    sigmas_opt: Optional[torch.Tensor] = None,
    lock_user_arch: bool = False,
    cads_mode: str = "Preset Default",
    weirdness_mode: str = "Off",
    attention_guidance: str = "Preset Default",
    rescale_cfg_mode: str = "Preset Default",
    lighting_mode: str = "Preset Default (Standard)",
    freeu_mode: str = "Preset Default",
    dit_freeu_mode: str = "Preset Default (Off)",
    split_brain_mode: str = "Preset Default (Off)",
) -> Tuple[Any, torch.Tensor, torch.Tensor, str]:
    """
    Shared core execution pipeline used by all Simple, Advanced, and Universal Ultimate Refiner nodes.
    """
    user_selected_arch = normalize_architecture_name(str(params.get("target_architecture", "SDXL")))

    # Ensure defaults for new subsystems exist
    params.setdefault("weirdness_enabled", False)
    params.setdefault("weirdness_amount", 0.0)
    params.setdefault("weirdness_end", 0.22)
    params.setdefault("attn_focus_enabled", False)
    params.setdefault("attn_focus_scale", 1.10)
    params.setdefault("attn_focus_start", 0.20)
    params.setdefault("attn_focus_end", 0.85)
    params.setdefault("freeu_preserve_luminance", False)
    params.setdefault("latent_exposure_bias", 0.0)
    params.setdefault("latent_contrast_gain", 1.0)
    params.setdefault("latent_ambient_shift", 0.0)
    params.setdefault("latent_emissive_boost", 0.0)
    params.setdefault("latent_temp_shift", 0.0)
    params.setdefault("pag_highpass_color_lock", False)
    params.setdefault("lighting_mode", "Preset Default (Standard)")
    params.setdefault("spectral_dc_scale", 0.55)
    params.setdefault("spectral_mid_scale", 1.10)
    params.setdefault("spectral_high_early", 0.72)
    params.setdefault("spectral_high_late", 1.06)
    params.setdefault("dit_freeu_enabled", False)
    params.setdefault("dit_attn_boost", 1.07)
    params.setdefault("dit_mlp_dampen", 0.85)
    params.setdefault("dit_mlp_hf_boost", 1.05)
    params.setdefault("dit_freeu_start", 0.35)
    params.setdefault("dit_freeu_end", 0.62)
    params.setdefault("split_brain_enabled", False)
    params.setdefault("split_brain_tilt", 0.0)
    params.setdefault("split_brain_start", 0.35)
    params.setdefault("split_brain_end", 0.82)

    # 1. Apply preset values if a named preset is active
    preset_entry = preset_lookup.get(preset_name) or PRESETS.get(preset_name)
    if preset_entry and preset_entry.get("values") is not None:
        for k, v in preset_entry["values"].items():
            params[k] = v
        # If the node explicitly sets target_architecture (e.g., DiT nodes or SDXL-only nodes)
        # and the preset isn't a specific "... Base Default", preserve the user's architecture selection
        if lock_user_arch or ("Base Default" not in preset_name and user_selected_arch != "Auto-Detect"):
            params["target_architecture"] = user_selected_arch

    # 1b. Apply optional Simple-node CADS, Weirdness, Attention Guidance, Rescale CFG, Lighting, DiT FreeU & Split-Brain overrides
    params = apply_cads_mode_override(params, cads_mode)
    if weirdness_mode and weirdness_mode != "Off":
        params = apply_weirdness_mode_override(params, weirdness_mode)
    if attention_guidance and attention_guidance != "Preset Default":
        params = apply_attention_guidance_override(params, attention_guidance)
    if rescale_cfg_mode and not str(rescale_cfg_mode).startswith("Preset"):
        params = apply_rescale_cfg_override(params, rescale_cfg_mode)
    if lighting_mode and not str(lighting_mode).startswith("Preset"):
        params = apply_lighting_mode_override(params, lighting_mode)
    if freeu_mode and not str(freeu_mode).startswith("Preset"):
        params = apply_freeu_mode_override(params, freeu_mode)
    if dit_freeu_mode and not str(dit_freeu_mode).startswith("Preset"):
        params = apply_dit_freeu_mode_override(params, dit_freeu_mode)
    if split_brain_mode and not str(split_brain_mode).startswith("Preset"):
        params = apply_split_brain_mode_override(params, split_brain_mode)

    # 2. Resolve architecture (SDXL vs Anima, Krea 2 RAW, Krea 2 Turbo, Ideogram 4 FP8)
    resolved_arch, is_unet, is_flow_matching = detect_model_architecture(
        model, user_choice=str(params.get("target_architecture", "SDXL"))
    )
    params["target_architecture"] = resolved_arch

    # Note: Keep Rescale CFG strictly opt-in (Preset Default = pure native CFG on both EPS and V-Pred,
    # passing through any upstream RescaleCFG node untouched). Modern V-Pred checkpoints with our
    # recalibrated hooks stay clean at normal CFGs without forcing 0.65 RescaleCFG, which can weaken
    # LoRA constraints and let unwanted checkpoint priors bleed through.

    # 3. Apply architecture-specific safety rules for DiT style presets
    if "Ideogram 4" in resolved_arch and preset_entry and preset_entry.get("values") is not None:
        min_start = 0.24 if "Ultra" in preset_name else 0.28
        params["dd_start"] = max(float(params.get("dd_start", 0.28)), min_start)
    elif "Turbo" in resolved_arch and preset_entry and preset_entry.get("values") is not None:
        if "Base Default" not in preset_name:
            params["detail_amount"] = round(min(0.18, float(params.get("detail_amount", 0.10)) * 0.45), 3)
        params["pag_enabled"] = False
        params["cads_enabled"] = False
        params["rescale_cfg_enabled"] = False
        params["smart_auto_balance"] = False
        params["dit_freeu_enabled"] = False
        params["split_brain_enabled"] = False

    # 4. Enforce MODEL_CAPABILITIES for the resolved architecture
    caps = MODEL_CAPABILITIES.get(resolved_arch, MODEL_CAPABILITIES["SDXL"])
    if not caps.get("supports_freeu", True):
        params["freeu_enabled"] = False
    if not caps.get("supports_dit_freeu", not is_unet):
        params["dit_freeu_enabled"] = False
    if not caps.get("supports_split_brain", True):
        params["split_brain_enabled"] = False
    if not caps.get("supports_sag", True):
        params["sag_enabled"] = False
    if not caps.get("supports_pag", True):
        params["pag_enabled"] = False
    if not caps.get("supports_cads", True):
        params["cads_enabled"] = False
    if not caps.get("supports_rescale_apg", True):
        params["rescale_cfg_enabled"] = False
    if not caps.get("supports_smart_balance", True):
        params["smart_auto_balance"] = False

    # 5. Apply 4-level Highres / BBox / SEGS / USDU Reduction
    # Snapshot un-reduced base parameters so 100%-denoise passes (e.g. 1MP Base KSampler sharing
    # this MODEL wire) keep 100% seed consistency while partial-denoise passes (USDU/HiresFix) get the reduction!
    # If the user explicitly selects Full Bypass, bypass both the base snapshot and partial passes.
    has_reduction = bool(highres_bbox_reduction and str(highres_bbox_reduction) not in ("None", "False", "0"))
    if highres_bbox_reduction and str(highres_bbox_reduction).startswith("Full"):
        params = apply_upscale_reduction(params, highres_bbox_reduction)
        base_params_snapshot = dict(params)
    else:
        base_params_snapshot = dict(params) if has_reduction else None
        params = apply_upscale_reduction(params, highres_bbox_reduction)
    params["highres_bbox_reduction"] = highres_bbox_reduction

    patched_model = model.clone()

    # 6. Patch FreeU V2 (SDXL UNet) & DiT FreeU (Flow-Matching DiTs)
    patched_model = apply_freeu_v2(
        patched_model,
        enabled=bool(params["freeu_enabled"]),
        b1=float(params["freeu_b1"]),
        b2=float(params["freeu_b2"]),
        s1=float(params["freeu_s1"]),
        s2=float(params["freeu_s2"]),
        start_pct=float(params["freeu_start"]),
        end_pct=float(params["freeu_end"]),
        is_unet=is_unet,
        preserve_dc_luminance=bool(params.get("freeu_preserve_luminance", False)),
        full_denoise_overrides=base_params_snapshot,
    )
    patched_model = apply_dit_freeu(
        patched_model,
        enabled=bool(params.get("dit_freeu_enabled", False)),
        attn_boost=float(params.get("dit_attn_boost", 1.07)),
        mlp_dampen=float(params.get("dit_mlp_dampen", 0.85)),
        mlp_hf_boost=float(params.get("dit_mlp_hf_boost", 1.05)),
        start_pct=float(params.get("dit_freeu_start", 0.35)),
        end_pct=float(params.get("dit_freeu_end", 0.62)),
        is_unet=is_unet,
        is_flow_matching=is_flow_matching,
        preserve_dc=True,
        full_denoise_overrides=base_params_snapshot,
    )

    # 6a. Patch Split-Brain Timestep (Depth-Wise Sigma / AdaLN Decoupler — SDXL + DiT)
    patched_model = apply_split_brain_timestep(
        patched_model,
        enabled=bool(params.get("split_brain_enabled", False)),
        tilt=float(params.get("split_brain_tilt", 0.0)),
        start_pct=float(params.get("split_brain_start", 0.35)),
        end_pct=float(params.get("split_brain_end", 0.82)),
        is_unet=is_unet,
        is_flow_matching=is_flow_matching,
        full_denoise_overrides=base_params_snapshot,
    )

    # 6b. Opt-in 3D Latent Relighting (Zero hooks when lighting_mode is Preset Default)
    patched_model = apply_latent_lighting_grade(
        patched_model,
        exposure_bias=float(params.get("latent_exposure_bias", 0.0)),
        contrast_gain=float(params.get("latent_contrast_gain", 1.0)),
        ambient_shift=float(params.get("latent_ambient_shift", params.get("latent_exposure_bias", 0.0))),
        emissive_boost=float(params.get("latent_emissive_boost", 0.0)),
        temp_shift=float(params.get("latent_temp_shift", 0.0)),
        is_flow_matching=is_flow_matching,
    )

    # 6b. Patch Step-Gated Attention Temperature Focus (0% speed penalty micro-feature sharpener)
    early_warmth = 0.0
    if bool(params.get("cads_enabled")):
        early_warmth += float(params.get("cads_creativity", 0.0))
    if bool(params.get("weirdness_enabled")):
        early_warmth += float(params.get("weirdness_amount", 0.0)) * 0.65

    patched_model = apply_attention_focus(
        patched_model,
        enabled=bool(params.get("attn_focus_enabled", False)),
        scale=float(params.get("attn_focus_scale", 1.10)),
        start_pct=float(params.get("attn_focus_start", 0.20)),
        end_pct=float(params.get("attn_focus_end", 0.85)),
        early_creative_warmth=early_warmth,
        is_flow_matching=is_flow_matching,
        full_denoise_overrides=base_params_snapshot,
    )

    # 7. Patch PAG and SAG (Step-window gated; lock PAG to highpass on SDXL unless Bright & Airy explicitly disables it!)
    src_p = base_params_snapshot if base_params_snapshot is not None else params
    lighting_str = str(src_p.get("lighting_mode", ""))
    if lighting_str.startswith("Bright") and src_p.get("pag_highpass_color_lock") is False:
        use_pag_color_lock = False
    else:
        use_pag_color_lock = bool(is_unet) or bool(src_p.get("pag_highpass_color_lock", False)) or (
            bool(src_p.get("rescale_cfg_enabled", False))
            and str(src_p.get("guidance_mode", "Disabled")) != "Disabled"
            and float(src_p.get("rescale_cfg_multiplier", 0.0)) >= 0.45
        )
    patched_model = apply_pag_and_sag(
        patched_model,
        pag_enabled=bool(params["pag_enabled"]),
        pag_scale=float(params["pag_scale"]),
        pag_start=float(params["pag_start"]),
        pag_end=float(params["pag_end"]),
        sag_enabled=bool(params["sag_enabled"]),
        sag_scale=float(params["sag_scale"]),
        sag_blur_sigma=float(params["sag_blur_sigma"]),
        sag_start=float(params["sag_start"]),
        sag_end=float(params["sag_end"]),
        is_unet=is_unet,
        is_flow_matching=is_flow_matching,
        highpass_color_lock=use_pag_color_lock,
        full_denoise_overrides=base_params_snapshot,
    )

    # 8. Patch APG / Rescale CFG & Smart Cross-Modulation
    dd_info = {
        "enabled": bool(params["detail_daemon_enabled"]),
        "amount": float(params["detail_amount"]),
        "start": float(params["dd_start"]),
        "end": float(params["dd_end"]),
        "bias": float(params["dd_bias"]),
        "exponent": float(params["dd_exponent"]),
        "fade": float(params["dd_fade"]),
        "smooth": bool(params["dd_smooth"]),
    }
    pag_info = {
        "enabled": bool(params["pag_enabled"]),
        "scale": float(params["pag_scale"]),
        "start": float(params["pag_start"]),
        "end": float(params["pag_end"]),
    }
    patched_model = apply_rescale_cfg(
        patched_model,
        enabled=bool(params["rescale_cfg_enabled"]),
        multiplier=float(params["rescale_cfg_multiplier"]),
        guidance_mode=str(params["guidance_mode"]),
        apg_eta=float(params["apg_eta"]),
        smart_auto_balance=bool(params["smart_auto_balance"]),
        dd_params=dd_info,
        pag_params=pag_info,
        is_flow_matching=is_flow_matching,
        full_denoise_overrides=base_params_snapshot,
        spectral_dc_scale=float(params.get("spectral_dc_scale", 0.55)),
        spectral_mid_scale=float(params.get("spectral_mid_scale", 1.10)),
        spectral_high_early=float(params.get("spectral_high_early", 0.72)),
        spectral_high_late=float(params.get("spectral_high_late", 1.06)),
    )

    # 9. Patch Detail Daemon + High-Frequency Micro-Noise + CADS + Weirdness/Chaos Engine
    patched_model = apply_detail_daemon_model_patch(
        patched_model,
        enabled=bool(params["detail_daemon_enabled"]),
        amount=float(params["detail_amount"]),
        start=float(params["dd_start"]),
        end=float(params["dd_end"]),
        bias=float(params["dd_bias"]),
        exponent=float(params["dd_exponent"]),
        start_offset=float(params["dd_start_offset"]),
        end_offset=float(params["dd_end_offset"]),
        fade=float(params["dd_fade"]),
        smooth=bool(params["dd_smooth"]),
        cfg_scale_override=float(params["dd_cfg_scale_override"]),
        hf_noise_enabled=bool(params["hf_noise_enabled"]),
        hf_noise_amount=float(params["hf_noise_amount"]),
        hf_noise_seed_offset=int(params["hf_noise_seed_offset"]),
        cads_enabled=bool(params["cads_enabled"]),
        cads_creativity=float(params["cads_creativity"]),
        cads_end=float(params["cads_end"]),
        weirdness_enabled=bool(params.get("weirdness_enabled", False)),
        weirdness_amount=float(params.get("weirdness_amount", 0.0)),
        weirdness_end=float(params.get("weirdness_end", 0.22)),
        is_flow_matching=is_flow_matching,
        full_denoise_overrides=base_params_snapshot,
    )

    # 10. Prepare base & modified SIGMAS schedule and diagnostics from the active base parameters
    # (base_params_snapshot when highres_bbox_reduction is Medium/High so HEALTH_REPORT, SIGMAS,
    # and DIAGNOSTIC_GRAPH accurately reflect full-denoise base generation settings rather than
    # partial-denoise tile reduction parameters).
    report_params = dict(base_params_snapshot) if base_params_snapshot is not None else dict(params)
    report_params["highres_bbox_reduction"] = highres_bbox_reduction

    if sigmas_opt is not None and len(sigmas_opt) >= 2:
        base_sigmas_tensor = sigmas_opt.clone().detach().float()
        effective_steps = len(base_sigmas_tensor) - 1
    else:
        effective_steps = max(4, int(preview_steps))
        base_sigmas_tensor = generate_simulated_base_sigmas(
            steps=effective_steps, is_flow_matching=is_flow_matching
        )

    modified_sigmas_tensor, dd_schedule = modify_sigmas_tensor(
        base_sigmas_tensor,
        enabled=bool(report_params["detail_daemon_enabled"]),
        amount=float(report_params["detail_amount"]),
        start=float(report_params["dd_start"]),
        end=float(report_params["dd_end"]),
        bias=float(report_params["dd_bias"]),
        exponent=float(report_params["dd_exponent"]),
        start_offset=float(report_params["dd_start_offset"]),
        end_offset=float(report_params["dd_end_offset"]),
        fade=float(report_params["dd_fade"]),
        smooth=bool(report_params["dd_smooth"]),
        is_flow_matching=is_flow_matching,
        cfg_scale_override=float(report_params.get("dd_cfg_scale_override", 0.0)),
    )

    base_sigmas_np = base_sigmas_tensor.cpu().numpy().astype(np.float64)
    mod_sigmas_np = modified_sigmas_tensor.cpu().numpy().astype(np.float64)

    preset_label = preset_name
    if highres_bbox_reduction and not highres_bbox_reduction.startswith("None"):
        preset_label = f"{preset_name} [{highres_bbox_reduction}]"

    diag = analyze_enhancer_settings(
        resolved_arch=resolved_arch,
        is_unet=is_unet,
        is_flow_matching=is_flow_matching,
        preset_name=preset_label,
        steps=effective_steps,
        base_sigmas=base_sigmas_np,
        modified_sigmas=mod_sigmas_np,
        dd_schedule=dd_schedule,
        params=report_params,
    )

    report_str = format_health_report_string(diag, report_params)
    diagnostic_image = render_diagnostic_graph_tensor(
        base_sigmas=base_sigmas_np,
        modified_sigmas=mod_sigmas_np,
        dd_schedule=dd_schedule,
        diag=diag,
        params=report_params,
    )

    return (patched_model, modified_sigmas_tensor, diagnostic_image, report_str)


# =============================================================================
# 1. Ultimate Refiner - SDXL (Simple)
# =============================================================================
class SDXLMegaEnhancerSimple:
    """
    Ultimate Refiner - SDXL (Simple)
    Streamlined preset-only refiner for SDXL (EPS & V-Pred: Illustrious, NoobAI, Photoreal).
    Exposes only the Style/Tier preset selector and Highres/BBox Reduction mode.
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = COMMON_SEARCH_ALIASES
    RETURN_TYPES = ("MODEL", "SIGMAS", "IMAGE", "STRING")
    RETURN_NAMES = ("MODEL", "SIGMAS", "DIAGNOSTIC_GRAPH", "HEALTH_REPORT")
    FUNCTION = "enhance_sdxl_simple"
    DESCRIPTION = (
        "Simple SDXL refiner. Select an enhancement style (Anime, Realism, Hardline: "
        "Low / Medium / High / Ultra) to boost detail, sharpness, and depth without complex tuning."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        simple_presets = [k for k in SDXL_PRESETS.keys() if k != "Custom"]
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Your SDXL / Illustrious / NoobAI / Pony model from Load Checkpoint or LoRA Loader."}),
                "preset": (
                    simple_presets,
                    {"default": "Anime - Medium", "tooltip": SIMPLE_SETTING_OVERVIEWS["preset"]},
                ),
                "cads_mode": (
                    CADS_MODES,
                    {"default": "Preset Default", "tooltip": SIMPLE_SETTING_OVERVIEWS["cads_mode"]},
                ),
                "weirdness_mode": (
                    WEIRDNESS_MODES,
                    {"default": WEIRDNESS_MODES[0], "tooltip": SIMPLE_SETTING_OVERVIEWS["weirdness_mode"]},
                ),
                "attention_guidance": (
                    ATTENTION_GUIDANCE_MODES,
                    {"default": "Preset Default", "tooltip": SIMPLE_SETTING_OVERVIEWS["attention_guidance"]},
                ),
                "rescale_cfg_mode": (
                    RESCALE_CFG_MODES,
                    {"default": RESCALE_CFG_MODES[0], "tooltip": SIMPLE_SETTING_OVERVIEWS["rescale_cfg_mode"]},
                ),
                "lighting_mode": (
                    LIGHTING_MODES,
                    {"default": LIGHTING_MODES[0], "tooltip": SIMPLE_SETTING_OVERVIEWS["lighting_mode"]},
                ),
                "highres_bbox_reduction": (
                    UPSCALE_REDUCTION_MODES,
                    {"default": UPSCALE_REDUCTION_MODES[2], "tooltip": SIMPLE_SETTING_OVERVIEWS["highres_bbox_reduction"]},
                ),
                "preview_steps": (
                    "INT",
                    {"default": 28, "min": 4, "max": 120, "step": 1, "tooltip": SIMPLE_SETTING_OVERVIEWS["preview_steps"]},
                ),
                "freeu_mode": (
                    FREEU_MODES,
                    {"default": FREEU_MODES[0], "tooltip": SIMPLE_SETTING_OVERVIEWS["freeu_mode"]},
                ),
                "split_brain_mode": (
                    SPLIT_BRAIN_MODES,
                    {"default": SPLIT_BRAIN_MODES[0], "tooltip": SIMPLE_SETTING_OVERVIEWS["split_brain_mode"]},
                ),
            },
            "optional": {
                "sigmas_opt": ("SIGMAS", {"tooltip": SIMPLE_SETTING_OVERVIEWS["sigmas_opt"]}),
            },
        }

    def enhance_sdxl_simple(
        self,
        model,
        preset: str = "Anime - Medium",
        cads_mode: str = "Preset Default",
        weirdness_mode: str = "Off",
        attention_guidance: str = "Preset Default",
        rescale_cfg_mode: str = "Preset Default",
        lighting_mode: str = "Preset Default (Standard)",
        highres_bbox_reduction: str = UPSCALE_REDUCTION_MODES[2],
        preview_steps: int = 28,
        sigmas_opt: Optional[torch.Tensor] = None,
        freeu_mode: str = "Preset Default",
        split_brain_mode: str = "Preset Default (Off)",
    ) -> Tuple[Any, torch.Tensor, torch.Tensor, str]:
        base_vals = dict(SDXL_PRESETS["SDXL Base Default"]["values"])
        base_vals["target_architecture"] = "SDXL"
        return _execute_refiner_pipeline(
            model=model,
            params=base_vals,
            preset_name=preset,
            preset_lookup=SDXL_PRESETS,
            highres_bbox_reduction=highres_bbox_reduction,
            preview_steps=preview_steps,
            sigmas_opt=sigmas_opt,
            lock_user_arch=True,
            cads_mode=cads_mode,
            weirdness_mode=weirdness_mode,
            attention_guidance=attention_guidance,
            rescale_cfg_mode=rescale_cfg_mode,
            lighting_mode=lighting_mode,
            freeu_mode=freeu_mode,
            split_brain_mode=split_brain_mode,
        )


# =============================================================================
# 2. Ultimate Refiner - SDXL (Advanced)
# =============================================================================
class SDXLMegaEnhancerAdvanced:
    """
    Ultimate Refiner - SDXL (Advanced)
    Full R&D control node dedicated to SDXL (EPS & V-Pred).
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = COMMON_SEARCH_ALIASES
    RETURN_TYPES = ("MODEL", "SIGMAS", "IMAGE", "STRING")
    RETURN_NAMES = ("MODEL", "SIGMAS", "DIAGNOSTIC_GRAPH", "HEALTH_REPORT")
    FUNCTION = "enhance_sdxl_advanced"
    DESCRIPTION = (
        "Advanced SDXL refiner combining Detail Daemon, High-Frequency Micro-Noise, CADS, "
        "PAG, SAG, FreeU V2, APG + Rescale CFG, and 4-level Highres/BBox Reduction."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        preset_names = list(SDXL_PRESETS.keys())
        req = {"model": ("MODEL", {"tooltip": "SDXL model input (EPS or V-Pred)."})}
        req.update(_sdxl_advanced_inputs(preset_names, default_preset="SDXL Base Default"))
        return {
            "required": req,
            "optional": {
                "sigmas_opt": ("SIGMAS", {"tooltip": "Optional SIGMAS schedule input."}),
            },
        }

    def enhance_sdxl_advanced(
        self,
        model,
        preset: str = "SDXL Base Default",
        highres_bbox_reduction: str = UPSCALE_REDUCTION_MODES[2],
        detail_daemon_enabled: bool = True,
        detail_amount: float = 0.12,
        dd_start: float = 0.35,
        dd_end: float = 0.78,
        dd_bias: float = 0.58,
        dd_exponent: float = 1.0,
        dd_start_offset: float = 0.0,
        dd_end_offset: float = 0.0,
        dd_fade: float = 0.10,
        dd_smooth: bool = True,
        dd_cfg_scale_override: float = 0.0,
        hf_noise_enabled: bool = True,
        hf_noise_amount: float = 0.05,
        hf_noise_seed_offset: int = 0,
        cads_enabled: bool = False,
        cads_creativity: float = 0.12,
        cads_end: float = 0.25,
        weirdness_enabled: bool = False,
        weirdness_amount: float = 0.0,
        weirdness_end: float = 0.22,
        attn_focus_enabled: bool = False,
        attn_focus_scale: float = 1.10,
        attn_focus_start: float = 0.35,
        attn_focus_end: float = 0.85,
        pag_enabled: bool = True,
        pag_scale: float = 0.50,
        pag_start: float = 0.35,
        pag_end: float = 0.60,
        sag_enabled: bool = False,
        sag_scale: float = 0.45,
        sag_blur_sigma: float = 2.0,
        sag_start: float = 0.35,
        sag_end: float = 0.60,
        freeu_enabled: bool = False,
        freeu_b1: float = 1.03,
        freeu_b2: float = 1.02,
        freeu_s1: float = 0.98,
        freeu_s2: float = 0.85,
        freeu_start: float = 0.35,
        freeu_end: float = 0.50,
        rescale_cfg_enabled: bool = False,
        guidance_mode: str = "Disabled",
        rescale_cfg_multiplier: float = 0.0,
        apg_eta: float = 0.85,
        smart_auto_balance: bool = False,
        preview_steps: int = 28,
        sigmas_opt: Optional[torch.Tensor] = None,
        spectral_dc_scale: float = 0.55,
        spectral_mid_scale: float = 1.10,
        spectral_high_early: float = 0.72,
        spectral_high_late: float = 1.06,
        split_brain_enabled: bool = False,
        split_brain_tilt: float = 0.12,
        split_brain_start: float = 0.35,
        split_brain_end: float = 0.82,
    ) -> Tuple[Any, torch.Tensor, torch.Tensor, str]:
        params: Dict[str, Any] = {
            "target_architecture": "SDXL",
            "detail_daemon_enabled": detail_daemon_enabled,
            "detail_amount": detail_amount,
            "dd_start": dd_start,
            "dd_end": dd_end,
            "dd_bias": dd_bias,
            "dd_exponent": dd_exponent,
            "dd_start_offset": dd_start_offset,
            "dd_end_offset": dd_end_offset,
            "dd_fade": dd_fade,
            "dd_smooth": dd_smooth,
            "dd_cfg_scale_override": dd_cfg_scale_override,
            "hf_noise_enabled": hf_noise_enabled,
            "hf_noise_amount": hf_noise_amount,
            "hf_noise_seed_offset": hf_noise_seed_offset,
            "cads_enabled": cads_enabled,
            "cads_creativity": cads_creativity,
            "cads_end": cads_end,
            "weirdness_enabled": weirdness_enabled,
            "weirdness_amount": weirdness_amount,
            "weirdness_end": weirdness_end,
            "attn_focus_enabled": attn_focus_enabled,
            "attn_focus_scale": attn_focus_scale,
            "attn_focus_start": attn_focus_start,
            "attn_focus_end": attn_focus_end,
            "pag_enabled": pag_enabled,
            "pag_scale": pag_scale,
            "pag_start": pag_start,
            "pag_end": pag_end,
            "sag_enabled": sag_enabled,
            "sag_scale": sag_scale,
            "sag_blur_sigma": sag_blur_sigma,
            "sag_start": sag_start,
            "sag_end": sag_end,
            "freeu_enabled": freeu_enabled,
            "freeu_b1": freeu_b1,
            "freeu_b2": freeu_b2,
            "freeu_s1": freeu_s1,
            "freeu_s2": freeu_s2,
            "freeu_start": freeu_start,
            "freeu_end": freeu_end,
            "rescale_cfg_enabled": rescale_cfg_enabled,
            "guidance_mode": guidance_mode,
            "rescale_cfg_multiplier": rescale_cfg_multiplier,
            "apg_eta": apg_eta,
            "smart_auto_balance": smart_auto_balance,
            "spectral_dc_scale": spectral_dc_scale,
            "spectral_mid_scale": spectral_mid_scale,
            "spectral_high_early": spectral_high_early,
            "spectral_high_late": spectral_high_late,
            "split_brain_enabled": split_brain_enabled,
            "split_brain_tilt": split_brain_tilt,
            "split_brain_start": split_brain_start,
            "split_brain_end": split_brain_end,
        }
        return _execute_refiner_pipeline(
            model=model,
            params=params,
            preset_name=preset,
            preset_lookup=SDXL_PRESETS,
            highres_bbox_reduction=highres_bbox_reduction,
            preview_steps=preview_steps,
            sigmas_opt=sigmas_opt,
            lock_user_arch=True,
        )


# =============================================================================
# 3. Ultimate Refiner - DiT (Simple)
# =============================================================================
class DiTMegaEnhancerSimple:
    """
    Ultimate Refiner - DiT (Simple)
    Streamlined preset-only refiner for Flow-Matching DiT models (Anima, Krea 2 RAW, Krea 2 Turbo, Ideogram 4 FP8).
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = COMMON_SEARCH_ALIASES
    RETURN_TYPES = ("MODEL", "SIGMAS", "IMAGE", "STRING")
    RETURN_NAMES = ("MODEL", "SIGMAS", "DIAGNOSTIC_GRAPH", "HEALTH_REPORT")
    FUNCTION = "enhance_dit_simple"
    DESCRIPTION = (
        "Preset-driven Flow-Matching DiT refiner for Krea 2 RAW/Turbo, Flux, Qwen-Image, Anima, and single/dual-stream DiTs. "
        "Coordinates 0-pass DiT FreeU, Spectral 3-Band CFG, Split-Brain Timestep, and live Sigma Telemetry."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        simple_dit_presets = [k for k in DIT_PRESETS.keys() if k != "Custom"]
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Your Flow-Matching DiT model (Krea 2 RAW/Turbo, Flux, Qwen-Image, Anima, or Ideogram 4 FP8)."}),
                "target_architecture": (
                    DIT_ARCHITECTURES,
                    {"default": "Anima", "tooltip": SIMPLE_SETTING_OVERVIEWS["target_architecture"]},
                ),
                "preset": (
                    simple_dit_presets,
                    {"default": "Anime - Medium", "tooltip": SIMPLE_SETTING_OVERVIEWS["preset"]},
                ),
                "cads_mode": (
                    CADS_MODES,
                    {"default": "Preset Default", "tooltip": SIMPLE_SETTING_OVERVIEWS["cads_mode"]},
                ),
                "weirdness_mode": (
                    WEIRDNESS_MODES,
                    {"default": WEIRDNESS_MODES[0], "tooltip": SIMPLE_SETTING_OVERVIEWS["weirdness_mode"]},
                ),
                "attention_guidance": (
                    ATTENTION_GUIDANCE_MODES,
                    {"default": "Preset Default", "tooltip": SIMPLE_SETTING_OVERVIEWS["attention_guidance"]},
                ),
                "rescale_cfg_mode": (
                    RESCALE_CFG_MODES,
                    {"default": RESCALE_CFG_MODES[0], "tooltip": SIMPLE_SETTING_OVERVIEWS["rescale_cfg_mode"]},
                ),
                "lighting_mode": (
                    LIGHTING_MODES,
                    {"default": LIGHTING_MODES[0], "tooltip": SIMPLE_SETTING_OVERVIEWS["lighting_mode"]},
                ),
                "highres_bbox_reduction": (
                    UPSCALE_REDUCTION_MODES,
                    {"default": UPSCALE_REDUCTION_MODES[2], "tooltip": SIMPLE_SETTING_OVERVIEWS["highres_bbox_reduction"]},
                ),
                "preview_steps": (
                    "INT",
                    {"default": 28, "min": 4, "max": 120, "step": 1, "tooltip": SIMPLE_SETTING_OVERVIEWS["preview_steps"]},
                ),
                "dit_freeu_mode": (
                    DIT_FREEU_MODES,
                    {"default": DIT_FREEU_MODES[0], "tooltip": SIMPLE_SETTING_OVERVIEWS["dit_freeu_mode"]},
                ),
                "split_brain_mode": (
                    SPLIT_BRAIN_MODES,
                    {"default": SPLIT_BRAIN_MODES[0], "tooltip": SIMPLE_SETTING_OVERVIEWS["split_brain_mode"]},
                ),
            },
            "optional": {
                "sigmas_opt": ("SIGMAS", {"tooltip": SIMPLE_SETTING_OVERVIEWS["sigmas_opt"]}),
            },
        }

    def enhance_dit_simple(
        self,
        model,
        target_architecture: str = "Anima",
        preset: str = "Anime - Medium",
        cads_mode: str = "Preset Default",
        weirdness_mode: str = "Off",
        attention_guidance: str = "Preset Default",
        rescale_cfg_mode: str = "Preset Default",
        lighting_mode: str = "Preset Default (Standard)",
        highres_bbox_reduction: str = UPSCALE_REDUCTION_MODES[2],
        preview_steps: int = 28,
        sigmas_opt: Optional[torch.Tensor] = None,
        dit_freeu_mode: str = "Preset Default (Off)",
        split_brain_mode: str = "Preset Default (Off)",
    ) -> Tuple[Any, torch.Tensor, torch.Tensor, str]:
        base_vals = dict(DIT_PRESETS["Anima Base Default"]["values"])
        base_vals["target_architecture"] = target_architecture
        return _execute_refiner_pipeline(
            model=model,
            params=base_vals,
            preset_name=preset,
            preset_lookup=DIT_PRESETS,
            highres_bbox_reduction=highres_bbox_reduction,
            preview_steps=preview_steps,
            sigmas_opt=sigmas_opt,
            lock_user_arch=False,
            cads_mode=cads_mode,
            weirdness_mode=weirdness_mode,
            attention_guidance=attention_guidance,
            rescale_cfg_mode=rescale_cfg_mode,
            lighting_mode=lighting_mode,
            dit_freeu_mode=dit_freeu_mode,
            split_brain_mode=split_brain_mode,
        )


# =============================================================================
# 4. Ultimate Refiner - DiT (Advanced)
# =============================================================================
class DiTMegaEnhancerAdvanced:
    """
    Ultimate Refiner - DiT (Advanced)
    Dedicated Flow-Matching DiT R&D node for Anima, Krea 2 RAW, Krea 2 Turbo, and Ideogram 4 FP8.
    Omits UNet-only FreeU V2 and SAG controls for a clean, focused interface.
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = COMMON_SEARCH_ALIASES
    RETURN_TYPES = ("MODEL", "SIGMAS", "IMAGE", "STRING")
    RETURN_NAMES = ("MODEL", "SIGMAS", "DIAGNOSTIC_GRAPH", "HEALTH_REPORT")
    FUNCTION = "enhance_dit_advanced"
    DESCRIPTION = (
        "Advanced Flow-Matching DiT refiner for Krea 2 RAW/Turbo, Flux, Qwen-Image, Anima, and Ideogram 4 FP8. "
        "Exposes all DiT-compatible subsystems (Detail Daemon, 0-Pass DiT FreeU, Spectral 3-Band CFG, Split-Brain Timestep, HF Micro-Noise, CADS, Weirdness, PAG, and APG/Rescale CFG)."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        dit_preset_names = list(DIT_PRESETS.keys())
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Flow-Matching DiT model (Krea 2 RAW/Turbo, Flux, Qwen-Image, Anima, or Ideogram 4 FP8)."}),
                "target_architecture": (
                    DIT_ARCHITECTURES,
                    {"default": "Anima", "tooltip": SETTING_OVERVIEWS["target_architecture"]},
                ),
                "preset": (
                    dit_preset_names,
                    {"default": "Anima Base Default", "tooltip": SETTING_OVERVIEWS["preset"]},
                ),
                "highres_bbox_reduction": (
                    UPSCALE_REDUCTION_MODES,
                    {"default": UPSCALE_REDUCTION_MODES[2], "tooltip": SETTING_OVERVIEWS["highres_bbox_reduction"]},
                ),
                # --- 1. Detail Daemon ---
                "detail_daemon_enabled": (
                    "BOOLEAN",
                    {"default": True, "tooltip": SETTING_OVERVIEWS["detail_daemon_enabled"]},
                ),
                "detail_amount": (
                    "FLOAT",
                    {"default": 0.20, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["detail_amount"]},
                ),
                "dd_start": (
                    "FLOAT",
                    {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dd_start"]},
                ),
                "dd_end": (
                    "FLOAT",
                    {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dd_end"]},
                ),
                "dd_bias": (
                    "FLOAT",
                    {"default": 0.56, "min": 0.01, "max": 0.99, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dd_bias"]},
                ),
                "dd_exponent": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.05, "tooltip": SETTING_OVERVIEWS["dd_exponent"]},
                ),
                "dd_start_offset": (
                    "FLOAT",
                    {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dd_start_offset"]},
                ),
                "dd_end_offset": (
                    "FLOAT",
                    {"default": 0.0, "min": -0.5, "max": 0.5, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dd_end_offset"]},
                ),
                "dd_fade": (
                    "FLOAT",
                    {"default": 0.10, "min": 0.0, "max": 0.95, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dd_fade"]},
                ),
                "dd_smooth": (
                    "BOOLEAN",
                    {"default": True, "tooltip": SETTING_OVERVIEWS["dd_smooth"]},
                ),
                "dd_cfg_scale_override": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.5, "tooltip": SETTING_OVERVIEWS["dd_cfg_scale_override"]},
                ),
                # --- 2. High-Frequency Micro-Noise ---
                "hf_noise_enabled": (
                    "BOOLEAN",
                    {"default": True, "tooltip": SETTING_OVERVIEWS["hf_noise_enabled"]},
                ),
                "hf_noise_amount": (
                    "FLOAT",
                    {"default": 0.05, "min": 0.0, "max": 0.50, "step": 0.01, "tooltip": SETTING_OVERVIEWS["hf_noise_amount"]},
                ),
                "hf_noise_seed_offset": (
                    "INT",
                    {"default": 0, "min": 0, "max": 999999, "step": 1, "tooltip": SETTING_OVERVIEWS["hf_noise_seed_offset"]},
                ),
                # --- 3. CADS Conditioning & Pose Annealing ---
                "cads_enabled": (
                    "BOOLEAN",
                    {"default": False, "tooltip": SETTING_OVERVIEWS["cads_enabled"]},
                ),
                "cads_creativity": (
                    "FLOAT",
                    {"default": 0.12, "min": 0.0, "max": 0.50, "step": 0.01, "tooltip": SETTING_OVERVIEWS["cads_creativity"]},
                ),
                "cads_end": (
                    "FLOAT",
                    {"default": 0.25, "min": 0.05, "max": 0.50, "step": 0.01, "tooltip": SETTING_OVERVIEWS["cads_end"]},
                ),
                # --- 3b. Weirdness / Unique Spectral Noise & Orthogonal Concept Drift ---
                "weirdness_enabled": (
                    "BOOLEAN",
                    {"default": False, "tooltip": SETTING_OVERVIEWS["weirdness_enabled"]},
                ),
                "weirdness_amount": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": SETTING_OVERVIEWS["weirdness_amount"]},
                ),
                "weirdness_end": (
                    "FLOAT",
                    {"default": 0.22, "min": 0.05, "max": 0.45, "step": 0.01, "tooltip": SETTING_OVERVIEWS["weirdness_end"]},
                ),
                # --- 3c. Step-Gated Attention Temperature Focus ---
                "attn_focus_enabled": (
                    "BOOLEAN",
                    {"default": False, "tooltip": SETTING_OVERVIEWS["attn_focus_enabled"]},
                ),
                "attn_focus_scale": (
                    "FLOAT",
                    {"default": 1.10, "min": 0.85, "max": 1.35, "step": 0.01, "tooltip": SETTING_OVERVIEWS["attn_focus_scale"]},
                ),
                "attn_focus_start": (
                    "FLOAT",
                    {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["attn_focus_start"]},
                ),
                "attn_focus_end": (
                    "FLOAT",
                    {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["attn_focus_end"]},
                ),
                # --- 4. PAG (Opt-in single-block DiT identity-V PAG; disabled by default for maximum speed) ---
                "pag_enabled": (
                    "BOOLEAN",
                    {"default": False, "tooltip": SETTING_OVERVIEWS["pag_enabled"]},
                ),
                "pag_scale": (
                    "FLOAT",
                    {"default": 1.00, "min": 0.0, "max": 10.0, "step": 0.05, "tooltip": SETTING_OVERVIEWS["pag_scale"]},
                ),
                "pag_start": (
                    "FLOAT",
                    {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["pag_start"]},
                ),
                "pag_end": (
                    "FLOAT",
                    {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["pag_end"]},
                ),
                # --- 5. APG, Rescale CFG & Smart Auto-Balance ---
                "rescale_cfg_enabled": (
                    "BOOLEAN",
                    {"default": False, "tooltip": SETTING_OVERVIEWS["rescale_cfg_enabled"]},
                ),
                "guidance_mode": (
                    GUIDANCE_MODES,
                    {"default": "Disabled", "tooltip": SETTING_OVERVIEWS["guidance_mode"]},
                ),
                "rescale_cfg_multiplier": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["rescale_cfg_multiplier"]},
                ),
                "apg_eta": (
                    "FLOAT",
                    {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["apg_eta"]},
                ),
                "smart_auto_balance": (
                    "BOOLEAN",
                    {"default": False, "tooltip": SETTING_OVERVIEWS["smart_auto_balance"]},
                ),
                # --- 6. Visualizer Step Count ---
                "preview_steps": (
                    "INT",
                    {"default": 28, "min": 4, "max": 120, "step": 1, "tooltip": SETTING_OVERVIEWS["preview_steps"]},
                ),
                # --- 7. DiT FreeU (Attention vs. MLP Residual Spectral Balancer) ---
                "dit_freeu_enabled": (
                    "BOOLEAN",
                    {"default": False, "tooltip": SETTING_OVERVIEWS["dit_freeu_enabled"]},
                ),
                "dit_attn_boost": (
                    "FLOAT",
                    {"default": 1.07, "min": 0.85, "max": 1.30, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dit_attn_boost"]},
                ),
                "dit_mlp_dampen": (
                    "FLOAT",
                    {"default": 0.85, "min": 0.40, "max": 1.30, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dit_mlp_dampen"]},
                ),
                "dit_mlp_hf_boost": (
                    "FLOAT",
                    {"default": 1.05, "min": 0.80, "max": 1.30, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dit_mlp_hf_boost"]},
                ),
                "dit_freeu_start": (
                    "FLOAT",
                    {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dit_freeu_start"]},
                ),
                "dit_freeu_end": (
                    "FLOAT",
                    {"default": 0.62, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["dit_freeu_end"]},
                ),
                # --- 8. Spectral 3-Band CFG Tuning ---
                "spectral_dc_scale": (
                    "FLOAT",
                    {"default": 0.55, "min": 0.10, "max": 1.50, "step": 0.02, "tooltip": SETTING_OVERVIEWS["spectral_dc_scale"]},
                ),
                "spectral_mid_scale": (
                    "FLOAT",
                    {"default": 1.10, "min": 0.50, "max": 1.60, "step": 0.02, "tooltip": SETTING_OVERVIEWS["spectral_mid_scale"]},
                ),
                "spectral_high_early": (
                    "FLOAT",
                    {"default": 0.72, "min": 0.20, "max": 1.50, "step": 0.02, "tooltip": SETTING_OVERVIEWS["spectral_high_early"]},
                ),
                "spectral_high_late": (
                    "FLOAT",
                    {"default": 1.06, "min": 0.50, "max": 1.60, "step": 0.02, "tooltip": SETTING_OVERVIEWS["spectral_high_late"]},
                ),
                # --- 9. Split-Brain Timestep (Depth-Wise AdaLN Decoupler) ---
                "split_brain_enabled": (
                    "BOOLEAN",
                    {"default": False, "tooltip": SETTING_OVERVIEWS["split_brain_enabled"]},
                ),
                "split_brain_tilt": (
                    "FLOAT",
                    {"default": 0.12, "min": -0.30, "max": 0.30, "step": 0.01, "tooltip": SETTING_OVERVIEWS["split_brain_tilt"]},
                ),
                "split_brain_start": (
                    "FLOAT",
                    {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["split_brain_start"]},
                ),
                "split_brain_end": (
                    "FLOAT",
                    {"default": 0.82, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": SETTING_OVERVIEWS["split_brain_end"]},
                ),
            },
            "optional": {
                "sigmas_opt": ("SIGMAS", {"tooltip": "Optional SIGMAS schedule input."}),
            },
        }

    def enhance_dit_advanced(
        self,
        model,
        target_architecture: str = "Anima",
        preset: str = "Anima Base Default",
        highres_bbox_reduction: str = UPSCALE_REDUCTION_MODES[2],
        detail_daemon_enabled: bool = True,
        detail_amount: float = 0.20,
        dd_start: float = 0.35,
        dd_end: float = 0.85,
        dd_bias: float = 0.56,
        dd_exponent: float = 1.0,
        dd_start_offset: float = 0.0,
        dd_end_offset: float = 0.0,
        dd_fade: float = 0.10,
        dd_smooth: bool = True,
        dd_cfg_scale_override: float = 0.0,
        hf_noise_enabled: bool = True,
        hf_noise_amount: float = 0.05,
        hf_noise_seed_offset: int = 0,
        cads_enabled: bool = False,
        cads_creativity: float = 0.12,
        cads_end: float = 0.25,
        weirdness_enabled: bool = False,
        weirdness_amount: float = 0.0,
        weirdness_end: float = 0.22,
        attn_focus_enabled: bool = False,
        attn_focus_scale: float = 1.10,
        attn_focus_start: float = 0.35,
        attn_focus_end: float = 0.85,
        pag_enabled: bool = False,
        pag_scale: float = 1.00,
        pag_start: float = 0.35,
        pag_end: float = 0.65,
        rescale_cfg_enabled: bool = False,
        guidance_mode: str = "Disabled",
        rescale_cfg_multiplier: float = 0.0,
        apg_eta: float = 0.85,
        smart_auto_balance: bool = False,
        preview_steps: int = 28,
        sigmas_opt: Optional[torch.Tensor] = None,
        dit_freeu_enabled: bool = False,
        dit_attn_boost: float = 1.07,
        dit_mlp_dampen: float = 0.85,
        dit_mlp_hf_boost: float = 1.05,
        dit_freeu_start: float = 0.35,
        dit_freeu_end: float = 0.62,
        spectral_dc_scale: float = 0.55,
        spectral_mid_scale: float = 1.10,
        spectral_high_early: float = 0.72,
        spectral_high_late: float = 1.06,
        split_brain_enabled: bool = False,
        split_brain_tilt: float = 0.12,
        split_brain_start: float = 0.35,
        split_brain_end: float = 0.82,
    ) -> Tuple[Any, torch.Tensor, torch.Tensor, str]:
        params: Dict[str, Any] = {
            "target_architecture": target_architecture,
            "detail_daemon_enabled": detail_daemon_enabled,
            "detail_amount": detail_amount,
            "dd_start": dd_start,
            "dd_end": dd_end,
            "dd_bias": dd_bias,
            "dd_exponent": dd_exponent,
            "dd_start_offset": dd_start_offset,
            "dd_end_offset": dd_end_offset,
            "dd_fade": dd_fade,
            "dd_smooth": dd_smooth,
            "dd_cfg_scale_override": dd_cfg_scale_override,
            "hf_noise_enabled": hf_noise_enabled,
            "hf_noise_amount": hf_noise_amount,
            "hf_noise_seed_offset": hf_noise_seed_offset,
            "cads_enabled": cads_enabled,
            "cads_creativity": cads_creativity,
            "cads_end": cads_end,
            "weirdness_enabled": weirdness_enabled,
            "weirdness_amount": weirdness_amount,
            "weirdness_end": weirdness_end,
            "attn_focus_enabled": attn_focus_enabled,
            "attn_focus_scale": attn_focus_scale,
            "attn_focus_start": attn_focus_start,
            "attn_focus_end": attn_focus_end,
            "pag_enabled": pag_enabled,
            "pag_scale": pag_scale,
            "pag_start": pag_start,
            "pag_end": pag_end,
            "sag_enabled": False,
            "sag_scale": 0.0,
            "sag_blur_sigma": 2.0,
            "sag_start": 0.10,
            "sag_end": 0.70,
            "freeu_enabled": False,
            "freeu_b1": 1.0,
            "freeu_b2": 1.0,
            "freeu_s1": 1.0,
            "freeu_s2": 1.0,
            "freeu_start": 0.0,
            "freeu_end": 0.45,
            "dit_freeu_enabled": dit_freeu_enabled,
            "dit_attn_boost": dit_attn_boost,
            "dit_mlp_dampen": dit_mlp_dampen,
            "dit_mlp_hf_boost": dit_mlp_hf_boost,
            "dit_freeu_start": dit_freeu_start,
            "dit_freeu_end": dit_freeu_end,
            "rescale_cfg_enabled": rescale_cfg_enabled,
            "guidance_mode": guidance_mode,
            "rescale_cfg_multiplier": rescale_cfg_multiplier,
            "apg_eta": apg_eta,
            "smart_auto_balance": smart_auto_balance,
            "spectral_dc_scale": spectral_dc_scale,
            "spectral_mid_scale": spectral_mid_scale,
            "spectral_high_early": spectral_high_early,
            "spectral_high_late": spectral_high_late,
            "split_brain_enabled": split_brain_enabled,
            "split_brain_tilt": split_brain_tilt,
            "split_brain_start": split_brain_start,
            "split_brain_end": split_brain_end,
        }
        return _execute_refiner_pipeline(
            model=model,
            params=params,
            preset_name=preset,
            preset_lookup=DIT_PRESETS,
            highres_bbox_reduction=highres_bbox_reduction,
            preview_steps=preview_steps,
            sigmas_opt=sigmas_opt,
            lock_user_arch=False,
        )
