"""
ComfyUI Post-Processing Image Nodes for Ultimate Refiner:
1. `UltimateRefinerColorSimple`: Ultimate Refiner - Color & Lighting (Simple)
2. `UltimateRefinerColorAdvanced`: Ultimate Refiner - Color & Lighting (Advanced)
"""

from typing import Dict, Any, Tuple, Optional
import torch

try:
    from ..core.color_enhancer import (
        COLOR_ENHANCER_PRESETS,
        COLOR_PRESET_NAMES,
        COLOR_COMPARISON_MODES,
        COLOR_MATCH_METHODS,
        apply_reference_color_match,
        apply_color_and_lighting_grade,
        render_color_comparison_sheet,
    )
except ImportError:
    from core.color_enhancer import (
        COLOR_ENHANCER_PRESETS,
        COLOR_PRESET_NAMES,
        COLOR_COMPARISON_MODES,
        COLOR_MATCH_METHODS,
        apply_reference_color_match,
        apply_color_and_lighting_grade,
        render_color_comparison_sheet,
    )

CATEGORY_NAME = "Hydra's Refiner Nodes"

COMMON_SEARCH_ALIASES = [
    "Hydra's Refiner Nodes",
    "Hydras Refiner Nodes",
    "Hydra's Refiner",
    "Hydra Refiner",
    "Ultimate Refiner",
    "Color Enhancer",
    "Lighting Enhancer",
    "Color Match",
    "Color Grade",
    "Clarity",
    "Vibrance",
]


def _format_color_report(
    preset_name: str,
    params: Dict[str, Any],
    effect_strength: float,
    color_match_method: str = "Disabled (Off)",
    color_match_strength: float = 1.0,
    has_ref: bool = False,
) -> str:
    desc = COLOR_ENHANCER_PRESETS.get(preset_name, {}).get("description", "Custom Color & Lighting Grade")
    cm_status = (
        f"{color_match_method} (Strength: {color_match_strength:.2f})"
        if (has_ref and not str(color_match_method).startswith("Disabled") and color_match_strength > 1e-4)
        else "Disabled / No Reference Connected"
    )
    lines = [
        f"=== Ultimate Refiner - Color & Lighting Enhancer ===",
        f"Preset          : {preset_name}",
        f"Effect Strength : {effect_strength:.2f}",
        f"Color Match     : {cm_status}",
        f"Overview        : {desc}",
        f"----------------------------------------------------",
        f"Exposure (EV)   : {float(params.get('exposure', 0.0)):+.2f}",
        f"Shadow Lift     : {float(params.get('shadow_lift', 0.0)):+.2f}",
        f"Midtone Gamma   : {float(params.get('midtone_gamma', 1.0)):.2f}",
        f"Highlight Recov : {float(params.get('highlight_recovery', 0.0)):+.2f}",
        f"Black Point     : {float(params.get('black_point', 0.0)):+.3f}",
        f"Contrast Curve  : {float(params.get('contrast_s_curve', 0.0)):+.2f} (Auto-Adaptive: {bool(params.get('auto_adaptive_tonal', False))})",
        f"Clarity (Tanh)  : {float(params.get('clarity_micro_contrast', 0.0)):+.2f}",
        f"Emissive Bloom  : {float(params.get('emissive_glow_bloom', 0.0)):.2f}",
        f"Smart Vibrance  : {float(params.get('vibrance', 0.0)):+.2f}",
        f"Saturation      : {float(params.get('saturation', 0.0)):+.2f}",
        f"Temp / Tint     : {float(params.get('temperature', 0.0)):+.2f} / {float(params.get('tint', 0.0)):+.2f}",
    ]
    return "\n".join(lines)


class UltimateRefinerColorSimple:
    """
    Ultimate Refiner - Color & Lighting (Simple)
    Fast GPU post-processing image node with built-in Reference Color Match (`hm-mvgd-hm`, `mkl`, `reinhard`, etc.),
    14 Retinex lighting/color presets, quick exposure/shadow/vibrance nudge sliders, and an instant
    Before|After or All-Presets XY comparison preview.
    Places `images` (your primary or upscaled output) in Input Slot 0 and `image_ref_opt` (your 1MP base
    generation) in Input Slot 1 so bypassing the node in ComfyUI ALWAYS passes your primary image through!
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = COMMON_SEARCH_ALIASES
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("ENHANCED_IMAGE", "COMPARISON_PREVIEW", "GRADE_REPORT")
    FUNCTION = "enhance_color_simple"
    DESCRIPTION = (
        "GPU post-processing color matching, Retinex lighting, and clarity enhancer. "
        "Optionally connect a base reference image to 'image_ref_opt' to restore color and contrast "
        "after upscaling (using hm-mvgd-hm, hm-mkl-hm, mvgd, mkl, hm, or reinhard) before applying a lighting preset. "
        "Because 'images' is Input Slot 0, bypassing this node passes the primary image through unchanged."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        simple_presets = [p for p in COLOR_PRESET_NAMES if p != "Neutral / Custom Sliders Only"]
        return {
            "required": {
                "images": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Primary IMAGE input (Input Slot 0 — connect your base or upscaled output here). "
                            "Bypassing this node forwards Slot 0 unchanged."
                        )
                    },
                ),
                "preset": (
                    simple_presets,
                    {
                        "default": "Auto-Adaptive Clarity & Vibrance (Color Enhancer Default)",
                        "tooltip": (
                            "Pick the mood/finish you want (e.g., Auto-Adaptive Clarity for a clean pop, Counter FreeU Brightness to restore deep shadows, "
                            "Midnight Sci-Fi for neon glow, or Bypass to run only Color Match)."
                        ),
                    },
                ),
                "effect_strength": (
                    "FLOAT",
                    {
                        "default": 1.00,
                        "min": 0.00,
                        "max": 2.00,
                        "step": 0.05,
                        "tooltip": (
                            "How strong the color/lighting grade is (0.0 = off, 1.0 = full preset look, 0.5 = half blend). "
                            "Lower this if a preset feels too intense."
                        ),
                    },
                ),
                "color_match_method": (
                    COLOR_MATCH_METHODS,
                    {
                        "default": "hm-mvgd-hm",
                        "tooltip": (
                            "Only runs if you plug your original 1MP image into image_ref_opt below. "
                            "'hm-mvgd-hm' is the best default for fixing washed-out colors/gamma after upscaling."
                        ),
                    },
                ),
                "color_match_strength": (
                    "FLOAT",
                    {
                        "default": 1.00,
                        "min": 0.00,
                        "max": 1.00,
                        "step": 0.05,
                        "tooltip": "How closely to match your original 1MP image's colors before applying the lighting preset (1.0 = full match, 0.0 = ignore reference).",
                    },
                ),
                "exposure_offset": (
                    "FLOAT",
                    {
                        "default": 0.00,
                        "min": -1.00,
                        "max": 1.00,
                        "step": 0.02,
                        "tooltip": "Quick brightness nudge on top of the preset (- = darker overall scene, + = brighter overall scene).",
                    },
                ),
                "shadow_depth": (
                    "FLOAT",
                    {
                        "default": 0.00,
                        "min": -1.00,
                        "max": 1.00,
                        "step": 0.02,
                        "tooltip": "Quick shadow nudge (- = richer, deeper dark areas without crushing details; + = brighten dark corners).",
                    },
                ),
                "vibrance_offset": (
                    "FLOAT",
                    {
                        "default": 0.00,
                        "min": -1.00,
                        "max": 1.00,
                        "step": 0.05,
                        "tooltip": "Quick color pop nudge (+ makes dull colors livelier while keeping skin/already-bright colors safe from clipping).",
                    },
                ),
                "comparison_mode": (
                    COLOR_COMPARISON_MODES,
                    {
                        "default": "Single (Fastest — Skip Preview Sheet)",
                        "tooltip": (
                            "Controls the COMPARISON_PREVIEW output: keep on Single for fastest workflow, Side-by-Side to check Before|After, "
                            "or All Lighting Presets XY Grid to preview all 14 styles at once."
                        ),
                    },
                ),
            },
            "optional": {
                "image_ref_opt": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Optional reference IMAGE for color matching (Input Slot 1 — connect your base image here "
                            "to restore original color and contrast after upscaling). Placed on Slot 1 so bypassing forwards Slot 0."
                        )
                    },
                ),
            },
        }

    def enhance_color_simple(
        self,
        images: torch.Tensor,
        preset: str = "Auto-Adaptive Clarity & Vibrance (Color Enhancer Default)",
        effect_strength: float = 1.00,
        color_match_method: str = "hm-mvgd-hm",
        color_match_strength: float = 1.00,
        exposure_offset: float = 0.00,
        shadow_depth: float = 0.00,
        vibrance_offset: float = 0.00,
        comparison_mode: str = "Single (Fastest — Skip Preview Sheet)",
        image_ref_opt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        orig_device = images.device
        is_bypass = (preset == "Bypass (Unchanged)") or (effect_strength <= 1e-4)
        # 1. Optional pre-grade Color Match against image_ref_opt (kept on GPU when grading follows!)
        working_images = apply_reference_color_match(
            images=images,
            reference_image=image_ref_opt,
            method=color_match_method,
            strength=color_match_strength,
            keep_on_device=(not is_bypass),
        )

        # 2. Apply Retinex Lighting & Clarity Preset
        if is_bypass:
            params = dict(COLOR_ENHANCER_PRESETS["Bypass (Unchanged)"]["values"])
            enhanced = working_images.clamp(0.0, 1.0).to(device=orig_device)
        else:
            p_entry = COLOR_ENHANCER_PRESETS.get(
                preset, COLOR_ENHANCER_PRESETS["Auto-Adaptive Clarity & Vibrance (Color Enhancer Default)"]
            )
            params = dict(p_entry["values"])
            params["exposure"] = float(params.get("exposure", 0.0)) + float(exposure_offset)
            params["shadow_lift"] = float(params.get("shadow_lift", 0.0)) + float(shadow_depth)
            params["vibrance"] = float(params.get("vibrance", 0.0)) + float(vibrance_offset)
            enhanced = apply_color_and_lighting_grade(
                working_images, params, effect_strength=effect_strength, output_device=orig_device
            )

        comp_preview = render_color_comparison_sheet(
            orig_image=images,
            enhanced_image=enhanced,
            preset_name=preset,
            params=params,
            effect_strength=effect_strength,
            comparison_mode=comparison_mode,
            grid_source=working_images,
        )
        del working_images
        report = _format_color_report(
            preset,
            params,
            effect_strength,
            color_match_method=color_match_method,
            color_match_strength=color_match_strength,
            has_ref=(image_ref_opt is not None),
        )
        return (enhanced, comp_preview, report)


class UltimateRefinerColorAdvanced:
    """
    Ultimate Refiner - Color & Lighting Enhancer (Advanced)
    Full manual slider control over all tonal, lighting, clarity, bloom, vibrance, white-balance,
    split-toning, and built-in Reference Color Matching (`image_ref_opt`).
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = COMMON_SEARCH_ALIASES
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("ENHANCED_IMAGE", "COMPARISON_PREVIEW", "GRADE_REPORT")
    FUNCTION = "enhance_color_advanced"
    DESCRIPTION = (
        "Advanced GPU Color Match, Retinex Lighting & Clarity Enhancer with full manual controls over "
        "reference color matching (hm-mvgd-hm, mkl, reinhard, etc.), exposure, shadow lift, midtone gamma, "
        "highlight recovery, multi-scale tanh clarity, emissive bloom, smart vibrance, and split-toning."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "images": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Primary IMAGE input (Input Slot 0 — connect your base or upscaled output here). "
                            "Bypassing this node forwards Slot 0 unchanged."
                        )
                    },
                ),
                "preset": (
                    COLOR_PRESET_NAMES,
                    {
                        "default": "Auto-Adaptive Clarity & Vibrance (Color Enhancer Default)",
                        "tooltip": (
                            "Select a Retinex grading preset to auto-populate all 20 tonal/color sliders in the UI, "
                            "or choose 'Neutral / Custom Sliders Only' for pure manual grading."
                        ),
                    },
                ),
                "effect_strength": (
                    "FLOAT",
                    {
                        "default": 1.00,
                        "min": 0.00,
                        "max": 2.00,
                        "step": 0.05,
                        "tooltip": "Linear interpolation blend between post-Color-Match input and final graded image (0.0 = Color Match only, 1.0 = 100% grade, >1.0 = overdrive).",
                    },
                ),
                "color_match_method": (
                    COLOR_MATCH_METHODS,
                    {
                        "default": "hm-mvgd-hm",
                        "tooltip": (
                            "Reference color transfer algorithm applied before grading when image_ref_opt is connected: "
                            "hm-mvgd-hm (histogram -> Multivariate Gaussian Distribution covariance transfer -> histogram refinement), "
                            "hm-mkl-hm (Monge-Kantorovich Linear), mvgd, mkl, hm, reinhard (Lab mean/std), or Disabled."
                        ),
                    },
                ),
                "color_match_strength": (
                    "FLOAT",
                    {
                        "default": 1.00,
                        "min": 0.00,
                        "max": 1.00,
                        "step": 0.05,
                        "tooltip": "Blend factor (0.0–1.0) between original input and color-matched output prior to Retinex grading.",
                    },
                ),
                "exposure": (
                    "FLOAT",
                    {"default": 0.00, "min": -1.00, "max": 1.00, "step": 0.02, "tooltip": "Scene-referred EV exposure shift applied in linear/gamma-balanced space (-1.0 to +1.0 EV)."},
                ),
                "shadow_lift": (
                    "FLOAT",
                    {"default": 0.00, "min": -1.00, "max": 1.00, "step": 0.02, "tooltip": "Toe-weighted shadow luminance curve with dark-detail floor protection (- = richer low-key shadows, + = open shadow fill)."},
                ),
                "midtone_gamma": (
                    "FLOAT",
                    {"default": 1.00, "min": 0.50, "max": 1.80, "step": 0.02, "tooltip": "Power-law midtone gamma exponent (< 1.0 compresses midtones darker/moodier, > 1.0 lifts midtones brighter)."},
                ),
                "highlight_recovery": (
                    "FLOAT",
                    {"default": 0.00, "min": -0.50, "max": 1.00, "step": 0.02, "tooltip": "Shoulder highlight roll-off (+ recovers clipped sky/specular highlights, - adds crisp specular snap)."},
                ),
                "black_point": (
                    "FLOAT",
                    {"default": 0.000, "min": -0.150, "max": 0.150, "step": 0.005, "tooltip": "Normalized black-level offset (+ anchors true 0% blacks, - lifts blacks for matte/pastel film curves)."},
                ),
                "contrast_s_curve": (
                    "FLOAT",
                    {"default": 0.00, "min": -0.50, "max": 1.00, "step": 0.02, "tooltip": "Symmetric S-curve contrast gain around 0.5 mid-luminance (- softens contrast, + deepens punch)."},
                ),
                "auto_adaptive_tonal": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Measures 2%–98% luminance quantiles per frame to normalize dynamic range and apply an adaptive contrast S-curve automatically."},
                ),
                "clarity_micro_contrast": (
                    "FLOAT",
                    {"default": 1.00, "min": -0.50, "max": 1.50, "step": 0.05, "tooltip": "Texture-masked multi-scale tanh local clarity: detects smooth gradients (skies/skin) vs. textured edges (fur/fabric) so grain never forms in smooth areas."},
                ),
                "emissive_glow_bloom": (
                    "FLOAT",
                    {"default": 0.00, "min": 0.00, "max": 1.00, "step": 0.02, "tooltip": "Multi-radius screen-space Gaussian bloom isolating high-luminance emissive pixels (neon, holograms, lanterns, rim lights)."},
                ),
                "vibrance": (
                    "FLOAT",
                    {"default": 0.50, "min": -1.00, "max": 1.50, "step": 0.05, "tooltip": "Saturation-weighted smart vibrance: boosts muted chroma while attenuating gain on already-saturated pixels to prevent neon clipping."},
                ),
                "saturation": (
                    "FLOAT",
                    {"default": 0.00, "min": -1.00, "max": 1.00, "step": 0.02, "tooltip": "Uniform chroma multiplier across all pixels (-1.0 = grayscale, 0.0 = neutral, +1.0 = max saturation)."},
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.00, "min": -1.00, "max": 1.00, "step": 0.02, "tooltip": "White-balance R/B opponent shift (- = cool arctic/moonlight blue, + = warm golden-hour amber)."},
                ),
                "tint": (
                    "FLOAT",
                    {"default": 0.00, "min": -1.00, "max": 1.00, "step": 0.02, "tooltip": "Green / Magenta axis balance (- = cyan/emerald tint, + = magenta/violet tint)."},
                ),
                "shadow_tint_r": (
                    "FLOAT",
                    {"default": 0.00, "min": -1.00, "max": 1.00, "step": 0.02, "tooltip": "Low-luminance split-toning Red offset (- = cool teal/cyan shadows, + = warm crimson shadows)."},
                ),
                "shadow_tint_g": (
                    "FLOAT",
                    {"default": 0.00, "min": -1.00, "max": 1.00, "step": 0.02, "tooltip": "Low-luminance split-toning Green offset."},
                ),
                "shadow_tint_b": (
                    "FLOAT",
                    {"default": 0.00, "min": -1.00, "max": 1.00, "step": 0.02, "tooltip": "Low-luminance split-toning Blue offset (+ = deep cobalt/navy shadows)."},
                ),
                "highlight_tint_r": (
                    "FLOAT",
                    {"default": 0.00, "min": -1.00, "max": 1.00, "step": 0.02, "tooltip": "High-luminance split-toning Red offset (+ = warm sunlit/amber highlights)."},
                ),
                "highlight_tint_g": (
                    "FLOAT",
                    {"default": 0.00, "min": -1.00, "max": 1.00, "step": 0.02, "tooltip": "High-luminance split-toning Green offset."},
                ),
                "highlight_tint_b": (
                    "FLOAT",
                    {"default": 0.00, "min": -1.00, "max": 1.00, "step": 0.02, "tooltip": "High-luminance split-toning Blue offset (+ = icy/moonlit highlights)."},
                ),
                "comparison_mode": (
                    COLOR_COMPARISON_MODES,
                    {"default": "Single (Fastest — Skip Preview Sheet)", "tooltip": "Controls COMPARISON_PREVIEW: Single (fastest, returns enhanced image), Side-by-Side (Before | After), or All Lighting Presets XY Grid."},
                ),
            },
            "optional": {
                "image_ref_opt": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Optional reference IMAGE for color matching (Input Slot 1 — connect your base image here "
                            "to restore original color and contrast after upscaling)."
                        )
                    },
                ),
            },
        }

    def enhance_color_advanced(
        self,
        images: torch.Tensor,
        preset: str = "Auto-Adaptive Clarity & Vibrance (Color Enhancer Default)",
        effect_strength: float = 1.00,
        color_match_method: str = "hm-mvgd-hm",
        color_match_strength: float = 1.00,
        exposure: float = 0.00,
        shadow_lift: float = 0.00,
        midtone_gamma: float = 1.00,
        highlight_recovery: float = 0.00,
        black_point: float = 0.000,
        contrast_s_curve: float = 0.00,
        auto_adaptive_tonal: bool = True,
        clarity_micro_contrast: float = 1.00,
        emissive_glow_bloom: float = 0.00,
        vibrance: float = 0.50,
        saturation: float = 0.00,
        temperature: float = 0.00,
        tint: float = 0.00,
        shadow_tint_r: float = 0.00,
        shadow_tint_g: float = 0.00,
        shadow_tint_b: float = 0.00,
        highlight_tint_r: float = 0.00,
        highlight_tint_g: float = 0.00,
        highlight_tint_b: float = 0.00,
        comparison_mode: str = "Single (Fastest — Skip Preview Sheet)",
        image_ref_opt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        orig_device = images.device
        is_bypass = (preset == "Bypass (Unchanged)") or (effect_strength <= 1e-4)
        working_images = apply_reference_color_match(
            images=images,
            reference_image=image_ref_opt,
            method=color_match_method,
            strength=color_match_strength,
            keep_on_device=(not is_bypass),
        )

        slider_params = {
            "exposure": exposure,
            "shadow_lift": shadow_lift,
            "midtone_gamma": midtone_gamma,
            "highlight_recovery": highlight_recovery,
            "black_point": black_point,
            "contrast_s_curve": contrast_s_curve,
            "auto_adaptive_tonal": auto_adaptive_tonal,
            "clarity_micro_contrast": clarity_micro_contrast,
            "emissive_glow_bloom": emissive_glow_bloom,
            "vibrance": vibrance,
            "saturation": saturation,
            "temperature": temperature,
            "tint": tint,
            "shadow_tint_r": shadow_tint_r,
            "shadow_tint_g": shadow_tint_g,
            "shadow_tint_b": shadow_tint_b,
            "highlight_tint_r": highlight_tint_r,
            "highlight_tint_g": highlight_tint_g,
            "highlight_tint_b": highlight_tint_b,
        }

        if is_bypass:
            params = dict(COLOR_ENHANCER_PRESETS["Bypass (Unchanged)"]["values"])
            enhanced = working_images.clamp(0.0, 1.0).to(device=orig_device)
        elif preset in COLOR_ENHANCER_PRESETS and preset != "Neutral / Custom Sliders Only":
            default_vals = COLOR_ENHANCER_PRESETS["Auto-Adaptive Clarity & Vibrance (Color Enhancer Default)"]["values"]
            sliders_match_default = all(
                abs(float(slider_params[k]) - float(default_vals[k])) < 1e-5
                for k in default_vals
                if isinstance(default_vals[k], (int, float))
            ) and (bool(slider_params["auto_adaptive_tonal"]) == bool(default_vals["auto_adaptive_tonal"]))
            if sliders_match_default and preset != "Auto-Adaptive Clarity & Vibrance (Color Enhancer Default)":
                params = dict(COLOR_ENHANCER_PRESETS[preset]["values"])
            else:
                params = slider_params
            enhanced = apply_color_and_lighting_grade(
                working_images, params, effect_strength=effect_strength, output_device=orig_device
            )
        else:
            params = slider_params
            enhanced = apply_color_and_lighting_grade(
                working_images, params, effect_strength=effect_strength, output_device=orig_device
            )

        comp_preview = render_color_comparison_sheet(
            orig_image=images,
            enhanced_image=enhanced,
            preset_name=preset,
            params=params,
            effect_strength=effect_strength,
            comparison_mode=comparison_mode,
            grid_source=working_images,
        )
        del working_images
        report = _format_color_report(
            preset,
            params,
            effect_strength,
            color_match_method=color_match_method,
            color_match_strength=color_match_strength,
            has_ref=(image_ref_opt is not None),
        )
        return (enhanced, comp_preview, report)
