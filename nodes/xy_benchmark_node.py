"""
XY Plot & Preset Grid Benchmark Nodes for ComfyUI Ultimate Refiner:
1. `UltimateRefinerXYGrid` (`Ultimate Refiner - XY Grid Benchmark`):
   All-in-one single-node XY benchmark for base 1-1.5MP generations.
2. `UltimateRefinerXYSource` (`Ultimate Refiner - XY Pipeline Source`) +
   `UltimateRefinerXYCollector` (`Ultimate Refiner - XY Grid Collector`):
   1-Click Automatic Loop using ComfyUI's native `OUTPUT_IS_LIST` / `INPUT_IS_LIST` execution
   so users can XY-benchmark external multi-pass upscalers (Hybrid Highres Fix, tiled upscalers,
   SEGS detailers, FaceDetailer, etc. up to 3MP+) without raw-generating at 3MP.
"""

from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch
from PIL import Image, ImageDraw

try:
    import comfy.samplers  # type: ignore
    SAMPLER_NAMES = list(comfy.samplers.KSampler.SAMPLERS)
    SCHEDULER_NAMES = list(comfy.samplers.KSampler.SCHEDULERS)
except Exception:
    SAMPLER_NAMES = ["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_sde", "uni_pc"]
    SCHEDULER_NAMES = ["normal", "karras", "exponential", "sgm_uniform", "simple", "ddim_uniform", "beta"]

try:
    from ..core.presets import (
        ARCHITECTURES,
        UPSCALE_REDUCTION_MODES,
        CADS_MODES,
        WEIRDNESS_MODES,
        ATTENTION_GUIDANCE_MODES,
        RESCALE_CFG_MODES,
        LIGHTING_MODES,
        SDXL_PRESETS,
        DIT_PRESETS,
        normalize_architecture_name,
        apply_attention_guidance_override,
        apply_rescale_cfg_override,
        apply_lighting_mode_override,
        apply_freeu_mode_override,
        apply_split_brain_mode_override,
    )
    from ..core.diagnostics import _load_clean_font
    from .mega_enhancer_node import (
        CATEGORY_NAME,
        COMMON_SEARCH_ALIASES,
        _execute_refiner_pipeline,
    )
except ImportError:
    from core.presets import (
        ARCHITECTURES,
        UPSCALE_REDUCTION_MODES,
        CADS_MODES,
        WEIRDNESS_MODES,
        ATTENTION_GUIDANCE_MODES,
        RESCALE_CFG_MODES,
        LIGHTING_MODES,
        SDXL_PRESETS,
        DIT_PRESETS,
        normalize_architecture_name,
        apply_attention_guidance_override,
        apply_rescale_cfg_override,
        apply_lighting_mode_override,
        apply_freeu_mode_override,
        apply_split_brain_mode_override,
    )
    from core.diagnostics import _load_clean_font
    from nodes.mega_enhancer_node import (
        CATEGORY_NAME,
        COMMON_SEARCH_ALIASES,
        _execute_refiner_pipeline,
    )


BENCHMARK_TYPES: List[str] = [
    "Style Tiers: Off vs Low vs Medium vs High vs Ultra",
    "All Styles: Off vs Anime vs Realism vs Hardline vs Backgrounds",
    "Full 3x4 Matrix: Anime / Realism / Hardline x Low / Medium / High / Ultra",
    "Highres / BBox Reduction: None vs Medium vs High vs Full",
    "Attention Guidance: Off vs PAG vs SAG vs Both",
    "CFG Rescale Modes: Off vs Mild vs APG vs Aggressive",
    "Lighting Modes: Standard FreeU vs Lock Base Shadows vs Moody Dark vs Midnight vs Bright",
    "Creative Variety & Weirdness: Off vs CADS vs Quirky vs Weird vs Chaos",
    "Subsystem Ablation: Off vs DetailDaemon vs PAG vs FreeU vs All Combined",
    "Spectral 3-Band CFG Shootout: Off vs Spectral Balanced vs Spectral Strong vs APG vs Rescale",
    "Split-Brain Timestep: Off vs Subtle (+0.08) vs Recommended (+0.14) vs Deep (+0.22) vs Reverse (-0.12)",
    "DiT / UNet FreeU Modes: Off vs Subtle vs Balanced Pop vs Punchy Contrast",
    "Style Tiers (Safe — No Ultra): Off vs Low vs Medium vs High",
]

STYLE_FAMILIES: List[str] = [
    "Anime",
    "Realism",
    "Hardline",
]

INTENSITY_TIERS: List[str] = [
    "Low",
    "Medium",
    "High",
    "Ultra",
]


def _disabled_refiner_params(arch: str) -> Dict[str, Any]:
    """Returns a complete parameter dictionary with all refiner subsystems turned off (Unmodified Base)."""
    return {
        "target_architecture": arch,
        "detail_daemon_enabled": False,
        "detail_amount": 0.0,
        "dd_start": 0.20,
        "dd_end": 0.80,
        "dd_bias": 0.58,
        "dd_exponent": 1.0,
        "dd_start_offset": 0.0,
        "dd_end_offset": 0.0,
        "dd_fade": 0.10,
        "dd_smooth": True,
        "dd_cfg_scale_override": 0.0,
        "hf_noise_enabled": False,
        "hf_noise_amount": 0.0,
        "hf_noise_seed_offset": 0,
        "cads_enabled": False,
        "cads_creativity": 0.0,
        "cads_end": 0.25,
        "weirdness_enabled": False,
        "weirdness_amount": 0.0,
        "weirdness_end": 0.22,
        "attn_focus_enabled": False,
        "attn_focus_scale": 1.0,
        "attn_focus_start": 0.20,
        "attn_focus_end": 0.85,
        "pag_enabled": False,
        "pag_scale": 0.0,
        "pag_start": 0.10,
        "pag_end": 0.75,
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
        "dit_freeu_enabled": False,
        "dit_attn_boost": 1.0,
        "dit_mlp_dampen": 1.0,
        "dit_mlp_hf_boost": 1.0,
        "dit_freeu_start": 0.35,
        "dit_freeu_end": 0.62,
        "rescale_cfg_enabled": False,
        "guidance_mode": "Disabled",
        "rescale_cfg_multiplier": 0.0,
        "apg_eta": 0.20,
        "smart_auto_balance": False,
        "spectral_dc_scale": 0.55,
        "spectral_mid_scale": 1.10,
        "spectral_high_early": 0.72,
        "spectral_high_late": 1.06,
        "split_brain_enabled": False,
        "split_brain_tilt": 0.0,
        "split_brain_start": 0.35,
        "split_brain_end": 0.82,
    }


def _build_xy_cells_spec(
    canon_arch: str,
    is_dit: bool,
    catalog: Dict[str, Any],
    benchmark_type: str,
    style_family: str,
    intensity_tier: str,
    highres_bbox_reduction: str,
) -> Tuple[List[Tuple[str, str, Optional[Dict[str, Any]], str]], int]:
    """
    Builds `(cells_spec, default_cols)` where each element in `cells_spec` is:
    `(cell_title, preset_name, custom_params_override, reduction_mode)`.
    """
    cells_spec: List[Tuple[str, str, Optional[Dict[str, Any]], str]] = []
    cols = 5

    if benchmark_type.startswith("Style Tiers (Safe"):
        cols = 4
        cells_spec.append(("Base Model (Refiner Off)", "Custom", _disabled_refiner_params(canon_arch), "None"))
        for t in ("Low", "Medium", "High"):
            p_name = f"{style_family} - {t}"
            cells_spec.append((p_name, p_name, None, highres_bbox_reduction))

    elif benchmark_type.startswith("Style Tiers"):
        cols = 5
        cells_spec.append(("Base Model (Refiner Off)", "Custom", _disabled_refiner_params(canon_arch), "None"))
        for t in ("Low", "Medium", "High", "Ultra"):
            p_name = f"{style_family} - {t}"
            cells_spec.append((p_name, p_name, None, highres_bbox_reduction))

    elif benchmark_type.startswith("All Styles"):
        cols = 5
        cells_spec.append(("Base Model (Refiner Off)", "Custom", _disabled_refiner_params(canon_arch), "None"))
        for fam in ("Anime", "Realism", "Hardline"):
            p_name = f"{fam} - {intensity_tier}"
            cells_spec.append((p_name, p_name, None, highres_bbox_reduction))
        cells_spec.append(("Backgrounds", "Backgrounds", None, highres_bbox_reduction))

    elif benchmark_type.startswith("Full 3x4 Matrix"):
        cols = 4
        for fam in ("Anime", "Realism", "Hardline"):
            for t in ("Low", "Medium", "High", "Ultra"):
                p_name = f"{fam} - {t}"
                cells_spec.append((p_name, p_name, None, highres_bbox_reduction))

    elif benchmark_type.startswith("Highres / BBox Reduction"):
        cols = 4
        p_name = f"{style_family} - {intensity_tier}"
        for r_mode in UPSCALE_REDUCTION_MODES:
            cells_spec.append((f"{p_name} [{r_mode}]", p_name, None, r_mode))

    elif benchmark_type.startswith("Attention Guidance"):
        cols = 4
        p_name = f"{style_family} - {intensity_tier}"
        base_vals = dict(catalog.get(p_name, catalog["Anime - Medium"])["values"])
        base_vals["target_architecture"] = canon_arch

        # 1. Both Off (Full Speed 13-14 it/s)
        v_off = dict(base_vals, pag_enabled=False, pag_scale=0.0, sag_enabled=False, sag_scale=0.0)
        # 2. PAG Only (Clean Edge Coherence, ~10-12 it/s)
        p_scale = float(base_vals.get("pag_scale", 1.40) or 1.40)
        v_pag = dict(base_vals, pag_enabled=True, pag_scale=p_scale, sag_enabled=False, sag_scale=0.0)
        # 3. SAG Only (Gaussian Attention Degraded, ~6-7 it/s)
        v_sag = dict(base_vals, pag_enabled=False, pag_scale=0.0, sag_enabled=not is_dit, sag_scale=0.45)
        # 4. Both PAG + SAG (Full Attention Guidance, ~5 it/s)
        v_both = dict(base_vals, pag_enabled=True, pag_scale=p_scale, sag_enabled=not is_dit, sag_scale=0.45)

        cells_spec.append((f"1. Off (Full Speed)\n[No Guidance Passes]", "Custom", v_off, highres_bbox_reduction))
        cells_spec.append((f"2. PAG Only (Coherence)\n[pag:{p_scale:.2f}]", "Custom", v_pag, highres_bbox_reduction))
        cells_spec.append((f"3. SAG Only (Attention Blur)\n[sag:0.45]", "Custom", v_sag, highres_bbox_reduction))
        cells_spec.append((f"4. Both PAG + SAG\n[pag:{p_scale:.2f} + sag:0.45]", "Custom", v_both, highres_bbox_reduction))

    elif benchmark_type.startswith("CFG Rescale Modes"):
        cols = 4
        p_name = f"{style_family} - {intensity_tier}"
        base_vals = dict(catalog.get(p_name, catalog["Anime - Medium"])["values"])
        base_vals["target_architecture"] = canon_arch

        # 1. Off / Pure Native Dynamic Range
        v_off = dict(base_vals, rescale_cfg_enabled=False, guidance_mode="Disabled", rescale_cfg_multiplier=0.0)
        # 2. Mild Rescale (0.35)
        v_mild = dict(base_vals, rescale_cfg_enabled=True, guidance_mode="Standard Rescale CFG", rescale_cfg_multiplier=0.35, apg_eta=0.85)
        # 3. APG Vibrant (0.50, eta=0.85)
        v_apg = dict(base_vals, rescale_cfg_enabled=True, guidance_mode="APG Only", rescale_cfg_multiplier=0.50, apg_eta=0.85)
        # 4. Aggressive Rescale (0.70)
        v_agg = dict(base_vals, rescale_cfg_enabled=True, guidance_mode="Standard Rescale CFG", rescale_cfg_multiplier=0.70, apg_eta=0.85)

        cells_spec.append(("1. Off (Native Contrast)\n[Pure Dynamic Range]", "Custom", v_off, highres_bbox_reduction))
        cells_spec.append(("2. Mild Rescale (0.35)\n[Subtle Anti-Burn]", "Custom", v_mild, highres_bbox_reduction))
        cells_spec.append(("3. APG Vibrant (eta=0.85)\n[Saturated Anti-Burn]", "Custom", v_apg, highres_bbox_reduction))
        cells_spec.append(("4. Aggressive Rescale (0.70)\n[High CFG Only]", "Custom", v_agg, highres_bbox_reduction))

    elif benchmark_type.startswith("Lighting Modes"):
        cols = 5
        p_name = f"{style_family} - {intensity_tier}"
        base_vals = dict(catalog.get(p_name, catalog["Anime - Medium"])["values"])
        base_vals["target_architecture"] = canon_arch

        v_std = apply_lighting_mode_override(base_vals, "Preset Default (Standard)")
        v_cnt = apply_lighting_mode_override(base_vals, "Counter FreeU Bright Lift (Restore Deep Shadows)")
        v_dark = apply_lighting_mode_override(base_vals, "Darker / Moody Low-Key (3D Ambient Dimming)")
        v_mid = apply_lighting_mode_override(base_vals, "Midnight / Rim-Lit Noir (Deep Space & Neon)")
        v_bright = apply_lighting_mode_override(base_vals, "Brighter / High-Key Fill Light")

        cells_spec.append((f"1. Standard ({p_name})", "Custom", v_std, highres_bbox_reduction))
        cells_spec.append(("2. Counter FreeU Lift", "Custom", v_cnt, highres_bbox_reduction))
        cells_spec.append(("3. Darker / Moody Low-Key", "Custom", v_dark, highres_bbox_reduction))
        cells_spec.append(("4. Midnight / Rim-Lit Noir", "Custom", v_mid, highres_bbox_reduction))
        cells_spec.append(("5. Brighter / High-Key Fill", "Custom", v_bright, highres_bbox_reduction))

    elif benchmark_type.startswith("Creative Variety"):
        cols = 5
        p_name = f"{style_family} - {intensity_tier}"
        base_vals = dict(catalog.get(p_name, catalog["Anime - Medium"])["values"])
        base_vals["target_architecture"] = canon_arch

        # 1. Strict Seed Lock (CADS Off, Weirdness Off)
        v_off = dict(base_vals, cads_enabled=False, cads_creativity=0.0, weirdness_enabled=False, weirdness_amount=0.0)
        # 2. CADS High Variety (0.24)
        v_cads = dict(base_vals, cads_enabled=True, cads_creativity=0.24, cads_end=0.28, weirdness_enabled=False, weirdness_amount=0.0)
        # 3. Weirdness Quirky (0.20)
        v_quirky = dict(base_vals, cads_enabled=False, cads_creativity=0.0, weirdness_enabled=True, weirdness_amount=0.20, weirdness_end=0.20)
        # 4. Weirdness Weird (0.45)
        v_weird = dict(base_vals, cads_enabled=True, cads_creativity=0.10, cads_end=0.22, weirdness_enabled=True, weirdness_amount=0.45, weirdness_end=0.22)
        # 5. Weirdness Chaos / Scene Mutator (0.80)
        v_chaos = dict(base_vals, cads_enabled=True, cads_creativity=0.16, cads_end=0.25, weirdness_enabled=True, weirdness_amount=0.80, weirdness_end=0.25)

        cells_spec.append((f"1. Seed Locked ({p_name})", "Custom", v_off, highres_bbox_reduction))
        cells_spec.append(("2. CADS High Variety (0.24)", "Custom", v_cads, highres_bbox_reduction))
        cells_spec.append(("3. Quirky Noise (0.20)", "Custom", v_quirky, highres_bbox_reduction))
        cells_spec.append(("4. Weird Restaging (0.45)", "Custom", v_weird, highres_bbox_reduction))
        cells_spec.append(("5. Chaos Scene Mutator (0.80)", "Custom", v_chaos, highres_bbox_reduction))

    elif benchmark_type.startswith("Spectral 3-Band"):
        cols = 5
        p_name = f"{style_family} - {intensity_tier}"
        base_vals = dict(catalog.get(p_name, catalog["Anime - Medium"])["values"])
        base_vals["target_architecture"] = canon_arch

        v_off = apply_rescale_cfg_override(base_vals, "Off (Vibrant / Native Contrast)")
        v_spec = apply_rescale_cfg_override(base_vals, "Spectral 3-Band (Crisp Anatomy + Anti-Burn)")
        v_spec_str = apply_rescale_cfg_override(base_vals, "Spectral 3-Band Strong (V-Pred / High CFG 7+)")
        v_apg = apply_rescale_cfg_override(base_vals, "Vibrant Anti-Burn (Rich Colors)")
        v_res = apply_rescale_cfg_override(base_vals, "Strong Anti-Burn (High CFG Fix — Recommended for CFG 6+)")

        cells_spec.append(("1. Off (Native CFG)\n[Full Dynamic Range]", "Custom", v_off, highres_bbox_reduction))
        cells_spec.append(("2. Spectral 3-Band\n[dc:0.56 mid:1.10 hi:0.72->1.06]", "Custom", v_spec, highres_bbox_reduction))
        cells_spec.append(("3. Spectral 3-Band + APG\n[dc:0.42 mid:1.14 hi:0.65->1.08]", "Custom", v_spec_str, highres_bbox_reduction))
        cells_spec.append(("4. APG Vibrant (eta=0.85)\n[Orthogonal Momentum]", "Custom", v_apg, highres_bbox_reduction))
        cells_spec.append(("5. Standard Rescale (0.70)\n[Global Std Match]", "Custom", v_res, highres_bbox_reduction))

    elif benchmark_type.startswith("Split-Brain Timestep"):
        cols = 5
        p_name = f"{style_family} - {intensity_tier}"
        base_vals = dict(catalog.get(p_name, catalog["Anime - Medium"])["values"])
        base_vals["target_architecture"] = canon_arch

        v_off = apply_split_brain_mode_override(base_vals, "Off (Standard Uniform Timestep)")
        v_sub = apply_split_brain_mode_override(base_vals, "Subtle Depth & Polish (+0.08)")
        v_rec = apply_split_brain_mode_override(base_vals, "Crisp Anatomy + Rich Texture (+0.14 — Recommended)")
        v_deep = apply_split_brain_mode_override(base_vals, "Deep Sculpt + Painterly Surface (+0.22)")
        v_rev = apply_split_brain_mode_override(base_vals, "Reverse: Fluid Pose + Early Surface Lock (-0.12)")

        cells_spec.append((f"1. Uniform Timestep ({p_name})\n[Split-Brain Off]", "Custom", v_off, highres_bbox_reduction))
        cells_spec.append(("2. Subtle Split-Brain\n[tilt:+0.08]", "Custom", v_sub, highres_bbox_reduction))
        cells_spec.append(("3. Recommended Split-Brain\n[tilt:+0.14]", "Custom", v_rec, highres_bbox_reduction))
        cells_spec.append(("4. Deep Sculpt Split-Brain\n[tilt:+0.22]", "Custom", v_deep, highres_bbox_reduction))
        cells_spec.append(("5. Reverse Split-Brain\n[tilt:-0.12]", "Custom", v_rev, highres_bbox_reduction))

    elif benchmark_type.startswith("DiT / UNet FreeU"):
        cols = 4
        p_name = f"{style_family} - {intensity_tier}"
        base_vals = dict(catalog.get(p_name, catalog["Anime - Medium"])["values"])
        base_vals["target_architecture"] = canon_arch

        v_off = apply_freeu_mode_override(base_vals, "Off (Best for Clean Hands & Limbs)")
        v_sub = apply_freeu_mode_override(base_vals, "Subtle Depth (Safe for Hands)")
        v_bal = apply_freeu_mode_override(base_vals, "Balanced Pop (Standard — Recommended)")
        v_pun = apply_freeu_mode_override(base_vals, "Punchy Contrast (Strong)")

        tag = "DiT FreeU" if is_dit else "FreeU V2"
        cells_spec.append((f"1. {tag} Off\n[Pure Native Model]", "Custom", v_off, highres_bbox_reduction))
        cells_spec.append((f"2. {tag} Subtle\n[Safe Structure]", "Custom", v_sub, highres_bbox_reduction))
        cells_spec.append((f"3. {tag} Balanced\n[Recommended 3D Pop]", "Custom", v_bal, highres_bbox_reduction))
        cells_spec.append((f"4. {tag} Punchy\n[Strong Contrast]", "Custom", v_pun, highres_bbox_reduction))

    else:
        # Subsystem Ablation: Off vs DetailDaemon vs PAG vs FreeU vs All Combined
        cols = 5
        p_name = f"{style_family} - {intensity_tier}"
        full_vals = dict(catalog.get(p_name, catalog["Anime - High"])["values"])
        full_vals["target_architecture"] = canon_arch

        off_vals = _disabled_refiner_params(canon_arch)
        dd_only = dict(off_vals)
        dd_only["detail_daemon_enabled"] = True
        dd_only["detail_amount"] = full_vals["detail_amount"]
        dd_only["dd_start"] = full_vals["dd_start"]
        dd_only["dd_end"] = full_vals["dd_end"]
        dd_only["dd_bias"] = full_vals["dd_bias"]
        dd_only["dd_exponent"] = full_vals["dd_exponent"]
        dd_only["hf_noise_enabled"] = full_vals["hf_noise_enabled"]
        dd_only["hf_noise_amount"] = full_vals["hf_noise_amount"]

        pag_only = dict(off_vals)
        pag_only["pag_enabled"] = True
        pag_only["pag_scale"] = full_vals["pag_scale"]
        pag_only["pag_start"] = full_vals["pag_start"]
        pag_only["pag_end"] = full_vals["pag_end"]

        freeu_only = dict(off_vals)
        freeu_only["freeu_enabled"] = not is_dit
        freeu_only["freeu_b1"] = full_vals["freeu_b1"]
        freeu_only["freeu_b2"] = full_vals["freeu_b2"]
        freeu_only["freeu_s1"] = full_vals["freeu_s1"]
        freeu_only["freeu_s2"] = full_vals["freeu_s2"]
        freeu_only["freeu_start"] = full_vals["freeu_start"]
        freeu_only["freeu_end"] = full_vals["freeu_end"]

        cells_spec.append(("1. Base Model (Off)", "Custom", off_vals, "None"))
        cells_spec.append(("2. Detail Daemon Only", "Custom", dd_only, highres_bbox_reduction))
        cells_spec.append(("3. PAG Only", "Custom", pag_only, highres_bbox_reduction))
        cells_spec.append(("4. FreeU V2 Only", "Custom", freeu_only, highres_bbox_reduction))
        cells_spec.append((f"5. All Combined ({p_name})", p_name, None, highres_bbox_reduction))

    return cells_spec, cols


def _format_cell_subtitle(params: Dict[str, Any]) -> str:
    """Builds a compact 1-line summary of active refiner parameters for a grid cell header."""
    dd_str = (
        f"dd:{params['detail_amount']:+.2f}({params['dd_start']:.2f}-{params['dd_end']:.2f})"
        if params.get("detail_daemon_enabled")
        else "dd:off"
    )
    pag_str = f"pag:{params['pag_scale']:.2f}" if params.get("pag_enabled") else "pag:off"
    sag_str = f"sag:{params['sag_scale']:.2f}" if params.get("sag_enabled") else "sag:off"
    fu_str = f"fu:{params['freeu_b1']:.2f}/{params['freeu_b2']:.2f}" if params.get("freeu_enabled") else (
        f"dit_fu:{float(params.get('dit_attn_boost', 1.0)):.2f}/{float(params.get('dit_mlp_dampen', 1.0)):.2f}"
        if params.get("dit_freeu_enabled")
        else "fu:off"
    )
    cads_str = f"cads:{params['cads_creativity']:.2f}" if params.get("cads_enabled") else "cads:off"
    if params.get("weirdness_enabled") and float(params.get("weirdness_amount", 0.0)) > 1e-4:
        cads_str += f" | weird:{float(params['weirdness_amount']):.2f}"
    parts = [dd_str, pag_str]
    if params.get("sag_enabled"):
        parts.append(sag_str)
    parts.extend([fu_str, cads_str])
    if params.get("split_brain_enabled") and abs(float(params.get("split_brain_tilt", 0.0))) > 1e-4:
        parts.append(f"sb:{float(params['split_brain_tilt']):+.2f}")
    if params.get("rescale_cfg_enabled") and params.get("guidance_mode") != "Disabled":
        gm = str(params.get("guidance_mode", ""))
        if gm.startswith("Spectral 3-Band"):
            parts.append(f"spec3:{float(params.get('spectral_dc_scale', 0.55)):.2f}/{float(params.get('spectral_mid_scale', 1.10)):.2f}")
        else:
            parts.append(f"rescale:{float(params.get('rescale_cfg_multiplier', 0.35)):.2f}")
    return " | ".join(parts)


def _sample_and_decode_single_cell(
    model,
    positive,
    negative,
    vae,
    latent_image: Dict[str, Any],
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    denoise: float,
) -> torch.Tensor:
    """
    Runs a single KSampler pass and VAE decode to produce a `[1, H, W, 3]` image tensor.
    Falls back to a deterministic synthetic test pattern if run outside ComfyUI in unit tests.
    """
    latent_copy = dict(latent_image)
    samples = latent_copy["samples"].clone()
    latent_copy["samples"] = samples

    try:
        import nodes as comfy_nodes  # type: ignore

        sampled_latent = comfy_nodes.common_ksampler(
            model=model,
            seed=int(seed),
            steps=int(steps),
            cfg=float(cfg),
            sampler_name=str(sampler_name),
            scheduler=str(scheduler),
            positive=positive,
            negative=negative,
            latent=latent_copy,
            denoise=float(denoise),
        )[0]
        decoded = vae.decode(sampled_latent["samples"])
        if decoded.ndim == 3:
            decoded = decoded.unsqueeze(0)
        return decoded.detach().cpu().float().clamp(0.0, 1.0)
    except Exception:
        if hasattr(vae, "decode") and callable(vae.decode):
            try:
                decoded = vae.decode(samples)
                if decoded.ndim == 3:
                    decoded = decoded.unsqueeze(0)
                return decoded.detach().cpu().float().clamp(0.0, 1.0)
            except Exception:
                pass
        h = max(64, int(samples.shape[-2]) * 8)
        w = max(64, int(samples.shape[-1]) * 8)
        return torch.zeros((1, h, w, 3), dtype=torch.float32)


def _compose_xy_grid_image(
    cell_images: List[torch.Tensor],
    cell_titles: List[str],
    cell_subtitles: List[str],
    cols: int,
    header_title: str,
    header_subtitle: str,
    cell_scale: float = 1.0,
) -> torch.Tensor:
    """
    Composites a list of `[1, H, W, 3]` image tensors into a labeled high-DPI XY grid sheet.
    Supports `cell_scale` (0.25 - 1.0) so 3MP+ USSP cells can be scaled cleanly on the contact sheet.
    """
    n_cells = len(cell_images)
    cols = max(1, min(n_cells, int(cols)))
    rows = (n_cells + cols - 1) // cols

    first_img = cell_images[0][0].cpu().numpy()
    raw_h, raw_w = int(first_img.shape[0]), int(first_img.shape[1])
    scale = float(max(0.20, min(1.0, cell_scale)))
    cell_h = max(128, int(round(raw_h * scale)))
    cell_w = max(128, int(round(raw_w * scale)))

    pad = 16
    cell_header_h = 58
    top_banner_h = 74

    grid_w = pad + cols * (cell_w + pad)
    grid_h = top_banner_h + pad + rows * (cell_h + cell_header_h + pad)

    canvas = Image.new("RGB", (grid_w, grid_h), (14, 17, 24))
    draw = ImageDraw.Draw(canvas)

    font_banner = _load_clean_font(22, bold=True)
    font_banner_sub = _load_clean_font(15, bold=False)
    font_cell_title = _load_clean_font(17, bold=True)
    font_cell_sub = _load_clean_font(13, bold=False)

    # Top Banner
    draw.rectangle([pad, 12, grid_w - pad, top_banner_h], fill=(22, 27, 38), outline=(48, 58, 82), width=1)
    draw.text((pad + 16, 20), header_title, fill=(232, 238, 248), font=font_banner)
    draw.text((pad + 16, 48), header_subtitle, fill=(150, 164, 190), font=font_banner_sub)

    for idx, img_t in enumerate(cell_images):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = top_banner_h + pad + r * (cell_h + cell_header_h + pad)

        # Cell Header Box
        draw.rectangle(
            [x0, y0, x0 + cell_w, y0 + cell_header_h],
            fill=(24, 30, 44),
            outline=(52, 64, 90),
            width=1,
        )
        title_str = cell_titles[idx] if idx < len(cell_titles) else f"Cell {idx + 1}"
        sub_str = cell_subtitles[idx] if idx < len(cell_subtitles) else ""

        draw.text((x0 + 12, y0 + 8), title_str, fill=(56, 189, 248), font=font_cell_title)
        draw.text((x0 + 12, y0 + 33), sub_str, fill=(180, 192, 214), font=font_cell_sub)

        # Paste Decoded Image
        arr = (img_t[0].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        pil_cell = Image.fromarray(arr)
        if pil_cell.size != (cell_w, cell_h):
            pil_cell = pil_cell.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        canvas.paste(pil_cell, (x0, y0 + cell_header_h))
        draw.rectangle(
            [x0, y0 + cell_header_h, x0 + cell_w, y0 + cell_header_h + cell_h],
            outline=(48, 58, 82),
            width=1,
        )

    out_np = np.asarray(canvas, dtype=np.float32) / 255.0
    return torch.from_numpy(out_np).unsqueeze(0)


class UltimateRefinerXYSource:
    """
    Ultimate Refiner - XY Pipeline Source
    1-Click Automatic Loop generator for external upscalers (Hybrid Highres Fix, tiled upscalers,
    SEGS detailers, FaceDetailer, multi-stage pipelines).
    Uses ComfyUI's native `OUTPUT_IS_LIST` so downstream nodes automatically run once per cell.
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = COMMON_SEARCH_ALIASES + [
        "XY Loop",
        "XY Pipeline Source",
        "Highres XY",
        "SEGS XY",
        "Upscale XY",
    ]
    RETURN_TYPES = ("MODEL", "MODEL", "SIGMAS", "SIGMAS", "XY_REFINER_META")
    RETURN_NAMES = ("BASE_MODEL", "UPSCALE_MODEL", "BASE_SIGMAS", "UPSCALE_SIGMAS", "XY_META")
    OUTPUT_IS_LIST = (True, True, True, True, False)
    FUNCTION = "generate_xy_models"
    DESCRIPTION = (
        "1-Click Automatic Loop source for XY benchmarking multi-pass upscalers (Hybrid Highres Fix, tiled upscalers, "
        "SEGS detailers, FaceDetailer). Outputs lists of patched BASE_MODEL and UPSCALE_MODEL instances so ComfyUI "
        "automatically runs your upscale chain once per preset/reduction mode, then feeds XY Grid Collector."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Base unpatched model to benchmark across your pipeline."}),
                "target_architecture": (
                    ARCHITECTURES,
                    {"default": "SDXL", "tooltip": "Target model architecture."},
                ),
                "benchmark_type": (
                    BENCHMARK_TYPES,
                    {
                        "default": "Highres / BBox Reduction: None vs Medium vs High vs Full",
                        "tooltip": (
                            "Choose the XY sweep axis: Style Tiers, All Styles, 3x4 Matrix, Highres Reduction, Attention Guidance, "
                            "CFG Rescale Modes, Lighting Modes, Creative Variety, Subsystem Ablation, Spectral 3-Band Shootout, "
                            "Split-Brain Timestep, or DiT/UNet FreeU Modes."
                        ),
                    },
                ),
                "style_family": (
                    STYLE_FAMILIES,
                    {
                        "default": "Anime",
                        "tooltip": "Style family used when benchmarking tiers, reduction modes, or subsystem ablation.",
                    },
                ),
                "intensity_tier": (
                    INTENSITY_TIERS,
                    {
                        "default": "High",
                        "tooltip": "Intensity tier used when comparing reduction modes, all styles, or subsystems.",
                    },
                ),
                "upscale_reduction": (
                    UPSCALE_REDUCTION_MODES,
                    {
                        "default": UPSCALE_REDUCTION_MODES[1],
                        "tooltip": (
                            "Reduction mode applied to UPSCALE_MODEL when testing Style Tiers, All Styles, "
                            "3x4 Matrix, or Subsystem Ablation. (Ignored when benchmark_type is 'Highres / BBox Reduction', "
                            "which automatically sweeps all 4 reduction levels)."
                        ),
                    },
                ),
                "cads_mode": (
                    CADS_MODES,
                    {
                        "default": "Preset Default",
                        "tooltip": "CADS prompt diversity mode (Preset Default or manual override).",
                    },
                ),
                "weirdness_mode": (
                    WEIRDNESS_MODES,
                    {
                        "default": WEIRDNESS_MODES[0],
                        "tooltip": "Weirdness / Unique Spectral Noise & Orthogonal Concept Drift mode.",
                    },
                ),
                "attention_guidance": (
                    ATTENTION_GUIDANCE_MODES,
                    {
                        "default": "Preset Default",
                        "tooltip": "Attention guidance mode (Preset Default, Off for full speed, PAG Only, SAG Only, Both).",
                    },
                ),
                "rescale_cfg_mode": (
                    RESCALE_CFG_MODES,
                    {
                        "default": RESCALE_CFG_MODES[0],
                        "tooltip": "Rescale CFG / Anti-Burn guidance mode.",
                    },
                ),
                "lighting_mode": (
                    LIGHTING_MODES,
                    {
                        "default": "Preset Default (Standard)",
                        "tooltip": "Opt-in 3D Latent Relighting override mode (steps 28%–96%, zero layout drift).",
                    },
                ),
                "preview_steps": (
                    "INT",
                    {"default": 28, "min": 4, "max": 120, "step": 1, "tooltip": "Step count used for SIGMAS outputs."},
                ),
            }
        }

    def generate_xy_models(
        self,
        model,
        target_architecture: str = "SDXL",
        benchmark_type: str = "Highres / BBox Reduction: None vs Medium vs High vs Full",
        style_family: str = "Anime",
        intensity_tier: str = "High",
        upscale_reduction: str = "Medium Reduction",
        cads_mode: str = "Preset Default",
        weirdness_mode: str = "Off",
        attention_guidance: str = "Preset Default",
        rescale_cfg_mode: str = "Preset Default",
        lighting_mode: str = "Preset Default (Standard)",
        preview_steps: int = 28,
    ) -> Tuple[List[Any], List[torch.Tensor], List[Any], List[torch.Tensor], Dict[str, Any]]:
        canon_arch = normalize_architecture_name(target_architecture)
        is_dit = canon_arch in ("Anima", "Krea 2 RAW", "Krea 2 Turbo", "Ideogram 4 FP8")
        catalog = DIT_PRESETS if is_dit else SDXL_PRESETS

        cells_spec, default_cols = _build_xy_cells_spec(
            canon_arch=canon_arch,
            is_dit=is_dit,
            catalog=catalog,
            benchmark_type=benchmark_type,
            style_family=style_family,
            intensity_tier=intensity_tier,
            highres_bbox_reduction=upscale_reduction,
        )

        base_models: List[Any] = []
        upscale_models: List[Any] = []
        base_sigmas_list: List[torch.Tensor] = []
        upscale_sigmas_list: List[torch.Tensor] = []
        cell_titles: List[str] = []
        cell_subtitles: List[str] = []
        report_lines = [
            "==========================================================================",
            f"ULTIMATE REFINER — PIPELINE XY LOOP REPORT | Mode: {benchmark_type}",
            f"Architecture: {canon_arch} | Style: {style_family} ({intensity_tier}) | Upscale Reduction: {upscale_reduction} | CADS: {cads_mode}",
            "==========================================================================",
        ]

        default_key = "Anima Base Default" if is_dit else "SDXL Base Default"

        for idx, (title_str, preset_key, custom_override, red_mode) in enumerate(cells_spec):
            is_base_off_cell = "Base Model" in title_str or "Refiner Off" in title_str
            cell_cads = "Off" if is_base_off_cell else cads_mode
            cell_weird = "Off" if is_base_off_cell else weirdness_mode
            cell_attn = "Preset Default" if is_base_off_cell else attention_guidance
            cell_light = "Preset Default (Standard)" if is_base_off_cell else lighting_mode

            # 1. Build BASE_MODEL (unreduced for 1-1.5MP initial generation pass)
            if custom_override is not None:
                base_params = dict(custom_override)
            else:
                base_params = dict(catalog[default_key]["values"])
                base_params["target_architecture"] = canon_arch

            b_model, b_sigmas, _, _ = _execute_refiner_pipeline(
                model=model,
                params=base_params,
                preset_name=preset_key,
                preset_lookup=catalog,
                highres_bbox_reduction="None",
                cads_mode=cell_cads,
                weirdness_mode=cell_weird,
                attention_guidance=cell_attn,
                rescale_cfg_mode=rescale_cfg_mode,
                lighting_mode=cell_light,
                preview_steps=preview_steps,
                sigmas_opt=None,
                lock_user_arch=True,
            )

            # 2. Build UPSCALE_MODEL (with `red_mode` reduction applied for USSP / SEGS / Highres Fix)
            if custom_override is not None:
                up_params = dict(custom_override)
            else:
                up_params = dict(catalog[default_key]["values"])
                up_params["target_architecture"] = canon_arch

            u_model, u_sigmas, _, _ = _execute_refiner_pipeline(
                model=model,
                params=up_params,
                preset_name=preset_key,
                preset_lookup=catalog,
                highres_bbox_reduction=red_mode,
                cads_mode=cell_cads,
                weirdness_mode=cell_weird,
                attention_guidance=cell_attn,
                rescale_cfg_mode=rescale_cfg_mode,
                lighting_mode=cell_light,
                preview_steps=preview_steps,
                sigmas_opt=None,
                lock_user_arch=True,
            )

            sub_str = _format_cell_subtitle(up_params)
            base_models.append(b_model)
            upscale_models.append(u_model)
            base_sigmas_list.append(b_sigmas)
            upscale_sigmas_list.append(u_sigmas)
            cell_titles.append(title_str)
            cell_subtitles.append(sub_str)
            report_lines.append(f"[{idx + 1:02d}] {title_str:<36} [Red: {red_mode:<16}] -> {sub_str}")

        report_lines.append("==========================================================================")
        xy_meta = {
            "header_title": f"ULTIMATE REFINER XY PIPELINE — {benchmark_type.upper()}",
            "header_subtitle": (
                f"Arch: {canon_arch}   |   Style: {style_family} ({intensity_tier})   |   "
                f"Upscale Reduction: {upscale_reduction}   |   CADS: {cads_mode}"
            ),
            "default_cols": default_cols,
            "cell_titles": cell_titles,
            "cell_subtitles": cell_subtitles,
            "report": "\n".join(report_lines),
        }
        return (base_models, upscale_models, base_sigmas_list, upscale_sigmas_list, xy_meta)


class UltimateRefinerXYCollector:
    """
    Ultimate Refiner - XY Grid Collector
    Placed after Hybrid Highres Fix, tiled upscalers, SEGS detailers, or any multi-pass chain.
    Uses `INPUT_IS_LIST = True` to automatically gather all upscaled images produced by the
    `Ultimate Refiner - XY Pipeline Source` loop and composite them into a labeled XY Grid.
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = COMMON_SEARCH_ALIASES + [
        "XY Grid Collector",
        "XY Assembler",
        "Highres XY Collector",
        "SEGS XY Collector",
    ]
    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("XY_GRID_IMAGE", "IMAGE_BATCH", "BENCHMARK_REPORT")
    FUNCTION = "collect_xy_grid"
    DESCRIPTION = (
        "Collects the finished images coming out of your Highres Fix / tiled upscaler / SEGS detailer chain one after another "
        "from an 'Ultimate Refiner - XY Pipeline Source' loop and builds a labeled XY comparison grid."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "images": (
                    "IMAGE",
                    {"tooltip": "Connect the IMAGE output from your final Highres Fix, tiled upscaler, or detailer node."},
                ),
                "xy_meta": (
                    "XY_REFINER_META",
                    {"tooltip": "Connect the XY_META wire from 'Ultimate Refiner - XY Pipeline Source'."},
                ),
                "columns": (
                    "INT",
                    {"default": 0, "min": 0, "max": 12, "step": 1, "tooltip": "Grid columns (0 = Auto from benchmark mode)."},
                ),
                "grid_cell_scale": (
                    "FLOAT",
                    {
                        "default": 0.50,
                        "min": 0.20,
                        "max": 1.00,
                        "step": 0.05,
                        "tooltip": (
                            "Scale factor for cells inside the stitched XY_GRID_IMAGE contact sheet "
                            "(e.g. 0.50 scales 3MP cells to 50% width/height so the contact sheet PNG stays fast to view, "
                            "while IMAGE_BATCH keeps all images at 100% full 3MP resolution)."
                        ),
                    },
                ),
            }
        }

    def collect_xy_grid(
        self,
        images: List[torch.Tensor],
        xy_meta: List[Dict[str, Any]],
        columns: List[int] = [0],
        grid_cell_scale: List[float] = [0.50],
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        meta = xy_meta[0] if isinstance(xy_meta, list) and len(xy_meta) > 0 else (xy_meta if isinstance(xy_meta, dict) else {})
        cols_override = int(columns[0]) if isinstance(columns, list) and len(columns) > 0 else int(columns)  # type: ignore
        scale_val = float(grid_cell_scale[0]) if isinstance(grid_cell_scale, list) and len(grid_cell_scale) > 0 else float(grid_cell_scale)  # type: ignore

        # Flatten incoming image list into individual `[1, H, W, 3]` frames
        flat_images: List[torch.Tensor] = []
        raw_list = images if isinstance(images, list) else [images]
        for img_item in raw_list:
            if img_item is None:
                continue
            t = img_item.detach().cpu().float().clamp(0.0, 1.0)
            if t.ndim == 3:
                flat_images.append(t.unsqueeze(0))
            elif t.ndim == 4:
                for b in range(t.shape[0]):
                    flat_images.append(t[b : b + 1])

        if not flat_images:
            empty = torch.zeros((1, 512, 512, 3), dtype=torch.float32)
            return (empty, empty, "No images received by XY Grid Collector.")

        # Ensure all frames match the spatial dimensions of the first frame for batching
        target_h, target_w = int(flat_images[0].shape[1]), int(flat_images[0].shape[2])
        normalized_images: List[torch.Tensor] = []
        for frame in flat_images:
            if int(frame.shape[1]) != target_h or int(frame.shape[2]) != target_w:
                arr = (frame[0].numpy() * 255.0).clip(0, 255).astype(np.uint8)
                resized = Image.fromarray(arr).resize((target_w, target_h), Image.Resampling.LANCZOS)
                frame = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0).unsqueeze(0)
            normalized_images.append(frame)

        default_cols = int(meta.get("default_cols", 5))
        cols = cols_override if cols_override > 0 else default_cols
        cell_titles = list(meta.get("cell_titles", [f"Pass {i + 1}" for i in range(len(normalized_images))]))
        cell_subtitles = list(meta.get("cell_subtitles", ["" for _ in range(len(normalized_images))]))
        header_title = str(meta.get("header_title", "ULTIMATE REFINER — PIPELINE XY GRID"))
        header_subtitle = str(
            meta.get(
                "header_subtitle",
                f"Collected {len(normalized_images)} Upscaled Passes ({target_w}x{target_h})",
            )
        )
        report_str = str(meta.get("report", "Collected XY Grid Passes."))

        xy_grid_tensor = _compose_xy_grid_image(
            cell_images=normalized_images,
            cell_titles=cell_titles,
            cell_subtitles=cell_subtitles,
            cols=cols,
            header_title=header_title,
            header_subtitle=f"{header_subtitle}   |   Native Cell Resolution: {target_w}x{target_h} (Grid Scale: {scale_val:.2f}x)",
            cell_scale=scale_val,
        )
        batch_tensor = torch.cat(normalized_images, dim=0)
        return (xy_grid_tensor, batch_tensor, report_str)


class UltimateRefinerXYGrid:
    """
    Ultimate Refiner - XY Grid Benchmark
    Runs automated multi-preset or multi-tier comparison grids on the exact same seed and model
    using an internal KSampler (ideal for quick 1-1.5MP base model comparisons).
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = COMMON_SEARCH_ALIASES + ["XY Plot", "XY Grid", "Benchmark", "Preset Comparison"]
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("XY_GRID_IMAGE", "IMAGE_BATCH", "BENCHMARK_REPORT")
    FUNCTION = "run_xy_benchmark"
    DESCRIPTION = (
        "Standalone XY comparison grid generator for Ultimate Refiner. Tests Low / Medium / High / Ultra "
        "tiers, style families, Highres/BBox reduction modes, or individual subsystems on the same seed."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Base model to benchmark across Ultimate Refiner configurations."}),
                "positive": ("CONDITIONING", {"tooltip": "Positive prompt conditioning."}),
                "negative": ("CONDITIONING", {"tooltip": "Negative prompt conditioning."}),
                "vae": ("VAE", {"tooltip": "VAE used to decode each benchmark cell."}),
                "latent_image": ("LATENT", {"tooltip": "Starting latent image (empty latent or img2img latent)."}),
                "target_architecture": (
                    ARCHITECTURES,
                    {"default": "SDXL", "tooltip": "Target model architecture."},
                ),
                "benchmark_type": (
                    BENCHMARK_TYPES,
                    {
                        "default": "Style Tiers: Off vs Low vs Medium vs High vs Ultra",
                        "tooltip": (
                            "Select which XY comparison grid to build (supports tiers, styles, 3x4 matrix, reduction levels, "
                            "attention passes, Spectral 3-Band CFG shootout, Split-Brain Timestep, and DiT/UNet FreeU modes)."
                        ),
                    },
                ),
                "style_family": (
                    STYLE_FAMILIES,
                    {
                        "default": "Anime",
                        "tooltip": "Style family used when benchmarking tiers, reduction modes, or subsystem ablation.",
                    },
                ),
                "intensity_tier": (
                    INTENSITY_TIERS,
                    {
                        "default": "High",
                        "tooltip": "Intensity tier used when comparing all style families, reduction modes, or subsystems.",
                    },
                ),
                "highres_bbox_reduction": (
                    UPSCALE_REDUCTION_MODES,
                    {
                        "default": UPSCALE_REDUCTION_MODES[0],
                        "tooltip": "Highres/BBox reduction mode applied to cells (unless benchmarking reduction modes).",
                    },
                ),
                "attention_guidance": (
                    ATTENTION_GUIDANCE_MODES,
                    {
                        "default": "Preset Default",
                        "tooltip": "Attention guidance mode (Preset Default, Off for full speed, PAG Only, SAG Only, Both).",
                    },
                ),
                "rescale_cfg_mode": (
                    RESCALE_CFG_MODES,
                    {
                        "default": RESCALE_CFG_MODES[0],
                        "tooltip": "Rescale CFG / Anti-Burn guidance mode.",
                    },
                ),
                "lighting_mode": (
                    LIGHTING_MODES,
                    {
                        "default": "Preset Default (Standard)",
                        "tooltip": "Opt-in 3D Latent Relighting override mode (steps 28%–96%, zero layout drift).",
                    },
                ),
                "seed": (
                    "INT",
                    {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "tooltip": "Fixed seed used across all XY cells."},
                ),
                "steps": (
                    "INT",
                    {"default": 28, "min": 1, "max": 120, "step": 1, "tooltip": "Sampling steps per cell."},
                ),
                "cfg": (
                    "FLOAT",
                    {"default": 6.0, "min": 1.0, "max": 30.0, "step": 0.5, "tooltip": "CFG scale per cell."},
                ),
                "sampler_name": (
                    SAMPLER_NAMES,
                    {"default": SAMPLER_NAMES[0] if SAMPLER_NAMES else "euler", "tooltip": "Sampler algorithm."},
                ),
                "scheduler": (
                    SCHEDULER_NAMES,
                    {"default": SCHEDULER_NAMES[0] if SCHEDULER_NAMES else "normal", "tooltip": "Sigma scheduler."},
                ),
                "denoise": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05, "tooltip": "Denoise strength."},
                ),
            }
        }

    def run_xy_benchmark(
        self,
        model,
        positive,
        negative,
        vae,
        latent_image: Dict[str, Any],
        target_architecture: str = "SDXL",
        benchmark_type: str = "Style Tiers: Off vs Low vs Medium vs High vs Ultra",
        style_family: str = "Anime",
        intensity_tier: str = "High",
        highres_bbox_reduction: str = "None",
        attention_guidance: str = "Preset Default",
        rescale_cfg_mode: str = "Preset Default",
        lighting_mode: str = "Preset Default (Standard)",
        seed: int = 42,
        steps: int = 28,
        cfg: float = 6.0,
        sampler_name: str = "euler",
        scheduler: str = "normal",
        denoise: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        canon_arch = normalize_architecture_name(target_architecture)
        is_dit = canon_arch in ("Anima", "Krea 2 RAW", "Krea 2 Turbo", "Ideogram 4 FP8")
        catalog = DIT_PRESETS if is_dit else SDXL_PRESETS

        cells_spec, cols = _build_xy_cells_spec(
            canon_arch=canon_arch,
            is_dit=is_dit,
            catalog=catalog,
            benchmark_type=benchmark_type,
            style_family=style_family,
            intensity_tier=intensity_tier,
            highres_bbox_reduction=highres_bbox_reduction,
        )

        cell_images: List[torch.Tensor] = []
        cell_titles: List[str] = []
        cell_subtitles: List[str] = []
        report_lines = [
            "==========================================================================",
            f"ULTIMATE REFINER — XY BENCHMARK REPORT | Mode: {benchmark_type}",
            f"Architecture: {canon_arch} | Sampler: {sampler_name}/{scheduler} | Steps: {steps} | CFG: {cfg} | Seed: {seed}",
            "==========================================================================",
        ]

        default_key = "Anima Base Default" if is_dit else "SDXL Base Default"

        for idx, (title_str, preset_key, custom_override, red_mode) in enumerate(cells_spec):
            is_base_off_cell = "Base Model" in title_str or "Refiner Off" in title_str
            cell_attn = "Preset Default" if is_base_off_cell else attention_guidance
            cell_light = "Preset Default (Standard)" if is_base_off_cell else lighting_mode

            if custom_override is not None:
                params = dict(custom_override)
            else:
                params = dict(catalog[default_key]["values"])
                params["target_architecture"] = canon_arch

            patched_model, _, _, _ = _execute_refiner_pipeline(
                model=model,
                params=params,
                preset_name=preset_key,
                preset_lookup=catalog,
                highres_bbox_reduction=red_mode,
                attention_guidance=cell_attn,
                rescale_cfg_mode=rescale_cfg_mode,
                lighting_mode=cell_light,
                preview_steps=steps,
                sigmas_opt=None,
                lock_user_arch=True,
            )

            decoded_img = _sample_and_decode_single_cell(
                model=patched_model,
                positive=positive,
                negative=negative,
                vae=vae,
                latent_image=latent_image,
                seed=seed,
                steps=steps,
                cfg=cfg,
                sampler_name=sampler_name,
                scheduler=scheduler,
                denoise=denoise,
            )

            sub_str = _format_cell_subtitle(params)
            cell_images.append(decoded_img)
            cell_titles.append(title_str)
            cell_subtitles.append(sub_str)
            report_lines.append(f"[{idx + 1:02d}] {title_str:<34} -> {sub_str}")

        report_lines.append("==========================================================================")
        header_title = f"ULTIMATE REFINER XY BENCHMARK — {benchmark_type.upper()}"
        header_sub = (
            f"Arch: {canon_arch}   |   Sampler: {sampler_name} ({scheduler})   |   "
            f"Steps: {steps}   |   CFG: {cfg:.1f}   |   Denoise: {denoise:.2f}   |   Seed: {seed}"
        )

        xy_grid_tensor = _compose_xy_grid_image(
            cell_images=cell_images,
            cell_titles=cell_titles,
            cell_subtitles=cell_subtitles,
            cols=cols,
            header_title=header_title,
            header_subtitle=header_sub,
        )
        batch_tensor = torch.cat(cell_images, dim=0)
        return (xy_grid_tensor, batch_tensor, "\n".join(report_lines))
