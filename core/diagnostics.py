"""
Sigma Perturbation, Conflict Detection & Visual Diagnostic Dashboard Engine
for Hydra's Refiner Nodes (Ultimate Refiner).

Analyzes how much the base model's sigma schedule, latent frequencies, conditioning, and
attention space are being altered across SDXL (UNet), Anima (Cosmos DiT), Krea 2 (MMDiT RAW/Turbo),
and Ideogram 4 FP8 (Single-Stream DiT).
"""

from typing import Dict, Any, List, Tuple
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def analyze_enhancer_settings(
    resolved_arch: str,
    is_unet: bool,
    is_flow_matching: bool,
    preset_name: str,
    steps: int,
    base_sigmas: np.ndarray,
    modified_sigmas: np.ndarray,
    dd_schedule: np.ndarray,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluates all active enhancer parameters and sigma schedules to compute:
    - `risk_score` (0 to 100)
    - `status_level` ("OPTIMAL", "MODERATE BOOST", "HIGH PERTURBATION WARNING", "CRITICAL BURN / ARTIFACT RISK")
    - `warnings`: List of warning strings explaining potential visual artifacts
    - `notes`: List of informational notes on active enhancers & architecture behavior
    - `step_stress`: 1D array (length `steps`) of cumulative perturbation intensity per step
    """
    warnings: List[str] = []
    notes: List[str] = []
    risk_score = 0.0

    dd_on = bool(params.get("detail_daemon_enabled", False))
    dd_amt = float(params.get("detail_amount", 0.0))
    dd_start = float(params.get("dd_start", 0.2))
    dd_end = float(params.get("dd_end", 0.8))

    hf_on = bool(params.get("hf_noise_enabled", False))
    hf_amt = float(params.get("hf_noise_amount", 0.08))

    cads_on = bool(params.get("cads_enabled", False))
    cads_creativity = float(params.get("cads_creativity", 0.12))
    cads_end = float(params.get("cads_end", 0.25))

    pag_on = bool(params.get("pag_enabled", False))
    pag_scale = float(params.get("pag_scale", 1.5))
    pag_start = float(params.get("pag_start", 0.0))
    pag_end = float(params.get("pag_end", 1.0))

    sag_on = bool(params.get("sag_enabled", False))
    sag_scale = float(params.get("sag_scale", 0.5))
    sag_start = float(params.get("sag_start", 0.0))
    sag_end = float(params.get("sag_end", 1.0))

    freeu_on = bool(params.get("freeu_enabled", False))
    b1 = float(params.get("freeu_b1", 1.1))
    b2 = float(params.get("freeu_b2", 1.2))
    freeu_start = float(params.get("freeu_start", 0.0))
    freeu_end = float(params.get("freeu_end", 1.0))

    rcfg_on = bool(params.get("rescale_cfg_enabled", False))
    guidance_mode = str(params.get("guidance_mode", "APG + Rescale Hybrid (Recommended SDXL)"))
    rcfg_mult = float(params.get("rescale_cfg_multiplier", 0.7))
    apg_eta = float(params.get("apg_eta", 0.20))
    smart_balance = bool(params.get("smart_auto_balance", True))

    dit_fu_on = bool(params.get("dit_freeu_enabled", False)) and not is_unet
    dit_attn_b = float(params.get("dit_attn_boost", 1.07))
    dit_mlp_d = float(params.get("dit_mlp_dampen", 0.85))
    dit_fu_s = float(params.get("dit_freeu_start", 0.35))
    dit_fu_e = float(params.get("dit_freeu_end", 0.62))

    sb_on = bool(params.get("split_brain_enabled", False)) and abs(float(params.get("split_brain_tilt", 0.0))) > 1e-4
    sb_tilt = float(params.get("split_brain_tilt", 0.0))
    sb_s = float(params.get("split_brain_start", 0.35))
    sb_e = float(params.get("split_brain_end", 0.82))

    # 1. Architecture compatibility checks
    if not is_unet:
        if freeu_on:
            warnings.append(
                f"[Architecture Notice] FreeU V2 is enabled, but {resolved_arch} is a Transformer (DiT) "
                "without UNet skip-connection upsample blocks. FreeU V2 has been safely auto-bypassed."
            )
        if sag_on:
            warnings.append(
                f"[Architecture Notice] SAG is designed for SDXL UNet spatial self-attention maps and is "
                f"auto-bypassed on {resolved_arch}. Use PAG or Detail Daemon instead."
            )

    # 2. Ideogram 4 FP8 Typography & Layout Protection checks
    if "Ideogram 4" in resolved_arch:
        if dd_on and abs(dd_amt) > 0.05:
            if dd_start < 0.22:
                risk_score += 26.0
                warnings.append(
                    f"[Ideogram 4 Typography Risk] Detail Daemon starts early (dd_start={dd_start:.2f} < 0.22). "
                    "Ideogram 4 FP8 locks in letter glyphs, kerning, and JSON layout bounding boxes in the first 25% of steps. "
                    "Keep dd_start >= 0.25 to prevent warped text!"
                )
            else:
                notes.append(
                    f"[Ideogram 4 Typography Safe] Detail Daemon starts at {dd_start:.2f} (>= 0.22), preserving "
                    "early-step text rendering and layout fidelity."
                )
        if cads_on and cads_creativity > 0.08:
            risk_score += 18.0
            warnings.append(
                f"[Ideogram 4 Text Prompt Warning] CADS conditioning noise ({cads_creativity:.2f}) is active on "
                "Ideogram 4 FP8. Perturbing early text embeddings can cause misspelled words in rendered signs/logos."
            )

    # 3. Krea 2 Turbo (8-Step Distilled) checks
    if "Turbo" in resolved_arch:
        if steps > 14:
            warnings.append(
                f"[Krea 2 Turbo Step Count] Preview steps is set to {steps}, but Krea 2 Turbo is an 8-step "
                "distilled model (recommended: 6–10 steps)."
            )
        if dd_on and abs(dd_amt) > 0.18:
            risk_score += 32.0
            warnings.append(
                f"[Distilled Model Burn Risk] Detail Daemon amount ({dd_amt:+.2f}) is too aggressive for an "
                "8-step distilled model (Krea 2 Turbo). Values above +0.15 can cause severe stepping artifacts."
            )
        if pag_on and pag_scale > 0.8:
            risk_score += 20.0
            warnings.append(
                f"[Distilled Guidance Warning] PAG (scale={pag_scale:.2f}) on 8-step Krea 2 Turbo doubles "
                "inference time and can over-sharpen distilled trajectories."
            )

    # 4. Detail Daemon + High-Frequency Micro-Noise checks
    if dd_on and abs(dd_amt) > 1e-4:
        if is_unet:
            if dd_amt > 0.35:
                risk_score += 45.0
                warnings.append(
                    f"[Severe SDXL Crunch / HDR Burn] Detail Daemon amount ({dd_amt:+.2f}) is very high for SDXL! "
                    "Values > 0.30 on SDXL cause deep-fried halos, crunchy skin, and metallic noise. "
                    "Recommended SDXL sweet spot: +0.08 to +0.25."
                )
            elif dd_amt > 0.25:
                risk_score += 24.0
                warnings.append(
                    f"[High SDXL Detail Push] Detail Daemon amount ({dd_amt:+.2f}) is above standard SDXL range "
                    "(0.08–0.22). Ensure APG / Rescale CFG is enabled to prevent highlight clipping."
                )
            elif dd_amt < -0.25:
                risk_score += 20.0
                warnings.append(
                    f"[Strong Smoothing Warning] Negative Detail Daemon ({dd_amt:+.2f}) will heavily blur "
                    "fine textures (plastic/wax appearance)."
                )
        else:
            if dd_amt > 0.50:
                risk_score += 40.0
                warnings.append(
                    f"[DiT Sigma Overdrive] Detail Daemon ({dd_amt:+.2f}) exceeds safe Flow-Matching range "
                    "(0.15–0.40) and may leave un-denoised grain in flat areas."
                )
            elif dd_amt > 0.35:
                risk_score += 18.0

        if dd_start < 0.12 and abs(dd_amt) > 0.10:
            risk_score += 22.0
            warnings.append(
                f"[Early Composition Distortion] Detail Daemon starts very early (dd_start={dd_start:.2f} < 0.12). "
                "Modifying high-noise early sigmas alters global anatomy and subject proportions. Recommended: 0.18–0.28."
            )

        if dd_end > 0.92 and dd_amt > 0.12:
            risk_score += 20.0
            warnings.append(
                f"[Late-Step Noise Residue] Detail Daemon ends very late (dd_end={dd_end:.2f} > 0.92). "
                "The sampler needs the final 10–15% of steps unperturbed to clean up micro-noise."
            )

        if dd_amt >= 0.18 and not hf_on and is_unet:
            notes.append(
                "[Deterministic Sampler Tip] Using high Detail Daemon without High-Frequency Micro-Noise "
                "can look 'crunchy' on Euler/DPM++ 2M. Enable HF Micro-Noise (0.06–0.14) for organic pores & foliage!"
            )

    if hf_on and hf_amt > 0.30:
        risk_score += 22.0
        warnings.append(
            f"[Excessive High-Frequency Micro-Noise] hf_noise_amount ({hf_amt:.2f} > 0.30) may leave visible "
            "fine grain on smooth surfaces. Recommended range: 0.05–0.18."
        )
    elif hf_on and dd_on and dd_amt > 0.05:
        # Organic micro-noise prevents deterministic crunch slightly
        notes.append(
            f"[Organic Detail Seed Active] High-Frequency Fourier Micro-Noise ({hf_amt:.2f}) is synced to "
            "the Detail Daemon curve, seeding fine texture without altering macro composition."
        )

    # 5. CADS Creative Variety checks
    if cads_on and cads_creativity > 1e-4:
        if cads_creativity > 0.35:
            risk_score += 20.0
            warnings.append(
                f"[High CADS Conditioning Noise] cads_creativity ({cads_creativity:.2f} > 0.35) may cause "
                "prompt drift or anatomical weirdness. Sweet spot for pose/face variety: 0.10–0.25."
            )
        if cads_end > 0.40:
            risk_score += 18.0
            warnings.append(
                f"[Late CADS Annealing] cads_end ({cads_end:.2f} > 0.40) keeps conditioning noisy too long "
                "into mid-steps. Keep cads_end between 0.18 and 0.30."
            )
        else:
            notes.append(
                f"[CADS Creative Variety Active] Annealing prompt conditioning noise ({cads_creativity:.2f} -> 0.0) "
                f"over the first {int(cads_end*100)}% of steps to unlock fresh poses and layouts."
            )

    # 5b. Weirdness / Chaos & Attention Focus checks
    weird_on = bool(params.get("weirdness_enabled", False))
    weird_amt = float(params.get("weirdness_amount", 0.0))
    weird_end = float(params.get("weirdness_end", 0.22))
    if weird_on and weird_amt > 1e-4:
        if weird_amt >= 0.70:
            notes.append(
                f"[Chaos Scene Mutator Active] Spectral 1/f Pink Waves + Orthogonal Concept Rotation "
                f"(amount={weird_amt:.2f}) over steps 0%->{int(weird_end*100)}% will dramatically re-stage camera angle and scene layout."
            )
        else:
            notes.append(
                f"[Weirdness / Unique Noise Active] Injecting 1/f spectral waves + orthogonal concept drift "
                f"(amount={weird_amt:.2f}) over steps 0%->{int(weird_end*100)}%."
            )

    af_on = bool(params.get("attn_focus_enabled", True))
    af_scale = float(params.get("attn_focus_scale", 1.10))
    if af_on and abs(af_scale - 1.0) > 1e-3:
        notes.append(
            f"[Attention Temperature Focus Active] Self-Attention QK focus={af_scale:.2f}x "
            f"[{float(params.get('attn_focus_start', 0.20)):.2f}->{float(params.get('attn_focus_end', 0.85)):.2f}] "
            "sharpening micro-emblems, irises, and fine edges (0% speed penalty)."
        )

    # 6. PAG & SAG checks
    if pag_on:
        if pag_scale > 3.0:
            risk_score += 30.0
            warnings.append(
                f"[High PAG Scale] PAG scale ({pag_scale:.2f}) > 3.0 often causes over-saturated edges and "
                "posterized shading. Recommended SDXL range: 1.2–2.4."
            )
        elif pag_scale > 2.2:
            risk_score += 12.0

    if pag_on and sag_on and is_unet:
        overlap_start = max(pag_start, sag_start)
        overlap_end = min(pag_end, sag_end)
        if overlap_end > overlap_start:
            risk_score += 25.0
            warnings.append(
                f"[PAG + SAG Simultaneous Overlap] PAG and SAG overlap between steps {int(overlap_start*100)}% "
                f"and {int(overlap_end*100)}%. Running both adds 2 extra UNet passes per step (slower sampling) "
                "and can over-cook contrast."
            )

    # 7. FreeU V2 & DiT FreeU + Split-Brain Timestep checks
    if dit_fu_on:
        notes.append(
            f"[DiT FreeU Active] attn={dit_attn_b:.2f}x, mlp_low={dit_mlp_d:.2f}x, "
            f"mlp_hf={float(params.get('dit_mlp_hf_boost', 1.05)):.2f}x [{dit_fu_s:.2f}->{dit_fu_e:.2f}] (0 extra passes)."
        )
    if sb_on:
        notes.append(
            f"[Split-Brain Timestep Active] Depth-wise sigma tilt={sb_tilt:+.2f} "
            f"[{sb_s:.2f}->{sb_e:.2f}] (0 extra passes)."
        )
    if freeu_on and is_unet:
        if b1 > 1.32 or b2 > 1.45:
            risk_score += 25.0
            warnings.append(
                f"[FreeU V2 Backbone Over-Boost] b1={b1:.2f}, b2={b2:.2f} is very aggressive and may cause "
                "oversaturated blobs or geometric distortion."
            )
        if (b1 > 1.18 or b2 > 1.28) and freeu_end > 0.70:
            risk_score += 18.0
            warnings.append(
                f"[FreeU V2 Plastic Texture Risk] High FreeU backbone boost running until {int(freeu_end*100)}% "
                "of steps can create synthetic/plastic skin and surfaces. Try setting freeu_end to 0.45–0.60."
            )

    # 8. Cumulative Stacking Check vs. APG / Rescale CFG & Smart Auto-Balance
    active_boosters = sum(
        [
            1 if (dd_on and dd_amt > 0.12) else 0,
            1 if (pag_on and pag_scale > 1.2) else 0,
            1 if (sag_on and is_unet and sag_scale > 0.4) else 0,
            1 if (freeu_on and is_unet and (b1 > 1.12 or b2 > 1.2)) else 0,
        ]
    )
    has_cfg_protection = rcfg_on and guidance_mode != "Disabled"
    if active_boosters >= 2 and not has_cfg_protection and not smart_balance:
        risk_score += 24.0
        warnings.append(
            f"[Missing Anti-Burn Protection] You have {active_boosters} detail/guidance boosters stacked, "
            "but APG / Rescale CFG and Smart Auto-Balance are disabled! Enable APG + Rescale Hybrid to prevent burn."
        )
    else:
        if has_cfg_protection:
            mitigation = 14.0 * rcfg_mult if "APG" in guidance_mode else 11.0 * rcfg_mult
            risk_score = max(0.0, risk_score - mitigation)
            notes.append(
                f"[Anti-Burn Active] {guidance_mode} (mult={rcfg_mult:.2f}, eta={apg_eta:.2f}) is preventing saturation/contrast burn."
            )
        if smart_balance and active_boosters >= 1:
            risk_score = max(0.0, risk_score - 6.0)
            notes.append(
                "[Smart Cross-Modulation Active] Auto-dipping effective CFG during peak Detail Daemon + PAG steps."
            )

    # 9. Compute per-step cumulative perturbation stress curve
    steps = max(1, int(steps))
    t_grid = np.linspace(0.0, 1.0, steps)
    step_stress = np.zeros(steps, dtype=np.float64)

    for i, t in enumerate(t_grid):
        s_val = 0.0
        if dd_on and i < len(dd_schedule):
            s_val += abs(float(dd_schedule[i])) * (2.2 if is_unet else 1.5)
        if hf_on and dd_on and (dd_start <= t <= dd_end):
            s_val += hf_amt * 0.45
        if cads_on and t < cads_end:
            s_val += cads_creativity * (1.0 - t / max(1e-4, cads_end)) * 0.5
        if pag_on and (pag_start <= t <= pag_end):
            s_val += (pag_scale / 3.0) * 0.35
        if sag_on and is_unet and (sag_start <= t <= sag_end):
            s_val += (sag_scale / 1.5) * 0.30
        if freeu_on and is_unet and (freeu_start <= t <= freeu_end):
            s_val += (abs(b1 - 1.0) + abs(b2 - 1.0)) * 0.55
        if dit_fu_on and (dit_fu_s <= t <= dit_fu_e):
            s_val += (abs(dit_attn_b - 1.0) + abs(1.0 - dit_mlp_d)) * 0.45
        if sb_on and (sb_s <= t <= sb_e):
            s_val += abs(sb_tilt) * 0.55
        if has_cfg_protection:
            s_val *= (1.0 - 0.24 * rcfg_mult)
        if smart_balance:
            s_val *= 0.90
        step_stress[i] = min(1.0, s_val)

    peak_stress = float(np.max(step_stress)) if len(step_stress) > 0 else 0.0
    risk_score = float(min(100.0, max(0.0, risk_score + peak_stress * 32.0)))

    if risk_score < 28.0:
        status_level = "OPTIMAL"
    elif risk_score < 58.0:
        status_level = "MODERATE BOOST"
    elif risk_score < 78.0:
        status_level = "HIGH PERTURBATION WARNING"
    else:
        status_level = "CRITICAL BURN / ARTIFACT RISK"

    if not warnings and risk_score < 28.0:
        notes.append("All sigma, frequency, and attention enhancements are within safe architectural tolerances.")

    n_active = min(len(base_sigmas) - 1, len(modified_sigmas) - 1)
    if n_active > 0:
        b_slice = np.maximum(1e-6, base_sigmas[:n_active])
        m_slice = modified_sigmas[:n_active]
        pct_deltas = ((m_slice - b_slice) / b_slice) * 100.0
        max_abs_idx = int(np.argmax(np.abs(pct_deltas)))
        peak_sigma_delta_pct = float(pct_deltas[max_abs_idx])
        mean_sigma_delta_pct = float(np.mean(pct_deltas))
    else:
        peak_sigma_delta_pct = 0.0
        mean_sigma_delta_pct = 0.0

    return {
        "resolved_arch": resolved_arch,
        "is_unet": is_unet,
        "is_flow_matching": is_flow_matching,
        "preset_name": preset_name,
        "risk_score": round(risk_score, 1),
        "status_level": status_level,
        "peak_sigma_delta_pct": round(peak_sigma_delta_pct, 2),
        "mean_sigma_delta_pct": round(mean_sigma_delta_pct, 2),
        "warnings": warnings,
        "notes": notes,
        "step_stress": step_stress,
    }


def format_health_report_string(diag: Dict[str, Any], params: Dict[str, Any]) -> str:
    """Formats a clean, human-readable diagnostic report for the `HEALTH_REPORT` string output."""
    lines = [
        "====================================================================",
        f"⚡ MEGA ENHANCER DIAGNOSTIC REPORT | Status: {diag['status_level']} ({diag['risk_score']}/100)",
        "====================================================================",
        f"• Target Architecture : {diag['resolved_arch']} ({'UNet Diffusion' if diag['is_unet'] else 'Flow-Matching DiT'})",
        f"• Active Preset       : {diag['preset_name']}",
        f"• Peak Sigma Shift    : {diag['peak_sigma_delta_pct']:+.2f}% (Mean across steps: {diag['mean_sigma_delta_pct']:+.2f}%)",
        "",
        "--- Active Subsystem Summary ---",
    ]

    if params.get("detail_daemon_enabled"):
        lines.append(
            f"  [ON]  Detail Daemon   : amount={params['detail_amount']:+.2f}, "
            f"window=[{params['dd_start']:.2f} -> {params['dd_end']:.2f}], "
            f"bias={params['dd_bias']:.2f}, exp={params['dd_exponent']:.2f}, fade={params['dd_fade']:.2f}"
        )
    else:
        lines.append("  [OFF] Detail Daemon")

    if params.get("hf_noise_enabled") and float(params.get("hf_noise_amount", 0.0)) > 1e-4:
        lines.append(
            f"  [ON]  HF Micro-Noise  : amount={params['hf_noise_amount']:.2f} (Fourier high-pass detail seed, offset={params.get('hf_noise_seed_offset', 0)})"
        )
    else:
        lines.append("  [OFF] HF Micro-Noise")

    if params.get("cads_enabled") and float(params.get("cads_creativity", 0.0)) > 1e-4:
        lines.append(
            f"  [ON]  CADS Creativity : creativity={params['cads_creativity']:.2f}, anneal_window=[0.00 -> {params.get('cads_end', 0.25):.2f}] (Prompt + Mid-Band Pose Drift)"
        )
    else:
        lines.append("  [OFF] CADS Creativity")

    if params.get("weirdness_enabled") and float(params.get("weirdness_amount", 0.0)) > 1e-4:
        lines.append(
            f"  [ON]  Weirdness/Chaos : amount={float(params['weirdness_amount']):.2f}, window=[0.00 -> {float(params.get('weirdness_end', 0.22)):.2f}] (1/f Pink Waves + Orthogonal Drift)"
        )
    else:
        lines.append("  [OFF] Weirdness/Chaos")

    if params.get("attn_focus_enabled", True) and abs(float(params.get("attn_focus_scale", 1.0)) - 1.0) > 1e-4:
        lines.append(
            f"  [ON]  Attention Focus : scale={float(params.get('attn_focus_scale', 1.10)):.2f}x, window=[{float(params.get('attn_focus_start', 0.20)):.2f} -> {float(params.get('attn_focus_end', 0.85)):.2f}]"
        )
    else:
        lines.append("  [OFF] Attention Focus")

    if params.get("pag_enabled"):
        lines.append(
            f"  [ON]  PAG Guidance    : scale={params['pag_scale']:.2f}, "
            f"window=[{params['pag_start']:.2f} -> {params['pag_end']:.2f}]"
        )
    else:
        lines.append("  [OFF] PAG Guidance")

    if params.get("sag_enabled"):
        state_str = "ON" if diag["is_unet"] else "AUTO-BYPASSED (DiT)"
        lines.append(
            f"  [{state_str}] SAG Guidance    : scale={params['sag_scale']:.2f}, "
            f"blur={params['sag_blur_sigma']:.1f}, window=[{params['sag_start']:.2f} -> {params['sag_end']:.2f}]"
        )
    else:
        lines.append("  [OFF] SAG Guidance")

    if params.get("freeu_enabled"):
        state_str = "ON" if diag["is_unet"] else "AUTO-BYPASSED (DiT)"
        lines.append(
            f"  [{state_str}] FreeU V2        : b1={params['freeu_b1']:.2f}, b2={params['freeu_b2']:.2f}, "
            f"s1={params['freeu_s1']:.2f}, s2={params['freeu_s2']:.2f}, "
            f"window=[{params['freeu_start']:.2f} -> {params['freeu_end']:.2f}]"
        )
    else:
        lines.append("  [OFF] FreeU V2")

    if params.get("dit_freeu_enabled") and not diag["is_unet"]:
        lines.append(
            f"  [ON]  DiT FreeU       : attn={float(params.get('dit_attn_boost', 1.07)):.2f}, "
            f"mlp_low={float(params.get('dit_mlp_dampen', 0.85)):.2f}, "
            f"mlp_hf={float(params.get('dit_mlp_hf_boost', 1.05)):.2f}, "
            f"window=[{float(params.get('dit_freeu_start', 0.35)):.2f} -> {float(params.get('dit_freeu_end', 0.62)):.2f}]"
        )
    elif not diag["is_unet"]:
        lines.append("  [OFF] DiT FreeU")

    if params.get("split_brain_enabled") and abs(float(params.get("split_brain_tilt", 0.0))) > 1e-4:
        lines.append(
            f"  [ON]  Split-Brain     : tilt={float(params.get('split_brain_tilt', 0.0)):+.2f}, "
            f"window=[{float(params.get('split_brain_start', 0.35)):.2f} -> {float(params.get('split_brain_end', 0.82)):.2f}]"
        )
    else:
        lines.append("  [OFF] Split-Brain Timestep")

    if params.get("rescale_cfg_enabled") and params.get("guidance_mode") != "Disabled":
        gm_str = str(params.get("guidance_mode", ""))
        if gm_str.startswith("Spectral 3-Band"):
            lines.append(
                f"  [ON]  CFG Protection  : mode='{gm_str}', "
                f"dc={float(params.get('spectral_dc_scale', 0.55)):.2f}, "
                f"mid={float(params.get('spectral_mid_scale', 1.10)):.2f}, "
                f"hi={float(params.get('spectral_high_early', 0.72)):.2f}->{float(params.get('spectral_high_late', 1.06)):.2f}"
            )
        else:
            lines.append(
                f"  [ON]  CFG Protection  : mode='{gm_str}', "
                f"mult={params['rescale_cfg_multiplier']:.2f}, apg_eta={params.get('apg_eta', 0.20):.2f}, "
                f"smart_auto_balance={params.get('smart_auto_balance', True)}"
            )
    else:
        lines.append(f"  [OFF] CFG Protection (smart_auto_balance={params.get('smart_auto_balance', False)})")

    if diag["warnings"]:
        lines.append("")
        lines.append("⚠️ WARNINGS & ARTIFACT ALERTS:")
        for w in diag["warnings"]:
            lines.append(f"  ! {w}")

    if diag["notes"]:
        lines.append("")
        lines.append("ℹ️ DIAGNOSTIC NOTES:")
        for n in diag["notes"]:
            lines.append(f"  * {n}")

    lines.append("====================================================================")
    return "\n".join(lines)


def _load_clean_font(size: int = 18, bold: bool = False):
    """
    Loads a crisp anti-aliased TrueType font at `size` px across Windows, Linux, and macOS,
    falling back to Pillow 10+'s scalable `load_default(size=size)`.
    """
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_diagnostic_graph_tensor(
    base_sigmas: np.ndarray,
    modified_sigmas: np.ndarray,
    dd_schedule: np.ndarray,
    diag: Dict[str, Any],
    params: Dict[str, Any],
    width: int = 1920,
    height: int = 1160,
) -> torch.Tensor:
    """
    Renders a Full-HD (`1920x1160`) dark-mode telemetry dashboard (`[1, H, W, 3]` float32 tensor in `[0, 1]`)
    using anti-aliased TrueType fonts and word-wrapped diagnostic alerts.
    """
    import textwrap

    s = width / 960.0
    img = Image.new("RGB", (width, height), (14, 17, 24))
    draw = ImageDraw.Draw(img)

    font_title = _load_clean_font(int(round(17 * s)), bold=True)
    font_sub = _load_clean_font(int(round(13 * s)), bold=False)
    font_sec = _load_clean_font(int(round(13 * s)), bold=True)
    font_axis = _load_clean_font(int(round(12 * s)), bold=False)
    font_body = _load_clean_font(int(round(13 * s)), bold=False)

    c_bg_panel = (22, 27, 38)
    c_border = (48, 58, 82)
    c_grid = (34, 42, 60)
    c_text = (232, 238, 248)
    c_muted = (150, 164, 190)
    c_cyan = (56, 189, 248)
    c_magenta = (244, 114, 182)
    c_amber = (251, 191, 36)
    c_green = (52, 211, 153)
    c_red = (248, 113, 113)
    c_purple = (168, 85, 247)
    c_orange = (251, 146, 60)

    risk = diag["risk_score"]
    if risk < 28.0:
        status_color = c_green
    elif risk < 58.0:
        status_color = c_amber
    else:
        status_color = c_red

    def sc(v: float) -> int:
        return int(round(v * s))

    # 1. Header Bar
    draw.rectangle([sc(12), sc(10), width - sc(12), sc(56)], fill=c_bg_panel, outline=c_border, width=max(1, sc(1)))
    draw.text(
        (sc(24), sc(14)),
        "ULTIMATE REFINER — SIGMA & PERTURBATION TELEMETRY",
        fill=c_text,
        font=font_title,
    )
    draw.text(
        (sc(24), sc(36)),
        f"Arch: {diag['resolved_arch']}   |   Preset: {diag['preset_name']}   |   Peak Sigma Shift: {diag['peak_sigma_delta_pct']:+.2f}%",
        fill=c_muted,
        font=font_sub,
    )

    badge_x1 = width - sc(310)
    draw.rectangle([badge_x1, sc(15), width - sc(22), sc(51)], fill=(28, 35, 50), outline=status_color, width=max(2, sc(2)))
    draw.text(
        (badge_x1 + sc(14), sc(23)),
        f"{diag['status_level']} ({risk:.0f}/100)",
        fill=status_color,
        font=font_sec,
    )

    # 2. Left Chart: Sigma Schedule Comparison (Base vs Effective)
    c1_x1, c1_y1, c1_x2, c1_y2 = sc(16), sc(66), sc(472), sc(296)
    draw.rectangle([c1_x1, c1_y1, c1_x2, c1_y2], fill=c_bg_panel, outline=c_border, width=max(1, sc(1)))
    draw.text(
        (c1_x1 + sc(14), c1_y1 + sc(8)),
        "SIGMA SCHEDULE (Base Cyan vs. Effective Magenta)",
        fill=c_text,
        font=font_sec,
    )

    gx1, gy1, gx2, gy2 = c1_x1 + sc(46), c1_y1 + sc(34), c1_x2 - sc(18), c1_y2 - sc(24)
    for i in range(5):
        gy = int(gy1 + (gy2 - gy1) * (i / 4.0))
        draw.line([(gx1, gy), (gx2, gy)], fill=c_grid, width=max(1, sc(1)))
        gx = int(gx1 + (gx2 - gx1) * (i / 4.0))
        draw.line([(gx, gy1), (gx, gy2)], fill=c_grid, width=max(1, sc(1)))

    n_pts = len(base_sigmas)
    s_max = float(max(1e-4, np.max(base_sigmas)))
    draw.text((c1_x1 + sc(8), gy1 - sc(6)), f"{s_max:.1f}", fill=c_muted, font=font_axis)
    draw.text((c1_x1 + sc(12), gy2 - sc(8)), "0.0", fill=c_muted, font=font_axis)
    draw.text((gx1, gy2 + sc(5)), "0%", fill=c_muted, font=font_axis)
    draw.text(((gx1 + gx2) // 2 - sc(14), gy2 + sc(5)), "50%", fill=c_muted, font=font_axis)
    draw.text((gx2 - sc(32), gy2 + sc(5)), "100%", fill=c_muted, font=font_axis)

    if n_pts >= 2:
        base_pts: List[Tuple[int, int]] = []
        mod_pts: List[Tuple[int, int]] = []
        for idx in range(n_pts):
            px = int(gx1 + (gx2 - gx1) * (idx / float(n_pts - 1)))
            b_norm = float(base_sigmas[idx]) / s_max
            m_norm = float(modified_sigmas[idx]) / s_max
            py_b = int(gy2 - (gy2 - gy1) * max(0.0, min(1.15, b_norm)))
            py_m = int(gy2 - (gy2 - gy1) * max(0.0, min(1.15, m_norm)))
            base_pts.append((px, py_b))
            mod_pts.append((px, py_m))

        draw.line(base_pts, fill=c_cyan, width=max(2, sc(2.5)))
        draw.line(mod_pts, fill=c_magenta, width=max(2, sc(2.5)))

    # 3. Right Chart: Detail Daemon Curve & Step Perturbation Stress (Both plotted from 0.0 midline)
    c2_x1, c2_y1, c2_x2, c2_y2 = sc(486), sc(66), width - sc(16), sc(296)
    draw.rectangle([c2_x1, c2_y1, c2_x2, c2_y2], fill=c_bg_panel, outline=c_border, width=max(1, sc(1)))
    draw.text(
        (c2_x1 + sc(14), c2_y1 + sc(8)),
        "DETAIL CURVE (Pink) & PERTURBATION LOAD (Amber)",
        fill=c_text,
        font=font_sec,
    )

    rx1, ry1, rx2, ry2 = c2_x1 + sc(48), c2_y1 + sc(34), c2_x2 - sc(18), c2_y2 - sc(24)
    ry_zero = int((ry1 + ry2) / 2)
    for i in range(5):
        ry = int(ry1 + (ry2 - ry1) * (i / 4.0))
        draw.line([(rx1, ry), (rx2, ry)], fill=c_grid, width=max(1, sc(1)))
    draw.line([(rx1, ry_zero), (rx2, ry_zero)], fill=c_border, width=max(1, sc(1.5)))

    draw.text((c2_x1 + sc(8), ry1 - sc(6)), "+0.6", fill=c_muted, font=font_axis)
    draw.text((c2_x1 + sc(12), ry_zero - sc(7)), " 0.0", fill=c_muted, font=font_axis)
    draw.text((c2_x1 + sc(8), ry2 - sc(8)), "-0.6", fill=c_muted, font=font_axis)

    n_steps = len(dd_schedule)
    step_stress = diag["step_stress"]
    if n_steps >= 2:
        dd_pts: List[Tuple[int, int]] = []
        stress_pts: List[Tuple[int, int]] = []
        for idx in range(n_steps):
            px = int(rx1 + (rx2 - rx1) * (idx / float(n_steps - 1)))
            val = float(dd_schedule[idx]) if params.get("detail_daemon_enabled") else 0.0
            norm_v = max(-1.0, min(1.0, val / 0.6))
            py_dd = int(ry_zero - (ry_zero - ry1) * norm_v)
            dd_pts.append((px, py_dd))

            st_val = float(step_stress[idx]) if idx < len(step_stress) else 0.0
            norm_st = max(0.0, min(1.0, st_val))
            py_st = int(ry_zero - (ry_zero - ry1) * norm_st)
            stress_pts.append((px, py_st))

        draw.line(stress_pts, fill=c_amber, width=max(2, sc(2.2)))
        draw.line(dd_pts, fill=c_magenta, width=max(3, sc(3)))

    # 4. Active Step-Window Timeline Bars (including CADS & HF Micro-Noise)
    t_x1, t_y1, t_x2, t_y2 = sc(16), sc(306), width - sc(16), sc(436)
    draw.rectangle([t_x1, t_y1, t_x2, t_y2], fill=c_bg_panel, outline=c_border, width=max(1, sc(1)))
    draw.text(
        (t_x1 + sc(14), t_y1 + sc(7)),
        "ACTIVE SAMPLING STEP WINDOWS (0% Start -> 100% Final Step)",
        fill=c_text,
        font=font_sec,
    )

    bar_x1, bar_x2 = t_x1 + sc(185), t_x2 - sc(24)
    dd_active = bool(params.get("detail_daemon_enabled")) and abs(float(params.get("detail_amount", 0.0))) > 1e-4
    hf_active = bool(params.get("hf_noise_enabled")) and float(params.get("hf_noise_amount", 0.0)) > 1e-4
    cads_active = bool(params.get("cads_enabled")) and float(params.get("cads_creativity", 0.0)) > 1e-4

    timelines = [
        ("Detail Daemon + HF Seed" if hf_active else "Detail Daemon", dd_active or hf_active, float(params.get("dd_start", 0.2)), float(params.get("dd_end", 0.8)), c_magenta),
        ("CADS Creative Variety", cads_active, 0.0, float(params.get("cads_end", 0.25)), c_orange),
        ("PAG Guidance", bool(params.get("pag_enabled")) and float(params.get("pag_scale", 0.0)) > 1e-4, float(params.get("pag_start", 0.0)), float(params.get("pag_end", 1.0)), c_cyan),
        ("SAG Guidance (UNet)", bool(params.get("sag_enabled")) and diag["is_unet"] and float(params.get("sag_scale", 0.0)) > 1e-4, float(params.get("sag_start", 0.0)), float(params.get("sag_end", 1.0)), c_purple),
        (
            "FreeU V2 (UNet)" if diag["is_unet"] else "DiT FreeU (Attn/MLP)",
            (bool(params.get("freeu_enabled")) and diag["is_unet"]) or (bool(params.get("dit_freeu_enabled")) and not diag["is_unet"]),
            float(params.get("freeu_start", 0.0) if diag["is_unet"] else params.get("dit_freeu_start", 0.35)),
            float(params.get("freeu_end", 1.0) if diag["is_unet"] else params.get("dit_freeu_end", 0.62)),
            c_green,
        ),
    ]

    for row_idx, (label, is_active, s_pct, e_pct, col) in enumerate(timelines):
        by = t_y1 + sc(28) + row_idx * sc(19)
        draw.text((t_x1 + sc(14), by - sc(2)), label, fill=c_text if is_active else c_muted, font=font_body)
        draw.rectangle([bar_x1, by + sc(2), bar_x2, by + sc(13)], fill=(14, 17, 24), outline=c_grid, width=max(1, sc(1)))
        if is_active and e_pct > s_pct:
            bx_s = int(bar_x1 + (bar_x2 - bar_x1) * max(0.0, min(1.0, s_pct)))
            bx_e = int(bar_x1 + (bar_x2 - bar_x1) * max(0.0, min(1.0, e_pct)))
            draw.rectangle([bx_s, by + sc(2), bx_e, by + sc(13)], fill=col)

    # 5. Bottom Diagnostics & Warnings Panel
    w_x1, w_y1, w_x2, w_y2 = sc(16), sc(446), width - sc(16), height - sc(12)
    draw.rectangle([w_x1, w_y1, w_x2, w_y2], fill=c_bg_panel, outline=c_border, width=max(1, sc(1)))
    draw.text(
        (w_x1 + sc(14), w_y1 + sc(8)),
        "DIAGNOSTIC ALERTS & ARCHITECTURAL GUIDANCE:",
        fill=status_color,
        font=font_sec,
    )

    messages: List[Tuple[str, Tuple[int, int, int]]] = []
    for w_msg in diag["warnings"]:
        messages.append((f"• {w_msg}", c_amber if risk < 65 else c_red))
    for n_msg in diag["notes"]:
        messages.append((f"• {n_msg}", c_green))

    cur_y = w_y1 + sc(30)
    line_step = sc(17)
    for msg, col in messages[:4]:
        wrapped = textwrap.wrap(msg, width=118, subsequent_indent="   ")
        for line in wrapped[:2]:
            if cur_y + line_step <= w_y2 - sc(4):
                draw.text((w_x1 + sc(16), cur_y), line, fill=col, font=font_body)
                cur_y += line_step

    np_img = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(np_img).unsqueeze(0)
