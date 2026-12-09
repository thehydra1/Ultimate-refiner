import math
import torch
import pytest

from core.hybrid_hires import (
    HIGHRES_MODES,
    PRE_UPSCALE_MODES,
    is_model_v_prediction,
    resolve_highres_mode,
    shape_macro_protected_noise,
    attach_attention_entropy_scaling,
    attach_frequency_structure_anchor,
    attach_latent_multidiffusion_wrapper,
    _build_1d_tile_starts,
    _make_cosine_tile_weight,
)
from core.detail_daemon import apply_detail_daemon_model_patch
from core.patchers import _gaussian_blur_2d
from nodes.hybrid_hires_node import UltimateRefinerHybridHiresFix
from __init__ import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS


class _MockVPredSampling:
    sigma_max = torch.tensor(14.614642)
    sigma_min = torch.tensor(0.0291675)

    def calculate_denoised(self, sigma, model_output, model_input):
        s = sigma.view(sigma.shape[:1] + (1,) * (model_input.ndim - 1))
        c_skip = 1.0 / (s * s + 1.0)
        c_out = -s / torch.sqrt(s * s + 1.0)
        return model_input * c_skip + model_output * c_out


class _MockModelPatcher:
    def __init__(self, ms=None):
        self._ms = ms
        self.model_options = {"transformer_options": {}}
        self.load_device = torch.device("cpu")
        self.current_device = torch.device("cpu")

    def clone(self):
        m = _MockModelPatcher(self._ms)
        m.model_options = {
            k: (v.copy() if isinstance(v, dict) else (list(v) if isinstance(v, list) else v))
            for k, v in self.model_options.items()
        }
        return m

    def get_model_object(self, name):
        if name == "model_sampling":
            return self._ms
        return None

    def set_model_attn1_patch(self, fn):
        to = self.model_options.setdefault("transformer_options", {})
        to.setdefault("patches", {}).setdefault("attn1_patch", []).append(fn)

    def set_model_sampler_post_cfg_function(self, fn):
        self.model_options.setdefault("sampler_post_cfg_function", []).append(fn)

    def set_model_sampler_cfg_function(self, fn):
        self.model_options["sampler_cfg_function"] = fn

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn


def test_hybrid_hires_node_registered_and_tooltips():
    assert "UltimateRefinerHybridHiresFix" in NODE_CLASS_MAPPINGS
    assert NODE_DISPLAY_NAME_MAPPINGS["UltimateRefinerHybridHiresFix"] == "Ultimate Refiner - Highres Fix (Hybrid)"

    schema = UltimateRefinerHybridHiresFix.INPUT_TYPES()
    for section in ("required", "optional"):
        for k, spec in schema.get(section, {}).items():
            assert len(spec) >= 2 and isinstance(spec[1], dict), f"Missing metadata for {k}"
            assert spec[1].get("tooltip", "").strip(), f"Empty tooltip on {k}"


def test_resolve_highres_mode_auto_and_explicit():
    # 832x1216 -> 1.5x (1248x1824 = 2.17MP) and 2.0x (1664x2432 = 3.86MP) -> Single-Pass Native
    assert resolve_highres_mode(HIGHRES_MODES[0], 1248, 1824, 832, 1216) == "single_pass"
    assert resolve_highres_mode(HIGHRES_MODES[0], 1664, 2432, 832, 1216) == "single_pass"
    # 832x1216 -> 3.0x (2496x3648 = 8.68MP) -> Step-Synchronized Latent MultiDiffusion
    assert resolve_highres_mode(HIGHRES_MODES[0], 2496, 3648, 832, 1216) == "multidiffusion"
    # Explicit overrides
    assert resolve_highres_mode(HIGHRES_MODES[1], 3072, 3072, 1024, 1024) == "single_pass"
    assert resolve_highres_mode(HIGHRES_MODES[2], 1536, 1536, 1024, 1024) == "multidiffusion"


def test_macro_protected_noise_preserves_unit_variance_and_cuts_low_freq():
    torch.manual_seed(42)
    raw = torch.randn(1, 4, 192, 192)
    shaped = shape_macro_protected_noise(raw, suppression=0.75, blur_sigma=3.2)
    assert shaped.shape == raw.shape
    assert float(shaped.std()) == pytest.approx(float(raw.std()), abs=0.02)
    low_raw = float(_gaussian_blur_2d(raw, sigma=4.0).var())
    low_shaped = float(_gaussian_blur_2d(shaped, sigma=4.0).var())
    assert low_shaped < low_raw * 0.40


def test_attention_entropy_scaling_and_structure_anchor():
    m = _MockModelPatcher(_MockVPredSampling())
    assert is_model_v_prediction(m) is True

    m = attach_attention_entropy_scaling(m, strength=1.0, target_w=1664, target_h=2432)
    attn_fn = m.model_options["transformer_options"]["patches"]["attn1_patch"][0]

    # Small sequence (<= 1024) stays untouched
    q_small = torch.ones(1, 1024, 64)
    q_o, k_o, v_o = attn_fn(q_small, q_small, q_small, {})
    assert torch.allclose(q_o, q_small)

    # Large 2x sequence (4096 tokens) scales Q & K cleanly while leaving V untouched
    q_big = torch.ones(1, 4096, 64)
    v_big = torch.ones(1, 4096, 64) * 2.0
    q_o2, k_o2, v_o2 = attn_fn(q_big, q_big, v_big, {})
    assert float(q_o2.mean()) > 1.03 and float(q_o2.mean()) < 1.15
    assert torch.allclose(v_o2, v_big)

    # Structure anchor locks low-freq drift while passing high-freq detail through untouched
    torch.manual_seed(7)
    z_ref = torch.zeros(1, 4, 128, 128)
    # Create a macro shift (+2.0 constant blob) + fine checkerboard high-frequency detail
    yy = torch.arange(128).view(1, 1, 128, 1)
    xx = torch.arange(128).view(1, 1, 1, 128)
    hf_checker = (((yy + xx) % 2) * 2.0 - 1.0).expand(1, 4, 128, 128).float()
    z_drifted = torch.ones(1, 4, 128, 128) * 2.0 + hf_checker

    m_anc = attach_frequency_structure_anchor(_MockModelPatcher(), z_ref=z_ref, anchor_strength=0.80, scale_ratio=1.5)
    post_fn = m_anc.model_options["sampler_post_cfg_function"][0]
    sigs = torch.linspace(2.5, 0.0, 11)
    # Early step (step 0): macro mean pulled down strongly toward 0, HF checker amplitude ~1.0 preserved!
    out_early = post_fn({
        "denoised": z_drifted.clone(),
        "sigma": torch.tensor([float(sigs[0])]),
        "model_options": {"transformer_options": {"sample_sigmas": sigs}},
    })
    assert float(out_early.mean()) < 1.15
    out_hf = out_early - _gaussian_blur_2d(out_early, sigma=3.0)
    assert float(out_hf.abs().mean()) > 0.90

    # Late step (step 9 -> local_prog=0.90 >= 0.65): 100% bypassed!
    out_late = post_fn({
        "denoised": z_drifted.clone(),
        "sigma": torch.tensor([float(sigs[9])]),
        "model_options": {"transformer_options": {"sample_sigmas": sigs}},
    })
    assert torch.allclose(out_late, z_drifted, atol=1e-6)


def test_step_synchronized_latent_multidiffusion_exact_partition_of_unity():
    # Verify overlapping latent tiles merge with ZERO seams (exact identity on any smooth/linear field!)
    m = _MockModelPatcher()
    m = attach_latent_multidiffusion_wrapper(
        m, tile_w_px=512, tile_h_px=512, overlap_px=128, tile_batch_size=2, per_step_jitter=True, vae_downscale=8
    )
    wrapper = m.model_options["model_function_wrapper"]

    # Identity UNet: returns input_x * 0.5 + 1.25 -> merged output must equal input_x * 0.5 + 1.25 to float32 precision!
    calls = []

    def fake_apply_model(x, t, **c):
        calls.append(tuple(x.shape))
        return x * 0.5 + 1.25

    torch.manual_seed(99)
    x_canvas = torch.randn(2, 4, 144, 192)  # 1152x1536 px -> multiple 64x64 latent tiles!
    for sig_val in (3.0, 2.0, 1.0, 0.5):
        out = wrapper(
            fake_apply_model,
            {
                "input": x_canvas,
                "timestep": torch.tensor([sig_val, sig_val]),
                "c": {"c_crossattn": torch.randn(2, 77, 2048), "transformer_options": {}},
                "cond_or_uncond": [0, 1],
            },
        )
        assert out.shape == x_canvas.shape
        assert torch.allclose(out, x_canvas * 0.5 + 1.25, atol=1e-5)

    assert len(calls) > 4  # Confirms tiling actually executed across all steps


def test_vpred_detail_daemon_recalibration_prevents_c_skip_noise_leak():
    """
    Verifies that on a V-Prediction model, Detail Daemon's lying sigma recalibrates
    `c_skip(sigma_true)` & `c_out(sigma_true)` so a constant zero-v prediction NEVER leaks
    raw noisy `input_x` into `denoised` via inflated `c_skip(sigma_eff)`.
    """
    ms = _MockVPredSampling()
    m = _MockModelPatcher(ms)
    m = apply_detail_daemon_model_patch(
        m,
        enabled=True,
        amount=0.35,
        start=0.20,
        end=0.80,
        bias=0.50,
        hf_noise_enabled=True,
        hf_noise_amount=0.20,
        is_flow_matching=False,
    )
    wrapper = m.model_options["model_function_wrapper"]

    torch.manual_seed(11)
    x_true = torch.randn(1, 4, 32, 32)
    v_const = torch.randn(1, 4, 32, 32)
    # Realistic Karras-like schedule where index 14 (t=0.50, peak of DD) has sigma ~ 1.5
    from core.detail_daemon import generate_simulated_base_sigmas
    sigs = generate_simulated_base_sigmas(28, is_flow_matching=False)
    sigma_true = torch.tensor([float(sigs[14])])

    def vpred_apply_model(x_in, t_in, **c):
        return ms.calculate_denoised(t_in, v_const, x_in)

    # Expected exact denoised at true sigma (zero c_skip inflation & zero raw HF static leak)
    expected_true = ms.calculate_denoised(sigma_true, v_const, x_true)

    # With new V-Pred-safe recalibration (default): matches exact true sigma formula!
    out_safe = wrapper(
        vpred_apply_model,
        {
            "input": x_true,
            "timestep": sigma_true,
            "c": {"transformer_options": {"sample_sigmas": sigs}},
        },
    )
    assert torch.allclose(out_safe, expected_true, atol=1e-4)

    # With legacy flag enabled (`_ur_vpred_legacy_dd=True`): shows the huge c_skip leak error!
    out_legacy = wrapper(
        vpred_apply_model,
        {
            "input": x_true,
            "timestep": sigma_true,
            "c": {"transformer_options": {"sample_sigmas": sigs, "_ur_vpred_legacy_dd": True, "_ur_hf_legacy_leak": True}},
        },
    )
    err_safe = float((out_safe - expected_true).abs().mean())
    err_legacy = float((out_legacy - expected_true).abs().mean())
    assert err_safe < 1e-4
    assert err_legacy > 0.04  # Legacy leaks massive noise into x_0 on V-Pred (>400x worse than safe)!


def test_hybrid_hires_node_end_to_end_mock():
    node = UltimateRefinerHybridHiresFix()
    img = torch.rand(1, 256, 256, 3)
    m = _MockModelPatcher(_MockVPredSampling())
    out_img, out_lat = node.highres_fix(
        image=img,
        model=m,
        positive=[],
        negative=[],
        vae=None,
        upscale_by=1.50,
        highres_mode=HIGHRES_MODES[0],
        steps=10,
        cfg=5.0,
        denoise=0.40,
    )
    assert out_img.shape == (1, 384, 384, 3)
    assert out_lat["samples"].shape == (1, 4, 48, 48)


def test_anti_hallucination_midband_suppresses_smooth_region_invention_while_keeping_real_edges():
    """
    Verify creation-gated mid-band anti-hallucination lock damps newly invented blobs in smooth regions
    (like empty wall tiles in MultiDiffusion) while allowing genuine existing object edges to sharpen.
    """
    z_ref = torch.zeros(1, 4, 128, 128)
    # Place a genuine sharp object edge on the left side (cols 16..40)
    z_ref[:, :, 40:88, 16:40] = 1.5

    # Simulate a drifted prediction that:
    # (a) sharpens the real object on the left, AND
    # (b) hallucinates a brand-new mid-band blob on the right smooth wall (cols 80..104)
    z_pred = z_ref.clone()
    z_pred[:, :, 40:88, 16:40] = 2.0  # Real object intensified
    # Hallucinated 12px mid-band prop on empty wall
    yy, xx = torch.meshgrid(torch.arange(128, dtype=torch.float32), torch.arange(128, dtype=torch.float32), indexing="ij")
    blob = torch.exp(-((yy - 64.0) ** 2 + (xx - 92.0) ** 2) / (2.0 * 4.5 ** 2)) * 2.5
    z_pred = z_pred + blob.view(1, 1, 128, 128)

    sigs = torch.linspace(2.5, 0.0, 11)
    args = {
        "denoised": z_pred.clone(),
        "sigma": torch.tensor([float(sigs[0])]),
        "model_options": {"transformer_options": {"sample_sigmas": sigs}},
    }

    m_off = attach_frequency_structure_anchor(
        _MockModelPatcher(), z_ref=z_ref, anchor_strength=0.65, scale_ratio=1.5, anti_hallucination_midband=False
    )
    m_on = attach_frequency_structure_anchor(
        _MockModelPatcher(), z_ref=z_ref, anchor_strength=0.65, scale_ratio=1.5, anti_hallucination_midband=True
    )

    out_off = m_off.model_options["sampler_post_cfg_function"][0](dict(args, denoised=z_pred.clone()))
    out_on = m_on.model_options["sampler_post_cfg_function"][0](dict(args, denoised=z_pred.clone()))

    # On the smooth right wall where z_ref had zero structure, anti_hallucination_midband must damp the hallucinated blob strongly
    blob_peak_off = float(out_off[:, :, 58:70, 86:98].abs().mean())
    blob_peak_on = float(out_on[:, :, 58:70, 86:98].abs().mean())
    assert blob_peak_on < blob_peak_off * 0.70

    # Meanwhile the real object edge on the left stays preserved and well-defined
    edge_on = float(out_on[:, :, 40:88, 16:40].mean())
    assert edge_on > 1.45


def test_auto_vpred_rescale_cfg_routing_vpred_vs_eps():
    """
    Verify SDXLMegaEnhancerSimple keeps RescaleCFG opt-in (disabled under Preset Default on both
    V-Prediction and EPS SDXL models, while passing through any upstream sampler_cfg_function and
    activating cleanly when Strong Anti-Burn is explicitly selected).
    """
    from nodes.mega_enhancer_node import SDXLMegaEnhancerSimple

    class _MockEPSSampling:
        sigma_max = torch.tensor(14.614642)
        sigma_min = torch.tensor(0.0291675)

        def calculate_denoised(self, sigma, model_output, model_input):
            s = sigma.view(sigma.shape[:1] + (1,) * (model_input.ndim - 1))
            return model_input - model_output * s

    class _MockSDXLModel(_MockModelPatcher):
        def __init__(self, ms):
            super().__init__(ms)
            self.model = type("M", (), {"diffusion_model": type("U", (), {"input_blocks": [], "output_blocks": []})()})()

        def set_model_input_block_patch(self, fn):
            pass

        def set_model_output_block_patch(self, fn):
            pass

        def set_model_attn1_output_patch(self, fn):
            pass

        def set_model_attn2_output_patch(self, fn):
            pass

        def set_model_patch_replace(self, fn, name, block_name, number, transformer_index=None):
            pass

        def clone(self):
            c = _MockSDXLModel(self._ms)
            c.model_options = {
                k: (v.copy() if isinstance(v, dict) else (list(v) if isinstance(v, list) else v))
                for k, v in self.model_options.items()
            }
            return c

    node = SDXLMegaEnhancerSimple()

    # V-Pred model with Preset Default -> keeps native CFG untouched (no silent 0.65 RescaleCFG)
    m_vpred_out, _, _, rep_vpred = node.enhance_sdxl_simple(
        _MockSDXLModel(_MockVPredSampling()),
        preset="Anime - Medium",
        highres_bbox_reduction="None",
        rescale_cfg_mode="Preset Default",
        preview_steps=20,
    )
    assert "sampler_cfg_function" not in m_vpred_out.model_options

    # Explicit Strong Anti-Burn -> activates Standard Rescale CFG (0.70) on demand
    m_vpred_strong, _, _, rep_vpred_strong = node.enhance_sdxl_simple(
        _MockSDXLModel(_MockVPredSampling()),
        preset="Anime - Medium",
        highres_bbox_reduction="None",
        rescale_cfg_mode="Strong Anti-Burn (High CFG Fix — Recommended for CFG 6+)",
        preview_steps=20,
    )
    assert "sampler_cfg_function" in m_vpred_strong.model_options
    assert "0.70" in rep_vpred_strong

    # Upstream RescaleCFG is preserved untouched when Preset Default is selected
    m_with_upstream = _MockSDXLModel(_MockVPredSampling())
    upstream_fn = lambda args: args["cond"]
    m_with_upstream.model_options["sampler_cfg_function"] = upstream_fn
    m_passthrough, _, _, _ = node.enhance_sdxl_simple(
        m_with_upstream,
        preset="Anime - Medium",
        highres_bbox_reduction="None",
        rescale_cfg_mode="Preset Default",
        preview_steps=20,
    )
    assert m_passthrough.model_options.get("sampler_cfg_function") is upstream_fn

    # EPS model -> leaves RescaleCFG disabled (no sampler_cfg_function)
    m_eps_out, _, _, rep_eps = node.enhance_sdxl_simple(
        _MockSDXLModel(_MockEPSSampling()),
        preset="Anime - Medium",
        highres_bbox_reduction="None",
        rescale_cfg_mode="Preset Default",
        preview_steps=20,
    )
    assert "sampler_cfg_function" not in m_eps_out.model_options


def test_spectral_3band_cfg_vpred_preserves_variance_without_washout():
    """
    Verify Spectral 3-Band CFG detects V-Prediction and preserves v-space standard deviation
    so V-Pred models do not suffer dark washout or over-contrast mutation.
    """
    from core.patchers import apply_rescale_cfg

    m = _MockModelPatcher(_MockVPredSampling())
    m = apply_rescale_cfg(
        m,
        enabled=True,
        multiplier=0.70,
        guidance_mode="Spectral 3-Band CFG",
        spectral_dc_scale=0.74,
        spectral_mid_scale=1.04,
    )
    cfg_fn = m.model_options["sampler_cfg_function"]

    torch.manual_seed(123)
    x_in = torch.randn(1, 4, 32, 32) * 1.5
    cond_x0 = torch.randn(1, 4, 32, 32)
    uncond_x0 = cond_x0 * 0.6 + torch.randn(1, 4, 32, 32) * 0.4
    sigma = torch.tensor([1.5])
    cond_scale = 5.0

    # ComfyUI passes cond = x_orig - x0_cond, uncond = x_orig - x0_uncond, and returns x_orig - x0_final
    sig = 1.5
    x_scaled = x_in / (sig * sig + 1.0)
    v_cond = ((x_scaled - cond_x0) * math.sqrt(sig * sig + 1.0)) / sig
    v_uncond = ((x_scaled - uncond_x0) * math.sqrt(sig * sig + 1.0)) / sig
    v_std_cfg = v_uncond + cond_scale * (v_cond - v_uncond)

    out_eps = cfg_fn({
        "cond": x_in - cond_x0,
        "uncond": x_in - uncond_x0,
        "cond_denoised": cond_x0,
        "uncond_denoised": uncond_x0,
        "cond_scale": cond_scale,
        "input": x_in,
        "sigma": sigma,
    })
    x0_spec = x_in - out_eps
    v_spec = ((x_scaled - x0_spec) * math.sqrt(sig * sig + 1.0)) / sig

    # V-space std should stay closely anchored to RescaleCFG(0.65) (dramatically closer to std_cond than raw CFG!)
    std_cond = float(v_cond.std())
    std_raw = float(v_std_cfg.std())
    std_spec = float(v_spec.std())
    expected_rescale65_std = 0.65 * std_cond + 0.35 * std_raw
    assert abs(std_spec - std_cond) < abs(std_raw - std_cond) * 0.45
    assert abs(std_spec - expected_rescale65_std) / expected_rescale65_std < 0.10


def test_zsnr_karras_partial_denoise_guard_prevents_sigma_explosion():
    """
    Verify build_zsnr_safe_partial_sigmas prevents V-Pred ZSNR (sigma_max ~4518) + karras/exponential
    from exploding partial-denoise sigma[0] to 28.08 (which destroys base images & spawns per-tile clones).
    """
    from core.hybrid_hires import build_zsnr_safe_partial_sigmas

    class _ZSNRVPredSampling:
        sigma_max = torch.tensor(4518.7637)
        sigma_min = torch.tensor(0.029167)

    class _NormalSDXLSampling:
        sigma_max = torch.tensor(14.614642)
        sigma_min = torch.tensor(0.029167)

    # Normal SDXL -> returns None (standard ComfyUI schedule already safe)
    assert build_zsnr_safe_partial_sigmas(_NormalSDXLSampling(), "karras", 18, 0.38) is None
    # ZSNR + sgm_uniform -> returns None (sgm_uniform indexes timesteps cleanly)
    assert build_zsnr_safe_partial_sigmas(_ZSNRVPredSampling(), "sgm_uniform", 18, 0.38) is None
    # ZSNR + full denoise -> returns None
    assert build_zsnr_safe_partial_sigmas(_ZSNRVPredSampling(), "karras", 28, 1.0) is None

    # ZSNR + karras partial denoise -> clamps safely!
    safe_k = build_zsnr_safe_partial_sigmas(_ZSNRVPredSampling(), "karras", 18, 0.38)
    assert safe_k is not None and len(safe_k) == 19
    assert float(safe_k[0]) < 1.5  # Safe refinement (~0.57), NOT 28.08!
    assert float(safe_k[-1]) == 0.0

    # ZSNR + exponential partial denoise -> clamps safely!
    safe_e = build_zsnr_safe_partial_sigmas(_ZSNRVPredSampling(), "exponential", 18, 0.38)
    assert safe_e is not None and len(safe_e) == 19
    assert float(safe_e[0]) < 1.5 and float(safe_e[-1]) == 0.0


def test_halo_free_pre_sharpen_boosts_micro_detail_without_ringing_or_chroma_shift():
    from core.hybrid_hires import apply_halo_free_pre_sharpen

    # Build synthetic image with subtle micro-texture + a hard 0->1 ink step edge
    img = torch.full((1, 64, 64, 3), 0.50)
    # Subtle micro-texture stripe on left
    img[:, :, 4:24:2, :] = 0.54
    # Hard step edge on right (black -> white)
    img[:, :, 40:, :] = 0.95
    img[:, :, 32:40, :] = 0.05

    out = apply_halo_free_pre_sharpen(img, strength=0.35, has_upscale_model=False)
    assert out.shape == img.shape
    # Micro-texture contrast increases cleanly
    diff_in = float((img[:, :, 4, 0] - img[:, :, 5, 0]).abs().mean())
    diff_out = float((out[:, :, 4, 0] - out[:, :, 5, 0]).abs().mean())
    assert diff_out > diff_in * 1.05
    # Hard step edge never develops huge overshoot ringing (> 0.025 max delta thanks to tanh clamp)
    assert float((out - img).abs().max()) < 0.025
    # Pure luminance delta -> R-G chroma difference stays zero!
    assert torch.allclose(out[..., 0] - out[..., 1], img[..., 0] - img[..., 1], atol=1e-5)


def test_align_sdxl_conditioning_size_updates_sdxl_and_ignores_plain():
    from core.hybrid_hires import align_sdxl_conditioning_size

    t = torch.zeros(1, 77, 2048)
    sdxl_cond = [[t, {"pooled_output": torch.zeros(1, 1280), "width": 832, "height": 1216, "target_width": 832, "target_height": 1216, "crop_w": 16}]]
    aligned = align_sdxl_conditioning_size(sdxl_cond, 1664, 2432)
    assert aligned[0][1]["width"] == 1664 and aligned[0][1]["height"] == 2432
    assert aligned[0][1]["target_width"] == 1664 and aligned[0][1]["target_height"] == 2432
    assert aligned[0][1]["crop_w"] == 0
    # Original untouched (non-destructive)
    assert sdxl_cond[0][1]["width"] == 832

    plain_cond = [[t, {"pooled_output": torch.zeros(1, 1280)}]]
    aligned_plain = align_sdxl_conditioning_size(plain_cond, 1664, 2432)
    assert "width" not in aligned_plain[0][1]


def test_highres_cfg_decay_wraps_rescale_cfg_smoothly():
    from core.hybrid_hires import attach_highres_cfg_decay

    seen_scales = []

    def fake_inner_cfg(args):
        seen_scales.append(float(args["cond_scale"]))
        return args["cond"]

    m = _MockModelPatcher()
    m.set_model_sampler_cfg_function(fake_inner_cfg)
    m = attach_highres_cfg_decay(m, cfg_decay=0.30)
    fn = m.model_options["sampler_cfg_function"]

    sigs = torch.linspace(2.0, 0.0, 11)
    dummy = torch.zeros(1, 4, 16, 16)
    for idx in (0, 5, 9):
        fn({
            "input": dummy,
            "cond": dummy,
            "uncond": dummy,
            "cond_scale": 5.0,
            "sigma": torch.tensor([float(sigs[idx])]),
            "model_options": {"transformer_options": {"sample_sigmas": sigs}},
        })
    assert seen_scales[0] == pytest.approx(5.0, abs=1e-4)
    assert seen_scales[1] < seen_scales[0] and seen_scales[1] > seen_scales[2]
    assert seen_scales[2] == pytest.approx(3.5, abs=0.05)


def test_wavelet_color_match_locks_low_freq_exposure_while_preserving_fine_detail():
    from core.hybrid_hires import apply_wavelet_color_match

    # Base image at mean brightness 0.55
    ref = torch.full((1, 128, 128, 3), 0.55)
    # Highres image darkened by -0.10 globally, PLUS crisp 1px checkerboard high-frequency fur texture!
    yy = torch.arange(128).view(1, 128, 1, 1)
    xx = torch.arange(128).view(1, 1, 128, 1)
    checker = (((yy + xx) % 2).float() * 2.0 - 1.0) * 0.08
    tgt = (torch.full((1, 128, 128, 3), 0.45) + checker).clamp(0.0, 1.0)

    out = apply_wavelet_color_match(tgt, ref, strength=0.80)
    # Global brightness pulled cleanly back toward 0.55 (~0.53)
    assert float(out.mean()) > 0.52
    # High-frequency 1px checkerboard amplitude preserved at >98%!!
    hf_in = float((tgt[:, :, 1:, :] - tgt[:, :, :-1, :]).abs().mean())
    hf_out = float((out[:, :, 1:, :] - out[:, :, :-1, :]).abs().mean())
    assert hf_out == pytest.approx(hf_in, rel=0.03)


def test_progressive_two_stage_pyramid_end_to_end_mock():
    from core.hybrid_hires import ITERATION_MODES

    node = UltimateRefinerHybridHiresFix()
    img = torch.rand(1, 256, 256, 3)
    m = _MockModelPatcher(_MockVPredSampling())

    seen_denoises = []
    orig_run = node._run_single_stage

    def _spy_run(*args, **kwargs):
        seen_denoises.append(kwargs.get("denoise"))
        return orig_run(*args, **kwargs)

    node._run_single_stage = _spy_run
    out_img, out_lat = node.highres_fix(
        image=img,
        model=m,
        positive=[],
        negative=[],
        vae=None,
        upscale_by=2.0,
        iterations=ITERATION_MODES[1],  # 2x (Double Pass)
        steps=12,
        cfg=5.0,
        denoise=0.34,
        denoise_2nd_pass=0.26,
    )
    assert out_img.shape == (1, 512, 512, 3)
    assert out_lat["samples"].shape == (1, 4, 64, 64)
    assert seen_denoises == [pytest.approx(0.34), pytest.approx(0.26)]

    # Verify 1.5x and 1.25x both split strictly into 2 distinct upscales (W_in < mid_w < target_w),
    # while 1.0x safely falls back to 1 pass (never re-denoising at the exact same resolution!)
    for scale, expect_stages in [(1.50, 2), (1.25, 2), (1.00, 1)]:
        seen_sizes = []
        node2 = UltimateRefinerHybridHiresFix()
        orig2 = node2._run_single_stage

        def _spy_sz(*args, **kwargs):
            seen_sizes.append((kwargs.get("target_w"), kwargs.get("target_h")))
            return orig2(*args, **kwargs)

        node2._run_single_stage = _spy_sz
        img_sdxl = torch.rand(1, 1216, 832, 3)
        node2.highres_fix(
            image=img_sdxl,
            model=m,
            positive=[],
            negative=[],
            vae=None,
            upscale_by=scale,
            iterations=ITERATION_MODES[1],
            steps=4,
            denoise=0.30,
            denoise_2nd_pass=0.25,
        )
        assert len(seen_sizes) == expect_stages, f"scale={scale} got {seen_sizes}"
        if expect_stages == 2:
            (mw, mh), (tw, th) = seen_sizes
            assert 832 < mw < tw and 1216 < mh < th


def test_32px_aspect_ratio_alignment_preserves_exact_15x_sdxl_buckets():
    """Verify 832x1216 -> 1248x1824, 1216x832 -> 1824x1248, 896x1152 -> 1344x1728 (0.0% stretch)."""
    node = UltimateRefinerHybridHiresFix()
    m = _MockModelPatcher(_MockVPredSampling())
    for (h_in, w_in), (h_exp, w_exp) in [
        ((1216, 832), (1824, 1248)),
        ((832, 1216), (1248, 1824)),
        ((1152, 896), (1728, 1344)),
    ]:
        img = torch.rand(1, h_in, w_in, 3)
        out_img, out_lat = node.highres_fix(
            image=img,
            model=m,
            positive=[],
            negative=[],
            vae=None,
            upscale_by=1.50,
            steps=4,
            denoise=0.0,  # fast dry-run checking exact target geometry
        )
        assert out_img.shape == (1, h_exp, w_exp, 3)
        assert out_lat["samples"].shape == (1, 4, h_exp // 8, w_exp // 8)


def test_luma_guarded_pre_sharpen_prevents_black_and_white_extreme_clipping():
    """Verify pre_sharpen protects near-black shadows & near-white highlights from clipping."""
    from core.hybrid_hires import apply_halo_free_pre_sharpen

    img = torch.full((1, 64, 64, 3), 0.50)
    # Near-black shadow edge (0.01 vs 0.04) and near-white highlight edge (0.96 vs 0.99)
    img[:, :20, :32, :] = 0.01
    img[:, :20, 32:, :] = 0.04
    img[:, 44:, :32, :] = 0.99
    img[:, 44:, 32:, :] = 0.96

    out = apply_halo_free_pre_sharpen(img, strength=0.40)
    # Extreme shadow & highlight deltas must be strongly attenuated (< 0.002)
    shadow_delta = float((out[:, :20, :32, :] - img[:, :20, :32, :]).abs().max())
    highlight_delta = float((out[:, 44:, :32, :] - img[:, 44:, :32, :]).abs().max())
    assert shadow_delta < 0.002
    assert highlight_delta < 0.002


def test_dual_scale_ycbcr_wavelet_lock_preserves_small_colored_prop_chroma():
    """
    Verify Dual-Scale YCbCr wavelet_color_lock restores a washed-out small (~28px) blue prop's
    hue/chroma back to the reference while keeping 1px luminance micro-detail >97% intact.
    """
    from core.hybrid_hires import apply_wavelet_color_match

    # Neutral grey background with a small 28x28 bright sky-blue pendant in the center
    ref = torch.full((1, 256, 256, 3), 0.50)
    ref[:, 114:142, 114:142, 0] = 0.15  # R
    ref[:, 114:142, 114:142, 1] = 0.55  # G
    ref[:, 114:142, 114:142, 2] = 0.95  # B (strong blue!)

    # Target where the pendant desaturated to neutral grey (0.50, 0.50, 0.50), plus 1px fine texture
    yy = torch.arange(256).view(1, 256, 1, 1)
    xx = torch.arange(256).view(1, 1, 256, 1)
    checker = (((yy + xx) % 2).float() * 2.0 - 1.0) * 0.05
    tgt = (torch.full((1, 256, 256, 3), 0.50) + checker).clamp(0.0, 1.0)

    out = apply_wavelet_color_match(tgt, ref, strength=0.65)
    # Inside the 28px pendant, B - R must strongly recover toward blue (> 0.25 vs 0.0 in washed-out tgt!)
    pendant_b_minus_r = float((out[:, 120:136, 120:136, 2] - out[:, 120:136, 120:136, 0]).mean())
    assert pendant_b_minus_r > 0.25

    # Fine 1px luminance checkerboard preserved >97%
    y_tgt = 0.299 * tgt[..., 0] + 0.587 * tgt[..., 1] + 0.114 * tgt[..., 2]
    y_out = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    hf_in = float((y_tgt[:, :, 1:] - y_tgt[:, :, :-1]).abs().mean())
    hf_out = float((y_out[:, :, 1:] - y_out[:, :, :-1]).abs().mean())
    assert hf_out == pytest.approx(hf_in, rel=0.04)


def test_dit_hybrid_hires_registration_and_tooltips():
    """Verify UltimateRefinerDiTHybridHiresFix is cleanly registered with tooltips on all inputs."""
    import __init__ as pkg

    assert "UltimateRefinerDiTHybridHiresFix" in pkg.NODE_CLASS_MAPPINGS
    assert pkg.NODE_DISPLAY_NAME_MAPPINGS["UltimateRefinerDiTHybridHiresFix"] == "Ultimate Refiner - DiT Highres Fix (Hybrid)"

    cls = pkg.NODE_CLASS_MAPPINGS["UltimateRefinerDiTHybridHiresFix"]
    schema = cls.INPUT_TYPES()
    for section in ("required", "optional"):
        for name, spec in schema.get(section, {}).items():
            assert isinstance(spec, tuple) and len(spec) >= 2 and isinstance(spec[1], dict), f"Missing options dict for {name}"
            tip = str(spec[1].get("tooltip", "")).strip()
            assert len(tip) > 10, f"Tooltip too short or missing for DiT Hybrid input '{name}'"


def test_5d_dit_noise_structure_anchor_detail_boost_and_multidiffusion():
    """
    Verify 5D `[B, 16, 1, H, W]` Flow-Matching DiT latents (Anima / Qwen-Image / Wan) work
    cleanly across:
    1. shape_macro_protected_noise (preserves 5D shape, mean, and exact unit std)
    2. attach_frequency_structure_anchor with dit_detail_boost (anchors low-freq & boosts mid-schedule HF on edges)
    3. attach_latent_multidiffusion_wrapper (exact float32 Partition-of-Unity identity on 5D!)
    """
    torch.manual_seed(42)
    z_5d = torch.randn(1, 16, 1, 64, 64)

    # 1. 5D macro-protected noise
    shaped = shape_macro_protected_noise(z_5d, suppression=0.40)
    assert shaped.shape == z_5d.shape
    assert torch.allclose(shaped.mean(dim=(-2, -1)), z_5d.mean(dim=(-2, -1)), atol=1e-4)
    assert torch.allclose(shaped.std(dim=(-2, -1)), z_5d.std(dim=(-2, -1)), atol=1e-4)

    # 2. 5D structure anchor + mid-schedule dit_detail_boost
    z_ref = torch.zeros(1, 16, 1, 64, 64)
    z_ref[:, :, :, 16:48, 16:48] = 1.0
    z_pred = z_ref.clone()
    # Add fine 1px texture inside the subject region
    yy = torch.arange(64).view(1, 1, 1, 64, 1)
    xx = torch.arange(64).view(1, 1, 1, 1, 64)
    hf_pattern = (((yy + xx) % 2).float() * 2.0 - 1.0) * 0.20
    z_pred[:, :, :, 16:48, 16:48] += hf_pattern[:, :, :, 16:48, 16:48]

    sigs = torch.linspace(0.55, 0.0, 11)
    # Test at progress = 0.50 (peak of sin(pi*u) boost window [0.25, 0.82])
    m_no_boost = attach_frequency_structure_anchor(
        _MockModelPatcher(), z_ref=z_ref, anchor_strength=0.40, scale_ratio=1.5, dit_detail_boost=0.0
    )
    m_boost = attach_frequency_structure_anchor(
        _MockModelPatcher(), z_ref=z_ref, anchor_strength=0.40, scale_ratio=1.5, dit_detail_boost=0.50
    )
    args = {
        "denoised": z_pred.clone(),
        "sigma": torch.tensor([float(sigs[5])]),
        "model_options": {"transformer_options": {"sample_sigmas": sigs}},
    }
    out_no_boost = m_no_boost.model_options["sampler_post_cfg_function"][0](dict(args, denoised=z_pred.clone()))
    out_boost = m_boost.model_options["sampler_post_cfg_function"][0](dict(args, denoised=z_pred.clone()))
    assert out_boost.shape == z_pred.shape
    hf_no_boost = float((out_no_boost[:, :, :, 20:44, 21:45] - out_no_boost[:, :, :, 20:44, 20:44]).abs().mean())
    hf_boost = float((out_boost[:, :, :, 20:44, 21:45] - out_boost[:, :, :, 20:44, 20:44]).abs().mean())
    assert hf_boost > hf_no_boost * 1.05

    # Verify dit_detail_boost turns completely OFF at final step (progress = 0.90 > 0.82)
    args_late = {
        "denoised": z_pred.clone(),
        "sigma": torch.tensor([float(sigs[9])]),
        "model_options": {"transformer_options": {"sample_sigmas": sigs}},
    }
    out_late = m_boost.model_options["sampler_post_cfg_function"][0](args_late)
    assert torch.allclose(out_late, z_pred, atol=1e-6)

    # 3. 5D Latent MultiDiffusion exact Partition-of-Unity identity
    m_md = attach_latent_multidiffusion_wrapper(
        _MockModelPatcher(),
        tile_w_px=256,
        tile_h_px=256,
        overlap_px=64,
        tile_batch_size=2,
        per_step_jitter=True,
        vae_downscale=8,
        frequency_split_blend=True,
    )
    wrapper = m_md.model_options["model_function_wrapper"]
    x_5d = torch.randn(1, 16, 1, 64, 64)
    out_md = wrapper(
        lambda x, t, **c: x * 1.25 - 0.1,
        {"input": x_5d, "timestep": torch.tensor([0.4]), "c": {}},
    )
    assert out_md.shape == x_5d.shape
    assert torch.allclose(out_md, x_5d * 1.25 - 0.1, atol=1e-5)


def test_dit_hybrid_hires_node_end_to_end_4d_16x_and_5d_8x_and_distilled_cfg():
    """
    Verify UltimateRefinerDiTHybridHiresFix end-to-end across:
    - 5D Anima-style 8x VAE (`[1, 16, 1, H/8, W/8]`) with `latent_opt` Hybrid blend
    - 4D Kromoss/Flux2-style 16x VAE (`[1, 32, H/16, W/16]`) at 1.5x and 2.0x Auto Pyramid
    - Distilled `cfg = 1.0` bypass of `cfg_decay` (never attaches CFG decay wrapper when cfg <= 1.15)
    """
    from nodes.hybrid_hires_node import UltimateRefinerDiTHybridHiresFix

    class _MockFlowSampling:
        sigma_max = torch.tensor(1.0)
        sigma_min = torch.tensor(0.0)
        noise_scale = 1.0

        def percent_to_sigma(self, p: float) -> float:
            # shift = 3.0 rational curve (Anima)
            t = 1.0 - float(p)
            return (3.0 * t) / (1.0 + 2.0 * t)

    class _Mock5DVAE:
        def spacial_compression_encode(self):
            return 8

        def spacial_compression_decode(self):
            return 8

        def encode(self, pixels):
            B, H, W, _ = pixels.shape
            return torch.zeros((B, 16, 1, H // 8, W // 8), dtype=torch.float32)

        def decode(self, samples):
            B, _, _, H, W = samples.shape
            return torch.full((B, H * 8, W * 8, 3), 0.5, dtype=torch.float32)

    class _Mock16xVAE:
        def spacial_compression_encode(self):
            return 16

        def spacial_compression_decode(self):
            return 16

        def encode(self, pixels):
            B, H, W, _ = pixels.shape
            return torch.zeros((B, 32, H // 16, W // 16), dtype=torch.float32)

        def decode(self, samples):
            B, _, H, W = samples.shape
            return torch.full((B, H * 16, W * 16, 3), 0.5, dtype=torch.float32)

    node = UltimateRefinerDiTHybridHiresFix()

    # 1. 5D Anima-style 8x VAE at 1.5x (832x1216 -> exact 1248x1824) with 5D latent_opt
    img_5d = torch.rand(1, 256, 256, 3)
    m_anima = _MockModelPatcher(_MockFlowSampling())
    out_img_5d, out_lat_5d = node.highres_fix_dit(
        image=img_5d,
        model=m_anima,
        positive=[],
        negative=[],
        vae=_Mock5DVAE(),
        upscale_by=1.50,
        pre_upscale_mode=PRE_UPSCALE_MODES[1],  # Hybrid Latent + Pixel Blend
        steps=10,
        cfg=3.5,
        denoise=0.32,
        latent_opt={"samples": torch.randn(1, 16, 1, 32, 32)},
    )
    assert out_img_5d.shape == (1, 384, 384, 3)
    assert out_lat_5d["samples"].shape == (1, 16, 1, 48, 48)

    # 2. 4D 16x VAE (Flux2 / Kromoss style) at 2.0x Auto 2-Stage Pyramid + distilled cfg=1.0
    m_kromoss = _MockModelPatcher(_MockFlowSampling())
    out_img_4d, out_lat_4d = node.highres_fix_dit(
        image=img_5d,
        model=m_kromoss,
        positive=[],
        negative=[],
        vae=_Mock16xVAE(),
        upscale_by=2.00,
        steps=8,
        cfg=1.0,  # Distilled DMD/Turbo!
        denoise=0.30,
        cfg_decay=0.25,
    )
    assert out_img_4d.shape == (1, 512, 512, 3)
    assert out_lat_4d["samples"].shape == (1, 32, 32, 32)

    # 3. Regression test: _get_model_sigma_bounds returns (sigma_max, sigma_min) -> Balanced Flow sigmas must start > 0.30!
    from core.patchers import _get_model_sigma_bounds
    from core.upscale_utils import (
        _analyze_dit_sampling_profile,
        _build_dit_shift_compensated_sigmas,
        _normalize_image_tensor_4d,
        _vae_encode_batch,
        _vae_decode_batch,
        _get_spatial_alignment_multiple,
    )

    s_max, s_min = _get_model_sigma_bounds(m_anima, is_flow_matching=True)
    assert s_max >= 0.99 and s_min <= 0.05
    prof = _analyze_dit_sampling_profile(m_anima, positive=[], cfg=3.5, s_max=s_max)
    assert prof["effective_shift"] == pytest.approx(3.0, rel=0.05)
    sigs = _build_dit_shift_compensated_sigmas(
        m_anima, "simple", steps=14, denoise=0.32, s_max=s_max,
        noise_scale=prof["noise_scale"], effective_shift=prof["effective_shift"], balance_power=0.5,
    )
    assert len(sigs) == 15
    assert 0.40 <= float(sigs[0]) <= 0.50
    assert float(sigs[-1]) == 0.0

    # 4. Verify 5D DiT VAE decode/encode normalization & alignment multiple in core.upscale_utils
    vae_5d = _Mock5DVAE()
    img_5d_test = torch.rand((1, 1, 64, 64, 3))
    norm_4d = _normalize_image_tensor_4d(img_5d_test)
    assert norm_4d.shape == (1, 64, 64, 3)
    lat_5d = _vae_encode_batch(vae_5d, img_5d_test)
    assert lat_5d.ndim == 5 and lat_5d.shape[0] == 1
    dec_4d = _vae_decode_batch(vae_5d, lat_5d, tiled_decode=True)
    assert dec_4d.shape == (1, 64, 64, 3)
    assert _get_spatial_alignment_multiple(m_anima, vae_5d, is_unet=False) >= 16


def test_streamlined_hybrid_presets_and_clean_user_facing_tooltips():
    """
    Verify SDXL & DiT Hybrid Highres Fix expose clean preset dropdowns (no redundant auto-detected
    V-Pred or micro-cond toggles) and that all 17 nodes have clean, generic user-facing tooltips.
    """
    import re
    import __init__ as pkg
    from core.hybrid_hires import (
        DETAIL_ENHANCE_MODES,
        ITERATION_MODES,
        PRE_UPSCALE_MODES,
        STRUCTURE_PROTECTION_MODES,
        VRAM_MODES,
        resolve_detail_enhance_preset,
        resolve_structure_protection_preset,
        resolve_vram_preset,
    )

    assert len(PRE_UPSCALE_MODES) == 2
    assert all("Pure Latent" not in m for m in PRE_UPSCALE_MODES)
    assert len(ITERATION_MODES) == 2 and ITERATION_MODES[0].startswith("1x") and ITERATION_MODES[1].startswith("2x")

    for key in ("UltimateRefinerHybridHiresFix", "UltimateRefinerDiTHybridHiresFix"):
        req = pkg.NODE_CLASS_MAPPINGS[key].INPUT_TYPES()["required"]
        assert "iterations" in req and req["iterations"][0] == ITERATION_MODES
        assert "denoise_2nd_pass" in req
        assert "pre_upscale_mode" in req and req["pre_upscale_mode"][0] == PRE_UPSCALE_MODES
        assert "detail_enhance" in req and req["detail_enhance"][0] == DETAIL_ENHANCE_MODES
        assert "structure_protection" in req and req["structure_protection"][0] == STRUCTURE_PROTECTION_MODES
        for removed in (
            "highres_mode",
            "progressive_mode",
            "vram_mode",
            "auto_vpred_rescale",
            "align_sdxl_micro_cond",
            "color_match_strength",
            "detail_polish",
            "pre_sharpen",
            "cfg_decay",
            "wavelet_color_lock",
        ):
            assert removed not in req, f"{key} should keep UI streamlined without raw {removed}"

    # Verify live VRAM auto-probing tiers (8-12GB, 16GB, 24-32GB allocator-aware)
    v_8gb = resolve_vram_preset("Auto (Recommended)", is_dit=False, total_vram_gb=8.0, free_vram_gb=5.5)
    assert v_8gb["tile_batch_size"] == 1 and v_8gb["tiled_decode"] is True
    v_16gb_sdxl = resolve_vram_preset("Auto (Recommended)", is_dit=False, total_vram_gb=16.0, free_vram_gb=11.0)
    assert v_16gb_sdxl["tile_batch_size"] == 2 and v_16gb_sdxl["tiled_decode"] is False
    v_16gb_dit = resolve_vram_preset("Auto (Recommended)", is_dit=True, total_vram_gb=16.0, free_vram_gb=11.0)
    assert v_16gb_dit["tile_batch_size"] == 1 and v_16gb_dit["tiled_decode"] is False
    v_32gb_sdxl = resolve_vram_preset("Auto (Recommended)", is_dit=False, total_vram_gb=32.0, free_vram_gb=22.0)
    assert v_32gb_sdxl["tile_batch_size"] == 4 and v_32gb_sdxl["tiled_decode"] is False
    v_32gb_dit = resolve_vram_preset("Auto (Recommended)", is_dit=True, total_vram_gb=32.0, free_vram_gb=22.0)
    assert v_32gb_dit["tile_batch_size"] == 2 and v_32gb_dit["tiled_decode"] is False
    # 32 GB card with cached ComfyUI models (5 GB free) must NOT falsely trigger tiled VAE decode!
    v_32gb_cached = resolve_vram_preset("Auto (Recommended)", is_dit=False, total_vram_gb=32.0, free_vram_gb=5.0)
    assert v_32gb_cached["tile_batch_size"] == 4 and v_32gb_cached["tiled_decode"] is False
    # Only drop down on 32 GB card if true allocator-aware free VRAM is critically low (< 2.0 GB)
    v_32gb_crit = resolve_vram_preset("Auto (Recommended)", is_dit=False, total_vram_gb=32.0, free_vram_gb=1.5)
    assert v_32gb_crit["tile_batch_size"] == 1 and v_32gb_crit["tiled_decode"] is True

    # Verify preset mappings for SDXL and DiT
    sdxl_bal = resolve_detail_enhance_preset("Balanced (Recommended)", is_dit=False)
    sdxl_crisp = resolve_detail_enhance_preset("Crisp (High Micro-Detail)", is_dit=False)
    sdxl_off = resolve_detail_enhance_preset("Off (Raw Diffusion)", is_dit=False)
    assert sdxl_crisp["detail_polish"] > sdxl_bal["detail_polish"] > sdxl_off["detail_polish"] == 0.0
    assert sdxl_bal["wavelet_color_lock"] == pytest.approx(0.60)

    dit_bal = resolve_detail_enhance_preset("Balanced (Recommended)", is_dit=True)
    dit_crisp = resolve_detail_enhance_preset("Crisp (High Micro-Detail)", is_dit=True)
    assert dit_crisp["dit_detail_boost"] > dit_bal["dit_detail_boost"] > 0.0

    prot_light = resolve_structure_protection_preset("Light (More Creative Freedom)", is_dit=False)
    prot_bal = resolve_structure_protection_preset("Balanced (Recommended)", is_dit=False)
    prot_strong = resolve_structure_protection_preset("Strong (Strict Pose & Detail Lock)", is_dit=False)
    assert prot_strong["structure_anchor_strength"] > prot_bal["structure_anchor_strength"] > prot_light["structure_anchor_strength"]

    vram_low = resolve_vram_preset("Low VRAM (Tiled Decode, Batch 1)", is_dit=True)
    assert vram_low["tiled_decode"] is True and vram_low["tile_batch_size"] == 1

    # Verify zero local-path or overly specific test strings leak into any user-facing tooltip across all 17 nodes
    forbidden = re.compile(r"[A-Z]:\\(?:Users|Stability|Color)|/home/|scarf-tip|stone-post", re.I)
    for node_key, node_cls in pkg.NODE_CLASS_MAPPINGS.items():
        schema = node_cls.INPUT_TYPES()
        for sec in ("required", "optional"):
            for fname, fspec in schema.get(sec, {}).items():
                tip = str(fspec[1].get("tooltip", ""))
                assert not forbidden.search(tip), f"Found overly specific tooltip in {node_key}.{fname}: {tip}"


def test_resolution_selector_sdxl_and_1536_buckets_and_workflows():
    """
    Verify UltimateRefinerResolutionSelector:
    - Lists custom, then 9 SDXL 1024x1024 buckets, then 9 exact 1.5x (1536x1536) buckets below them
    - Supports swap_dimensions, custom sizes, upscale_factor pass-through, batch_size, and 4ch/16ch/32ch latents
    - Replaced EmptyLatentImage / EmptySD3LatentImage across all example workflows cleanly
    """
    import json
    from pathlib import Path
    import __init__ as pkg
    from nodes.resolution_selector_node import (
        ASPECT_RATIO_LIST,
        LATENT_TYPES,
        RESOLUTION_PRESETS,
        UltimateRefinerResolutionSelector,
    )

    assert "UltimateRefinerResolutionSelector" in pkg.NODE_CLASS_MAPPINGS
    assert pkg.NODE_DISPLAY_NAME_MAPPINGS["UltimateRefinerResolutionSelector"] == "Ultimate Refiner - Resolution Selector"

    # Order: custom, 9 SDXL buckets, 9 1536 buckets directly below
    assert ASPECT_RATIO_LIST[0] == "custom"
    assert len(RESOLUTION_PRESETS) == 18
    sdxl_buckets = RESOLUTION_PRESETS[:9]
    hi1536_buckets = RESOLUTION_PRESETS[9:]
    assert sdxl_buckets[0] == ("1:1 square 1024x1024", 1024, 1024)
    assert hi1536_buckets[0] == ("1:1 square 1536x1536", 1536, 1536)
    for (_, sw, sh), (_, hw, hh) in zip(sdxl_buckets, hi1536_buckets):
        assert hw == int(round(sw * 1.5)) and hh == int(round(sh * 1.5))
        assert hw % 32 == 0 and hh % 32 == 0

    node = UltimateRefinerResolutionSelector()

    # SDXL bucket + swap_dimensions + upscale_factor pass-through
    w, h, uf, bs, lat = node.select_resolution(
        width=768,
        height=768,
        aspect_ratio="5:8 portrait 832x1216",
        swap_dimensions="On",
        upscale_factor=1.5,
        batch_size=2,
        latent_type=LATENT_TYPES[0],
    )
    assert (w, h, uf, bs) == (1216, 832, 1.5, 2)
    assert lat["samples"].shape == (2, 4, 832 // 8, 1216 // 8)

    # 1536 bucket + DiT 16ch 8x
    w2, h2, _, _, lat2 = node.select_resolution(
        aspect_ratio="3:4 portrait 1344x1728",
        swap_dimensions="Off",
        batch_size=1,
        latent_type=LATENT_TYPES[1],
    )
    assert (w2, h2) == (1344, 1728)
    assert lat2["samples"].shape == (1, 16, 1728 // 8, 1344 // 8)

    # Custom + DiT 32ch 16x
    w3, h3, _, _, lat3 = node.select_resolution(
        width=1536,
        height=1024,
        aspect_ratio="custom",
        swap_dimensions="Off",
        batch_size=1,
        latent_type=LATENT_TYPES[2],
    )
    assert (w3, h3) == (1536, 1024)
    assert lat3["samples"].shape == (1, 32, 1024 // 16, 1536 // 16)

    # Example workflows have replaced EmptyLatentImage / EmptySD3LatentImage with Resolution Selector
    wf_dir = Path(__file__).resolve().parent.parent / "example_workflows"
    for fname in (
        "1_SDXL_Simple_and_Hybrid_Highres_Fix.json",
        "2_DiT_Simple_and_Hybrid_Highres_Fix.json",
        "3_XY_Benchmark_Model_Tester.json",
    ):
        wf = json.loads((wf_dir / fname).read_text(encoding="utf-8"))
        types = [n["type"] for n in wf["nodes"]]
        assert "EmptyLatentImage" not in types, f"{fname} still has EmptyLatentImage"
        assert "EmptySD3LatentImage" not in types, f"{fname} still has EmptySD3LatentImage"
        assert "UltimateRefinerResolutionSelector" in types, f"{fname} missing UltimateRefinerResolutionSelector"







