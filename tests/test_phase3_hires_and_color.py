import inspect
import math
import torch
import pytest

from core.upscale_utils import (
    _upscale_with_optional_model,
    _vae_encode_batch,
    _vae_decode_batch,
    _analyze_dit_sampling_profile,
    _build_dit_shift_compensated_sigmas,
)
from core.hybrid_hires import (
    _build_1d_tile_starts,
    _make_cosine_tile_weight,
    _COSINE_TILE_WEIGHT_CACHE,
    clear_hybrid_hires_caches,
    attach_latent_multidiffusion_wrapper,
    attach_frequency_structure_anchor,
    build_zsnr_safe_partial_sigmas,
    apply_wavelet_color_match,
)
from core.detail_daemon import apply_detail_daemon_model_patch
from core.patchers import _gaussian_blur_2d
from nodes.hybrid_hires_node import (
    _strip_upstream_spatial_distortion_hooks,
    _blend_hybrid_latent_pixel,
)
from nodes.resolution_selector_node import (
    LATENT_TYPES,
    UltimateRefinerResolutionSelector,
)
from core.color_enhancer import (
    _COLOR_BLUR_KERNEL_CACHE,
    clear_color_enhancer_caches,
    _separable_gaussian_blur,
    _gpu_hist_match,
    apply_reference_color_match,
    apply_color_and_lighting_grade,
    render_color_comparison_sheet,
    _make_color_preset,
)
from nodes.color_enhancer_node import (
    UltimateRefinerColorSimple,
    UltimateRefinerColorAdvanced,
)


class _DummyPatcher:
    def __init__(self, inner_model=None):
        self.model = inner_model
        self.model_options = {"transformer_options": {}}
        self.load_device = torch.device("cpu")
        self.current_device = torch.device("cpu")

    def clone(self):
        c = _DummyPatcher(self.model)
        c.model_options = {
            k: (v.copy() if isinstance(v, dict) else (list(v) if isinstance(v, list) else v))
            for k, v in self.model_options.items()
        }
        return c

    def get_model_object(self, name):
        if name == "model":
            return self.model
        return getattr(self.model, name, None) if self.model is not None else None

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn

    def set_model_sampler_post_cfg_function(self, fn):
        self.model_options.setdefault("sampler_post_cfg_function", []).append(fn)


def test_upscale_skips_model_when_target_not_larger_and_vae_oom_fallback():
    called = {"n": 0}

    class _FakeUpscaleModel:
        scale = 4

        def __call__(self, x):
            called["n"] += 1
            return x

    img = torch.rand(1, 128, 128, 3)
    out = _upscale_with_optional_model(img, target_w=128, target_h=128, upscale_model=_FakeUpscaleModel())
    assert out.shape == (1, 128, 128, 3)
    assert called["n"] == 0

    # VAE encode OOM fallback to encode_tiled + B == 1 zero-copy
    tiled_used = {"enc": 0, "dec": 0}

    class _OOMVAE:
        def spacial_compression_encode(self):
            return 8

        def spacial_compression_decode(self):
            return 8

        def encode(self, px):
            raise RuntimeError("CUDA out of memory while encoding")

        def encode_tiled(self, px, tile_x=512, tile_y=512, overlap=64):
            tiled_used["enc"] += 1
            B, H, W, _ = px.shape
            return torch.zeros(B, 4, H // 8, W // 8)

        def decode(self, z):
            raise RuntimeError("CUDA out of memory while decoding")

        def decode_tiled(self, z, tile_x=64, tile_y=64, overlap=8):
            tiled_used["dec"] += 1
            B, _, H, W = z.shape
            return torch.full((B, H * 8, W * 8, 3), 0.5)

    z = _vae_encode_batch(_OOMVAE(), img, tiled_encode=False)
    assert z.shape == (1, 4, 16, 16)
    assert tiled_used["enc"] == 1
    dec = _vae_decode_batch(_OOMVAE(), z, tiled_decode=False)
    assert dec.shape == (1, 128, 128, 3)
    assert tiled_used["dec"] == 1


def test_edm_dit_s_max_guard_prevents_sigma_explosion():
    class _MockEDMSampling:
        sigma_max = torch.tensor(80.0)
        sigma_min = torch.tensor(0.002)
        noise_scale = 1.0

    m = _DummyPatcher(type("M", (), {"model_sampling": _MockEDMSampling()})())
    prof = _analyze_dit_sampling_profile(m, positive=[], cfg=4.0, s_max=80.0)
    assert prof["is_edm_like"] is True
    assert prof["effective_shift"] == pytest.approx(1.0)

    sigs = _build_dit_shift_compensated_sigmas(
        m, "karras", steps=12, denoise=0.32, s_max=80.0, effective_shift=1.0, balance_power=0.5
    )
    assert len(sigs) == 13
    assert float(sigs[-1]) == 0.0
    # Must NOT explode to 0.32 * 80.0 = 25.6! Native Karras tail at denoise=0.32 starts around ~1-3.
    assert float(sigs[0]) < 5.0


def test_multidiffusion_batch_division_2d_timestep_tile_starts_and_adm():
    # 1. _build_1d_tile_starts eliminates tiny shifted edge duplicates while guaranteeing >= overlap
    for total in (160, 192, 224, 256, 260, 320):
        for shift in (0, 16, 32, 48, 64):
            starts = _build_1d_tile_starts(total=total, tile=128, overlap=32, shift=shift)
            assert starts[0] == 0 and starts[-1] == total - 128
            for a, b in zip(starts, starts[1:]):
                gap = b - a
                assert gap <= 128 - 32, f"Overlap violation for total={total}, shift={shift}: {starts}"
                assert gap >= 16, f"Near-duplicate tile for total={total}, shift={shift}: {starts}"

    # 2. Cosine tile weight cache + cleanup
    clear_hybrid_hires_caches()
    w1 = _make_cosine_tile_weight(64, 64, 0, 64, 0, 64, 128, 128, 16, torch.device("cpu"))
    w2 = _make_cosine_tile_weight(64, 64, 0, 64, 0, 64, 128, 128, 16, torch.device("cpu"))
    assert w1 is w2 and len(_COSINE_TILE_WEIGHT_CACHE) == 1
    clear_hybrid_hires_caches()
    assert len(_COSINE_TILE_WEIGHT_CACHE) == 0

    # 3. eff_batch divided by B, 2D timestep repeat, and SDXL tile-size c_adm (`y`)
    class _FakeSDXLInner:
        adm_channels = 2816

        def embedder(self, v):
            return torch.full((256,), float(v.item()))

    m = _DummyPatcher(_FakeSDXLInner())
    m = attach_latent_multidiffusion_wrapper(
        m, tile_w_px=512, tile_h_px=512, overlap_px=128, tile_batch_size=4, per_step_jitter=False, vae_downscale=8
    )
    wrapper = m.model_options["model_function_wrapper"]

    seen_batches = []
    seen_y_tails = []

    def fake_apply(x, t, **c):
        seen_batches.append((x.shape[0], tuple(t.shape)))
        seen_y_tails.append(c["y"][:, 1280:].clone())
        return x * 0.5

    x_in = torch.randn(2, 4, 128, 128)  # B=2, 4 tiles of 64x64 -> eff_batch = 4//2 = 2 tiles -> batch_dim = 4
    t_2d = torch.tensor([[1.5, 0.2], [1.5, 0.2]])  # 2D timestep [B, 2]
    y_canvas = torch.cat([torch.ones(2, 1280), torch.full((2, 1536), 9999.0)], dim=1)
    out = wrapper(fake_apply, {"input": x_in, "timestep": t_2d, "c": {"y": y_canvas}})
    assert torch.allclose(out, x_in * 0.5, atol=1e-5)
    # With B=2 and tile_batch_size=4, eff_batch = 2 tiles -> total UNet batch = 4 (never 8!)
    assert all(b_dim <= 4 for b_dim, _ in seen_batches)
    assert all(t_sh == (b_dim, 2) for b_dim, t_sh in seen_batches)
    # SDXL c_adm tail was updated from 9999.0 to tile size 512.0 (height, width, 0, 0, target_h, target_w)
    assert float(seen_y_tails[0][0, 0]) == pytest.approx(512.0)
    assert float(seen_y_tails[0][0, 512]) == pytest.approx(0.0)


def test_selective_dd_unwrapping_preserves_third_party_wrapper_and_zsnr_inf():
    # Third-party TeaCache-style wrapper underneath UR base Detail Daemon
    teacache_calls = {"n": 0}

    def fake_teacache(apply_fn, args_dict):
        teacache_calls["n"] += 1
        return apply_fn(args_dict["input"], args_dict["timestep"], **args_dict["c"])

    m = _DummyPatcher()
    m.set_model_unet_function_wrapper(fake_teacache)
    m = apply_detail_daemon_model_patch(m, enabled=True, amount=0.30, start=0.0, end=1.0)
    assert getattr(m.model_options["model_function_wrapper"], "_ur_is_detail_daemon_wrapper", False) is True

    stripped = _strip_upstream_spatial_distortion_hooks(m, strip_unet_wrapper=True)
    # TeaCache wrapper is preserved while UR's upstream DD wrapper was cleanly unwrapped!
    assert stripped.model_options.get("model_function_wrapper") is fake_teacache
    assert stripped.model_options["transformer_options"].get("_ur_bypass_base_dd") is True

    # Even if TeaCache was wrapped OUTSIDE base DD, `_ur_bypass_base_dd` disables base DD while preserving TeaCache!
    m2 = _DummyPatcher()
    m2 = apply_detail_daemon_model_patch(m2, enabled=True, amount=0.40, start=0.0, end=1.0)
    dd_inner = m2.model_options["model_function_wrapper"]

    def outer_teacache(apply_fn, args_dict):
        teacache_calls["n"] += 1
        return dd_inner(apply_fn, args_dict)

    m2.set_model_unet_function_wrapper(outer_teacache)
    stripped2 = _strip_upstream_spatial_distortion_hooks(m2, strip_unet_wrapper=True)
    assert stripped2.model_options["model_function_wrapper"] is outer_teacache

    seen_t = []
    x = torch.randn(1, 4, 16, 16)
    sig = torch.tensor([1.5])
    stripped2.model_options["model_function_wrapper"](
        lambda xi, ti, **c: (seen_t.append(float(ti.item())), xi)[1],
        {"input": x, "timestep": sig, "c": {"transformer_options": stripped2.model_options["transformer_options"]}},
    )
    assert teacache_calls["n"] == 1
    assert seen_t[0] == pytest.approx(1.5, abs=1e-6)  # Base DD did NOT alter timestep!

    # ZSNR +inf sigma_max & polyexponential guard
    class _InfZSNR:
        sigma_max = torch.tensor(float("inf"))
        sigma_min = torch.tensor(0.0291675)

    sigs_inf = build_zsnr_safe_partial_sigmas(_InfZSNR(), "karras", 16, 0.35)
    assert sigs_inf is not None and len(sigs_inf) == 17 and math.isfinite(float(sigs_inf[0])) and float(sigs_inf[0]) < 2.0

    sigs_poly = build_zsnr_safe_partial_sigmas(_InfZSNR(), "polyexponential", 16, 0.35)
    assert sigs_poly is not None and len(sigs_poly) == 17 and math.isfinite(float(sigs_poly[0])) and float(sigs_poly[0]) < 2.0


def test_frequency_split_hybrid_blend_and_structure_anchor_cache():
    # Frequency-split hybrid blend preserves 100% of pixel HF checkerboard while pulling low-freq toward latent
    yy = torch.arange(32).view(1, 1, 32, 1)
    xx = torch.arange(32).view(1, 1, 1, 32)
    hf = (((yy + xx) % 2).float() * 2.0 - 1.0).expand(1, 4, 32, 32)
    z_pix = torch.zeros(1, 4, 32, 32) + hf
    z_lat = torch.ones(1, 4, 32, 32) * 2.0  # smooth, zero HF
    blended = _blend_hybrid_latent_pixel(z_pix, z_lat, low_freq_weight=0.35)
    assert float(blended.mean()) == pytest.approx(0.70, abs=0.05)
    # High-freq checkerboard amplitude must remain ~1.0 (not diluted by 0.65!)
    hf_out = blended - _gaussian_blur_2d(blended, sigma=1.5)
    assert float(hf_out.abs().mean()) > 0.95

    # Shape mismatch fallback is safe (returns z_pix untouched)
    bad_lat = torch.ones(2, 4, 32, 32)
    assert _blend_hybrid_latent_pixel(z_pix, bad_lat) is z_pix


def test_resolution_selector_custom_rounding_and_5d_presets():
    node = UltimateRefinerResolutionSelector()
    # Custom dims round to 16 for 16ch/8x and 32 for 32ch/16x
    w16, h16, _, _, lat16 = node.select_resolution(
        width=1000, height=1010, aspect_ratio="custom", latent_type=LATENT_TYPES[1]
    )
    assert w16 % 16 == 0 and h16 % 16 == 0
    assert lat16["samples"].shape == (1, 16, h16 // 8, w16 // 8)

    w32, h32, _, _, lat32 = node.select_resolution(
        width=1000, height=1010, aspect_ratio="custom", latent_type=LATENT_TYPES[2]
    )
    assert w32 % 32 == 0 and h32 % 32 == 0
    assert lat32["samples"].shape == (1, 32, h32 // 16, w32 // 16)

    # 5D causal latent presets
    anima_5d = [lt for lt in LATENT_TYPES if "16ch" in lt and "5D" in lt][0]
    w5a, h5a, _, _, lat5a = node.select_resolution(
        width=1024, height=1024, aspect_ratio="custom", batch_size=2, latent_type=anima_5d
    )
    assert lat5a["samples"].shape == (2, 16, 1, h5a // 8, w5a // 8)

    wan22_5d = [lt for lt in LATENT_TYPES if "48ch" in lt and "5D" in lt][0]
    w5w, h5w, _, _, lat5w = node.select_resolution(
        width=1000, height=1000, aspect_ratio="custom", batch_size=1, latent_type=wan22_5d
    )
    assert w5w % 32 == 0 and h5w % 32 == 0
    assert lat5w["samples"].shape == (1, 48, 1, h5w // 16, w5w // 16)


def test_color_enhancer_histc_thin_blur_gated_guided_and_node_defaults():
    # 1. O(N) histc histogram match: exact identity & exact linear shift
    torch.manual_seed(0)
    src = torch.rand(3, 4096) * 0.5  # [0, 0.5]
    ref = torch.rand(3, 4096) * 0.5 + 0.5  # [0.5, 1.0]
    same = _gpu_hist_match(src, src)
    assert float((same - src).abs().mean()) < 1e-3
    shifted = _gpu_hist_match(src, ref)
    assert float(shifted.mean()) == pytest.approx(0.75, abs=0.02)

    # 2. Reinhard string normalization ("Reinhard LAB (Natural)" routes cleanly to reinhard!)
    img = torch.rand(2, 64, 64, 3) * 0.4 + 0.1
    ref_img = torch.rand(1, 64, 64, 3) * 0.4 + 0.5
    out_r1 = apply_reference_color_match(img, ref_img, method="reinhard", strength=1.0)
    out_r2 = apply_reference_color_match(img, ref_img, method="Reinhard LAB (Natural)", strength=1.0)
    assert torch.allclose(out_r1, out_r2, atol=1e-5)

    # 3. Separate H/V pad handles thin 2x64 strips cleanly & unload cleanup clears kernel cache
    thin = torch.rand(1, 3, 2, 64)
    blurred = _separable_gaussian_blur(thin, sigma=3.0)
    assert blurred.shape == thin.shape and torch.isfinite(blurred).all()
    assert len(_COLOR_BLUR_KERNEL_CACHE) > 0
    clear_color_enhancer_caches()
    assert len(_COLOR_BLUR_KERNEL_CACHE) == 0

    # 4. Gated guided filter + bloom + vibrance + highlight roll-off
    p_vib_only = _make_color_preset(vibrance=0.5, emissive_glow_bloom=0.3)
    graded = apply_color_and_lighting_grade(img, p_vib_only, effect_strength=1.0)
    assert graded.shape == img.shape and float(graded.min()) >= 0.0 and float(graded.max()) <= 1.0

    # 5. Color node method defaults match INPUT_TYPES (`Single (Fastest — Skip Preview Sheet)`)
    sig_s = inspect.signature(UltimateRefinerColorSimple.enhance_color_simple)
    sig_a = inspect.signature(UltimateRefinerColorAdvanced.enhance_color_advanced)
    assert sig_s.parameters["comparison_mode"].default == "Single (Fastest — Skip Preview Sheet)"
    assert sig_a.parameters["comparison_mode"].default == "Single (Fastest — Skip Preview Sheet)"

    # 6. XY Grid grades `working_images` (post-Color-Match) instead of raw `images`
    node_s = UltimateRefinerColorSimple()
    enh, preview, _ = node_s.enhance_color_simple(
        images=img,
        preset="Bypass (Unchanged)",
        color_match_method="reinhard",
        color_match_strength=1.0,
        comparison_mode="All Lighting Presets XY Grid",
        image_ref_opt=ref_img,
    )
    assert preview.ndim == 4 and preview.shape[1] > 100 and preview.shape[2] > 100
    assert float(enh.mean()) > float(img.mean()) + 0.15
