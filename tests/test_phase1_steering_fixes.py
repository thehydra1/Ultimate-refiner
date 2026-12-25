"""
Phase 1 Unit Tests — Model Steering Correctness & Zero-Risk Math Fixes.
Covers:
1. DiT PAG disabled by default + guard against blockless DiTs + opt-in single-block identity-V PAG.
2. CFG == 1.0 / input_uncond is None short-circuit in Rescale/APG/Spectral CFG and PAG/SAG.
3. V-Pred ZSNR step-0 progress detection in estimate_step_progress_from_sigma.
4. DiT FreeU spatial fixes: Ideogram 4 pre-packed 128ch (ph=pw=1), Qwen-Image transformer_blocks
   + (img_attn, txt_attn) tuple outputs, MOSS-Image patch=1 & [img, txt] ordering.
5. WeakKeyDictionary _SIGMAS_CPU_CACHE + step-scoped transformer_options["_ur_sigmas_cpu"].
6. Flow-Matching CONST & COSMOS_RFLOW HF micro-noise c_skip subtraction + EDM sigma_data & sign.
7. Tiled Rescale CFG Disabled/Full Bypass isolation, V-Pred Spectral cur_mult scaling,
   unified use_fd fallback, and _gaussian_blur_2d small-dimension clamp.
8. Unload cache cleanup registration, thread-safe _seeded_randn, base_params_snapshot reporting,
   modify_sigmas_tensor is_flow_matching/cfg_scale_override, Ideogram4/Turbo dd_start,
   Bright & Airy pag_highpass_color_lock=False, and aligned Advanced widget defaults.
"""

import gc
import math
import threading
import weakref
import torch
import torch.nn as nn
import pytest

from core.presets import (
    DIT_PRESETS,
    SDXL_PRESETS,
    apply_lighting_mode_override,
)
from core.detail_daemon import (
    _SIGMAS_CPU_CACHE,
    _DEVICE_GEN_CACHE,
    _FREQ_FILTER_CACHE,
    _DD_SCHEDULE_CACHE,
    _get_cached_sigmas_cpu,
    _seeded_randn,
    clear_detail_daemon_caches,
    estimate_step_progress_from_sigma,
    modify_sigmas_tensor,
    apply_detail_daemon_model_patch,
)
from core.patchers import (
    _FOURIER_MASK_CACHE,
    _GAUSSIAN_KERNEL_CACHE,
    _LATENT_BASIS_CACHE,
    _SPECTRAL_CFG_MASK_CACHE,
    _DIT_FOURIER_BASIS_CACHE,
    _gaussian_blur_2d,
    _identity_v_attention_override,
    apply_pag_and_sag,
    apply_rescale_cfg,
    apply_dit_freeu,
    clear_patcher_caches,
)
from nodes.mega_enhancer_node import (
    SDXLMegaEnhancerSimple,
    SDXLMegaEnhancerAdvanced,
    DiTMegaEnhancerSimple,
    DiTMegaEnhancerAdvanced,
)
from nodes.smart_loader_node import _UNLOAD_CLEANUP_CALLBACKS


class _MockModelSampling:
    def __init__(self, sigma_max=14.614642, sigma_min=0.0291675, sigma_data=1.0):
        self.sigma_max = torch.tensor(sigma_max)
        self.sigma_min = torch.tensor(sigma_min)
        self.sigma_data = sigma_data


class _MockVPredSampling(_MockModelSampling):
    pass


class _MockEDMSampling(_MockModelSampling):
    def calculate_denoised(self, sigma, model_output, model_input):
        sd2 = self.sigma_data ** 2
        return model_input * sd2 / (sigma ** 2 + sd2) + model_output * sigma * self.sigma_data / ((sigma ** 2 + sd2) ** 0.5)


class _MockCosmosRFlowSampling(_MockModelSampling):
    pass


class _MockInnerModel:
    def __init__(self, dm=None, ms=None):
        self.diffusion_model = dm
        self.model_sampling = ms or _MockModelSampling()
        self.model_config = None


class _MockPatcher:
    def __init__(self, dm=None, ms=None):
        self.model = _MockInnerModel(dm=dm, ms=ms)
        self.model_options = {"transformer_options": {}}
        self.wrappers = {}

    def clone(self):
        c = _MockPatcher(dm=self.model.diffusion_model, ms=self.model.model_sampling)
        c.model_options = dict(self.model_options)
        c.model_options["transformer_options"] = dict(self.model_options.get("transformer_options", {}))
        c.wrappers = {k: list(v) for k, v in self.wrappers.items()}
        return c

    def get_model_object(self, name):
        if name == "model_sampling":
            return self.model.model_sampling
        if name == "diffusion_model":
            return self.model.diffusion_model
        return None

    def set_model_sampler_cfg_function(self, fn):
        self.model_options["sampler_cfg_function"] = fn

    def set_model_sampler_post_cfg_function(self, fn):
        self.model_options.setdefault("sampler_post_cfg_function", []).append(fn)

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn

    def set_model_output_block_patch(self, fn):
        self.model_options.setdefault("transformer_options", {}).setdefault("patches", {}).setdefault("output_block_patch", []).append(fn)

    def set_model_attn1_patch(self, fn):
        self.model_options.setdefault("transformer_options", {}).setdefault("patches", {}).setdefault("attn1_patch", []).append(fn)

    def add_wrapper(self, key, fn):
        self.wrappers.setdefault(key, []).append(fn)


def test_dit_presets_pag_disabled_and_opt_in_identity_v_pag():
    # 1. All DiT presets have pag_enabled=False by default while keeping calibrated pag_scale
    for pname, pentry in DIT_PRESETS.items():
        if pname == "Custom" or not pentry.get("values"):
            continue
        assert pentry["values"]["pag_enabled"] is False, f"{pname} should have pag_enabled=False"

    # 2. Blockless DiT attaches zero PAG hooks even when pag_enabled=True
    m_blockless = _MockPatcher(dm=nn.Identity(), ms=_MockModelSampling(1.0, 0.001))
    apply_pag_and_sag(m_blockless, pag_enabled=True, pag_scale=1.2, pag_start=0.2, pag_end=0.8, is_unet=False, is_flow_matching=True)
    assert len(m_blockless.model_options.get("sampler_post_cfg_function", [])) == 0

    # 3. Supported DiT runs single-block identity-V PAG strictly on middle block self-attention
    class _FakeDiTAttn(nn.Module):
        def forward(self, x, transformer_options):
            q = x
            k = x * 2.0
            v = x * 3.0
            ov = transformer_options.get("optimized_attention_override")
            orig = lambda qq, kk, vv, heads, **kw: vv * 0.5  # distinct from identity-V
            if ov is not None:
                return ov(orig, q, k, v, 4, skip_reshape=False, transformer_options=transformer_options)
            return orig(q, k, v, 4)

    class _FakeDiTBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _FakeDiTAttn()

        def forward(self, x, transformer_options):
            return self.self_attn(x, transformer_options)

    class _FakeDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([_FakeDiTBlock() for _ in range(4)])

    dm = _FakeDiT()
    m_dit = _MockPatcher(dm=dm, ms=_MockModelSampling(1.0, 0.001))
    apply_pag_and_sag(m_dit, pag_enabled=True, pag_scale=1.0, pag_start=0.2, pag_end=0.8, is_unet=False, is_flow_matching=True)
    post_fns = m_dit.model_options.get("sampler_post_cfg_function", [])
    assert len(post_fns) == 1

    seen_block_outs = []

    def fake_model_eval(x_in, sig_in, model_options=None):
        to = (model_options or {}).get("transformer_options", {})
        cur = x_in.reshape(1, -1, 4)
        for i, blk in enumerate(dm.blocks):
            out = blk(cur, to)
            seen_block_outs.append((i, float(out.mean())))
            cur = out
        return cur.reshape_as(x_in)

    x_lat = torch.ones((1, 4, 8, 8))
    cond_den = torch.ones_like(x_lat) * 2.0
    out = post_fns[0]({
        "model": fake_model_eval,
        "cond_denoised": cond_den,
        "uncond_denoised": torch.zeros_like(x_lat),
        "denoised": cond_den,
        "sigma": torch.tensor([0.5]),
        "cond_scale": 5.0,
        "model_options": {"transformer_options": {}},
        "input": x_lat,
        "cond": [],
        "uncond": [],
    })
    # Blocks 0, 1, 3 use orig (vv * 0.5 = 1.5x); ONLY block 2 (mid_idx = 4 // 2 = 2) uses identity-V (3.0x)!
    assert seen_block_outs[0][1] == pytest.approx(1.5, rel=1e-4)
    assert seen_block_outs[1][1] == pytest.approx(1.5 * 1.5, rel=1e-4)
    assert seen_block_outs[2][1] == pytest.approx(1.5 * 1.5 * 3.0, rel=1e-4)
    assert seen_block_outs[3][1] == pytest.approx(1.5 * 1.5 * 3.0 * 1.5, rel=1e-4)
    assert not torch.allclose(out, cond_den)

    # Cross-attention (L_q != L_k) must NOT be perturbed even inside gate
    q_ca = torch.ones((1, 2, 16, 8))
    k_ca = torch.ones((1, 2, 77, 8))
    v_ca = torch.ones((1, 2, 77, 8)) * 5.0
    sentinel = torch.zeros((1, 16, 16))
    res_ca = _identity_v_attention_override(
        lambda *a, **kw: sentinel,
        q_ca, k_ca, v_ca, 2,
        skip_reshape=True,
        transformer_options={"_ur_dit_pag_gate": [True]},
    )
    assert res_ca is sentinel


def test_cfg1_and_input_uncond_none_short_circuit():
    x = torch.randn((1, 4, 16, 16))
    cond_den = torch.randn((1, 4, 16, 16))
    cond_eps = x - cond_den
    dummy_uncond_den = torch.zeros_like(cond_den)
    dummy_uncond_eps = x - dummy_uncond_den

    for gmode in ("APG Only", "Spectral 3-Band CFG", "Standard Rescale CFG"):
        m = _MockPatcher()
        apply_rescale_cfg(m, enabled=True, multiplier=1.0, guidance_mode=gmode, apg_eta=0.2)
        fn = m.model_options["sampler_cfg_function"]

        # CFG == 1.0 returns exact cond residual without touching dummy uncond
        out_cfg1 = fn({
            "input": x, "cond": cond_eps, "uncond": dummy_uncond_eps,
            "cond_denoised": cond_den, "uncond_denoised": dummy_uncond_den,
            "cond_scale": 1.0, "sigma": torch.tensor([1.5]), "input_uncond": None,
        })
        assert torch.allclose(out_cfg1, cond_eps)

        # input_uncond is None even if cond_scale > 1.0 still short-circuits safely
        out_nou = fn({
            "input": x, "cond": cond_eps, "uncond": dummy_uncond_eps,
            "cond_denoised": cond_den, "uncond_denoised": dummy_uncond_den,
            "cond_scale": 5.0, "sigma": torch.tensor([1.5]), "input_uncond": None,
        })
        assert torch.allclose(out_nou, cond_eps)

    # PAG/SAG short-circuit at cond_scale=1.0 and SAG skips when uncond is None
    calls = {"n": 0}
    m_p = _MockPatcher()
    apply_pag_and_sag(m_p, pag_enabled=True, pag_scale=1.5, sag_enabled=True, sag_scale=0.5, is_unet=True)
    pfn = m_p.model_options["sampler_post_cfg_function"][0]
    out_p = pfn({
        "model": lambda *a, **k: calls.__setitem__("n", calls["n"] + 1) or x,
        "cond_denoised": cond_den, "uncond_denoised": dummy_uncond_den,
        "denoised": cond_den, "sigma": torch.tensor([2.5]),
        "cond_scale": 1.0, "model_options": {"transformer_options": {}},
        "input": x, "cond": [], "uncond": None,
    })
    assert calls["n"] == 0
    assert out_p is cond_den


def test_vpred_zsnr_step0_progress_detection():
    # V-Pred ZSNR s_max ~ 4518.76 with ddim_uniform starting at sigma[0] = 120.5 and AYS at 14.61
    for sig0 in (120.5, 14.614642):
        sigs = torch.linspace(sig0, 0.0, 21)
        t0 = estimate_step_progress_from_sigma(sig0, is_flow_matching=False, sample_sigmas=sigs, s_max=4518.76, s_min=0.029)
        assert t0 == pytest.approx(0.0, abs=1e-6), f"ZSNR full schedule sigma0={sig0} must start at t=0.0, got {t0}"

    # Real partial-denoise schedule (sigma[0] = 2.0 < 14.614642 * 0.78) starts > 0.4
    sigs_partial = torch.linspace(2.0, 0.0, 11)
    t_part = estimate_step_progress_from_sigma(2.0, is_flow_matching=False, sample_sigmas=sigs_partial, s_max=4518.76, s_min=0.029)
    assert t_part > 0.4


def test_dit_freeu_ideogram4_qwen_and_moss_spatial_fixes():
    # 1. Ideogram 4 pre-packed 128ch latents -> ph=pw=1 (gh=H, gw=W)
    class Ideogram4Transformer2DModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_size = 2
            self.ae_channels = 32
            self.layers = nn.ModuleList([self._make_blk() for _ in range(4)])

        def _make_blk(self):
            b = nn.Module()
            b.attention = nn.Identity()
            b.mlp = nn.Identity()
            return b

    dm_ideo = Ideogram4Transformer2DModel()
    m_ideo = _MockPatcher(dm=dm_ideo, ms=_MockModelSampling(1.0, 0.001))
    apply_dit_freeu(m_ideo, enabled=True, attn_boost=1.15, mlp_dampen=0.70, mlp_hf_boost=1.0, start_pct=0.0, end_pct=1.0, is_unet=False, is_flow_matching=True)
    wrapper = m_ideo.wrappers["diffusion_model"][0]

    x_ideo = torch.randn((1, 128, 8, 8))  # pre-packed: gh=8, gw=8 -> L_img = 64
    tok_ideo = torch.randn((1, 10 + 64, 16))  # [txt(10), img(64)]
    out_mlp_box = {}

    class _Exec:
        class_obj = dm_ideo
        def __call__(self, x, t, transformer_options=None):
            out_mlp_box["res"] = dm_ideo.layers[2].mlp(tok_ideo)
            return x

    wrapper(_Exec(), x_ideo, torch.tensor([0.5]), transformer_options={"sigmas": torch.tensor([0.5])})
    # Text prefix unchanged, image suffix filtered
    assert torch.allclose(out_mlp_box["res"][:, :10, :], tok_ideo[:, :10, :])
    assert not torch.allclose(out_mlp_box["res"][:, 10:, :], tok_ideo[:, 10:, :])

    # 2. Qwen-Image: dm.transformer_blocks + (img_attn, txt_attn) tuple output + img_mlp
    class QwenImageTransformer2DModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_size = 2
            self.transformer_blocks = nn.ModuleList([self._make_blk() for _ in range(4)])

        def _make_blk(self):
            b = nn.Module()
            b.attn = nn.Identity()
            b.img_mlp = nn.Identity()
            return b

    dm_qwen = QwenImageTransformer2DModel()
    m_qwen = _MockPatcher(dm=dm_qwen, ms=_MockModelSampling(1.0, 0.001))
    apply_dit_freeu(m_qwen, enabled=True, attn_boost=1.15, mlp_dampen=0.70, mlp_hf_boost=1.0, start_pct=0.0, end_pct=1.0, is_unet=False, is_flow_matching=True)
    w_qwen = m_qwen.wrappers["diffusion_model"][0]
    x_qwen = torch.randn((1, 16, 16, 16))  # patch=2 -> gh=8, gw=8 -> L_img=64
    img_t = torch.randn((1, 64, 16))
    txt_t = torch.randn((1, 20, 16))
    qwen_box = {}

    class _ExecQwen:
        class_obj = dm_qwen
        def __call__(self, x, t, transformer_options=None):
            qwen_box["attn"] = dm_qwen.transformer_blocks[2].attn((img_t, txt_t))
            qwen_box["mlp"] = dm_qwen.transformer_blocks[2].img_mlp(img_t)
            return x

    w_qwen(_ExecQwen(), x_qwen, torch.tensor([0.5]), transformer_options={"sigmas": torch.tensor([0.5])})
    assert isinstance(qwen_box["attn"], tuple) and len(qwen_box["attn"]) == 2
    assert not torch.allclose(qwen_box["attn"][0], img_t)
    assert torch.allclose(qwen_box["attn"][1], txt_t)
    assert not torch.allclose(qwen_box["mlp"], img_t)

    # 3. MOSS-Image: patch=1 and [img, txt] ordering (image FIRST!)
    class MOSSImage(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([self._make_blk() for _ in range(4)])

        def _make_blk(self):
            b = nn.Module()
            b.proj = nn.ModuleDict({"o": nn.Identity(), "ffn_down": nn.Identity()})
            return b

    dm_moss = MOSSImage()
    m_moss = _MockPatcher(dm=dm_moss, ms=_MockModelSampling(1.0, 0.001))
    apply_dit_freeu(m_moss, enabled=True, attn_boost=1.15, mlp_dampen=0.70, mlp_hf_boost=1.0, start_pct=0.0, end_pct=1.0, is_unet=False, is_flow_matching=True)
    w_moss = m_moss.wrappers["diffusion_model"][0]
    x_moss = torch.randn((1, 32, 8, 8))  # patch=1 -> L_img=64
    tok_moss = torch.randn((1, 64 + 12, 16))  # [img(64), txt(12)]
    moss_box = {}

    class _ExecMoss:
        class_obj = dm_moss
        def __call__(self, x, t, transformer_options=None):
            moss_box["o"] = dm_moss.layers[2].proj["o"](tok_moss)
            moss_box["ffn"] = dm_moss.layers[2].proj["ffn_down"](tok_moss)
            return x

    w_moss(_ExecMoss(), x_moss, torch.tensor([0.5]), transformer_options={"sigmas": torch.tensor([0.5])})
    # Image prefix modified, text suffix strictly untouched
    assert not torch.allclose(moss_box["o"][:, :64, :], tok_moss[:, :64, :])
    assert torch.allclose(moss_box["o"][:, 64:, :], tok_moss[:, 64:, :])
    assert not torch.allclose(moss_box["ffn"][:, :64, :], tok_moss[:, :64, :])
    assert torch.allclose(moss_box["ffn"][:, 64:, :], tok_moss[:, 64:, :])


def test_sigmas_weakkey_cache_and_unload_cleanup():
    assert isinstance(_SIGMAS_CPU_CACHE, weakref.WeakKeyDictionary)
    t_f16 = torch.linspace(10.0, 0.0, 11, dtype=torch.float16)
    to = {}
    c1 = _get_cached_sigmas_cpu(t_f16, transformer_options=to)
    c2 = _get_cached_sigmas_cpu(t_f16, transformer_options=to)
    assert c1 is c2
    assert "_ur_sigmas_cpu" in to
    del to, c1, c2, t_f16
    gc.collect()
    # Both cleanup callbacks registered with smart_loader_node
    assert clear_patcher_caches in _UNLOAD_CLEANUP_CALLBACKS
    assert clear_detail_daemon_caches in _UNLOAD_CLEANUP_CALLBACKS
    clear_patcher_caches()
    clear_detail_daemon_caches()
    assert len(_FOURIER_MASK_CACHE) == 0
    assert len(_FREQ_FILTER_CACHE) == 0
    assert len(_DEVICE_GEN_CACHE) == 0


def test_flow_matching_hf_noise_c_skip_and_edm_recalibration():
    # 1. CONST flow-matching (c_skip = 1.0): model_output == 0 -> denoised == x_used, so after
    # subtracting hf_delta * 1.0, output must equal exact original input_x (zero leaked FFT static!)
    x = torch.randn((2, 16, 16, 16))
    m_const = _MockPatcher(ms=_MockModelSampling(1.0, 0.001))
    apply_detail_daemon_model_patch(
        m_const, enabled=False, hf_noise_enabled=True, hf_noise_amount=0.35,
        start=0.0, end=1.0, is_flow_matching=True,
    )
    w_const = m_const.model_options["model_function_wrapper"]
    out_const = w_const(
        lambda x_in, t_in, **kw: x_in,  # CONST with zero velocity -> denoised = x_in
        {"input": x, "timestep": torch.tensor([0.5, 0.5]), "c": {"transformer_options": {}}},
    )
    assert torch.allclose(out_const, x, atol=1e-5)

    # 2. COSMOS_RFLOW (c_skip = 1 / (sigma + 1)): model_output == 0 -> denoised = x_in / (s + 1)
    m_cos = _MockPatcher(ms=_MockCosmosRFlowSampling(1.0, 0.001))
    apply_detail_daemon_model_patch(
        m_cos, enabled=False, hf_noise_enabled=True, hf_noise_amount=0.35,
        start=0.0, end=1.0, is_flow_matching=True,
    )
    w_cos = m_cos.model_options["model_function_wrapper"]
    s_cos = torch.tensor([0.5, 0.5])
    out_cos = w_cos(
        lambda x_in, t_in, **kw: x_in / (t_in.view(-1, 1, 1, 1) + 1.0),
        {"input": x, "timestep": s_cos, "c": {"transformer_options": {}}},
    )
    expected_cos = x / (s_cos.view(-1, 1, 1, 1) + 1.0)
    assert torch.allclose(out_cos, expected_cos, atol=1e-5)

    # 3. EDM with sigma_data=0.5 and '+' sign convention: exact recovery & reconstruction
    sd = 0.5
    m_edm = _MockPatcher(ms=_MockEDMSampling(80.0, 0.002, sigma_data=sd))
    apply_detail_daemon_model_patch(
        m_edm, enabled=True, amount=0.25, start=0.0, end=1.0, is_flow_matching=False,
    )
    w_edm = m_edm.model_options["model_function_wrapper"]
    const_f = torch.randn_like(x)

    def edm_apply(x_in, t_in, **kw):
        s = t_in.view(-1, 1, 1, 1)
        return x_in * (sd ** 2) / (s ** 2 + sd ** 2) + const_f * s * sd / torch.sqrt(s ** 2 + sd ** 2)

    s_true = torch.tensor([2.0, 2.0])
    out_edm = w_edm(edm_apply, {"input": x, "timestep": s_true, "c": {"transformer_options": {}}})
    expected_edm = edm_apply(x, s_true)
    assert torch.allclose(out_edm, expected_edm, atol=1e-4)


def test_tiled_rescale_no_leak_vpred_spectral_cur_mult_and_blur_clamp():
    x = torch.randn((1, 4, 16, 16))
    c_den = torch.randn((1, 4, 16, 16))
    u_den = torch.randn((1, 4, 16, 16))
    c_eps = x - c_den
    u_eps = x - u_den

    # 1. Tiled Rescale CFG must NOT leak fd_multiplier when reduced mode is Disabled
    m_tile = _MockPatcher()
    apply_rescale_cfg(
        m_tile,
        enabled=False, multiplier=0.0, guidance_mode="Disabled",
        full_denoise_overrides={"rescale_cfg_enabled": True, "guidance_mode": "Standard Rescale CFG", "rescale_cfg_multiplier": 0.75},
    )
    fn_tile = m_tile.model_options["sampler_cfg_function"]
    out_tile = fn_tile({
        "input": x, "cond": c_eps, "uncond": u_eps,
        "cond_denoised": c_den, "uncond_denoised": u_den,
        "cond_scale": 6.0, "sigma": torch.tensor([1.5]),
        "model_options": {"_ur_in_tiled_upscaler": True, "transformer_options": {}},
    })
    expected_raw = x - (u_den + 6.0 * (c_den - u_den))
    assert torch.allclose(out_tile, expected_raw, atol=1e-5)

    # 2. V-Pred Spectral honors cur_mult continuously (small mult -> approaches raw CFG, unlike hardcoded 0.65!)
    m_vp_small = _MockPatcher(ms=_MockVPredSampling())
    apply_rescale_cfg(
        m_vp_small, enabled=True, multiplier=0.0002, guidance_mode="Spectral 3-Band CFG",
        spectral_dc_scale=0.5, spectral_mid_scale=1.2,
    )
    fn_vp_small = m_vp_small.model_options["sampler_cfg_function"]
    out_vp_small = fn_vp_small({
        "input": x, "cond": c_eps, "uncond": u_eps,
        "cond_denoised": c_den, "uncond_denoised": u_den,
        "cond_scale": 6.0, "sigma": torch.tensor([2.0]),
        "model_options": {"transformer_options": {}},
    })
    m_vp_full = _MockPatcher(ms=_MockVPredSampling())
    apply_rescale_cfg(
        m_vp_full, enabled=True, multiplier=1.0, guidance_mode="Spectral 3-Band CFG",
        spectral_dc_scale=0.5, spectral_mid_scale=1.2,
    )
    out_vp_full = m_vp_full.model_options["sampler_cfg_function"]({
        "input": x, "cond": c_eps, "uncond": u_eps,
        "cond_denoised": c_den, "uncond_denoised": u_den,
        "cond_scale": 6.0, "sigma": torch.tensor([2.0]),
        "model_options": {"transformer_options": {}},
    })
    assert torch.allclose(out_vp_small, expected_raw, atol=1e-2)
    assert float((out_vp_small - expected_raw).abs().mean()) < 0.05 * float((out_vp_full - expected_raw).abs().mean())

    # 3. _gaussian_blur_2d handles tiny spatial dims without RuntimeError and preserves shape & DC
    for h, w in ((1, 1), (2, 3), (3, 1), (4, 4)):
        tiny = torch.ones((1, 4, h, w)) * 3.5
        blurred = _gaussian_blur_2d(tiny, sigma=2.8)
        assert blurred.shape == tiny.shape
        assert torch.allclose(blurred, tiny, atol=1e-5)


def test_base_params_snapshot_report_modify_sigmas_and_widget_defaults():
    # 1. modify_sigmas_tensor honors is_flow_matching and cfg_scale_override
    base_s = torch.linspace(1.0, 0.0, 11)
    mod_unet, _ = modify_sigmas_tensor(base_s, enabled=True, amount=0.2, start=0.0, end=1.0, is_flow_matching=False)
    mod_flow, _ = modify_sigmas_tensor(base_s, enabled=True, amount=0.2, start=0.0, end=1.0, is_flow_matching=True)
    mod_ovr, _ = modify_sigmas_tensor(base_s, enabled=True, amount=0.2, start=0.0, end=1.0, cfg_scale_override=6.0)
    assert not torch.allclose(mod_unet, mod_flow)
    assert float(mod_ovr[5]) < float(mod_unet[5]) < float(mod_flow[5])

    # 2. Ideogram 4 (0.28) and Krea 2 Turbo (0.25) dd_start preserved
    assert DIT_PRESETS["Ideogram 4 Base Default"]["values"]["dd_start"] == pytest.approx(0.28, abs=1e-4)
    assert DIT_PRESETS["Krea 2 Turbo Base Default"]["values"]["dd_start"] == pytest.approx(0.25, abs=1e-4)

    # 3. Bright & Airy honors pag_highpass_color_lock=False
    bright = apply_lighting_mode_override({"pag_highpass_color_lock": True}, "Bright & Airy (Fill Light)")
    assert bright["pag_highpass_color_lock"] is False

    # 4. HEALTH_REPORT & SIGMAS report base_params_snapshot (full-denoise) even under High tile protection
    m_sdxl = _MockPatcher()
    node = SDXLMegaEnhancerSimple()
    _, sig_high, _, rep_high = node.enhance_sdxl_simple(
        m_sdxl, preset="Realism - High", highres_bbox_reduction="High (Strong Tile Protection — Recommended)"
    )
    _, sig_none, _, rep_none = node.enhance_sdxl_simple(
        m_sdxl, preset="Realism - High", highres_bbox_reduction="None (Full Effect on Upscale)"
    )
    assert torch.allclose(sig_high, sig_none)
    assert "PAG" in rep_high

    # 5. Advanced widget defaults aligned with Base Default presets
    sdxl_req = SDXLMegaEnhancerAdvanced.INPUT_TYPES()["required"]
    assert sdxl_req["rescale_cfg_enabled"][1]["default"] is False
    assert sdxl_req["guidance_mode"][1]["default"] == "Disabled"
    assert sdxl_req["freeu_enabled"][1]["default"] is False
    assert sdxl_req["freeu_s2"][1]["default"] == pytest.approx(0.85, abs=1e-4)
    assert sdxl_req["attn_focus_enabled"][1]["default"] is False

    dit_req = DiTMegaEnhancerAdvanced.INPUT_TYPES()["required"]
    assert dit_req["rescale_cfg_enabled"][1]["default"] is False
    assert dit_req["guidance_mode"][1]["default"] == "Disabled"
    assert dit_req["pag_enabled"][1]["default"] is False
    assert dit_req["attn_focus_enabled"][1]["default"] is False

    # 6. Thread-safe _seeded_randn produces deterministic results across concurrent threads
    results = []
    def _worker():
        t = _seeded_randn((1, 4, 8, 8), torch.device("cpu"), 12345)
        results.append(t)
    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    for r in results[1:]:
        assert torch.allclose(results[0], r)
