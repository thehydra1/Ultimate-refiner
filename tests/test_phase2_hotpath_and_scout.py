"""
Phase 2 Unit Tests — Hot-Path GPU Syncs, torch.compile Persistent Hooks, & rfftn.
"""

import types
import torch
import torch.nn as nn
import pytest

from core.patchers import (
    _fourier_filter,
    _filter_dit_mlp_tokens,
    apply_attention_focus,
    apply_dit_freeu,
    apply_split_brain_timestep,
)
from core.detail_daemon import (
    _FREQ_FILTER_CACHE,
    _high_pass_fourier_noise,
    _band_pass_fourier_noise,
    _spectral_pink_noise,
)


class _MockMS:
    def __init__(self, s_max=14.614642, s_min=0.0291675, multiplier=None):
        self.sigma_max = torch.tensor(s_max)
        self.sigma_min = torch.tensor(s_min)
        if multiplier is not None:
            self.multiplier = multiplier


class _MockPatcher:
    def __init__(self, dm=None, ms=None):
        self.model = types.SimpleNamespace(diffusion_model=dm, model_sampling=ms or _MockMS(), model_config=None)
        self.model_options = {"transformer_options": {}}
        self.wrappers = {}
        self.attn1_patches = []

    def clone(self):
        c = _MockPatcher(self.model.diffusion_model, self.model.model_sampling)
        c.model_options = dict(self.model_options)
        return c

    def get_model_object(self, name):
        if name == "model_sampling":
            return self.model.model_sampling
        if name == "diffusion_model":
            return self.model.diffusion_model
        return None

    def set_model_attn1_patch(self, fn):
        self.attn1_patches.append(fn)

    def add_wrapper(self, key, fn):
        self.wrappers.setdefault(key, []).append(fn)


def test_persistent_outer_sample_hooks_dit_freeu_and_split_brain():
    # 1. DiT FreeU: hooks registered ONCE across 6 steps inside outer_sample, then removed cleanly!
    reg_counts = {"dit_freeu": 0}

    class _TrackedIdentity(nn.Identity):
        def register_forward_hook(self, hook, *args, **kwargs):
            reg_counts["dit_freeu"] += 1
            return super().register_forward_hook(hook, *args, **kwargs)

    class _FakeDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_size = 2
            self.blocks = nn.ModuleList()
            for _ in range(4):
                b = nn.Module()
                b.self_attn = _TrackedIdentity()
                b.mlp = _TrackedIdentity()
                self.blocks.append(b)

    dm = _FakeDiT()
    m = _MockPatcher(dm=dm, ms=_MockMS(1.0, 0.001))
    apply_dit_freeu(m, enabled=True, attn_boost=1.10, mlp_dampen=0.80, mlp_hf_boost=1.05, start_pct=0.2, end_pct=0.8, is_unet=False, is_flow_matching=True)

    outer_fn = m.wrappers["outer_sample"][0]
    dm_fn = m.wrappers["diffusion_model"][0]

    class _StepExec:
        class_obj = dm
        def __call__(self, x, t, transformer_options=None):
            tok = torch.randn((1, 64, 8))
            for b in dm.blocks:
                tok = b.self_attn(tok)
                tok = b.mlp(tok)
            return x

    def _run_6_steps():
        x = torch.randn((1, 16, 16, 16))
        sigs = torch.linspace(1.0, 0.0, 7)
        for i in range(6):
            dm_fn(_StepExec(), x, sigs[i:i+1], transformer_options={"sigmas": sigs[i:i+1], "sample_sigmas": sigs})
        return x

    outer_fn(_run_6_steps)
    # 2 target blocks * 2 hooks (attn + mlp) = 4 registrations TOTAL across all 6 steps (not 24!)
    assert reg_counts["dit_freeu"] == 4
    for mod in dm.modules():
        assert len(mod._forward_hooks) == 0

    # 2. Split-Brain UNet: hooks registered ONCE across 6 steps, AND time_embed batched 3-into-1 (1 call/active step!)
    sb_reg = {"hooks": 0, "time_embed_calls": 0, "time_embed_batch_sizes": []}

    class _TrackedResBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb_layers = nn.Linear(8, 8)
            self.skip_t_emb = False

        def register_forward_pre_hook(self, hook, *args, **kwargs):
            sb_reg["hooks"] += 1
            return super().register_forward_pre_hook(hook, *args, **kwargs)

        def forward(self, h, emb):
            return h + emb.mean()

    class _TrackedUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.model_channels = 8
            self.lin = nn.Linear(8, 8)
            self.input_blocks = nn.ModuleList([nn.Sequential(_TrackedResBlock()) for _ in range(3)])
            self.output_blocks = nn.ModuleList([nn.Sequential(_TrackedResBlock()) for _ in range(3)])

        def time_embed(self, t_emb):
            sb_reg["time_embed_calls"] += 1
            sb_reg["time_embed_batch_sizes"].append(int(t_emb.shape[0]))
            return self.lin(t_emb)

    unet = _TrackedUNet()
    m_sb = _MockPatcher(dm=unet, ms=_MockMS(14.61, 0.03))
    apply_split_brain_timestep(m_sb, enabled=True, tilt=0.14, start_pct=0.2, end_pct=0.8, is_unet=True, is_flow_matching=False)
    sb_outer = m_sb.wrappers["outer_sample"][0]
    sb_dm = m_sb.wrappers["diffusion_model"][0]

    class _UnetExec:
        class_obj = unet
        def __call__(self, x, t, transformer_options=None):
            emb = torch.zeros((x.shape[0], 8))
            h = x
            for blk in unet.input_blocks:
                for sub in blk:
                    h = sub(h, emb)
            for blk in unet.output_blocks:
                for sub in blk:
                    h = sub(h, emb)
            return h

    def _run_unet_6_steps():
        x = torch.randn((2, 4, 8, 8))
        sigs = torch.linspace(14.0, 0.0, 7)
        for i in range(6):
            sb_dm(_UnetExec(), x, torch.full((2,), 500.0), transformer_options={"sigmas": sigs[i:i+1], "sample_sigmas": sigs})
        return x

    sb_outer(_run_unet_6_steps)
    # Hooks registered ONCE (6 resblocks total, NOT 6*active_steps!)
    assert sb_reg["hooks"] == 6
    # Each active step makes ONE batched time_embed call of size 3 * B = 6 (NOT 3 separate calls of size 2!)
    assert sb_reg["time_embed_calls"] >= 2
    assert all(bs == 6 for bs in sb_reg["time_embed_batch_sizes"])
    for mod in unet.modules():
        assert len(mod._forward_pre_hooks) == 0


def test_attention_focus_skips_qk_rmsnorm_and_fused_dits_and_avoids_v_copy():
    # 1. Cosmos/Anima QK-RMSNorm DiT skipped (0 hooks)
    class MiniTrainDIT(nn.Module):
        pass
    m_anima = _MockPatcher(dm=MiniTrainDIT(), ms=_MockMS(1.0, 0.001))
    apply_attention_focus(m_anima, enabled=True, scale=1.15, is_flow_matching=True)
    assert len(m_anima.attn1_patches) == 0

    # 2. QwenImage21 fused prefix_cache DiT skipped (0 hooks)
    class QwenImage21Transformer2DModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.prefix_cache = None
    m_q21 = _MockPatcher(dm=QwenImage21Transformer2DModel(), ms=_MockMS(1.0, 0.001))
    apply_attention_focus(m_q21, enabled=True, scale=1.15, is_flow_matching=True)
    assert len(m_q21.attn1_patches) == 0

    # 3. Flux double_blocks DiT skipped (0 hooks)
    class Flux(nn.Module):
        def __init__(self):
            super().__init__()
            self.double_blocks = nn.ModuleList([nn.Identity()])
    m_flux = _MockPatcher(dm=Flux(), ms=_MockMS(1.0, 0.001))
    apply_attention_focus(m_flux, enabled=True, scale=1.15, is_flow_matching=True)
    assert len(m_flux.attn1_patches) == 0

    # 4. SDXL UNet attaches hook, caches step info across 70 calls, and does NOT copy value_attn1
    m_sdxl = _MockPatcher(dm=nn.Identity(), ms=_MockMS(14.61, 0.03))
    apply_attention_focus(m_sdxl, enabled=True, scale=1.15, start_pct=0.0, end_pct=1.0, is_flow_matching=False)
    assert len(m_sdxl.attn1_patches) == 1
    patch = m_sdxl.attn1_patches[0]
    q = torch.ones((1, 16, 32))
    v = torch.ones((1, 16, 32))[:, ::2, :]  # non-contiguous view to verify zero .contiguous() copy
    assert not v.is_contiguous()
    sig = torch.tensor([2.5])
    sigs = torch.linspace(14.61, 0.0, 21)
    for _ in range(70):
        # Pass fresh dict copy each call (matching ComfyUI BasicTransformerBlock)
        q_out, k_out, v_out = patch(q, q, v, {"sigmas": sig, "sample_sigmas": sigs})
        assert v_out is v


def test_rfftn_symmetry_dc_and_2gemm_dit_mlp_equivalence():
    # 1. _fourier_filter Hermitian symmetry & DC preservation on even and odd dims
    torch.manual_seed(7)
    for h, w in ((16, 16), (15, 21), (12, 20)):
        x = torch.randn((2, 4, h, w))
        y_dc = _fourier_filter(x, threshold=1, scale=0.5, preserve_dc=True)
        assert y_dc.shape == x.shape
        assert torch.allclose(y_dc.mean(dim=(-2, -1)), x.mean(dim=(-2, -1)), atol=1e-5)
        # Flip symmetry: filter(flip(x)) == flip(filter(x)) (fails with asymmetric fftn slices!)
        y_flip1 = _fourier_filter(torch.flip(x, dims=(-2, -1)), threshold=1, scale=0.5, preserve_dc=True)
        y_flip2 = torch.flip(y_dc, dims=(-2, -1))
        assert torch.allclose(y_flip1, y_flip2, atol=1e-5)

    # 2. _filter_dit_mlp_tokens (2 GEMMs) matches exact 2D fft2 for BOTH mlp_dampen & mlp_hf_boost
    gh, gw, D = 10, 12, 8
    tok = torch.randn((2, gh * gw, D))
    for preserve_dc in (True, False):
        out = _filter_dit_mlp_tokens(tok, gh, gw, mlp_dampen=0.72, mlp_hf_boost=1.18, threshold=1, preserve_dc=preserve_dc)
        img = tok.view(2, gh, gw, D).permute(0, 3, 1, 2)
        freq = torch.fft.fft2(img, dim=(-2, -1))
        mask = torch.full((1, 1, gh, gw), 1.18)  # high-band gets mlp_hf_boost
        for ky in (-1, 0, 1):
            for kx in (-1, 0, 1):
                mask[..., ky % gh, kx % gw] = 0.72  # low-band gets mlp_dampen
        if preserve_dc:
            mask[..., 0, 0] = 1.0
        exp = torch.fft.ifft2(freq * mask, dim=(-2, -1)).real.permute(0, 2, 3, 1).reshape(2, gh * gw, D)
        assert torch.allclose(out, exp, atol=1e-4)

    # 3. rfftn noise helpers + cached bp_env
    x4 = torch.randn((2, 4, 24, 32))
    assert _high_pass_fourier_noise(x4, 1, 0.5).shape == x4.shape
    assert _band_pass_fourier_noise(x4, 1, 0.1).shape == x4.shape
    assert _spectral_pink_noise(x4, 1, 0.1).shape == x4.shape
    assert any(k[1] == "bp_env" for k in _FREQ_FILTER_CACHE.keys())

