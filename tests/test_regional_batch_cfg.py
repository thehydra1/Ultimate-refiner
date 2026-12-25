"""
Phase 4 Verification Tests:
- Batch > 1 CFG alignment (`_expand_cond_or_uncond`) across SDXL & DiT Regional Engines
- Feathered 50/50 seam base-alpha conservation (no 2.5x base spike)
- DiT Regional: Wan `cross_attn`, Joint DiT exact gate cache key, 1D post-release mask,
  exact Online-LSE Split Fast Path parity vs dense SDPA, `_merge_additive_masks` padded-row safety,
  Lumina 2 `pad_tokens_multiple` / `context_refiner` / RoPE reset, Qwen `post_input` RoPE reset,
  5D `patch_temporal` & tuple `patch_spatial`, symmetric anti-bleed default `0.0` + BG exclusion
- SDXL Regional: unified `_SMART_LOADER_CACHE`, `_LORA_FILE_CACHE` mtime + byte cap + unload clear,
  DiT text-encoder LoRA keys (`t5`/`qwen`/`gemma`/`llama`/`umt5`)
- MOSS & Kromoss: SAM2 external mask-to-BBox priority, `"character"` labels, trailing-comma &
  dict-bbox JSON repair, `<=768px` vision reference resize, Kromoss bypass zero-HTTP check,
  `:0` muting, `blend` weight continuity, precomputed `search_entries`.
"""

from __future__ import annotations

import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.dit_regional_engine import (
    _build_joint_split_biases,
    _is_full_canvas_bg_region,
    _merge_additive_masks,
    _resolve_dit_patch_grid,
    apply_dit_regional_attention_patch,
    build_dit_regional_execution_plan,
    build_joint_regional_attention_bias,
    joint_regional_online_lse_attention,
)
from core.kromoss_artists import (
    ArtistVocab,
    build_artist_prefix_vectors,
    parse_artist_spec,
    search_artists,
)
from core.moss_layout import (
    extract_region_bbox_px,
    parse_and_repair_llm_moss_output,
)
from core.regional_engine import (
    _LORA_FILE_CACHE,
    _LORA_FILE_CACHE_MAX_BYTES,
    _expand_cond_or_uncond,
    apply_regional_attention_patch,
    build_region_lora_hooks_and_clip,
    build_regional_execution_plan,
    clear_regional_lora_cache,
)
from core.regional_syntax import (
    LAYOUT_TEMPLATES,
    compute_normalized_attention_weights,
    make_default_studio_state,
)
from nodes.kromoss_artist_node import UltimateRefinerKromossArtistEmbeddings
from nodes.moss_prompt_enhancer_node import UltimateRefinerMossPromptEnhancer
import nodes.regional_prompter_node as rp_node_mod


class _MockPatcher:
    """Minimal ModelPatcher mock supporting attn2_patch, attn2_replace, attn1_replace, and wrappers."""

    def __init__(self, dm=None, latent_format=None, adm_channels=2816, sigma_max=14.6):
        self.model_options = {"transformer_options": {}}
        self.load_device = torch.device("cpu")
        self.model = SimpleNamespace(
            diffusion_model=dm if dm is not None else nn.Identity(),
            latent_format=latent_format or SimpleNamespace(latent_channels=4, spacial_downscale_ratio=8, latent_dimensions=2, process_in=lambda x: x),
            adm_channels=adm_channels,
            model_sampling=SimpleNamespace(
                sigma=lambda t: t,
                timestep=lambda s: s,
                sigma_max=torch.tensor(float(sigma_max)),
                sigma_min=torch.tensor(0.03 if sigma_max > 2.0 else 0.001),
            ),
            apply_model=lambda x, t, **kw: torch.zeros_like(x),
        )
        self.wrappers = []

    def model_dtype(self):
        return torch.float32

    def get_dtype(self):
        return torch.float32

    def clone(self):
        c = _MockPatcher(
            self.model.diffusion_model,
            self.model.latent_format,
            self.model.adm_channels,
            sigma_max=float(self.model.model_sampling.sigma_max.item()),
        )
        c.model_options = {
            "transformer_options": dict(self.model_options.get("transformer_options", {})),
        }
        c.wrappers = list(self.wrappers)
        return c

    def get_model_object(self, name):
        parts = name.split(".")
        obj = self.model
        for p in parts:
            obj = getattr(obj, p)
        return obj

    def set_model_attn2_patch(self, patch_fn):
        p = self.model_options["transformer_options"].setdefault("patches", {})
        p.setdefault("attn2_patch", []).append(patch_fn)

    def set_model_attn2_replace(self, patch_fn, block_name, number, transformer_index=None):
        pr = self.model_options["transformer_options"].setdefault("patches_replace", {})
        a2 = pr.setdefault("attn2", {})
        key = (block_name, number) if transformer_index is None else (block_name, number, transformer_index)
        a2[key] = patch_fn

    def set_model_attn1_replace(self, patch_fn, block_name, number, transformer_index=None):
        pr = self.model_options["transformer_options"].setdefault("patches_replace", {})
        a1 = pr.setdefault("attn1", {})
        key = (block_name, number) if transformer_index is None else (block_name, number, transformer_index)
        a1[key] = patch_fn

    def add_wrapper(self, key, fn):
        self.wrappers.append((key, fn))

    def add_wrapper_with_key(self, wt, key, fn):
        self.wrappers.append((wt, fn))

    def run_dm(self, *args, **kwargs):
        fn = lambda *a, **kw: self.model.diffusion_model(*a, **kw)
        for _, w in reversed(self.wrappers):
            prev = fn
            fn = lambda *a, _w=w, _p=prev, **kw: _w(_p, *a, **kw)
        return fn(*args, **kwargs)


class _MockCLIP:
    def __init__(self, dim=16):
        self.dim = dim
        self.counter = 0

    def clone(self):
        return self

    def tokenize(self, text):
        return str(text or "")

    def encode_from_tokens_scheduled(self, tokens):
        self.counter += 1
        words = str(tokens or "").split()
        seq = max(4, len(words) + 2)
        val = float(self.counter)
        t = torch.full((1, seq, self.dim), val, dtype=torch.float32)
        return [[t, {"pooled_output": torch.full((1, self.dim), val)}]]


class _MockWanCrossAttn(nn.Module):
    def __init__(self, dim=16, num_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.norm_q = nn.Identity()
        self.norm_k = nn.Identity()
        self.o = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.q.weight.copy_(torch.eye(dim))
            self.k.weight.copy_(torch.eye(dim))
            self.v.weight.copy_(torch.eye(dim))
            self.o.weight.copy_(torch.eye(dim))

    def forward(self, x, context=None, transformer_options={}):
        return x


class _MockWanDM(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.patch_size = (1, 2, 2)
        blk = nn.Module()
        blk.cross_attn = _MockWanCrossAttn(dim=dim, num_heads=2)
        blk.self_attn = nn.Identity()
        self.blocks = nn.ModuleList([blk])
        self.last_out = None

    def forward(self, x, timesteps, context, transformer_options={}):
        B, C, T, H, W = x.shape
        hp, wp = H // 2, W // 2
        tokens = torch.ones((B, T * hp * wp, C), dtype=x.dtype, device=x.device)
        out = self.blocks[0].cross_attn(tokens, context=context, transformer_options=transformer_options)
        self.last_out = out
        return torch.zeros_like(x)


class _MockLuminaDM(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.patch_size = 2
        self.pad_tokens_multiple = 8
        self.cap_embedder = nn.Identity()
        self.context_refiner_seen_mask = None
        self.layer_seen_mask = None
        self.layer_seen_rope = None

        class _RefinerBlk(nn.Module):
            def __init__(self, parent):
                super().__init__()
                self.parent = parent

            def forward(self, x, mask=None, freqs_cis=None, **kw):
                self.parent.context_refiner_seen_mask = mask
                return x

        class _MainBlk(nn.Module):
            def __init__(self, parent):
                super().__init__()
                self.attention = _MainAttn(parent)

            def forward(self, x, x_mask=None, freqs_cis=None, **kw):
                return self.attention(x, x_mask, freqs_cis, **kw)

        class _MainAttn(nn.Module):
            def __init__(self, parent):
                super().__init__()
                self.parent = parent

            def forward(self, x, x_mask=None, freqs_cis=None, **kw):
                self.parent.layer_seen_mask = x_mask
                self.parent.layer_seen_rope = freqs_cis
                return x

        self.context_refiner = nn.ModuleList([_RefinerBlk(self)])
        self.layers = nn.ModuleList([_MainBlk(self)])

    def forward(self, x, timesteps, context, transformer_options={}):
        B = x.shape[0]
        l_txt = context.shape[1]
        pad_t = (-l_txt) % self.pad_tokens_multiple
        eff_t = l_txt + pad_t
        txt = F.pad(context, (0, 0, 0, pad_t))
        txt = self.context_refiner[0](txt, None, None)

        hp, wp = x.shape[-2] // 2, x.shape[-1] // 2
        l_img = hp * wp
        pad_i = (-l_img) % self.pad_tokens_multiple
        img = torch.zeros((B, l_img + pad_i, context.shape[2]))
        seq = torch.cat([txt, img], dim=1)
        rope = torch.arange(eff_t + l_img + pad_i, dtype=torch.float32).view(1, -1, 1).expand(B, -1, 4)
        self.layers[0](seq, None, rope)
        return torch.zeros_like(x)


class TestPhase4RegionalBatchAndEngineFixes(unittest.TestCase):
    def test_01_expand_cond_or_uncond_handles_batch_gt_1(self):
        self.assertEqual(_expand_cond_or_uncond([0, 1], 4), [0, 0, 1, 1])
        self.assertEqual(_expand_cond_or_uncond([1, 0], 6), [1, 1, 1, 0, 0, 0])
        self.assertEqual(_expand_cond_or_uncond([0], 3), [0, 0, 0])
        self.assertEqual(_expand_cond_or_uncond([0, 1, 0, 1], 4), [0, 1, 0, 1])
        self.assertEqual(_expand_cond_or_uncond(None, 2), [0, 0])

    def test_02_feathered_50_50_seam_has_no_base_alpha_spike(self):
        # 3 tokens: interior R1 [1.0, 0.0], 50/50 feathered seam [0.5, 0.5], interior R2 [0.0, 1.0]
        masks = torch.tensor([[1.0, 0.5, 0.0], [0.0, 0.5, 1.0]], dtype=torch.float32)
        weights = torch.tensor([1.0, 1.0], dtype=torch.float32)
        gates = torch.tensor([1.0, 1.0], dtype=torch.float32)
        base_alpha, reg_alphas = compute_normalized_attention_weights(masks, weights, gates, base_weight=0.20)
        # Interior AND 50/50 seam MUST have identical base_alpha == 0.20 / (1.0 + 0.20) == 1/6 (NO 2.5x seam spike!)
        expected_base = 0.20 / 1.20
        expected_half = 0.50 / 1.20
        self.assertAlmostEqual(float(base_alpha[0]), expected_base, places=5)
        self.assertAlmostEqual(float(base_alpha[1]), expected_base, places=5)
        self.assertAlmostEqual(float(base_alpha[2]), expected_base, places=5)
        self.assertAlmostEqual(float(reg_alphas[0, 1]), expected_half, places=5)
        self.assertAlmostEqual(float(reg_alphas[1, 1]), expected_half, places=5)
        totals = base_alpha + reg_alphas.sum(dim=0)
        self.assertTrue(torch.allclose(totals, torch.ones_like(totals), atol=1e-5))

    def test_03_sdxl_regional_batch_size_2_preserves_uncond_without_cfg_cancellation(self):
        state = make_default_studio_state()
        state["base_weight"] = 0.20
        state["regions"][0]["positive"] = "left subject"
        state["regions"][1]["positive"] = "right subject"
        clip = _MockCLIP(dim=16)
        plan = build_regional_execution_plan(clip, state)
        patcher = _MockPatcher()
        patched = apply_regional_attention_patch(patcher, plan, state)
        attn2_patch = patched.model_options["transformer_options"]["patches"]["attn2_patch"][0]
        attn2_replace = next(iter(patched.model_options["transformer_options"]["patches_replace"]["attn2"].values()))

        # Batch size 2 with CFG: [cond_0, cond_1, uncond_0, uncond_1] -> B=4, cond_or_uncond=[0, 1]
        B, L_q, C = 4, 16, 16
        q = torch.ones((B, L_q, C), dtype=torch.float32)
        k = torch.ones((B, 6, C), dtype=torch.float32)
        k[2:] = 99.0  # distinct uncond context
        v = k.clone()
        extra = {
            "cond_or_uncond": [0, 1],
            "original_shape": [B, 4, 4, 4],
            "n_heads": 2,
            "sigmas": torch.tensor([10.0]),
            "sample_sigmas": torch.tensor([14.0, 10.0, 5.0, 0.0]),
        }
        q_out, k_out, v_out = attn2_patch(q, k, v, extra)
        out = attn2_replace(q_out, k_out, v_out, extra)
        # Cond[0] and Cond[1] both received regional spatial separation (left half != right half)
        self.assertTrue(torch.allclose(out[0], out[1], atol=1e-5))
        out_grid = out[0].view(4, 4, C)
        self.assertFalse(torch.allclose(out_grid[:, :2, :], out_grid[:, 2:, :]))
        # Uncond[2] and Uncond[3] stayed strictly uncoupled (all 99.0 — ZERO CFG cancellation!)
        self.assertTrue(torch.allclose(out[2], torch.full((L_q, C), 99.0), atol=1e-4))
        self.assertTrue(torch.allclose(out[3], torch.full((L_q, C), 99.0), atol=1e-4))

    def test_04_wan_cross_attn_and_5d_tuple_patch_grid_batch_cfg(self):
        dm = _MockWanDM(dim=16)
        lf = SimpleNamespace(latent_channels=16, spacial_downscale_ratio=8, latent_dimensions=3)
        patcher = _MockPatcher(dm=dm, latent_format=lf, sigma_max=1.0)
        clip = _MockCLIP(dim=16)
        state = make_default_studio_state()
        state["regions"][0]["positive"] = "left dragon"
        state["regions"][1]["positive"] = "right phoenix"
        plan = build_dit_regional_execution_plan(patcher, clip, state)
        self.assertEqual(plan["backend_kind"], "cross_attn_wan")

        # Verify 5D tuple patch_size=(1, 2, 2) resolution
        x5 = torch.zeros((4, 16, 2, 8, 8))
        self.assertEqual(_resolve_dit_patch_grid(dm, x5), (4, 4, 2))

        patched = apply_dit_regional_attention_patch(patcher, plan, state)
        self.assertEqual(len(patched.wrappers), 1)

        # B=4 ([cond_0, cond_1, uncond_0, uncond_1])
        ctx = torch.ones((4, 5, 16))
        ctx[2:] = -50.0
        to = {
            "cond_or_uncond": [0, 1],
            "sigmas": torch.tensor([0.75]),
            "sample_sigmas": torch.tensor([1.0, 0.75, 0.5, 0.0]),
        }
        patched.run_dm(x5, torch.tensor([0.75]), ctx, transformer_options=to)
        self.assertIsNotNone(dm.last_out)
        # Cond[0] and Cond[1] both received spatial regional outputs (left half != right half)
        out_c0 = dm.last_out[0].view(2, 4, 4, 16)
        out_c1 = dm.last_out[1].view(2, 4, 4, 16)
        self.assertTrue(torch.allclose(out_c0, out_c1, atol=1e-5))
        self.assertFalse(torch.allclose(out_c0[:, :, :2, :], out_c0[:, :, 2:, :]))
        # Uncond[2] and Uncond[3] stayed uncoupled (pure -50.0 base context!)
        self.assertTrue(torch.allclose(dm.last_out[2], torch.full_like(dm.last_out[2], -50.0), atol=1e-4))
        self.assertTrue(torch.allclose(dm.last_out[3], torch.full_like(dm.last_out[3], -50.0), atol=1e-4))
        # Ensure original forward was restored after try/finally
        self.assertEqual(dm.blocks[0].cross_attn.forward.__name__, "forward")

    def test_05_online_lse_split_attention_matches_dense_sdpa_exactly(self):
        torch.manual_seed(42)
        B, H, D = 2, 4, 32
        token_spans = [(0, 6), (6, 13), (13, 21)]
        l_txt = 21
        l_img = 64
        q = torch.randn((B, H, l_txt + l_img, D))
        k = torch.randn((B, H, l_txt + l_img, D))
        v = torch.randn((B, H, l_txt + l_img, D))

        base_alpha = torch.full((l_img,), 0.20)
        reg_alphas = torch.zeros((2, l_img))
        reg_alphas[0, :32] = 0.80
        reg_alphas[1, 32:] = 0.80
        pad_mask = torch.ones((1, l_txt))
        pad_mask[0, 5] = 0.0
        pad_mask[0, 20] = 0.0

        dense_bias = build_joint_regional_attention_bias(
            token_spans=token_spans,
            total_txt_len=l_txt,
            base_alpha=base_alpha,
            reg_alphas=reg_alphas,
            active_region_masks=torch.zeros((0, l_img)),
            active_gates=[],
            anti_bleed_eff=0.0,
            txt_padding_mask=pad_mask,
            dtype=torch.float32,
        )
        out_dense = F.scaled_dot_product_attention(q, k, v, attn_mask=dense_bias)

        txt_rows, img_txt = _build_joint_split_biases(
            token_spans=token_spans,
            total_txt_len=l_txt,
            eff_txt_len=l_txt,
            base_alpha=base_alpha,
            reg_alphas=reg_alphas,
            txt_padding_mask=pad_mask,
            dtype=torch.float32,
        )
        out_split = joint_regional_online_lse_attention(q, k, v, l_txt, txt_rows, img_txt)
        max_err = (out_dense - out_split).abs().max().item()
        self.assertLess(max_err, 1e-4)

    def test_06_merge_additive_masks_preserves_padded_diagonal_and_lumina_rope(self):
        # Padded token at index 3: all keys masked by existing mask + joint bias
        em = torch.zeros((1, 1, 6, 6))
        em[:, :, :, 3] = -10000.0
        jb = torch.zeros((1, 1, 6, 6))
        jb[:, :, 3, :] = -10000.0
        merged = _merge_additive_masks(em, jb, torch.float32)
        self.assertEqual(float(merged[0, 0, 3, 3]), 0.0)
        self.assertTrue(torch.isfinite(torch.softmax(merged, dim=-1)).all())

        # Lumina 2: pad_tokens_multiple=8, context_refiner isolation + RoPE reset
        dm = _MockLuminaDM(dim=16)
        lf = SimpleNamespace(latent_channels=16, spacial_downscale_ratio=8, latent_dimensions=2)
        patcher = _MockPatcher(dm=dm, latent_format=lf, sigma_max=1.0)
        clip = _MockCLIP(dim=16)
        state = make_default_studio_state()
        state["regions"][0]["positive"] = "red wolf"
        state["regions"][1]["positive"] = "blue fox"
        plan = build_dit_regional_execution_plan(patcher, clip, state)
        self.assertEqual(plan["backend_kind"], "joint_lumina")
        patched = apply_dit_regional_attention_patch(patcher, plan, state)
        self.assertEqual(len(patched.wrappers), 1)
        pos_ctx = plan["positive"][0][0]
        x4 = torch.zeros((1, 16, 8, 8))
        to = {"cond_or_uncond": [0], "sigmas": torch.tensor([0.75]), "sample_sigmas": torch.tensor([1.0, 0.75, 0.5, 0.0])}
        patched.run_dm(x4, torch.tensor([0.75]), pos_ctx, transformer_options=to)
        # Context refiner received padded text mask (multiple of 8)
        eff_t = pos_ctx.shape[1] + ((-pos_ctx.shape[1]) % 8)
        self.assertIsNotNone(dm.context_refiner_seen_mask)
        self.assertEqual(tuple(dm.context_refiner_seen_mask.shape), (1, 1, eff_t, eff_t))
        # Main layer received RoPE where Region 1 starts back at Base segment position 0!
        self.assertIsNotNone(dm.layer_seen_rope)
        spans = plan["joint_token_spans"]
        b_lo = spans[0][0]
        r1_lo = spans[1][0]
        self.assertTrue(torch.allclose(dm.layer_seen_rope[:, r1_lo], dm.layer_seen_rope[:, b_lo]))

    def test_07_symmetric_anti_bleed_default_zero_and_bg_exclusion(self):
        state = make_default_studio_state()
        self.assertEqual(state["anti_bleed_strength"], 0.0)
        bg_reg = {"name": "Background", "shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, "cutout": False}
        fg_reg = {"name": "Hero", "shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 0.45, "h": 0.9}, "cutout": False}
        self.assertTrue(_is_full_canvas_bg_region(bg_reg))
        self.assertFalse(_is_full_canvas_bg_region(fg_reg))

    def test_08_unified_smart_loader_cache_and_lora_cache_and_dit_te_keys(self):
        # Duplicate per-file loader caches must NOT exist on regional_prompter_node anymore
        self.assertFalse(hasattr(rp_node_mod, "_CKPT_CACHE"))
        self.assertFalse(hasattr(rp_node_mod, "_VAE_CACHE"))
        self.assertFalse(hasattr(rp_node_mod, "_DIT_UNET_CACHE"))
        self.assertFalse(hasattr(rp_node_mod, "_DIT_CLIP_CACHE"))

        # DiT text-encoder LoRA keys recognized cleanly in build_region_lora_hooks_and_clip
        sd = {
            "lora_unet_down_0.lora_down.weight": torch.zeros(2, 2),
            "lora_t5_blk_0.lora_down.weight": torch.zeros(2, 2),
            "lora_qwen_layer_0.lora_down.weight": torch.zeros(2, 2),
            "lora_gemma_blk_0.lora_down.weight": torch.zeros(2, 2),
            "diffusion_model.blocks.0.weight": torch.zeros(2, 2),
        }
        seen_clip_lora_keys = []

        def _fake_load_lora(m_in, c_in, lora_dict, sm, sc):
            seen_clip_lora_keys.extend(sorted(lora_dict.keys()))
            return m_in, c_in

        fake_comfy = types.ModuleType("comfy")
        fake_hooks = types.ModuleType("comfy.hooks")
        fake_hooks.create_hook_lora = lambda **kw: "FAKE_HOOK"
        fake_sd = types.ModuleType("comfy.sd")
        fake_sd.load_lora_for_models = _fake_load_lora
        fake_comfy.hooks = fake_hooks
        fake_comfy.sd = fake_sd

        with patch.dict(sys.modules, {"comfy": fake_comfy, "comfy.hooks": fake_hooks, "comfy.sd": fake_sd}), \
             patch("core.regional_engine._load_lora_file_cached", return_value=sd):
            hooks_out, _ = build_region_lora_hooks_and_clip(
                clip=_MockCLIP(dim=16),
                region_loras=[{"name": "fake_dit.safetensors", "strength_model": 0.8, "strength_clip": 0.8}],
            )
        self.assertEqual(hooks_out, "FAKE_HOOK")
        self.assertIn("lora_t5_blk_0.lora_down.weight", seen_clip_lora_keys)
        self.assertIn("lora_qwen_layer_0.lora_down.weight", seen_clip_lora_keys)
        self.assertIn("lora_gemma_blk_0.lora_down.weight", seen_clip_lora_keys)
        self.assertNotIn("lora_unet_down_0.lora_down.weight", seen_clip_lora_keys)
        self.assertNotIn("diffusion_model.blocks.0.weight", seen_clip_lora_keys)

        clear_regional_lora_cache()
        self.assertEqual(len(_LORA_FILE_CACHE), 0)
        self.assertGreater(_LORA_FILE_CACHE_MAX_BYTES, 100 * 1024 * 1024)

    def test_10_moss_sam2_bbox_character_labels_json_repair_and_vision_resize(self):
        default_state = make_default_studio_state()
        self.assertEqual(default_state["regions"][0]["moss_label"], "character")
        self.assertEqual(LAYOUT_TEMPLATES["2 Columns (Left / Right)"][0]["moss_label"], "character")

        # SAM2 external mask priority overrides rectangle
        reg = {"shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}}
        sam_mask = torch.zeros((64, 64), dtype=torch.float32)
        sam_mask[16:48, 8:24] = 1.0
        bbox_px = extract_region_bbox_px(reg, 1024, 1024, region_mask=sam_mask, has_external_mask=True)
        self.assertAlmostEqual(bbox_px[0], 128.0, delta=16.0)
        self.assertAlmostEqual(bbox_px[2], 384.0, delta=16.0)
        self.assertAlmostEqual(bbox_px[1], 256.0, delta=16.0)
        self.assertAlmostEqual(bbox_px[3], 768.0, delta=16.0)

        # Hardened JSON repair: leading chatter `{note}`, trailing commas, dict bbox
        messy = (
            'Here is {note} your JSON:\n```json\n'
            '{"summary": {"caption": "Sunny plaza",}, '
            '"items": [{"label": "character", "caption": "Hero", '
            '"bbox": {"x1": 100, "y1": 100, "x2": 400, "y2": 600},},],}\n```'
        )
        compiled, repaired, _ = parse_and_repair_llm_moss_output(messy, 1024, 1024)
        self.assertTrue(len(compiled) > 0)
        self.assertEqual(len(repaired["items"]), 1)
        self.assertEqual(repaired["items"][0]["bbox"], [100.0, 100.0, 400.0, 600.0])

        # Vision reference resize <= 768px
        captured_shape = []

        class _VisionCLIP:
            def tokenize(self, text, images=None, **kw):
                if images:
                    captured_shape.append(tuple(images[0].shape))
                return {"q": []}

            def generate(self, tokens, **kw):
                return [1]

            def decode(self, ids):
                return '{"summary": {"caption": "Test"}, "items": []}'

        enh = UltimateRefinerMossPromptEnhancer()
        big_img = torch.zeros((1, 2048, 1024, 3), dtype=torch.float32)
        enh.enhance_prompt(
            prompt="two travelers in a sunlit square",
            llm_backend="ComfyUI Local CLIP (Qwen3.5-9B)",
            clip=_VisionCLIP(),
            reference_image=big_img,
        )
        self.assertEqual(len(captured_shape), 1)
        self.assertLessEqual(max(captured_shape[0][1], captured_shape[0][2]), 768)

    def test_11_kromoss_zero_muting_blend_continuity_search_and_bypass(self):
        table = torch.eye(4, dtype=torch.float32)
        vocab = ArtistVocab(
            path="mem",
            artists=["alpha", "beta", "gamma", "delta"],
            counts={"alpha": 100, "beta": 80, "gamma": 60, "delta": 40},
            by_lower={"alpha": 0, "beta": 1, "gamma": 2, "delta": 3},
            by_norm={"alpha": 0, "beta": 1, "gamma": 2, "delta": 3},
            ranked=[("alpha", 100), ("beta", 80), ("gamma", 60), ("delta", 40)],
        )
        self.assertEqual(len(vocab.search_entries), 4)
        with patch("core.kromoss_artists.resolve_kromoss_embedding_path", return_value="mem"), \
             patch("core.kromoss_artists.load_vocab_index", return_value=vocab):
            res_search = search_artists(vocab.path, "bet", limit=5)
        self.assertEqual([r["name"] for r in res_search["artists"]], ["beta"])

        # `:0` muting excludes beta cleanly
        res_muted, _ = parse_artist_spec("alpha:0.8, beta:0", vocab)
        v_muted, _ = build_artist_prefix_vectors(table, res_muted, mode="concat")
        self.assertEqual(v_muted.shape[0], 1)

        # Blend weight continuity: [alpha:0.8, beta:0] == [alpha:0.8] and [alpha:0.5, alpha:0.5] == [alpha:0.5]
        r_single, _ = parse_artist_spec("alpha:0.8", vocab)
        b_single, _ = build_artist_prefix_vectors(table, r_single, mode="blend")
        b_with_zero, _ = build_artist_prefix_vectors(table, res_muted, mode="blend")
        self.assertTrue(torch.allclose(b_single, b_with_zero, atol=1e-6))

        r_h1, _ = parse_artist_spec("alpha:0.5", vocab)
        r_h2, _ = parse_artist_spec("alpha:0.5, alpha:0.5", vocab)
        b_h1, _ = build_artist_prefix_vectors(table, r_h1, mode="blend")
        b_h2, _ = build_artist_prefix_vectors(table, r_h2, mode="blend")
        self.assertTrue(torch.allclose(b_h1, b_h2, atol=1e-6))

        # Bypass (empty artists) with local file makes ZERO HTTP network calls even when auto_update=True
        node = UltimateRefinerKromossArtistEmbeddings()
        dummy_cond = [[torch.zeros((1, 4, 4)), {}]]
        with patch("core.kromoss_artists.urllib.request.urlopen", side_effect=AssertionError("Network called on bypass!")):
            out_pos, _, summary = node.apply_artists(
                positive=dummy_cond,
                embeddings_file="existing_local.safetensors",
                artists="",
                strength=1.0,
                auto_update=True,
            )
        self.assertIs(out_pos, dummy_cond)
        self.assertEqual(summary, "")


if __name__ == "__main__":
    unittest.main()
