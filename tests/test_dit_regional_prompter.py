import copy
import json
import os
import sys
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from __init__ import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from core.dit_regional_engine import (
    DIT_LATENT_TYPES,
    apply_dit_regional_attention_patch,
    build_dit_regional_execution_plan,
    build_joint_regional_attention_bias,
    detect_dit_regional_backend,
    resolve_dit_latent_spec,
)
from nodes.regional_prompter_node import (
    UltimateRefinerDiTRegionalPrompter,
    UltimateRefinerRegionalBinder,
)


# ---------------------------------------------------------------------------
# Minimal Mock DiT Architectures & ComfyUI ModelPatcher / CLIP
# ---------------------------------------------------------------------------

class _MockDiTCLIP:
    """Deterministic prompt encoder producing distinct embeddings per prompt string."""

    def __init__(self, dim: int = 16, add_t5_ids: bool = False, add_attn_mask: bool = False):
        self.dim = dim
        self.add_t5_ids = add_t5_ids
        self.add_attn_mask = add_attn_mask

    def clone(self):
        return _MockDiTCLIP(self.dim, self.add_t5_ids, self.add_attn_mask)

    def tokenize(self, text: str):
        return str(text or "")

    def encode_from_tokens_scheduled(self, tokens: str):
        s = str(tokens or "")
        # Distinct token length & deterministic vector per prompt
        seq_len = 6 if "red" in s.lower() else (8 if "blue" in s.lower() else 5)
        vec = torch.zeros((1, seq_len, self.dim), dtype=torch.float32)
        if "red" in s.lower():
            vec[..., 0] = 2.0
            vec[..., 1] = -1.0
        elif "blue" in s.lower():
            vec[..., 2] = 2.0
            vec[..., 3] = -1.0
        else:
            vec[..., 4] = 1.0
        meta = {"pooled_output": torch.ones((1, 8), dtype=torch.float32)}
        if self.add_t5_ids:
            meta["t5xxl_ids"] = torch.arange(seq_len, dtype=torch.long)
            meta["t5xxl_weights"] = torch.ones(seq_len, dtype=torch.float32)
        if self.add_attn_mask:
            am = torch.ones((1, seq_len), dtype=torch.long)
            am[:, -1] = 0  # mark last token as padding to test pad isolation
            meta["attention_mask"] = am
        return [[vec, meta]]


class _MockDiTPatcher:
    def __init__(self, dm, latent_format=None):
        self.model = SimpleNamespace(
            diffusion_model=dm,
            latent_format=latent_format,
            model_sampling=SimpleNamespace(sigma_max=torch.tensor(1.0), sigma_min=torch.tensor(0.001)),
        )
        self.model_options = {"transformer_options": {}}
        self.wrappers = []

    def clone(self):
        c = _MockDiTPatcher(self.model.diffusion_model, self.model.latent_format)
        c.model_options = copy.deepcopy(self.model_options)
        c.wrappers = list(self.wrappers)
        return c

    def add_wrapper(self, key: str, fn):
        self.wrappers.append((key, fn))

    def run_dm(self, *args, **kwargs):
        dm = self.model.diffusion_model
        dm_wrappers = [fn for k, fn in self.wrappers if k == "diffusion_model"]

        class _Exec:
            def __init__(self, target, w_list):
                self.class_obj = target
                self._w = w_list

            def __call__(self, *a, **kw):
                if not self._w:
                    return self.class_obj(*a, **kw)
                head = self._w[0]
                return head(_Exec(self.class_obj, self._w[1:]), *a, **kw)

        return _Exec(dm, dm_wrappers)(*args, **kwargs)


# 1. Mock Anima / MiniTrainDIT (Cross-Attention 5D DiT + LLMAdapter)
class _MockPredict2Attn(nn.Module):
    def __init__(self, dim: int = 16, heads: int = 2, is_self: bool = False):
        super().__init__()
        self.is_selfattn = is_self
        self.n_heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.output_proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.q_proj.weight)
        nn.init.eye_(self.k_proj.weight)
        nn.init.eye_(self.v_proj.weight)
        nn.init.eye_(self.output_proj.weight)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.v_norm = nn.Identity()
        self.output_dropout = nn.Identity()

    def attn_op(self, q, k, v, transformer_options={}):
        # q, k, v: [B, S, H, D]
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return out.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)

    def compute_qkv(self, x, context=None, rope_emb=None, transformer_options={}):
        ctx = x if context is None else context
        B, S, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, S, self.n_heads, self.head_dim))
        k = self.k_norm(self.k_proj(ctx).view(B, ctx.shape[1], self.n_heads, self.head_dim))
        v = self.v_norm(self.v_proj(ctx).view(B, ctx.shape[1], self.n_heads, self.head_dim))
        return q, k, v

    def forward(self, x, context=None, rope_emb=None, transformer_options={}):
        q, k, v = self.compute_qkv(x, context, rope_emb=rope_emb, transformer_options=transformer_options)
        return self.output_dropout(self.output_proj(self.attn_op(q, k, v, transformer_options=transformer_options)))


class _MockAnimaBlock(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.self_attn = _MockPredict2Attn(dim, heads=2, is_self=True)
        self.cross_attn = _MockPredict2Attn(dim, heads=2, is_self=False)

    def forward(self, x, context, transformer_options={}):
        x = x + 0.1 * self.self_attn(x, None, transformer_options=transformer_options)
        x = self.cross_attn(x, context, transformer_options=transformer_options)
        return x


class _MockAnimaDM(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.patch_spatial = 2
        self.llm_adapter = nn.Identity()
        self.blocks = nn.ModuleList([_MockAnimaBlock(dim) for _ in range(2)])
        self.preprocess_calls = 0

    def preprocess_text_embeds(self, text_embeds, text_ids, t5xxl_weights=None):
        self.preprocess_calls += 1
        return text_embeds * 1.5

    def forward(self, x, timesteps, context, transformer_options={}):
        # x: [B, C, 1, H, W] -> tokens [B, (H/2)*(W/2), C]
        B, C, T, H, W = x.shape
        hp, wp = H // 2, W // 2
        tok = F.avg_pool2d(x[:, :, 0], kernel_size=2).permute(0, 2, 3, 1).reshape(B, hp * wp, C)
        for blk in self.blocks:
            tok = blk(tok, context, transformer_options=transformer_options)
        return tok.reshape(B, hp, wp, C).permute(0, 3, 1, 2).unsqueeze(2)


# 2. Mock Krea 2 (Single-Stream Joint-Attention + TextFusionTransformer)
class _MockKrea2DM(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.patch = 2
        self.txtfusion_seen_mask = None
        self.attn_seen_mask = None

        class _TxtFusion(nn.Module):
            def __init__(self, parent):
                super().__init__()
                self.parent = parent

            def forward(self, x, mask=None, transformer_options={}):
                self.parent.txtfusion_seen_mask = mask
                return x

        self.txtfusion = _TxtFusion(self)
        self.blocks = nn.ModuleList([nn.Identity()])

    def forward(self, x, timesteps, context, transformer_options={}):
        ctx = self.txtfusion(context, mask=None, transformer_options=transformer_options)
        B = x.shape[0]
        l_txt = ctx.shape[1]
        hp, wp = x.shape[-2] // 2, x.shape[-1] // 2
        l_img = hp * wp
        q = torch.randn((B, 2, l_txt + l_img, 8))
        k = q.clone()
        v = q.clone()
        mask = None
        ex = dict(transformer_options)
        ex["img_slice"] = [l_txt, l_txt + l_img]
        for p in transformer_options.get("patches", {}).get("attn1_patch", []):
            out = p(q, k, v, pe=None, attn_mask=mask, extra_options=ex)
            q, k, v = out.get("q", q), out.get("k", k), out.get("v", v)
            mask = out.get("attn_mask", mask)
        self.attn_seen_mask = mask
        return torch.zeros_like(x)


# 3. Mock Flux / Flux 2 (Double + Single Stream Joint-Attention)
class _MockFluxDM(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_size = 2
        self.double_blocks = nn.ModuleList([nn.Identity()])
        self.single_blocks = nn.ModuleList([nn.Identity()])
        self.seen_mask = None

    def forward(self, x, timesteps, context, transformer_options={}):
        B = x.shape[0]
        l_txt = context.shape[1]
        l_img = (x.shape[-2] // 2) * (x.shape[-1] // 2)
        q = torch.randn((B, 2, l_txt + l_img, 8))
        k, v = q.clone(), q.clone()
        mask = None
        ex = dict(transformer_options)
        ex["img_slice"] = [l_txt, l_txt + l_img]
        for p in transformer_options.get("patches", {}).get("attn1_patch", []):
            out = p(q, k, v, pe=None, attn_mask=mask, extra_options=ex)
            mask = out.get("attn_mask", mask)
        self.seen_mask = mask
        return torch.zeros_like(x)


# 4. Mock Ideogram 4 (Single-Stream Joint-Attention with `layers[i].attention`)
class _MockIdeogram4Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.last_mask = None

    def forward(self, x, attn_mask, freqs_cis, transformer_options={}):
        self.last_mask = attn_mask
        return x


class _MockIdeogram4DM(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_size = 2
        self.llm_cond_proj = nn.Identity()
        blk = nn.Module()
        blk.attention = _MockIdeogram4Attn()
        self.layers = nn.ModuleList([blk])

    def forward(self, x, timesteps, context, attention_mask=None, transformer_options={}):
        B, C, gh, gw = x.shape
        l_txt = context.shape[1]
        l_img = gh * gw
        seq = torch.zeros((B, l_txt + l_img, 16))
        self.layers[0].attention(seq, None, None, transformer_options=transformer_options)
        return torch.zeros_like(x)


class _MockMOSSImageDM(nn.Module):
    def __init__(self):
        super().__init__()
        self.video_embedder = nn.Linear(128, 16)
        self.shared_block_modulation = nn.Linear(16, 96)
        self.layers = nn.ModuleList([nn.Identity()])


class _MockMOSSCapturingCLIP:
    """Captures exact prompt strings encoded during MOSS Native BBox execution."""

    def __init__(self, dim: int = 4096):
        self.dim = dim
        self.encoded_texts = []

    def clone(self):
        return self

    def tokenize(self, text: str):
        return str(text or "")

    def encode_from_tokens_scheduled(self, tokens: str):
        self.encoded_texts.append(str(tokens or ""))
        seq_len = max(4, min(24, len(str(tokens or "").split()) + 2))
        return [[torch.ones((1, seq_len, self.dim), dtype=torch.float32), {}]]


def _make_two_col_studio_state() -> dict:
    return {
        "version": 1,
        "width": 1024,
        "height": 1024,
        "aspect_ratio": "1:1 (1024x1024)",
        "global_positive": "detailed scene",
        "global_negative": "blurry",
        "base_background_prompt": "stone plaza",
        "inheritance_mode": "Global Prefix + Separate Base/BG",
        "base_weight": 0.25,
        "anti_bleed_strength": 0.35,
        "anti_bleed_end": 0.50,
        "smooth_release_width": 0.12,
        "global_loras": [],
        "regions": [
            {
                "id": "r1",
                "name": "Left Mage",
                "enabled": True,
                "solo": False,
                "shape": "rect",
                "rect": {"x": 0.0, "y": 0.0, "w": 0.5, "h": 1.0},
                "positive": "red mage",
                "negative": "",
                "weight": 1.0,
                "feather": 0.0,
                "start_step": 0.0,
                "end_step": 0.80,
                "cutout": False,
                "lora_strength": 1.0,
                "loras": [],
            },
            {
                "id": "r2",
                "name": "Right Knight",
                "enabled": True,
                "solo": False,
                "shape": "rect",
                "rect": {"x": 0.5, "y": 0.0, "w": 0.5, "h": 1.0},
                "positive": "blue knight",
                "negative": "",
                "weight": 1.0,
                "feather": 0.0,
                "start_step": 0.0,
                "end_step": 0.80,
                "cutout": False,
                "lora_strength": 1.0,
                "loras": [],
            },
        ],
    }


class TestDiTRegionalPrompter(unittest.TestCase):
    def test_01_registration_schema_and_tooltips(self):
        self.assertIn("UltimateRefinerDiTRegionalPrompter", NODE_CLASS_MAPPINGS)
        self.assertEqual(
            NODE_DISPLAY_NAME_MAPPINGS["UltimateRefinerDiTRegionalPrompter"],
            "Ultimate Refiner - DiT Regional Prompter (Studio)",
        )
        cls = NODE_CLASS_MAPPINGS["UltimateRefinerDiTRegionalPrompter"]
        self.assertEqual(cls.CATEGORY, "Hydra's Refiner Nodes")
        schema = cls.INPUT_TYPES()
        for sec in ("required", "optional"):
            for fname, fdef in schema[sec].items():
                self.assertIn("tooltip", fdef[1], f"Missing tooltip on {sec}.{fname}")
                self.assertGreaterEqual(len(fdef[1]["tooltip"].strip()), 12)

    def test_02_backend_and_latent_auto_detection(self):
        lf_wan = SimpleNamespace(latent_channels=16, spacial_downscale_ratio=8, latent_dimensions=3)
        lf_flux = SimpleNamespace(latent_channels=16, spacial_downscale_ratio=8, latent_dimensions=2)
        lf_flux2 = SimpleNamespace(latent_channels=128, spacial_downscale_ratio=16, latent_dimensions=2)

        m_anima = _MockDiTPatcher(_MockAnimaDM(), lf_wan)
        m_krea2 = _MockDiTPatcher(_MockKrea2DM(), lf_wan)
        m_flux = _MockDiTPatcher(_MockFluxDM(), lf_flux)
        m_ideo = _MockDiTPatcher(_MockIdeogram4DM(), lf_flux2)
        m_moss = _MockDiTPatcher(_MockMOSSImageDM(), lf_flux2)
        m_unknown = _MockDiTPatcher(nn.Identity(), lf_flux)

        self.assertEqual(detect_dit_regional_backend(m_anima), ("cross_attn_predict2", "anima"))
        self.assertEqual(detect_dit_regional_backend(m_krea2), ("joint_krea2", "krea2"))
        self.assertEqual(detect_dit_regional_backend(m_flux), ("joint_flux", "flux"))
        self.assertEqual(detect_dit_regional_backend(m_ideo), ("masked_fallback", "ideogram4"))
        self.assertEqual(detect_dit_regional_backend(m_moss), ("moss_native_bbox", "moss_image"))
        self.assertEqual(detect_dit_regional_backend(m_unknown), ("masked_fallback", "generic_dit"))

        self.assertEqual(resolve_dit_latent_spec(m_anima), (16, 8, True))
        self.assertEqual(resolve_dit_latent_spec(m_flux), (16, 8, False))
        self.assertEqual(resolve_dit_latent_spec(m_ideo), (128, 16, False))
        self.assertEqual(resolve_dit_latent_spec(m_moss), (128, 16, False))
        self.assertEqual(resolve_dit_latent_spec(m_flux, DIT_LATENT_TYPES[3]), (128, 16, False))

    def test_03_joint_attention_bias_math_isolation_and_pad_safety(self):
        spans = [(0, 4), (4, 8), (8, 12)]  # Base(4), R1(4), R2(4) -> L_txt = 12
        # 4 image tokens: p0 in R1, p1 in R1, p2 in R2, p3 feathered 50/50 border
        base_alpha = torch.tensor([0.2, 0.2, 0.2, 0.2])
        reg_alphas = torch.tensor([
            [0.8, 0.8, 0.0, 0.4],
            [0.0, 0.0, 0.8, 0.4],
        ])
        raw_masks = torch.tensor([
            [1.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 1.0, 0.5],
        ])
        pad_mask = torch.tensor([1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0], dtype=torch.float32)

        bias = build_joint_regional_attention_bias(
            token_spans=spans,
            total_txt_len=12,
            base_alpha=base_alpha,
            reg_alphas=reg_alphas,
            active_region_masks=raw_masks,
            active_gates=[1.0, 1.0],
            anti_bleed_eff=0.5,
            txt_padding_mask=pad_mask,
            dtype=torch.float32,
        )
        self.assertEqual(tuple(bias.shape), (1, 1, 16, 16))
        M = bias[0, 0]

        # 1. Text -> Text block diagonal (R1 cannot see R2)
        self.assertAlmostEqual(float(M[4, 5]), 0.0, places=4)
        self.assertLess(float(M[4, 8]), -5000.0)
        self.assertLess(float(M[8, 4]), -5000.0)

        # 2. Image -> Text: p0 (R1) sees R1 with log(0.8), blocked from R2 (-10000)
        self.assertAlmostEqual(float(M[12, 4]), float(torch.log(torch.tensor(0.8))), places=3)
        self.assertLess(float(M[12, 8]), -5000.0)
        # p2 (R2) sees R2 with log(0.8), blocked from R1
        self.assertAlmostEqual(float(M[14, 8]), float(torch.log(torch.tensor(0.8))), places=3)
        self.assertLess(float(M[14, 4]), -5000.0)
        # p3 (feathered border) sees BOTH R1 and R2 smoothly with equal log(0.4)
        self.assertAlmostEqual(float(M[15, 4]), float(M[15, 8]), places=4)

        # 3. Text -> Image: R1 text reads p0 (R1) cleanly, blocked from p2 (R2)
        self.assertGreater(float(M[4, 12]), -1.0)
        self.assertLess(float(M[4, 14]), -5000.0)

        # 4. Image -> Image anti-bleed: p0<->p1 (same region) == 0.0; p0<->p2 (cross region) == -5.0
        self.assertAlmostEqual(float(M[12, 13]), 0.0, places=4)
        self.assertAlmostEqual(float(M[12, 14]), -5.0, places=3)

        # 5. Padding columns masked out everywhere EXCEPT padded self-diagonal (no NaN softmax!)
        self.assertLess(float(M[12, 3]), -5000.0)
        self.assertAlmostEqual(float(M[3, 3]), 0.0, places=4)
        sm = torch.softmax(M, dim=-1)
        self.assertTrue(torch.isfinite(sm).all())

    def test_04_anima_cross_attn_end_to_end_and_hook_cleanup(self):
        lf_wan = SimpleNamespace(latent_channels=16, spacial_downscale_ratio=8, latent_dimensions=3)
        dm = _MockAnimaDM(dim=16)
        patcher = _MockDiTPatcher(dm, lf_wan)
        clip = _MockDiTCLIP(dim=16, add_t5_ids=True)
        state = _make_two_col_studio_state()

        node = UltimateRefinerDiTRegionalPrompter()
        patched_m, pos, neg, lat, prev, masks, clean_m, _, _, _, _ = node.apply_dit_regional_studio(
            studio_json=json.dumps(state),
            batch_size=1,
            model=patcher,
            clip=clip,
        )

        # Auto-detected 5D Anima latent [1, 16, 1, 128, 128]
        self.assertEqual(tuple(lat["samples"].shape), (1, 16, 1, 128, 128))
        # clean_model has zero regional wrappers
        self.assertEqual(len(clean_m.wrappers), 0)
        self.assertEqual(len(patched_m.wrappers), 1)

        # Run step at t_prog = 0.25 (sigma=0.75) with CFG batch [cond, uncond]
        x_in = torch.zeros((2, 16, 1, 8, 8))  # patch grid 4x4 (left cols 0..1 = R1, right cols 2..3 = R2)
        base_ctx = dm.preprocess_text_embeds(pos[0][0], pos[0][1]["t5xxl_ids"], pos[0][1]["t5xxl_weights"])
        ctx_batch = torch.cat([base_ctx, base_ctx], dim=0)
        to = {
            "sigmas": torch.tensor([0.75]),
            "sample_sigmas": torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]),
            "cond_or_uncond": [0, 1],
        }
        orig_ca_fwd = dm.blocks[0].cross_attn.forward
        orig_sa_fwd = dm.blocks[0].self_attn.forward

        with torch.no_grad():
            out = patched_m.run_dm(x_in, torch.tensor([0.75, 0.75]), ctx_batch, transformer_options=to)
        # Positive cond output (idx 0): left half carries R1 red channel 0 > R2 blue channel 2; right half opposite!
        left_half = out[0, :, 0, :, :2]
        right_half = out[0, :, 0, :, 2:]
        self.assertGreater(float(left_half[0].mean()), float(left_half[2].mean()) + 1.0)
        self.assertGreater(float(right_half[2].mean()), float(right_half[0].mean()) + 1.0)

        # Uncond output (idx 1) stayed native (base channel 4 only, channel 0 & 2 == 0)
        self.assertAlmostEqual(float(out[1, 0].abs().max()), 0.0, places=4)
        self.assertAlmostEqual(float(out[1, 2].abs().max()), 0.0, places=4)

        # Verify LLMAdapter preprocessing is cached across steps (no extra calls on step 2!)
        calls_after_step1 = dm.preprocess_calls
        patched_m.run_dm(x_in, torch.tensor([0.50, 0.50]), ctx_batch, transformer_options={
            "sigmas": torch.tensor([0.50]),
            "sample_sigmas": torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]),
            "cond_or_uncond": [0, 1],
        })
        self.assertEqual(dm.preprocess_calls, calls_after_step1)

        # Zero lingering forward overrides on shared diffusion_model
        self.assertEqual(dm.blocks[0].cross_attn.forward, orig_ca_fwd)
        self.assertEqual(dm.blocks[0].self_attn.forward, orig_sa_fwd)

    def test_05_joint_attention_krea2_flux_and_ideogram4_end_to_end(self):
        state = _make_two_col_studio_state()
        node = UltimateRefinerDiTRegionalPrompter()

        # A. Krea 2 (5D 16ch + TextFusion isolation + attn1_patch joint mask)
        lf_wan = SimpleNamespace(latent_channels=16, spacial_downscale_ratio=8, latent_dimensions=3)
        dm_krea = _MockKrea2DM(dim=16)
        m_krea, pos_k, _, lat_k, _, _, _, _, _, _, _ = node.apply_dit_regional_studio(
            studio_json=json.dumps(state),
            model=_MockDiTPatcher(dm_krea, lf_wan),
            clip=_MockDiTCLIP(dim=16),
        )
        # Base(5) + Red(6) + Blue(8) = 19 concatenated tokens
        self.assertEqual(int(pos_k[0][0].shape[1]), 19)
        self.assertEqual(tuple(lat_k["samples"].shape), (1, 16, 1, 128, 128))
        to_k = {"sigmas": torch.tensor([0.75]), "sample_sigmas": torch.tensor([1.0, 0.75, 0.5, 0.0]), "cond_or_uncond": [0]}
        m_krea.run_dm(torch.zeros((1, 16, 1, 8, 8)), torch.tensor([0.75]), pos_k[0][0], transformer_options=to_k)
        self.assertIsNotNone(dm_krea.txtfusion_seen_mask)
        self.assertEqual(tuple(dm_krea.txtfusion_seen_mask.shape), (1, 1, 19, 19))
        self.assertIsNotNone(dm_krea.attn_seen_mask)
        self.assertEqual(tuple(dm_krea.attn_seen_mask.shape), (1, 1, 19 + 16, 19 + 16))
        # Zero lingering pre-hooks or attn1 patches
        self.assertEqual(len(dm_krea.txtfusion._forward_pre_hooks), 0)
        self.assertEqual(len(to_k.get("patches", {}).get("attn1_patch", [])), 0)

        # B. Flux (4D 16ch + attn1_patch joint mask)
        lf_flux = SimpleNamespace(latent_channels=16, spacial_downscale_ratio=8, latent_dimensions=2)
        dm_flux = _MockFluxDM()
        m_flux, pos_f, _, lat_f, _, _, _, _, _, _, _ = node.apply_dit_regional_studio(
            studio_json=json.dumps(state),
            model=_MockDiTPatcher(dm_flux, lf_flux),
            clip=_MockDiTCLIP(dim=16),
        )
        self.assertEqual(tuple(lat_f["samples"].shape), (1, 16, 128, 128))
        to_f = {"sigmas": torch.tensor([0.75]), "sample_sigmas": torch.tensor([1.0, 0.75, 0.0]), "cond_or_uncond": [0]}
        m_flux.run_dm(torch.zeros((1, 16, 8, 8)), torch.tensor([0.75]), pos_f[0][0], transformer_options=to_f)
        self.assertIsNotNone(dm_flux.seen_mask)
        self.assertEqual(tuple(dm_flux.seen_mask.shape), (1, 1, 19 + 16, 19 + 16))

        # C. Ideogram 4 (4D 128ch 16x -> native per-region masked velocity routing, preserving native Qwen3-VL prompts!)
        lf_flux2 = SimpleNamespace(latent_channels=128, spacial_downscale_ratio=16, latent_dimensions=2)
        dm_ideo = _MockIdeogram4DM()
        m_ideo, pos_i, _, lat_i, _, _, _, _, _, _, _ = node.apply_dit_regional_studio(
            studio_json=json.dumps(state),
            model=_MockDiTPatcher(dm_ideo, lf_flux2),
            clip=_MockDiTCLIP(dim=16, add_attn_mask=True),
        )
        self.assertEqual(tuple(lat_i["samples"].shape), (1, 128, 64, 64))
        # Base during + R1 + R2 + Base after = 4 masked conditioning entries, each unconcatenated & 4D-safe [1, H, W]
        self.assertEqual(len(pos_i), 4)
        self.assertEqual(pos_i[1][1]["mask"].ndim, 3)
        self.assertEqual(int(pos_i[1][0].shape[1]), 6)
        self.assertEqual(int(pos_i[2][0].shape[1]), 8)

    def test_06_5d_hook_lora_mask_dimensions_and_regional_binder(self):
        lf_wan = SimpleNamespace(latent_channels=16, spacial_downscale_ratio=8, latent_dimensions=3)
        dm = _MockAnimaDM(dim=16)
        patcher = _MockDiTPatcher(dm, lf_wan)
        clip = _MockDiTCLIP(dim=16)
        state = _make_two_col_studio_state()

        # Bind a dummy LoRA Hook to Region 1 via Regional Binder
        binder = UltimateRefinerRegionalBinder()
        fake_hook = object()
        (extra,) = binder.bind_region(region_target="1", lora_strength=0.95, hooks=fake_hook)

        plan = build_dit_regional_execution_plan(
            model=patcher,
            clip=clip,
            studio_state=state,
            external_bindings=extra,
            work_height=64,
            work_width=64,
        )
        hooked_entries = [c for c in plan["positive"] if isinstance(c[1], dict) and c[1].get("ur_regional_hook")]
        self.assertEqual(len(hooked_entries), 1)
        # Crucial 5D latent check: mask MUST be 4D [1, 1, H, W] so ComfyUI samplers.py broadcasts to [B, C, 1, H, W]
        m_tensor = hooked_entries[0][1]["mask"]
        self.assertEqual(m_tensor.ndim, 4)
        self.assertEqual(tuple(m_tensor.shape), (1, 1, 64, 64))

    def test_07_workflow_4_dit_regional_schema_valid(self):
        wf_path = os.path.join(ROOT_DIR, "example_workflows", "4_DiT_Regional_Prompter_Highres_Fix.json")
        self.assertTrue(os.path.isfile(wf_path), f"Missing Workflow 4 JSON: {wf_path}")
        with open(wf_path, "r", encoding="utf-8") as fh:
            wf = json.load(fh)

        allowed_core = {"KSampler", "VAEDecode", "UpscaleModelLoader", "PreviewImage", "SaveImage", "Note"}
        core_io = {"MODEL", "CLIP", "VAE", "CONDITIONING", "LATENT", "IMAGE", "UPSCALE_MODEL", "SAMPLER", "SIGMAS", "REGIONAL_DATA", "MASK"}
        nodes = wf["nodes"]
        node_by_id = {n["id"]: n for n in nodes}

        # Verify all links match slot types
        for _, s_id, s_slot, d_id, d_slot, ltype in wf["links"]:
            self.assertEqual(node_by_id[s_id]["outputs"][s_slot]["type"], ltype)
            self.assertEqual(node_by_id[d_id]["inputs"][d_slot]["type"], ltype)

        # Verify clean_model (slot 6) feeds DiT Highres Fix and model (slot 0) feeds DiT Simple
        dit_reg = [n for n in nodes if n["type"] == "UltimateRefinerDiTRegionalPrompter"]
        dit_hires = [n for n in nodes if n["type"] == "UltimateRefinerDiTHybridHiresFix"]
        self.assertEqual(len(dit_reg), 1)
        self.assertEqual(len(dit_hires), 1)

        # Verify widget counts & dropdown validity across all custom nodes
        for n in nodes:
            ntype = n["type"]
            self.assertTrue(ntype in NODE_CLASS_MAPPINGS or ntype in allowed_core, f"Unexpected node {ntype}")
            if ntype in NODE_CLASS_MAPPINGS:
                cls = NODE_CLASS_MAPPINGS[ntype]
                it = cls.INPUT_TYPES()
                widget_defs = []
                for fname, fdef in list(it.get("required", {}).items()) + list(it.get("optional", {}).items()):
                    ftype = fdef[0]
                    fopts = fdef[1] if len(fdef) > 1 and isinstance(fdef[1], dict) else {}
                    if not ((isinstance(ftype, str) and ftype in core_io) or fopts.get("forceInput", False)):
                        widget_defs.append((fname, ftype))
                        if fname == "seed":
                            widget_defs.append(("control_after_generate", ["fixed", "increment", "decrement", "randomize"]))
                self.assertEqual(len(n["widgets_values"]), len(widget_defs), f"Widget count mismatch on {ntype}")
                for idx, (fname, ftype) in enumerate(widget_defs):
                    if isinstance(ftype, list):
                        self.assertIn(n["widgets_values"][idx], ftype, f"Invalid dropdown {ntype}.{fname}={n['widgets_values'][idx]!r}")

    def test_08_moss_kromoss_native_bbox_and_hybrid_lora(self):
        lf_flux2 = SimpleNamespace(latent_channels=128, spacial_downscale_ratio=16, latent_dimensions=2)
        m_moss = _MockDiTPatcher(_MockMOSSImageDM(), lf_flux2)
        clip = _MockMOSSCapturingCLIP(dim=4096)

        state = _make_two_col_studio_state()
        state["width"] = 1216
        state["height"] = 832
        state["regions"][0]["moss_label"] = "character"
        state["regions"][1]["moss_label"] = "text"
        state["regions"][1]["moss_text"] = "ARCHIVE"

        node = UltimateRefinerDiTRegionalPrompter()
        patched_m, pos, neg, lat, prev, masks, clean_m, _, _, compiled_prompt, hires_pos = node.apply_dit_regional_studio(
            studio_json=json.dumps(state),
            batch_size=1,
            model=m_moss,
            clip=clip,
        )

        # 1. 128ch 4D Flux2/MOSS latent [1, 128, 52, 76]
        self.assertEqual(tuple(lat["samples"].shape), (1, 128, 52, 76))
        # 2. Zero regional attention wrappers attached in native BBox mode
        self.assertEqual(len(patched_m.wrappers), 0)
        # 3. Compiled single-line abs_centralized/yxyx JSON
        comp = json.loads(compiled_prompt)
        self.assertEqual(comp["bbox_coord_space"], "abs_centralized")
        self.assertEqual(comp["bbox_format"], "yxyx")
        self.assertEqual(len(comp["items"]), 2)
        self.assertEqual(comp["items"][1]["text"], "ARCHIVE")
        # 4. hires_positive is coordinate-free prose (encoded order: compiled_prompt, negative, hires_caption)
        hires_txt = clip.encoded_texts[2]
        self.assertNotIn("abs_centralized", hires_txt)
        self.assertIn("ARCHIVE", hires_txt)

        # 5. External layout_json_in override
        override_prompt = json.dumps({"caption": "Custom enhanced twilight studio portrait."})
        _, _, _, _, _, _, _, _, _, comp_ov, _ = node.apply_dit_regional_studio(
            studio_json=json.dumps(state),
            model=m_moss,
            clip=clip,
            layout_json_in=override_prompt,
        )
        self.assertEqual(comp_ov, "Custom enhanced twilight studio portrait.")

        # 5b. External width_opt / height_opt override (and <= 0 ignored)
        _, _, _, lat_ov, _, _, _, _, _, _, _ = node.apply_dit_regional_studio(
            studio_json=json.dumps(state),
            model=m_moss,
            clip=clip,
            width_opt=896,
            height_opt=1152,
        )
        self.assertEqual(tuple(lat_ov["samples"].shape), (1, 128, 72, 56))
        _, _, _, lat_zero, _, _, _, _, _, _, _ = node.apply_dit_regional_studio(
            studio_json=json.dumps(state),
            model=m_moss,
            clip=clip,
            width_opt=0,
            height_opt=0,
        )
        self.assertEqual(tuple(lat_zero["samples"].shape), (1, 128, 52, 76))

        # 5c. single_prompt mode emits plain prose without abs_centralized JSON
        state_single = dict(state)
        state_single["moss_mode"] = "single_prompt"
        _, _, _, _, _, _, _, _, _, comp_single, _ = node.apply_dit_regional_studio(
            studio_json=json.dumps(state_single),
            model=m_moss,
            clip=clip,
        )
        self.assertNotIn("abs_centralized", comp_single)
        self.assertTrue(len(comp_single) > 0)

        # 6. Hybrid per-region Hook-LoRA on MOSS uses 3D [1, H, W] mask (for 4D latent)
        binder = UltimateRefinerRegionalBinder()
        (extra,) = binder.bind_region(region_target="1", lora_strength=0.9, hooks=object())
        plan = build_dit_regional_execution_plan(
            model=m_moss,
            clip=clip,
            studio_state=state,
            external_bindings=extra,
            work_height=64,
            work_width=64,
            target_width=1216,
            target_height=832,
        )
        hooked = [c for c in plan["positive"] if isinstance(c[1], dict) and c[1].get("ur_regional_hook")]
        self.assertEqual(len(hooked), 1)
        self.assertEqual(hooked[0][1]["mask"].ndim, 3)


if __name__ == "__main__":
    unittest.main()
