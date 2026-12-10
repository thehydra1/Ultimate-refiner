"""
Unit & Integration Tests for Ultimate Refiner - Regional & Split Prompter Studio.

Covers:
1. Node registration, INPUT_TYPES, RETURN_TYPES, and Binder chaining
2. Split-Syntax parser (ADDBASE, ADDCOL, ADDROW, COUPLE, BREAK, MASK, REGION, STEP, FEATHER, CUTOUT, NEG:)
3. Mask rasterization (Rect, Polygon, Brush base64 PNG, External MASK), Feathering, Mute/Solo, Cutout occlusion
4. Partition-of-unity overlap normalization & auto-base fill
5. Smooth step-window gate & non-power-of-two UNet spatial resolution inference
6. End-to-end SDXL UNet `attn2_patch` + `attn2_replace` spatial isolation (including mixed 77/154 token lengths,
   per-region negatives, smooth release pass-through, and Hook-LoRA pass bypass)
7. Anti-bleed `attn1_replace` cross-region isolation & pre-existing PAG delegation
8. Full compatibility with `SDXLMegaEnhancerSimple`
"""

import base64
import io
import json
import os
import sys
import unittest

import numpy as np
import torch
from PIL import Image

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from __init__ import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from core.regional_syntax import (
    INHERITANCE_MODES,
    LAYOUT_TEMPLATES,
    compose_region_masks,
    compute_normalized_attention_weights,
    filter_active_regions,
    has_split_syntax,
    make_default_studio_state,
    parse_split_prompt_syntax,
    parse_studio_state,
    rasterize_region_mask,
    render_region_preview_image,
)
from core.regional_engine import (
    apply_global_lora_stack,
    apply_regional_attention_patch,
    build_region_lora_hooks_and_clip,
    build_regional_execution_plan,
    evaluate_region_gate,
    infer_spatial_hw,
)
from nodes.regional_prompter_node import (
    UltimateRefinerRegionalBinder,
    UltimateRefinerRegionalPrompter,
)
from nodes.mega_enhancer_node import SDXLMegaEnhancerSimple


# ---------------------------------------------------------------------------
# Lightweight Mock ComfyUI ModelPatcher & CLIP for deterministic testing
# ---------------------------------------------------------------------------

class _MockModelSampling:
    sigma_max = torch.tensor(14.614642)
    sigma_min = torch.tensor(0.0291675)


class _MockInnerModel:
    def __init__(self):
        self.model_sampling = _MockModelSampling()
        self.diffusion_model = None
        self.model_config = None


class MockModelPatcher:
    def __init__(self):
        self.model = _MockInnerModel()
        self.model_options = {"transformer_options": {"patches": {}, "patches_replace": {}}}

    def clone(self):
        c = MockModelPatcher()
        c.model = self.model
        to = self.model_options.get("transformer_options", {})
        c.model_options = {
            "transformer_options": {
                "patches": {k: list(v) for k, v in to.get("patches", {}).items()},
                "patches_replace": {k: dict(v) for k, v in to.get("patches_replace", {}).items()},
            }
        }
        return c

    def get_model_object(self, name):
        if name == "model_sampling":
            return self.model.model_sampling
        raise KeyError(name)

    def set_model_attn2_patch(self, fn):
        self.model_options["transformer_options"]["patches"].setdefault("attn2_patch", []).append(fn)

    def set_model_attn1_patch(self, fn):
        self.model_options["transformer_options"]["patches"].setdefault("attn1_patch", []).append(fn)

    def set_model_attn2_replace(self, fn, block_name, number, transformer_index=None):
        key = (block_name, number) if transformer_index is None else (block_name, number, transformer_index)
        self.model_options["transformer_options"]["patches_replace"].setdefault("attn2", {})[key] = fn

    def set_model_attn1_replace(self, fn, block_name, number, transformer_index=None):
        key = (block_name, number) if transformer_index is None else (block_name, number, transformer_index)
        self.model_options["transformer_options"]["patches_replace"].setdefault("attn1", {})[key] = fn

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn

    def set_model_sampler_cfg_function(self, fn):
        self.model_options["sampler_cfg_function"] = fn

    def set_model_sampler_post_cfg_function(self, fn):
        self.model_options.setdefault("sampler_post_cfg_function", []).append(fn)

    def set_model_output_block_patch(self, fn):
        self.model_options["transformer_options"]["patches"].setdefault("output_block_patch", []).append(fn)

    def set_model_input_block_patch(self, fn):
        self.model_options["transformer_options"]["patches"].setdefault("input_block_patch", []).append(fn)


class MockCLIP:
    """
    Deterministic mock CLIP that encodes prompts into orthogonal basis vectors
    so spatial cross-attention isolation can be measured cleanly.
    Supports variable token lengths: prompts containing `LONG_PROMPT` produce 154 tokens, else 77.
    """

    def __init__(self, dim: int = 32):
        self.dim = dim
        self.encoded_texts = []

    def tokenize(self, text: str):
        return str(text or "")

    def encode_from_tokens_scheduled(self, tokens: str):
        self.encoded_texts.append(tokens)
        seq_len = 154 if "LONG_PROMPT" in tokens else 77
        vec = torch.zeros((1, seq_len, self.dim), dtype=torch.float32)

        # Assign orthogonal directional signatures by keyword
        if "RED_WIZARD" in tokens:
            vec[:, :, 0:8] = 3.0
        elif "BLUE_KNIGHT" in tokens:
            vec[:, :, 8:16] = 3.0
        elif "NO_GLASSES" in tokens:
            vec[:, :, 16:24] = -3.0
        else:
            vec[:, :, 24:32] = 2.0

        # Add slight deterministic text-dependent variation across sequence so fingerprints are unique
        seed = sum(ord(c) for c in tokens) % 97 + 1
        vec[:, :, -1] = float(seed) * 0.05
        pooled = vec[:, 0, :].clone()
        return [[vec, {"pooled_output": pooled}]]


class MockHookGroup:
    def __init__(self, name: str):
        self.name = name


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------

class TestRegionalPrompter(unittest.TestCase):

    def test_01_node_registration_and_schema(self):
        self.assertIn("UltimateRefinerRegionalPrompter", NODE_CLASS_MAPPINGS)
        self.assertIn("UltimateRefinerRegionalBinder", NODE_CLASS_MAPPINGS)
        self.assertIn("UltimateRefinerRegionalPrompter", NODE_DISPLAY_NAME_MAPPINGS)
        self.assertIn("UltimateRefinerRegionalBinder", NODE_DISPLAY_NAME_MAPPINGS)

        inp = UltimateRefinerRegionalPrompter.INPUT_TYPES()
        self.assertIn("ckpt_name", inp["required"])
        self.assertIn("clip_skip", inp["required"])
        self.assertIn("vae_name", inp["required"])
        self.assertIn("studio_json", inp["required"])
        self.assertIn("split_prompt", inp["required"])
        self.assertIn("model", inp["optional"])
        self.assertIn("clip", inp["optional"])
        self.assertIn("vae", inp["optional"])
        self.assertIn("reference_image", inp["optional"])
        self.assertIn("extra_regions", inp["optional"])
        self.assertEqual(
            UltimateRefinerRegionalPrompter.RETURN_TYPES,
            ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "IMAGE", "MASK", "MODEL", "VAE", "CLIP"),
        )

    def test_02_split_syntax_parser(self):
        prompt = (
            "masterpiece, best quality, anime style\n"
            "ADDBASE\n"
            "NAME(Alice) STEP(0.0, 0.75) FEATHER(0.08) WEIGHT(1.2) RED_WIZARD NEG: blue hair\n"
            "ADDCOL\n"
            "NAME(Bob) CUTOUT BLUE_KNIGHT NEG: red hair\n"
            "ADDROW\n"
            "MASK(0.1, 0.6, 0.9, 1.0, 1.4) forest floor, glowing mushrooms"
        )
        self.assertTrue(has_split_syntax(prompt))
        global_pos, regions = parse_split_prompt_syntax(prompt)

        self.assertIn("masterpiece", global_pos)
        self.assertEqual(len(regions), 3)

        r0, r1, r2 = regions
        self.assertEqual(r0["name"], "Alice")
        self.assertAlmostEqual(r0["end_step"], 0.75, places=3)
        self.assertAlmostEqual(r0["feather"], 0.08, places=3)
        self.assertAlmostEqual(r0["weight"], 1.2, places=3)
        self.assertEqual(r0["positive"], "RED_WIZARD")
        self.assertEqual(r0["negative"], "blue hair")
        self.assertAlmostEqual(r0["rect"]["w"], 0.5, places=3)
        self.assertAlmostEqual(r0["rect"]["h"], 0.5, places=3)

        self.assertEqual(r1["name"], "Bob")
        self.assertTrue(r1["cutout"])
        self.assertEqual(r1["negative"], "red hair")

        self.assertAlmostEqual(r2["rect"]["x"], 0.1, places=3)
        self.assertAlmostEqual(r2["rect"]["y"], 0.6, places=3)
        self.assertAlmostEqual(r2["rect"]["w"], 0.8, places=3)
        self.assertAlmostEqual(r2["rect"]["h"], 0.4, places=3)
        self.assertAlmostEqual(r2["weight"], 1.4, places=3)

    def test_03_mask_rasterization_shapes_and_cutout(self):
        # Polygon diamond mask
        poly_reg = {
            "shape": "polygon",
            "polygon": [[0.5, 0.1], [0.9, 0.5], [0.5, 0.9], [0.1, 0.5]],
            "feather": 0.0,
        }
        m_poly = rasterize_region_mask(poly_reg, 64, 64, apply_feather=False)
        self.assertGreater(m_poly[32, 32].item(), 0.95)
        self.assertLess(m_poly[2, 2].item(), 0.05)

        # Brush PNG base64 mask
        pil = Image.new("L", (32, 32), 0)
        arr = np.zeros((32, 32), dtype=np.uint8)
        arr[8:24, 8:24] = 255
        pil = Image.fromarray(arr, mode="L")
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        m_brush = rasterize_region_mask({"shape": "brush", "brush_png": b64, "feather": 0.0}, 64, 64, apply_feather=False)
        self.assertGreater(m_brush[32, 32].item(), 0.95)
        self.assertLess(m_brush[2, 2].item(), 0.05)

        # Cutout occlusion: full-canvas background + center foreground with cutout=True
        bg = {"shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, "feather": 0.0, "cutout": False}
        fg = {"shape": "rect", "rect": {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5}, "feather": 0.0, "cutout": True}
        masks = compose_region_masks([bg, fg], 64, 64, apply_feather=False)
        # Center of background must be punched out (0.0), corners remain 1.0!
        self.assertLess(masks[0][32, 32].item(), 0.01)
        self.assertGreater(masks[0][4, 4].item(), 0.99)
        self.assertGreater(masks[1][32, 32].item(), 0.99)

    def test_04_partition_of_unity_and_mute_solo(self):
        # 2 regions on 1D sequence of 4 tokens:
        # tok 0: uncovered (0, 0) -> should be 100% base
        # tok 1: R1 only (1, 0)   -> R1 + base_weight
        # tok 2: overlap (1, 1)   -> normalized R1 + R2 + base_weight
        # tok 3: R2 only (0, 1)   -> R2 + base_weight
        rm = torch.tensor([
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ])
        rw = torch.tensor([1.0, 1.0])
        rg = torch.tensor([1.0, 1.0])
        base_a, reg_a = compute_normalized_attention_weights(rm, rw, rg, base_weight=0.25)

        # Partition of unity everywhere
        totals = base_a + reg_a.sum(dim=0)
        self.assertTrue(torch.allclose(totals, torch.ones_like(totals), atol=1e-4))
        # Token 0 uncovered -> 100% base
        self.assertAlmostEqual(base_a[0].item(), 1.0, places=4)
        # Token 1 -> 1.0 / 1.25 = 0.8 for R1, 0.2 for base
        self.assertAlmostEqual(reg_a[0, 1].item(), 0.8, places=4)
        self.assertAlmostEqual(base_a[1].item(), 0.2, places=4)
        # Token 2 overlap -> symmetric equal share for R1 and R2
        self.assertAlmostEqual(reg_a[0, 2].item(), reg_a[1, 2].item(), places=4)

        # Mute / Solo filtering
        regs = [
            {"id": "1", "enabled": True, "solo": False},
            {"id": "2", "enabled": False, "solo": True},   # muted beats solo
            {"id": "3", "enabled": True, "solo": True},
        ]
        active = filter_active_regions(regs)
        self.assertEqual([r["id"] for _, r in active], ["3"])

    def test_05_step_gate_and_spatial_hw_inference(self):
        # Smooth release window
        self.assertAlmostEqual(evaluate_region_gate(0.0, 0.0, 0.70, 0.15), 1.0, places=4)
        self.assertAlmostEqual(evaluate_region_gate(0.70, 0.0, 0.70, 0.15), 1.0, places=4)
        mid_release = evaluate_region_gate(0.775, 0.0, 0.70, 0.15)
        self.assertAlmostEqual(mid_release, 0.5, places=3)
        self.assertAlmostEqual(evaluate_region_gate(0.86, 0.0, 0.70, 0.15), 0.0, places=4)
        # Hold until completion if end_step == 1.0
        self.assertAlmostEqual(evaluate_region_gate(1.0, 0.0, 1.0, 0.12), 1.0, places=4)

        # SDXL portrait 832x1216 -> latent 104x152 -> /2 = 52x76 (3952) -> /4 = 26x38 (988)
        self.assertEqual(infer_spatial_hw(104 * 152, [1, 4, 152, 104]), (152, 104))
        self.assertEqual(infer_spatial_hw(52 * 76, [1, 4, 152, 104]), (76, 52))
        self.assertEqual(infer_spatial_hw(26 * 38, [1, 4, 152, 104]), (38, 26))
        # Odd latent dims: 105x153 -> ceil(/2) = 53x77 (4081)
        self.assertEqual(infer_spatial_hw(77 * 53, [1, 4, 153, 105]), (77, 53))

    def test_06_end_to_end_sdxl_attn2_isolation_and_mixed_lengths(self):
        state = make_default_studio_state(width=1024, height=1024)
        state["global_positive"] = "masterpiece"
        state["global_negative"] = "worst quality"
        state["base_weight"] = 0.0  # Pure 100% regional so we can verify crisp separation
        state["anti_bleed_strength"] = 0.45
        state["anti_bleed_end"] = 0.50
        state["regions"][0].update({
            "positive": "RED_WIZARD",
            "negative": "NO_GLASSES",
            "feather": 0.0,
            "start_step": 0.0,
            "end_step": 0.75,
        })
        state["regions"][1].update({
            "positive": "BLUE_KNIGHT LONG_PROMPT",  # 154 tokens vs 77 tokens!
            "negative": "",
            "feather": 0.0,
            "start_step": 0.0,
            "end_step": 0.75,
        })

        clip = MockCLIP(dim=32)
        model = MockModelPatcher()
        plan = build_regional_execution_plan(clip, state, work_height=64, work_width=64)
        patched = apply_regional_attention_patch(model, plan, state)

        attn2_patch = patched.model_options["transformer_options"]["patches"]["attn2_patch"][0]
        attn2_replace = patched.model_options["transformer_options"]["patches_replace"]["attn2"][("middle", 0)]

        # Simulate batch = [cond, uncond] at 16x16 spatial resolution (L=256), dim=32, 4 heads
        h_s, w_s = 16, 16
        L = h_s * w_s
        q = torch.ones((2, L, 32), dtype=torch.float32) * 0.5
        base_pos_ctx = plan["positive"][0][0]  # [1, 77, 32]
        base_neg_ctx = plan["negative"][0][0]  # [1, 77, 32]
        context = torch.cat([base_pos_ctx, base_neg_ctx], dim=0)  # [2, 77, 32]

        # Early step (sigma=12.0 -> t ~ 0.1)
        extra = {
            "n_heads": 4,
            "dim_head": 8,
            "original_shape": [2, 4, 128, 128],
            "sigmas": torch.tensor([12.0]),
            "cond_or_uncond": [0, 1],
        }
        q_out, k_exp, v_exp = attn2_patch(q, context, context, extra)
        # Q stays at batch=2 (1x projection!), K/V expanded to 5 tracks (pos base + 2 pos regs + neg base + 1 neg reg)
        self.assertEqual(q_out.shape[0], 2)
        self.assertEqual(k_exp.shape[0], 5)
        self.assertEqual(k_exp.shape[1], 154)  # Padded to max token length across mixed 77/154 tracks

        out = attn2_replace(q_out, k_exp, v_exp, extra)
        self.assertEqual(out.shape, (2, L, 32))

        # Check positive spatial separation on 16x16 grid:
        pos_grid = out[0].view(h_s, w_s, 32)
        left_half = pos_grid[:, :8, :]
        right_half = pos_grid[:, 8:, :]

        # Left half must have RED_WIZARD channels (0:8) >> BLUE_KNIGHT channels (8:16)
        self.assertGreater(left_half[:, :, 0:8].mean().item(), 2.0)
        self.assertLess(left_half[:, :, 8:16].abs().mean().item(), 0.05)

        # Right half must have BLUE_KNIGHT channels (8:16) >> RED_WIZARD channels (0:8)
        self.assertGreater(right_half[:, :, 8:16].mean().item(), 2.0)
        self.assertLess(right_half[:, :, 0:8].abs().mean().item(), 0.05)

        # Negative pass: Left half got NO_GLASSES (-3.0 on channels 16:24), Right half stayed global negative!
        neg_grid = out[1].view(h_s, w_s, 32)
        self.assertLess(neg_grid[:, :8, 16:24].mean().item(), -1.0)
        self.assertAlmostEqual(neg_grid[:, 8:, 16:24].abs().mean().item(), 0.0, places=3)

        # Late released step (sigma=0.04 -> t ~ 0.99 > 0.75 + 0.12): zero-overhead pass-through!
        extra_late = dict(extra, sigmas=torch.tensor([0.04]))
        q_l, k_l, v_l = attn2_patch(q, context, context, extra_late)
        self.assertEqual(k_l.shape[0], 2)  # Untouched!
        self.assertNotIn("_ur_regional_plan", extra_late)

    def test_07_anti_bleed_attn1_isolation_and_pag_coexistence(self):
        state = make_default_studio_state(width=1024, height=1024)
        state["anti_bleed_strength"] = 0.85
        state["anti_bleed_end"] = 0.50
        state["regions"][0]["feather"] = 0.0
        state["regions"][1]["feather"] = 0.0

        clip = MockCLIP(dim=32)
        model = MockModelPatcher()
        plan = build_regional_execution_plan(clip, state, work_height=64, work_width=64)
        patched = apply_regional_attention_patch(model, plan, state)

        attn1_replace = patched.model_options["transformer_options"]["patches_replace"]["attn1"][("middle", 0)]

        # 8x8 spatial grid (L=64): put distinct values in Left half vs Right half
        h_s, w_s = 8, 8
        L = h_s * w_s
        q = torch.ones((2, L, 32), dtype=torch.float32)
        k = torch.ones((2, L, 32), dtype=torch.float32)
        v = torch.zeros((2, L, 32), dtype=torch.float32)
        v_grid = v.view(2, h_s, w_s, 32)
        v_grid[:, :, :4, 0:16] = 1.0   # Left half value signature
        v_grid[:, :, 4:, 16:32] = 1.0  # Right half value signature

        extra = {
            "n_heads": 4,
            "dim_head": 8,
            "original_shape": [2, 4, 128, 128],
            "sigmas": torch.tensor([6.0]),  # Past 5% warmup -> active gentle symmetric anti-bleed
            "cond_or_uncond": [0, 1],
        }
        out = attn1_replace(q, k, v, extra)
        cond_grid = out[0].view(h_s, w_s, 32)
        uncond_grid = out[1].view(h_s, w_s, 32)

        # Both cond and uncond get identical symmetric dampening (prevents CFG neon explosion!)
        # and left half strongly favors Left values (0:16) over Right values (16:32)
        self.assertGreater(cond_grid[:, :4, 0:16].mean().item(), 0.85)
        self.assertLess(cond_grid[:, :4, 16:32].mean().item(), 0.15)
        self.assertTrue(torch.allclose(cond_grid, uncond_grid, atol=1e-4))

        # Verify SDXLMegaEnhancerSimple chains cleanly on top of the patched regional model!
        enhancer = SDXLMegaEnhancerSimple()
        enhanced_model, _, _, _ = enhancer.enhance_sdxl_simple(
            model=patched,
            preset="Anime - Medium",
        )
        # Regional attn2 patches remain intact after Mega Enhancer!
        self.assertIn("attn2_patch", enhanced_model.model_options["transformer_options"]["patches"])
        self.assertIn(("middle", 0), enhanced_model.model_options["transformer_options"]["patches_replace"]["attn2"])

    def test_08_full_node_execution_with_binder_hooks_and_reference(self):
        binder = UltimateRefinerRegionalBinder()
        hook_a = MockHookGroup("char_a_lora")
        ext_mask = torch.zeros((64, 64), dtype=torch.float32)
        ext_mask[:, :32] = 1.0

        (bindings1,) = binder.bind_region(region_target="1", lora_strength=0.9, hooks=hook_a, mask=ext_mask)
        (bindings2,) = binder.bind_region(region_target="Right Subject", lora_strength=1.0, prev_regions=bindings1)

        state = make_default_studio_state(width=832, height=1216)
        state["global_positive"] = "masterpiece"
        state["regions"][0]["positive"] = "RED_WIZARD"
        state["regions"][1]["positive"] = "BLUE_KNIGHT"

        ref_img = torch.rand((1, 256, 192, 3), dtype=torch.float32)
        node = UltimateRefinerRegionalPrompter()
        clip = MockCLIP(dim=32)
        model = MockModelPatcher()

        ret = node.apply_regional_studio(
            studio_json=json.dumps(state),
            split_prompt="",
            batch_size=2,
            model=model,
            clip=clip,
            vae="mock_vae",
            reference_image=ref_img,
            extra_regions=bindings2,
        )
        res = ret["result"] if isinstance(ret, dict) else ret
        patched_model, pos_cond, neg_cond, latent, preview_img, region_masks, clean_model, out_vae, out_clip = res

        # Verify `clean_model` has ZERO regional attn2_patch (safe for Double Highres Fix / Tiled Upscalers!)
        # while `patched_model` HAS regional attn2_patch!
        self.assertNotIn("attn2_patch", clean_model.model_options["transformer_options"]["patches"])
        self.assertIn("attn2_patch", patched_model.model_options["transformer_options"]["patches"])
        self.assertEqual(out_vae, "mock_vae")
        self.assertIs(out_clip, clip)

        # Verify clear error if neither ckpt_name nor wired model/clip is provided
        with self.assertRaises(ValueError):
            node.apply_regional_studio(studio_json=json.dumps(state))

        # Matching latent: batch=2, 4 channels, 1216/8=152, 832/8=104
        self.assertEqual(tuple(latent["samples"].shape), (2, 4, 152, 104))
        # Positive conditioning has: base_during_hooks + 1 Hooked LoRA entry + base_after_hooks (since end_step=0.80 < 1.0)
        self.assertEqual(len(pos_cond), 3)
        self.assertIn("mask", pos_cond[0][1])
        self.assertIn("mask", pos_cond[1][1])
        self.assertIn("hooks", pos_cond[1][1])
        self.assertAlmostEqual(pos_cond[1][1]["mask_strength"], 0.9, places=4)
        self.assertAlmostEqual(pos_cond[2][1]["start_percent"], 0.80, places=4)
        # Preview image is valid [1, H, W, 3]
        self.assertEqual(preview_img.ndim, 4)
        self.assertEqual(preview_img.shape[-1], 3)
        # Region masks batch matches [2, 1216, 832]
        self.assertEqual(tuple(region_masks.shape), (2, 1216, 832))

        # Verify Hook-LoRA pass bypasses attn2 coupling cleanly!
        attn2_patch = patched_model.model_options["transformer_options"]["patches"]["attn2_patch"][0]
        hook_ctx = pos_cond[1][0]  # Region 1 hooked tensor
        q_hook = torch.ones((1, 64, 32), dtype=torch.float32)
        extra_hook = {
            "n_heads": 4,
            "original_shape": [1, 4, 152, 104],
            "sigmas": torch.tensor([12.0]),
            "cond_or_uncond": [0],
        }
        _, k_h, _ = attn2_patch(q_hook, hook_ctx, hook_ctx, extra_hook)
        self.assertEqual(k_h.shape[0], 1)  # Bypassed coupling so LoRA runs cleanly with ONLY its own prompt!

    def test_09_regional_double_hires_example_workflow_valid(self):
        wf_path = os.path.join(
            ROOT_DIR,
            "example_workflows",
            "4_SDXL_Regional_Prompter_Double_Highres_Fix.json",
        )
        self.assertTrue(os.path.isfile(wf_path))
        with open(wf_path, "r", encoding="utf-8") as fh:
            raw = fh.read()
        self.assertNotIn("C:\\Users", raw)
        self.assertNotIn("D:\\Stability", raw)
        wf = json.loads(raw)
        by_id = {n["id"]: n for n in wf["nodes"]}
        for lid, src_id, src_slot, dst_id, dst_slot, ltype in wf["links"]:
            self.assertIn(src_id, by_id)
            self.assertIn(dst_id, by_id)
            self.assertEqual(by_id[src_id]["outputs"][src_slot]["type"], ltype)
            self.assertEqual(by_id[dst_id]["inputs"][dst_slot]["type"], ltype)

        # Verify exact widget count and valid combo values on every Ultimate Refiner node
        core_io = {
            "MODEL", "CLIP", "VAE", "CONDITIONING", "LATENT", "IMAGE", "MASK",
            "HOOKS", "REGIONAL_DATA", "UPSCALE_MODEL", "SAMPLER", "SIGMAS", "XY_REFINER_META",
        }
        for n in wf["nodes"]:
            ntype = n["type"]
            if ntype in NODE_CLASS_MAPPINGS:
                it = NODE_CLASS_MAPPINGS[ntype].INPUT_TYPES()
                wdefs = []
                for sec in ("required", "optional"):
                    for k, v in it.get(sec, {}).items():
                        if not (isinstance(v[0], str) and v[0] in core_io):
                            wdefs.append((k, v[0]))
                            if k == "seed":
                                wdefs.append(("control_after_generate", ["fixed", "increment", "decrement", "randomize"]))
                wv = n.get("widgets_values", [])
                self.assertEqual(len(wv), len(wdefs), f"Widget count mismatch on node {n['id']} ({ntype})")
                for (k, spec), val in zip(wdefs, wv):
                    if isinstance(spec, list) and k not in ("ckpt_name", "vae_name"):
                        self.assertIn(val, spec, f"Invalid combo value {k}={val!r} on node {n['id']} ({ntype})")

    def test_10_builtin_global_and_per_region_lora_stacker(self):
        # 1. Global LoRA Stacker skips disabled / zero-strength LoRAs and applies enabled ones in order
        applied_global = []
        def mock_lora_loader(m, c, name, sm, sc):
            applied_global.append((name, sm, sc))
            return m, c

        state = make_default_studio_state()
        state["global_loras"] = [
            {"name": "style_anime.safetensors", "strength_model": 0.75, "strength_clip": 0.60, "enabled": True},
            {"name": "disabled_one.safetensors", "strength_model": 1.0, "strength_clip": 1.0, "enabled": False},
            {"name": "zero_one.safetensors", "strength_model": 0.0, "strength_clip": 0.0, "enabled": True},
        ]
        state["regions"][0]["positive"] = "RED_WIZARD"
        state["regions"][0]["loras"] = [
            {"name": "char_alice.safetensors", "strength_model": 0.90, "strength_clip": 0.85, "enabled": True},
            {"name": "outfit_muted.safetensors", "strength_model": 0.80, "strength_clip": 0.80, "enabled": False},
        ]
        state["regions"][1]["positive"] = "BLUE_KNIGHT"
        state["regions"][1]["loras"] = []

        parsed = parse_studio_state(state)
        self.assertEqual(len(parsed["global_loras"]), 3)
        self.assertEqual(len(parsed["regions"][0]["loras"]), 2)

        model = MockModelPatcher()
        clip = MockCLIP(dim=32)
        apply_global_lora_stack(model, clip, parsed["global_loras"], lora_loader_fn=mock_lora_loader)
        self.assertEqual(applied_global, [("style_anime.safetensors", 0.75, 0.60)])

        # 2. Per-Region LoRA Stacker creates isolated HookGroup + private CLIP LoRA encoding for Region 1 ONLY
        built_hooks = []
        region_clip_loras = []
        def mock_hook_builder(name, sm, sc, prev):
            built_hooks.append((name, sm, sc))
            return MockHookGroup(name)

        def mock_clip_loader(m, c, name, sm, sc):
            region_clip_loras.append((name, sm, sc))
            return m, c

        plan = build_regional_execution_plan(
            clip=clip,
            studio_state=parsed,
            work_height=64,
            work_width=64,
            lora_loader_fn=mock_clip_loader,
            hook_builder_fn=mock_hook_builder,
        )
        self.assertEqual(built_hooks, [("char_alice.safetensors", 0.90, 0.85)])
        self.assertEqual(region_clip_loras, [("char_alice.safetensors", 0.0, 0.85)])
        # Positive conditioning = base_during_hooks + 1 masked Hook-LoRA entry + base_after_hooks
        self.assertEqual(len(plan["positive"]), 3)
        self.assertEqual(plan["positive"][1][1]["hooks"].name, "char_alice.safetensors")
        self.assertEqual(len(plan["hooked_fingerprints"]), 1)

    def test_11_symmetric_bottleneck_antibleed_and_background_exclusion(self):
        # 1. Verify default anti_bleed_strength is 0.0 (pure attn2 coupling -> zero seams & fastest)
        default_st = make_default_studio_state(width=1024, height=1024)
        self.assertEqual(default_st["anti_bleed_strength"], 0.0)

        # 2. When explicitly enabled (> 0), verify:
        #    (a) 64x64 detail layers (L=4096 > 1024) stay 100% unblocked so lineart/lighting never seam
        #    (b) 5% initial warmup stays unblocked for unified global composition
        #    (c) Semantic bottleneck layers (L <= 1024) apply symmetric cond+uncond dampening
        #    (d) Full-canvas Background regions in Cutout layouts are excluded (no glowing phantom boxes!)
        state = make_default_studio_state(width=1024, height=1024)
        state["anti_bleed_strength"] = 0.65
        state["anti_bleed_end"] = 0.50
        state["smooth_release_width"] = 0.10
        state["regions"] = [
            {
                "id": "r0", "name": "Background", "enabled": True, "solo": False,
                "shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                "positive": "park scenery", "feather": 0.0, "cutout": False,
            },
            {
                "id": "r1", "name": "Left Character", "enabled": True, "solo": False,
                "shape": "rect", "rect": {"x": 0.0, "y": 0.25, "w": 0.5, "h": 0.75},
                "positive": "RED_WIZARD", "feather": 0.0, "cutout": True,
            },
            {
                "id": "r2", "name": "Right Character", "enabled": True, "solo": False,
                "shape": "rect", "rect": {"x": 0.5, "y": 0.25, "w": 0.5, "h": 0.75},
                "positive": "BLUE_KNIGHT", "feather": 0.0, "cutout": True,
            },
        ]

        clip = MockCLIP(dim=32)
        model = MockModelPatcher()
        plan = build_regional_execution_plan(clip, state, work_height=64, work_width=64)
        patched = apply_regional_attention_patch(model, plan, state)

        attn1_map = patched.model_options["transformer_options"]["patches_replace"]["attn1"]
        self.assertIn(("output", 3), attn1_map)
        self.assertIn(("middle", 0), attn1_map)

        # (a) 64x64 detail block (L=4096 > 1024) MUST pass through unblocked (~0.0 mix)
        h_s, w_s = 64, 64
        L = h_s * w_s
        q = torch.zeros((2, L, 16), dtype=torch.float32)
        v = torch.zeros((2, L, 16), dtype=torch.float32)
        left_cols = torch.arange(L) % w_s < (w_s // 2)
        v[:, left_cols, :] = 1.0
        v[:, ~left_cols, :] = -1.0
        extra_64 = {
            "n_heads": 4,
            "sigmas": torch.tensor([5.0]),
            "original_shape": [2, 4, 128, 128],
            "cond_or_uncond": [0, 1],
            "block": ("output", 3),
        }
        out_64 = attn1_map[("output", 3)](q, q, v, extra_64)
        self.assertAlmostEqual(out_64[0, left_cols].mean().item(), 0.0, places=3)

        # (b) 16x16 bottleneck at t = 0.0 (5% layout warmup) -> unblocked (~0.0)
        h_c, w_c = 16, 16
        Lc = h_c * w_c
        qc = torch.zeros((2, Lc, 16), dtype=torch.float32)
        vc = torch.zeros((2, Lc, 16), dtype=torch.float32)
        grid_v = vc.view(2, h_c, w_c, 16)
        grid_v[:, 4:, :8, :] = 1.0    # Left Character (+1)
        grid_v[:, 4:, 8:, :] = -1.0   # Right Character (-1)
        grid_v[:, :4, :, :] = 0.0     # Top Background strip (0)

        extra_t0 = {
            "n_heads": 4,
            "sigmas": torch.tensor([14.6]),
            "original_shape": [2, 4, 64, 64],
            "cond_or_uncond": [0, 1],
            "block": ("middle", 0),
        }
        out_t0 = attn1_map[("middle", 0)](qc, qc, vc, extra_t0)
        self.assertAlmostEqual(out_t0[0].view(h_c, w_c, 16)[4:, :8].mean().item(), 0.0, places=3)

        # (c) At mid-step (t ~ 0.25, sigma ~ 4.5): Left & Right isolate symmetrically on BOTH cond & uncond,
        # while Background <-> Character attention remains UNBLOCKED (zero phantom box wall!)
        extra_t25 = dict(extra_t0, sigmas=torch.tensor([4.5]))
        out_t25 = attn1_map[("middle", 0)](qc, qc, vc, extra_t25)
        cond_g = out_t25[0].view(h_c, w_c, 16)
        uncond_g = out_t25[1].view(h_c, w_c, 16)
        self.assertGreater(cond_g[4:, :8].mean().item(), 0.35)
        self.assertLess(cond_g[4:, 8:].mean().item(), -0.35)
        self.assertTrue(torch.allclose(cond_g, uncond_g, atol=1e-4))
        # Background strip sees balanced left (+1) + right (-1) -> stays ~0.0 (unwalled!)
        self.assertAlmostEqual(cond_g[:4, :].mean().item(), 0.0, places=3)


if __name__ == "__main__":
    unittest.main()
