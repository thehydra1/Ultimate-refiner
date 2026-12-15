"""
Unit & Integration Tests for:
1. Ultimate Refiner - LoRA Stacker (`UltimateRefinerLoraStacker`)
2. Ultimate Refiner - Smart Loader (`UltimateRefinerSmartLoader`)
"""

import json
import os
import struct
import tempfile
import unittest

import __init__ as pkg
from nodes.lora_stacker_node import (
    MAX_LORA_SLOTS,
    UltimateRefinerLoraStacker,
    extract_safetensors_trigger_words,
)
from nodes.smart_loader_node import (
    CLIP_SKIP_MODES,
    MODEL_MODES,
    SAMPLING_TYPES,
    TORCH_COMPILE_MODES,
    TRIGGER_WORD_MODES,
    UltimateRefinerSmartLoader,
    _get_cached_checkpoint,
    _resolve_torch_compile_plan,
    apply_cached_torch_compile,
    clear_smart_loader_caches,
    merge_prompt_with_triggers,
    normalize_lora_stack_entries,
    resolve_smart_clip_skip,
)
from core.upscale_utils import _resize_image_tensor_4d, _upscale_with_optional_model


def _write_mock_safetensors(path: str, metadata: dict) -> None:
    header = {"__metadata__": metadata, "dummy": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(b"\x00\x00\x00\x00")


class TestLoraStackerAndSmartLoader(unittest.TestCase):
    def test_01_registration_and_schema(self):
        self.assertIn("UltimateRefinerLoraStacker", pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("UltimateRefinerSmartLoader", pkg.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            pkg.NODE_DISPLAY_NAME_MAPPINGS["UltimateRefinerLoraStacker"],
            "Ultimate Refiner - LoRA Stacker",
        )
        self.assertEqual(
            pkg.NODE_DISPLAY_NAME_MAPPINGS["UltimateRefinerSmartLoader"],
            "Ultimate Refiner - Smart Loader",
        )

        # LoRA Stacker: model & clip are optional, returns (MODEL, CLIP, LORA_STACK)
        ls_spec = UltimateRefinerLoraStacker.INPUT_TYPES()
        self.assertEqual(UltimateRefinerLoraStacker.RETURN_TYPES, ("MODEL", "CLIP", "LORA_STACK"))
        self.assertIn("model", ls_spec["optional"])
        self.assertIn("clip", ls_spec["optional"])
        for i in range(1, MAX_LORA_SLOTS + 1):
            self.assertIn(f"lora_{i}_enabled", ls_spec["required"])
            self.assertIn(f"lora_{i}_name", ls_spec["required"])
            self.assertIn(f"lora_{i}_model_strength", ls_spec["required"])
            self.assertIn(f"lora_{i}_clip_strength", ls_spec["required"])

        # Smart Loader schema
        sl_spec = UltimateRefinerSmartLoader.INPUT_TYPES()
        self.assertEqual(
            UltimateRefinerSmartLoader.RETURN_TYPES,
            ("MODEL", "CLIP", "VAE", "CONDITIONING", "CONDITIONING"),
        )
        for k in ("model_mode", "ckpt_name", "sampling_type", "clip_skip", "unet_name", "clip_name", "clip_name_2", "clip_type", "vae_name", "trigger_word_mode", "positive", "negative"):
            self.assertIn(k, sl_spec["required"])
        self.assertIn("lora_stack_opt", sl_spec["optional"])
        self.assertIn("trigger_words_opt", sl_spec["optional"])

    def test_02_lora_stacker_standalone_and_stack_only_modes(self):
        node = UltimateRefinerLoraStacker()
        applied = []

        def fake_loader(m, c, name, sm, sc):
            applied.append((name, round(sm, 4), round(sc, 4), c is not None))
            return (f"{m}+{name}({sm:.2f})", f"{c}+{name}({sc:.2f})" if c is not None else None)

        # 1. Stack-only mode (model=None, clip=None -> feeds Smart Loader without loading tensors twice)
        m_none, c_none, stack = node.apply_lora_stack(
            lora_count=3,
            global_strength=0.5,
            link_clip_strength=True,
            _lora_loader_fn=fake_loader,
            lora_1_enabled=True,
            lora_1_name="style_a.safetensors",
            lora_1_model_strength=0.8,
            lora_1_clip_strength=0.2,
            lora_2_enabled=False,
            lora_2_name="muted_b.safetensors",
            lora_2_model_strength=1.0,
            lora_3_enabled=True,
            lora_3_name="char_c.safetensors",
            lora_3_model_strength=1.0,
            lora_4_enabled=True,
            lora_4_name="hidden_d.safetensors",
            lora_4_model_strength=1.0,
        )
        self.assertIsNone(m_none)
        self.assertIsNone(c_none)
        self.assertEqual(applied, [])  # No eager loading when model is None!
        self.assertEqual(len(stack), 2)
        self.assertEqual(stack[0]["name"], "style_a.safetensors")
        self.assertAlmostEqual(stack[0]["strength_model"], 0.4)
        self.assertAlmostEqual(stack[0]["strength_clip"], 0.4)
        self.assertEqual(stack[1]["name"], "char_c.safetensors")
        self.assertAlmostEqual(stack[1]["strength_model"], 0.5)

        # 2. Standalone mode (model & clip wired, unlinked CLIP strength)
        m_out, c_out, stack2 = node.apply_lora_stack(
            model="M0",
            clip="C0",
            lora_count=1,
            global_strength=1.0,
            link_clip_strength=False,
            _lora_loader_fn=fake_loader,
            lora_1_enabled=True,
            lora_1_name="split.safetensors",
            lora_1_model_strength=0.9,
            lora_1_clip_strength=0.35,
        )
        self.assertEqual(applied, [("split.safetensors", 0.9, 0.35, True)])
        self.assertIn("split.safetensors", m_out)
        self.assertIn("split.safetensors", c_out)
        self.assertEqual(len(stack2), 1)

        # 3. global_strength=0.0 bypasses stack cleanly
        m_byp, c_byp, stack_byp = node.apply_lora_stack(
            model="M0",
            clip="C0",
            lora_count=3,
            global_strength=0.0,
            _lora_loader_fn=fake_loader,
            lora_1_enabled=True,
            lora_1_name="style_a.safetensors",
            lora_1_model_strength=1.0,
        )
        self.assertEqual((m_byp, c_byp, stack_byp), ("M0", "C0", []))

    def test_03_trigger_word_extraction_and_smart_merging(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = os.path.join(td, "explicit.safetensors")
            _write_mock_safetensors(p1, {"modelspec.trigger_phrase": "cel_ink, bold_outline"})

            p2 = os.path.join(td, "freq.safetensors")
            _write_mock_safetensors(
                p2,
                {
                    "ss_tag_frequency": json.dumps(
                        {
                            "10_ds": {
                                "solo": 500,
                                "masterpiece": 400,
                                "cel_ink": 300,
                                "velvet_shade": 250,
                                "soft_rim": 120,
                            }
                        }
                    )
                },
            )

            self.assertEqual(extract_safetensors_trigger_words(p1), ["cel_ink", "bold_outline"])
            self.assertEqual(extract_safetensors_trigger_words(p2), ["cel_ink", "velvet_shade", "soft_rim"])

            stacker = UltimateRefinerLoraStacker()
            path_map = {"explicit.safetensors": p1, "freq.safetensors": p2}
            _, _, lora_stack = stacker.apply_lora_stack(
                lora_count=2,
                global_strength=1.0,
                _resolve_path_fn=lambda n: path_map.get(n),
                lora_1_enabled=True,
                lora_1_name="explicit.safetensors",
                lora_1_model_strength=0.8,
                lora_2_enabled=True,
                lora_2_name="freq.safetensors",
                lora_2_model_strength=0.7,
            )

            # Prepend merges without overwriting user prompt and deduplicates existing tags (bold_outline)
            merged_pre = merge_prompt_with_triggers(
                positive="masterpiece, bold_outline, sunlit forest",
                lora_stack=lora_stack,
                extra_trigger_words="extra_tag, cel_ink",
                mode=TRIGGER_WORD_MODES[0],
            )
            self.assertEqual(
                merged_pre,
                "cel_ink, velvet_shade, soft_rim, extra_tag, masterpiece, bold_outline, sunlit forest",
            )

            # Append mode
            merged_app = merge_prompt_with_triggers(
                positive="sunlit forest",
                lora_stack=lora_stack,
                mode=TRIGGER_WORD_MODES[1],
            )
            self.assertTrue(merged_app.startswith("sunlit forest, cel_ink"))

            # Off mode leaves prompt 100% untouched
            merged_off = merge_prompt_with_triggers(
                positive="sunlit forest",
                lora_stack=lora_stack,
                extra_trigger_words="extra_tag",
                mode=TRIGGER_WORD_MODES[2],
            )
            self.assertEqual(merged_off, "sunlit forest")

    def test_04_smart_loader_sdxl_and_dit_end_to_end(self):
        loader = UltimateRefinerSmartLoader()
        events = []

        # 1. SDXL Checkpoint + V-Pred ZSNR + Clip Skip -2 + LoRA Stack + Auto Trigger Prepend
        stack = [
            {"name": "style_x.safetensors", "strength_model": 0.85, "strength_clip": 0.85, "trigger_words": ["velvet_fur"], "enabled": True}
        ]
        m, c, v, pos, neg = loader.load_and_encode(
            model_mode=MODEL_MODES[0],
            ckpt_name="sdxl_vpred.safetensors",
            sampling_type=SAMPLING_TYPES[1],  # V-Prediction + ZSNR
            clip_skip=-2,
            vae_name="Baked VAE",
            trigger_word_mode=TRIGGER_WORD_MODES[0],
            positive="masterpiece, fox, sunlit forest",
            negative="worst quality, blurry",
            lora_stack_opt=stack,
            trigger_words_opt="starlight_aura",
            _ckpt_loader_fn=lambda name: (f"CKPT_M({name})", f"CKPT_C({name})", f"CKPT_V({name})"),
            _sampling_patch_fn=lambda model, samp, zsnr: (events.append(("samp", samp, zsnr)) or f"{model}[{samp},zsnr={zsnr}]"),
            _clip_skip_fn=lambda clip, skip: (events.append(("skip", skip)) or f"{clip}[skip={skip}]"),
            _lora_loader_fn=lambda model, clip, name, sm, sc: (events.append(("lora", name, sm, sc)) or (f"{model}+{name}", f"{clip}+{name}")),
            _encode_fn=lambda clip, text: (clip, text),
        )
        self.assertIn("v_prediction,zsnr=True", m)
        self.assertIn("+style_x.safetensors", m)
        self.assertIn("skip=-2", c)
        self.assertIn("+style_x.safetensors", c)
        self.assertEqual(v, "CKPT_V(sdxl_vpred.safetensors)")
        # Prompt encoded using LoRA-patched CLIP with deduplicated triggers prepended!
        self.assertEqual(pos[0], c)
        self.assertEqual(pos[1], "velvet_fur, starlight_aura, masterpiece, fox, sunlit forest")
        self.assertEqual(neg[1], "worst quality, blurry")

        # 2. DiT Separate Loaders mode (Single CLIP Anima + External VAE)
        m2, c2, v2, pos2, neg2 = loader.load_and_encode(
            model_mode=MODEL_MODES[1],
            unet_name="anima_preview.safetensors",
            weight_dtype="fp8_e4m3fn",
            clip_name="qwen_3_06b.safetensors",
            clip_name_2="None",
            clip_type="qwen_image",
            vae_name="qwen_image_vae.safetensors",
            trigger_word_mode=TRIGGER_WORD_MODES[1],
            positive="a fox in a sunlit forest",
            negative="blurry",
            lora_stack_opt=stack,
            _unet_loader_fn=lambda name, dt: f"UNET({name},{dt})",
            _clip_loader_fn=lambda name, ct: f"CLIP({name},{ct})",
            _vae_loader_fn=lambda name: f"VAE({name})",
            _lora_loader_fn=lambda model, clip, name, sm, sc: (f"{model}+{name}", f"{clip}+{name}"),
            _encode_fn=lambda clip, text: (clip, text),
        )
        self.assertEqual(m2, "UNET(anima_preview.safetensors,fp8_e4m3fn)+style_x.safetensors")
        self.assertEqual(c2, "CLIP(qwen_3_06b.safetensors,qwen_image)+style_x.safetensors")
        self.assertEqual(v2, "VAE(qwen_image_vae.safetensors)")
        self.assertEqual(pos2[1], "a fox in a sunlit forest, velvet_fur")

        # 3. DiT Dual-CLIP mode (clip_name_2 != None)
        m3, c3, v3, _, _ = loader.load_and_encode(
            model_mode=MODEL_MODES[1],
            unet_name="flux_dev.safetensors",
            weight_dtype="default",
            clip_name="clip_l.safetensors",
            clip_name_2="t5xxl.safetensors",
            clip_type="flux",
            vae_name="ae.safetensors",
            positive="test",
            negative="",
            _unet_loader_fn=lambda name, dt: f"UNET({name})",
            _dual_clip_loader_fn=lambda c1, c2, ct: f"DUAL({c1},{c2},{ct})",
            _vae_loader_fn=lambda name: f"VAE({name})",
            _encode_fn=lambda clip, text: (clip, text),
        )
        self.assertEqual(c3, "DUAL(clip_l.safetensors,t5xxl.safetensors,flux)")

    def test_05_smart_clip_skip_auto_detection_and_overrides(self):
        # 1. Auto detects SDXL via dual clip_g + clip_l -> -2
        class _SDXLClip:
            cond_stage_model = type("CSM", (), {"clip_g": object(), "clip_l": object()})()

        class _SD15Clip:
            cond_stage_model = type("CSM", (), {"clip_l": object()})()

        self.assertEqual(resolve_smart_clip_skip(CLIP_SKIP_MODES[0], clip=_SDXLClip()), -2)
        self.assertEqual(resolve_smart_clip_skip(CLIP_SKIP_MODES[0], clip=_SD15Clip(), ckpt_name="v1-5-pruned.safetensors"), -1)
        self.assertEqual(resolve_smart_clip_skip(CLIP_SKIP_MODES[0], ckpt_name="NoobAI-XL-v1.1.safetensors"), -2)

        # 2. Explicit safetensors metadata ss_clip_skip / modelspec.architecture honored
        with tempfile.TemporaryDirectory() as td:
            p_meta = os.path.join(td, "custom_skip.safetensors")
            _write_mock_safetensors(p_meta, {"ss_clip_skip": "3"})
            self.assertEqual(resolve_smart_clip_skip(CLIP_SKIP_MODES[0], ckpt_path=p_meta), -3)

            p_xl = os.path.join(td, "generic_name.safetensors")
            _write_mock_safetensors(p_xl, {"modelspec.architecture": "stable-diffusion-xl-v1-base"})
            self.assertEqual(resolve_smart_clip_skip(CLIP_SKIP_MODES[0], ckpt_path=p_xl), -2)

        # 3. Manual modes & legacy integers
        self.assertEqual(resolve_smart_clip_skip("-1 (None / Last Layer)", clip=_SDXLClip()), -1)
        self.assertEqual(resolve_smart_clip_skip("-2 (SDXL / Pony / NoobAI / Illustrious)", clip=_SD15Clip()), -2)
        self.assertEqual(resolve_smart_clip_skip("-3"), -3)
        self.assertEqual(resolve_smart_clip_skip(-2), -2)
        self.assertEqual(resolve_smart_clip_skip(-1), -1)

    def test_06_easy_lora_stack_tuple_compatibility_and_cached_torch_compile(self):
        # 1. Tuple-style LORA_STACK (EasyLoraStack / Efficiency Nodes) + dict entries mixed cleanly
        raw_stack = [
            ("Google/NovelGen4.2.safetensors", 0.8, 0.5),
            ("None", 1.0, 1.0),
            ("Google/FluffyFur_v2.2.safetensors", 0.6),
            {"name": "style_dict.safetensors", "strength_model": 0.7, "strength_clip": 0.7, "enabled": True, "trigger_words": "plush"},
            {"name": "muted.safetensors", "strength_model": 1.0, "enabled": False},
        ]
        norm = normalize_lora_stack_entries(raw_stack)
        self.assertEqual(len(norm), 3)
        self.assertEqual(norm[0]["name"], "Google/NovelGen4.2.safetensors")
        self.assertAlmostEqual(norm[0]["strength_model"], 0.8)
        self.assertAlmostEqual(norm[0]["strength_clip"], 0.5)
        self.assertEqual(norm[1]["name"], "Google/FluffyFur_v2.2.safetensors")
        self.assertAlmostEqual(norm[1]["strength_clip"], 0.6)
        self.assertEqual(norm[2]["trigger_words"], "plush")

        # 2. Cached torch.compile compiles base diffusion_model ONCE and reuses across prompt/LoRA re-runs
        class _FakeBaseModel:
            def __init__(self):
                self.diffusion_model = object()

        class _FakeModelPatcher:
            def __init__(self, base):
                self.model = base
                self.model_options = {}
                self.wrappers = {}

            def clone(self, disable_dynamic=False):
                c = _FakeModelPatcher(self.model)
                c.model_options = dict(self.model_options)
                c.wrappers = {k: dict(v) for k, v in self.wrappers.items()}
                return c

            def remove_wrappers_with_key(self, wt, key):
                self.wrappers.get(wt, {}).pop(key, None)

            def add_wrapper_with_key(self, wt, key, fn):
                self.wrappers.setdefault(wt, {})[key] = fn

        class _FakeFSM:
            def __init__(self):
                self.decoder = object()

        class _FakeVAE:
            def __init__(self):
                self.first_stage_model = _FakeFSM()

        base = _FakeBaseModel()
        patcher = _FakeModelPatcher(base)
        vae = _FakeVAE()
        orig_decoder = vae.first_stage_model.decoder

        compile_calls = []

        def fake_compile(mod, **kwargs):
            compile_calls.append((mod, kwargs))
            return ("COMPILED", len(compile_calls), kwargs.get("mode", "default"))

        # Run 1: UNet + VAE compiles both once (VAE must use mode="default" to avoid CUDA Graph VRAM bloat!)
        m1, v1 = apply_cached_torch_compile(patcher, vae=vae, compile_mode=TORCH_COMPILE_MODES[2], _compile_fn=fake_compile)
        self.assertEqual(len(compile_calls), 2)
        self.assertEqual(compile_calls[1][1].get("mode"), "default")
        self.assertNotEqual(v1.first_stage_model.decoder, orig_decoder)
        self.assertEqual(m1.model_options.get("ur_torch_compile_mode"), "default")

        # Run 2 (simulating prompt edit / LoRA change on same cached BaseModel): ZERO new compile calls!
        m2, v2 = apply_cached_torch_compile(patcher, vae=vae, compile_mode=TORCH_COMPILE_MODES[2], _compile_fn=fake_compile)
        self.assertEqual(len(compile_calls), 2)

        # Run 3: Toggle Off restores original eager VAE decoder and removes compile wrapper
        m3, v3 = apply_cached_torch_compile(m2, vae=v2, compile_mode=TORCH_COMPILE_MODES[0], _compile_fn=fake_compile)
        self.assertIs(v3.first_stage_model.decoder, orig_decoder)
        self.assertEqual(len(compile_calls), 2)

        # Verify _resolve_torch_compile_plan enforces explicit opt-in & ignores legacy/invalid values
        for bad_val in ("", "Off", "off", "False", False, "None", None, "unexpected_legacy_value"):
            self.assertIsNone(_resolve_torch_compile_plan(bad_val))
        self.assertEqual(_resolve_torch_compile_plan(TORCH_COMPILE_MODES[1]), {"unet_mode": "default", "compile_vae": False})
        self.assertEqual(_resolve_torch_compile_plan(TORCH_COMPILE_MODES[2]), {"unet_mode": "default", "compile_vae": True})

        # 3. Verify SmartLoader applies tuple LoRAs end-to-end with torch_compile & hide_prompt_boxes at end of optional schema
        sl_spec = UltimateRefinerSmartLoader.INPUT_TYPES()
        self.assertIn("torch_compile", sl_spec["optional"])
        self.assertIn("hide_prompt_boxes", sl_spec["optional"])
        self.assertEqual(list(sl_spec["optional"].keys())[-2:], ["torch_compile", "hide_prompt_boxes"])
        self.assertEqual(sl_spec["optional"]["torch_compile"][1]["default"], "Off")
        self.assertIs(sl_spec["optional"]["hide_prompt_boxes"][1]["default"], False)

        applied_loras = []
        loader = UltimateRefinerSmartLoader()
        loader.load_and_encode(
            model_mode=MODEL_MODES[0],
            ckpt_name="None",
            positive="masterpiece, fox",
            negative="blurry",
            lora_stack_opt=[("Google/NovelGen4.2.safetensors", 0.75, 0.5)],
            model_opt=patcher,
            clip_opt="CLIP0",
            vae_opt=vae,
            torch_compile=TORCH_COMPILE_MODES[1],
            _lora_loader_fn=lambda m, c, n, sm, sc: (applied_loras.append((n, sm, sc)) or m, c),
            _encode_fn=lambda c, t: (c, t),
            _compile_fn=fake_compile,
        )
        self.assertEqual(applied_loras, [("Google/NovelGen4.2.safetensors", 0.75, 0.5)])

        # 4. hide_prompt_boxes=True skips trigger merging & CLIP encoding cleanly (Loader-Only mode)
        encode_calls = []
        lo_m, lo_c, lo_v, lo_pos, lo_neg = loader.load_and_encode(
            model_mode=MODEL_MODES[1],
            unet_name="kromoss.safetensors",
            clip_name="qwen3.5_9b.safetensors",
            clip_type="moss_image",
            vae_name="flux2-vae.safetensors",
            positive="ignored",
            negative="ignored",
            model_opt="KROMOSS_MODEL",
            clip_opt="QWEN_CLIP",
            vae_opt="FLUX2_VAE",
            hide_prompt_boxes=True,
            _encode_fn=lambda c, t: encode_calls.append((c, t)),
        )
        self.assertEqual(encode_calls, [])
        self.assertEqual((lo_m, lo_c, lo_v, lo_pos, lo_neg), ("KROMOSS_MODEL", "QWEN_CLIP", "FLUX2_VAE", None, None))

    def test_07_fast_resize_and_upscale_preserves_shape_and_bounds(self):
        import torch

        img = torch.rand(2, 64, 64, 3, dtype=torch.float32)
        out = _resize_image_tensor_4d(img, target_h=96, target_w=128, target_device=torch.device("cpu"))
        self.assertEqual(tuple(out.shape), (2, 96, 128, 3))
        self.assertEqual(out.dtype, torch.float32)
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)

        # 5D DiT-style tensor normalizes and resizes cleanly
        img_5d = torch.rand(1, 1, 64, 64, 3, dtype=torch.float32)
        out_5d = _upscale_with_optional_model(img_5d, target_w=80, target_h=80, upscale_model=None)
        self.assertEqual(tuple(out_5d.shape), (1, 80, 80, 3))

    def test_08_smart_loader_one_slot_ckpt_cache_preserves_base_model_and_evicts_on_switch(self):
        clear_smart_loader_caches()
        loads = []

        class _CloneableModel:
            def __init__(self, base):
                self.model = base

            def clone(self):
                return _CloneableModel(self.model)

        class _CloneableClip:
            def __init__(self, tag):
                self.tag = tag

            def clone(self):
                return _CloneableClip(self.tag)

        def fake_disk_load(name):
            loads.append(name)
            return (_CloneableModel(object()), _CloneableClip(name), f"VAE({name})")

        m1, c1, v1 = _get_cached_checkpoint("3wolf.safetensors", fake_disk_load)
        m2, c2, v2 = _get_cached_checkpoint("3wolf.safetensors", fake_disk_load)
        # Same checkpoint -> 1 disk load, distinct clones sharing the exact same BaseModel for torch.compile cache!
        self.assertEqual(loads, ["3wolf.safetensors"])
        self.assertIsNot(m1, m2)
        self.assertIs(m1.model, m2.model)
        self.assertIsNot(c1, c2)
        self.assertEqual(v1, v2)

        # Switching checkpoint evicts old entry and loads the new one once
        m3, _, _ = _get_cached_checkpoint("noobai.safetensors", fake_disk_load)
        self.assertEqual(loads, ["3wolf.safetensors", "noobai.safetensors"])
        self.assertIsNot(m1.model, m3.model)
        clear_smart_loader_caches()

    def test_09_torch_compile_dit_failsafe_blocks_dit_mode_and_dit_model_opt(self):
        class _FakeDiTModule:
            double_blocks = [object()]
            single_blocks = [object()]

        class _FakeBase:
            def __init__(self, dm):
                self.diffusion_model = dm

        class _FakePatcher:
            def __init__(self, dm):
                self.model = _FakeBase(dm)
                self.model_options = {}

            def clone(self, disable_dynamic=False):
                return _FakePatcher(self.model.diffusion_model)

        compile_calls = []

        def fake_compile(mod, **kwargs):
            compile_calls.append(mod)
            return mod

        # 1. DiT model_opt wired even while model_mode is SDXL -> auto-bypassed!
        dit_patcher = _FakePatcher(_FakeDiTModule())
        apply_cached_torch_compile(
            dit_patcher,
            compile_mode=TORCH_COMPILE_MODES[2],
            is_dit_mode=False,
            _compile_fn=fake_compile,
        )
        self.assertEqual(compile_calls, [])

        # 2. Explicit DiT mode -> auto-bypassed even for generic mock UNet!
        generic_patcher = _FakePatcher(object())
        apply_cached_torch_compile(
            generic_patcher,
            compile_mode=TORCH_COMPILE_MODES[1],
            is_dit_mode=True,
            _compile_fn=fake_compile,
        )
        self.assertEqual(compile_calls, [])

    def test_10_gguf_autoscan_and_dispatch(self):
        import sys
        import types
        from nodes.smart_loader_node import _list_folder_with_gguf, _load_clip_smart, _load_unet_smart

        calls = []

        class _FakeFolderPaths:
            folder_names_and_paths = {
                "diffusion_models": ([], {".safetensors"}),
                "unet_gguf": ([], {".gguf"}),
                "text_encoders": ([], {".safetensors"}),
                "clip_gguf": ([], {".gguf"}),
            }

            @staticmethod
            def get_filename_list(key):
                return {
                    "diffusion_models": ["kromoss_bf16.safetensors"],
                    "unet_gguf": ["kromoss-Q8_0.gguf"],
                    "text_encoders": ["qwen3.5_9b.safetensors"],
                    "clip_gguf": ["qwen3.5-Q8_0.gguf"],
                }.get(key, [])

        class _FakeUNETLoader:
            def load_unet(self, name, dt):
                calls.append(("std_unet", name, dt))
                return (f"STD_UNET:{name}:{dt}",)

        class _FakeUnetGGUF:
            def load_unet(self, name):
                calls.append(("gguf_unet", name))
                return (f"GGUF_UNET:{name}",)

        class _FakeCLIPLoader:
            def load_clip(self, name, ctype):
                calls.append(("std_clip", name, ctype))
                return (f"STD_CLIP:{name}:{ctype}",)

        class _FakeDualCLIPLoader:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"type": (["flux", "sd3"],)}}

            def load_clip(self, c1, c2, ctype):
                calls.append(("std_dual_clip", c1, c2, ctype))
                return (f"STD_DUAL:{c1}+{c2}:{ctype}",)

        class _FakeCLIPGGUF:
            def load_clip(self, name, ctype):
                calls.append(("gguf_clip", name, ctype))
                return (f"GGUF_CLIP:{name}:{ctype}",)

        class _FakeDualCLIPGGUF:
            def load_clip(self, c1, c2, ctype):
                calls.append(("gguf_dual_clip", c1, c2, ctype))
                return (f"GGUF_DUAL:{c1}+{c2}:{ctype}",)

        fake_nodes = types.ModuleType("nodes")
        fake_nodes.UNETLoader = _FakeUNETLoader
        fake_nodes.CLIPLoader = _FakeCLIPLoader
        fake_nodes.DualCLIPLoader = _FakeDualCLIPLoader
        fake_nodes.NODE_CLASS_MAPPINGS = {
            "UnetLoaderGGUF": _FakeUnetGGUF,
            "CLIPLoaderGGUF": _FakeCLIPGGUF,
            "DualCLIPLoaderGGUF": _FakeDualCLIPGGUF,
        }

        prev_fp = sys.modules.get("folder_paths")
        prev_nodes = sys.modules.get("nodes")
        sys.modules["folder_paths"] = _FakeFolderPaths
        sys.modules["nodes"] = fake_nodes
        try:
            self.assertEqual(
                _list_folder_with_gguf("diffusion_models", "unet_gguf"),
                ["kromoss-Q8_0.gguf", "kromoss_bf16.safetensors"],
            )
            self.assertEqual(
                _list_folder_with_gguf("text_encoders", "clip_gguf"),
                ["qwen3.5-Q8_0.gguf", "qwen3.5_9b.safetensors"],
            )
            self.assertEqual(_load_unet_smart("kromoss-Q8_0.gguf", "fp8_e4m3fn"), "GGUF_UNET:kromoss-Q8_0.gguf")
            self.assertEqual(_load_unet_smart("kromoss_bf16.safetensors", "fp8_e4m3fn"), "STD_UNET:kromoss_bf16.safetensors:fp8_e4m3fn")
            self.assertEqual(_load_clip_smart("qwen3.5-Q8_0.gguf", "None", "moss_image"), "GGUF_CLIP:qwen3.5-Q8_0.gguf:moss_image")
            self.assertEqual(_load_clip_smart("qwen3.5-Q8_0.gguf", "t5.safetensors", "flux"), "GGUF_DUAL:qwen3.5-Q8_0.gguf+t5.safetensors:flux")

            fake_nodes.NODE_CLASS_MAPPINGS.clear()
            with self.assertRaises(RuntimeError):
                _load_unet_smart("kromoss-Q8_0.gguf", "default")
        finally:
            if prev_fp is None:
                sys.modules.pop("folder_paths", None)
            else:
                sys.modules["folder_paths"] = prev_fp
            if prev_nodes is None:
                sys.modules.pop("nodes", None)
            else:
                sys.modules["nodes"] = prev_nodes


if __name__ == "__main__":
    unittest.main()
