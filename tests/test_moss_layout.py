import json
import os
import sys
import unittest
from types import SimpleNamespace

import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from __init__ import NODE_CLASS_MAPPINGS
from core.moss_layout import (
    abs_xyxy_to_centered_yxyx,
    build_moss_hires_global_caption,
    centered_yxyx_to_abs_xyxy,
    compile_moss_layout_draft,
    compile_studio_state_to_moss_prompt,
    extract_region_bbox_px,
    moss_draft_or_compiled_to_studio_state,
    parse_and_repair_llm_moss_output,
)
from core.regional_syntax import make_default_studio_state
from nodes.moss_prompt_enhancer_node import UltimateRefinerMossPromptEnhancer


class _MockQwen35CLIP:
    """Mock Qwen3.5-9B CLIP implementing tokenize + generate + decode."""

    def __init__(self, reply_text: str):
        self.reply_text = reply_text
        self.last_tokenize_args = None
        self.last_tokenize_kwargs = None
        self.last_generate_kwargs = None

    def tokenize(self, text, **kwargs):
        self.last_tokenize_args = text
        self.last_tokenize_kwargs = kwargs
        return {"qwen35_9b": [[(1, 1.0)]]}

    def generate(self, tokens, **kwargs):
        self.last_generate_kwargs = kwargs
        return [101, 102]

    def decode(self, ids):
        return self.reply_text


class TestMossLayoutAndEnhancer(unittest.TestCase):
    def test_01_exact_openmoss_coordinate_parity_and_roundtrip(self):
        # Official OpenMOSS layout.md example: 1536x1024, cup [176, 224, 800, 864] -> [-288, -592, 352, 32]
        out = abs_xyxy_to_centered_yxyx([176, 224, 800, 864], 1536, 1024)
        self.assertEqual(out, [-288, -592, 352, 32])

        # Round-trip back to abs xyxy
        rt = centered_yxyx_to_abs_xyxy(out, 1536, 1024)
        self.assertEqual(rt, [176.0, 224.0, 800.0, 864.0])

        # Fractional edge enclosure: floor top/left, ceil bottom/right
        frac = abs_xyxy_to_centered_yxyx([100.8, 200.9, 300.1, 400.2], 1024, 1024)
        self.assertEqual(frac, [200 - 512, 100 - 512, 401 - 512, 301 - 512])

    def test_02_validation_errors(self):
        # Non-multiple of 16
        with self.assertRaises(ValueError):
            abs_xyxy_to_centered_yxyx([0, 0, 100, 100], 1000, 1024)

        # Out of bounds
        with self.assertRaises(ValueError):
            abs_xyxy_to_centered_yxyx([0, 0, 1200, 500], 1024, 1024)

        # Missing literal text on label='text'
        bad_text_draft = {
            "width": 1024,
            "height": 1024,
            "bbox_coord_space": "abs",
            "bbox_format": "xyxy",
            "summary": {"caption": "Poster."},
            "items": [{"label": "text", "caption": "Bold title.", "bbox": [100, 100, 500, 200]}],
        }
        with self.assertRaises(ValueError):
            compile_moss_layout_draft(bad_text_draft)

        # Unknown root key
        bad_key_draft = {
            "width": 1024,
            "height": 1024,
            "bbox_coord_space": "abs",
            "bbox_format": "xyxy",
            "summary": {"caption": "Poster."},
            "items": [{"label": "object", "caption": "Cup.", "bbox": [100, 100, 500, 200]}],
            "extra_notes": "not allowed",
        }
        with self.assertRaises(ValueError):
            compile_moss_layout_draft(bad_key_draft)

    def test_03_studio_state_shapes_to_moss_and_hires_caption(self):
        state = make_default_studio_state(1024, 1024)
        state["global_positive"] = "Warm sunlit study room, cozy atmosphere."
        state["regions"][0]["positive"] = "A young scholar in a navy coat reading."
        state["regions"][0]["moss_label"] = "character"
        state["regions"][1]["shape"] = "polygon"
        state["regions"][1]["polygon"] = [[0.5, 0.25], [0.75, 0.25], [0.75, 0.75], [0.5, 0.75]]
        state["regions"][1]["positive"] = "Antique brass lamp on oak desk."
        state["regions"][1]["moss_label"] = "object"
        state["regions"].append({
            "id": "r3",
            "name": "Headline",
            "enabled": True,
            "solo": False,
            "shape": "rect",
            "rect": {"x": 0.25, "y": 0.0625, "w": 0.5, "h": 0.125},
            "positive": "Serif gold title.",
            "moss_label": "text",
            "moss_text": "ARCHIVE",
        })

        compiled_str, draft = compile_studio_state_to_moss_prompt(state, 1024, 1024)
        compiled = json.loads(compiled_str)
        self.assertEqual(compiled["bbox_coord_space"], "abs_centralized")
        self.assertEqual(compiled["bbox_format"], "yxyx")
        self.assertEqual(len(compiled["items"]), 3)
        # Polygon [0.5..0.75, 0.25..0.75] on 1024x1024 -> [512, 256, 768, 768] -> centered [-256, 0, 256, 256]
        self.assertEqual(compiled["items"][1]["bbox"], [-256, 0, 256, 256])
        self.assertEqual(compiled["items"][2]["label"], "text")
        self.assertEqual(compiled["items"][2]["text"], "ARCHIVE")

        # Brush / tensor mask bbox extraction
        mask = torch.zeros((64, 64), dtype=torch.float32)
        mask[16:32, 32:48] = 1.0
        px_box = extract_region_bbox_px({"shape": "brush"}, 1024, 1024, region_mask=mask)
        self.assertEqual(px_box, [512, 256, 768, 512])

        # Coordinate-free hires caption must contain zero JSON/bbox tokens
        hires_cap = build_moss_hires_global_caption(draft)
        self.assertIn("Warm sunlit study room", hires_cap)
        self.assertIn('"ARCHIVE"', hires_cap)
        self.assertNotIn("abs_centralized", hires_cap)
        self.assertNotIn("bbox", hires_cap)

        # Round-trip compiled JSON back into Studio state
        imported = moss_draft_or_compiled_to_studio_state(compiled_str, width=1024, height=1024)
        self.assertEqual(len(imported["regions"]), 3)
        self.assertEqual(imported["regions"][2]["moss_label"], "text")
        self.assertEqual(imported["regions"][2]["moss_text"], "ARCHIVE")

    def test_04_parse_and_repair_llm_output_and_locked_boxes(self):
        # 1. LLM leaks <think>, markdown fence, unknown keys, alias label, and slightly OOB box
        noisy_llm = (
            "<think>Planning layout...</think>\n"
            "```json\n"
            '{"width": 1024, "height": 1024, "bbox_coord_space": "abs", "bbox_format": "xyxy", '
            '"summary": {"caption": "Sunlit garden tea party.", "canvas": "single"}, '
            '"items": [{"id": "x1", "label": "person", "caption": "A smiling botanist in a linen apron.", "bbox": [-10, 100, 500, 1100]}]}\n'
            "```"
        )
        compiled_str, repaired, notes = parse_and_repair_llm_moss_output(noisy_llm, 1024, 1024)
        self.assertIsNotNone(repaired)
        self.assertEqual(repaired["items"][0]["label"], "character")
        self.assertEqual(repaired["items"][0]["bbox"], [0.0, 100.0, 500.0, 1024.0])
        self.assertTrue(any("Stripped unsupported keys" in n for n in notes))
        comp_obj = json.loads(compiled_str)
        self.assertEqual(comp_obj["items"][0]["bbox"], [100 - 512, 0 - 512, 1024 - 512, 500 - 512])

        # 2. Locked boxes mode: LLM tries to move bbox, change label, and alter text -> must remain strictly locked!
        locked = {
            "width": 1024,
            "height": 1024,
            "bbox_coord_space": "abs",
            "bbox_format": "xyxy",
            "summary": {"caption": "Cozy cafe"},
            "items": [
                {"label": "text", "caption": "Sign", "text": "OPEN DAILY", "bbox": [256, 64, 768, 192]},
            ],
        }
        drifting_llm = json.dumps({
            "width": 512,
            "height": 512,
            "bbox_coord_space": "abs",
            "bbox_format": "xyxy",
            "summary": {"caption": "Warm golden morning inside an artisan espresso bar."},
            "items": [
                {"label": "object", "caption": "Hand-painted cream enamel signboard with crisp charcoal serif letters.", "text": "CLOSED", "bbox": [0, 0, 512, 512]},
            ],
        })
        c2, r2, _ = parse_and_repair_llm_moss_output(drifting_llm, 1024, 1024, locked_draft=locked)
        self.assertEqual(r2["width"], 1024)
        self.assertEqual(r2["items"][0]["label"], "text")
        self.assertEqual(r2["items"][0]["text"], "OPEN DAILY")
        self.assertEqual(r2["items"][0]["bbox"], [256, 64, 768, 192])
        self.assertIn("Hand-painted cream enamel signboard", r2["items"][0]["caption"])
        self.assertIn("OPEN DAILY", c2)

    def test_05_moss_prompt_enhancer_node_modes(self):
        from nodes.moss_prompt_enhancer_node import resolve_api_endpoint

        node = UltimateRefinerMossPromptEnhancer()

        # 0. Off bypass mode returns empty strings & 0x0 dims so Studio keeps its own resolution
        c_off, s_off, h_off, d_off, l_off, w_off, ht_off = node.enhance_prompt(
            mode="Off (Bypass — Use Studio Directly)",
            resolution="3:2 Landscape (1216x832)",
            prompt="ignored",
        )
        self.assertEqual((c_off, s_off, h_off, d_off), ("", "", "", ""))
        self.assertEqual((w_off, ht_off), (0, 0))
        self.assertIn("Bypassed", l_off)
        self.assertEqual(resolve_api_endpoint("OpenRouter (openrouter.ai)", "http://127.0.0.1:8080/v1"), "https://openrouter.ai/api/v1")
        self.assertEqual(resolve_api_endpoint("Custom URL (Use api_base_url)", "http://10.0.0.5:5000/v1"), "http://10.0.0.5:5000/v1")

        # 0b. prompt_knowledge system prompt assembly (Auto vs Full vs Off)
        from core.moss_layout import MOSS_AUTO_LAYOUT_SYSTEM_PROMPT, build_moss_system_prompt

        sys_auto_ext = build_moss_system_prompt(
            MOSS_AUTO_LAYOUT_SYSTEM_PROMPT,
            prompt_knowledge="Auto (Full for External / Compact for Embedded)",
            llm_backend="External OpenAI-Compatible API (llama.cpp / OpenRouter / Ollama)",
        )
        sys_auto_emb = build_moss_system_prompt(
            MOSS_AUTO_LAYOUT_SYSTEM_PROMPT,
            prompt_knowledge="Auto (Full for External / Compact for Embedded)",
            llm_backend="Embedded CLIP (Qwen3.5-9B / Zero Extra VRAM)",
        )
        sys_full_cust = build_moss_system_prompt(
            MOSS_AUTO_LAYOUT_SYSTEM_PROMPT,
            prompt_knowledge="Full MOSS/Kromoss Skill + Examples",
            custom_system_prompt="Warm storybook palette",
        )
        sys_off_cust = build_moss_system_prompt(
            MOSS_AUTO_LAYOUT_SYSTEM_PROMPT,
            prompt_knowledge="Off (Custom System Prompt Only)",
            custom_system_prompt="Raw prompt only",
        )
        self.assertIn("Full MOSS-Image / Kromoss Prompting Knowledge & Examples", sys_auto_ext)
        self.assertNotIn("Full MOSS-Image / Kromoss Prompting Knowledge & Examples", sys_auto_emb)
        self.assertIn("Full MOSS-Image / Kromoss Prompting Knowledge & Examples", sys_full_cust)
        self.assertIn("Warm storybook palette", sys_full_cust)
        self.assertEqual(sys_off_cust, "Raw prompt only")

        # A. Embedded CLIP mode: must pass explicit thinking=False (never None!) + strip </think>
        llm_reply = (
            "<think>Analyzing composition</think>\n"
            '{"width": 1024, "height": 1024, "bbox_coord_space": "abs", "bbox_format": "xyxy", '
            '"summary": {"caption": "Sunlit botanical greenhouse."}, '
            '"items": [{"label": "character", "caption": "Gardener watering ferns.", "bbox": [128, 128, 512, 896]}]}'
        )
        mock_clip = _MockQwen35CLIP(llm_reply)
        compiled, studio_s, hires_cap, draft_s, log_s, out_w, out_h = node.enhance_prompt(
            mode="Auto (Caption or Layout)",
            llm_backend="Embedded CLIP (Qwen3.5-9B / Zero Extra VRAM)",
            prompt="greenhouse gardener",
            resolution="1:1 (1024x1024)",
            width=768,
            height=768,
            seed=7,
            thinking=False,
            clip=mock_clip,
            reference_image=torch.zeros((1, 64, 64, 3)),
            custom_system_prompt="Use twilight tones",
            prompt_knowledge="Full MOSS/Kromoss Skill + Examples",
        )
        self.assertEqual((out_w, out_h), (1024, 1024))
        self.assertIs(mock_clip.last_tokenize_kwargs["thinking"], False)
        self.assertIn("system_prompt", mock_clip.last_tokenize_kwargs)
        self.assertIn("Full MOSS-Image / Kromoss Prompting Knowledge & Examples", mock_clip.last_tokenize_kwargs["system_prompt"])
        self.assertIn("Use twilight tones", mock_clip.last_tokenize_kwargs["system_prompt"])
        self.assertIn("images", mock_clip.last_tokenize_kwargs)
        comp_json = json.loads(compiled)
        self.assertEqual(comp_json["bbox_coord_space"], "abs_centralized")
        self.assertIn("Gardener watering ferns", hires_cap)
        self.assertIn("Analyzing composition", log_s)
        st_parsed = json.loads(studio_s)
        self.assertEqual(len(st_parsed["regions"]), 1)

        # B. Compile Draft JSON Only (No LLM) with resolution preset override
        st_in = make_default_studio_state(1024, 1024)
        st_in["global_positive"] = "Quiet library."
        st_in["regions"][0]["positive"] = "Scholar reading."
        st_in["regions"][1]["positive"] = ""
        c_only, _, h_only, d_only, _, w_only, h_res_only = node.enhance_prompt(
            mode="Compile Draft JSON Only (No LLM)",
            resolution="3:2 Landscape (1216x832)",
            width=512,
            height=512,
            studio_json_in=json.dumps(st_in),
        )
        self.assertEqual((w_only, h_res_only), (1216, 832))
        self.assertIn('"bbox_format":"yxyx"', c_only)
        self.assertIn("Scholar reading", h_only)

        # C. Passthrough Raw LLM JSON with Custom manual resolution
        raw_in = json.dumps({"caption": "A serene twilight harbor with glowing fishing lanterns."})
        c_pt, _, h_pt, _, _, w_pt, h_pt_dim = node.enhance_prompt(
            mode="Force Caption (Prose Only)",
            llm_backend="Passthrough Raw LLM JSON (No LLM Call)",
            resolution="Custom (Use Width / Height)",
            width=896,
            height=1152,
            raw_llm_output_in=raw_in,
        )
        self.assertEqual((w_pt, h_pt_dim), (896, 1152))
        self.assertEqual(c_pt, "A serene twilight harbor with glowing fishing lanterns.")
        self.assertEqual(h_pt, c_pt)

    def test_06_workflow_5_kromoss_schema_and_wiring_valid(self):
        wf_path = os.path.join(
            ROOT_DIR, "example_workflows", "5_Kromoss_MOSS_Native_BBox_Regional_Studio.json"
        )
        jpg_path = os.path.join(
            ROOT_DIR, "example_workflows", "5_Kromoss_MOSS_Native_BBox_Regional_Studio.jpg"
        )
        self.assertTrue(os.path.isfile(wf_path), f"Missing Workflow 5 JSON: {wf_path}")
        self.assertTrue(os.path.isfile(jpg_path), f"Missing Workflow 5 JPG: {jpg_path}")

        with open(wf_path, "r", encoding="utf-8") as fh:
            raw_txt = fh.read()
        self.assertNotIn("C:\\Users", raw_txt)
        self.assertNotIn("D:\\Stability", raw_txt)
        wf = json.loads(raw_txt)
        import uuid
        self.assertEqual(str(uuid.UUID(wf["id"])), wf["id"])

        allowed_core = {"UNETLoader", "CLIPLoader", "VAELoader", "KSampler", "VAEDecode", "PreviewImage", "SaveImage", "Note"}
        core_io = {"MODEL", "CLIP", "VAE", "CONDITIONING", "LATENT", "IMAGE", "UPSCALE_MODEL", "SAMPLER", "SIGMAS", "REGIONAL_DATA", "MASK", "LORA_STACK"}
        nodes = wf["nodes"]
        node_by_id = {n["id"]: n for n in nodes}

        for _, s_id, s_slot, d_id, d_slot, ltype in wf["links"]:
            self.assertEqual(node_by_id[s_id]["outputs"][s_slot]["type"], ltype)
            self.assertEqual(node_by_id[d_id]["inputs"][d_slot]["type"], ltype)

        # Verify LoRA Stacker (DiT) -> Smart Loader (DiT Kromoss) wiring
        stacker_nodes = [n for n in nodes if n["type"] == "UltimateRefinerLoraStacker"]
        smart_nodes = [n for n in nodes if n["type"] == "UltimateRefinerSmartLoader"]
        self.assertEqual(len(stacker_nodes), 1)
        self.assertEqual(len(smart_nodes), 1)
        sl_vals = smart_nodes[0]["widgets_values"]
        self.assertEqual(sl_vals[0], "DiT / Separate Loaders (Anima, Flux, Qwen)")
        self.assertEqual(sl_vals[4], "kromoss_bf16_OPD-priming.safetensors")
        self.assertEqual(sl_vals[6], "qwen3.5_9b_bf16.safetensors")
        self.assertEqual(sl_vals[8], "moss_image")
        self.assertEqual(sl_vals[9], "flux2-vae.safetensors")
        self.assertIs(sl_vals[-1], True)
        self.assertTrue(any(
            s_id == stacker_nodes[0]["id"] and s_slot == 2 and d_id == smart_nodes[0]["id"] and d_slot == 0 and lt == "LORA_STACK"
            for _, s_id, s_slot, d_id, d_slot, lt in wf["links"]
        ))

        # Verify Enhancer Node 5 -> Studio Node 4 pre-wiring (compiled_prompt + width + height) and Off default
        enh_nodes = [n for n in nodes if n["type"] == "UltimateRefinerMossPromptEnhancer"]
        reg_nodes = [n for n in nodes if n["type"] == "UltimateRefinerDiTRegionalPrompter"]
        self.assertEqual(len(enh_nodes), 1)
        self.assertEqual(len(reg_nodes), 1)
        enh_id = enh_nodes[0]["id"]
        reg_id = reg_nodes[0]["id"]
        self.assertEqual(enh_nodes[0]["widgets_values"][0], "Off (Bypass \u2014 Use Studio Directly)")
        self.assertTrue(any(s_id == enh_id and s_slot == 0 and d_id == reg_id and d_slot == 5 and lt == "STRING" for _, s_id, s_slot, d_id, d_slot, lt in wf["links"]))
        self.assertTrue(any(s_id == enh_id and s_slot == 5 and d_id == reg_id and d_slot == 6 and lt == "INT" for _, s_id, s_slot, d_id, d_slot, lt in wf["links"]))
        self.assertTrue(any(s_id == enh_id and s_slot == 6 and d_id == reg_id and d_slot == 7 and lt == "INT" for _, s_id, s_slot, d_id, d_slot, lt in wf["links"]))

        # Verify Highres Fix & Smart Detailer are omitted and VAEDecode connects directly to SaveImage
        node_types = {n["type"] for n in nodes}
        self.assertNotIn("UltimateRefinerDiTHybridHiresFix", node_types)
        self.assertNotIn("UltimateRefinerSmartDetailer", node_types)
        vae_dec_nodes = [n for n in nodes if n["type"] == "VAEDecode"]
        save_nodes = [n for n in nodes if n["type"] == "SaveImage"]
        self.assertEqual(len(vae_dec_nodes), 1)
        self.assertEqual(len(save_nodes), 1)
        self.assertTrue(any(
            s_id == vae_dec_nodes[0]["id"] and s_slot == 0 and d_id == save_nodes[0]["id"] and d_slot == 0 and lt == "IMAGE"
            for _, s_id, s_slot, d_id, d_slot, lt in wf["links"]
        ))

        # Verify negative conditioning never enters KromossArtistEmbeddings
        artist_nodes = [n for n in nodes if n["type"] == "UltimateRefinerKromossArtistEmbeddings"]
        self.assertEqual(len(artist_nodes), 1)
        art_id = artist_nodes[0]["id"]
        for _, s_id, s_slot, d_id, d_slot, _ in wf["links"]:
            if d_id == art_id:
                # Source must be slot 1 (positive) or slot 10 (hires_positive) on Studio, NEVER slot 2 (negative)
                self.assertIn(s_slot, (1, 10))

        # Verify Turbo LoRA pre-selected in LoRA Stacker & 8-step CFG 1.0 Turbo defaults on KSampler
        self.assertEqual(
            stacker_nodes[0]["widgets_values"][4],
            "opd-priming-8-steps-dmd-lora_cfg-static_20000.safetensors",
        )
        ks_nodes = [n for n in nodes if n["type"] == "KSampler"]
        self.assertEqual(len(ks_nodes), 1)
        self.assertEqual(ks_nodes[0]["widgets_values"][2], 8)
        self.assertEqual(ks_nodes[0]["widgets_values"][3], 1)

        # Verify widget counts & dropdown values across all custom nodes
        dynamic_file_fields = {
            "unet_name",
            "clip_name",
            "vae_name",
            "embeddings_file",
            *{f"lora_{i}_name" for i in range(1, 11)},
        }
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
                    if isinstance(ftype, list) and fname not in dynamic_file_fields:
                        self.assertIn(n["widgets_values"][idx], ftype, f"Invalid dropdown {ntype}.{fname}={n['widgets_values'][idx]!r}")


if __name__ == "__main__":
    unittest.main()
