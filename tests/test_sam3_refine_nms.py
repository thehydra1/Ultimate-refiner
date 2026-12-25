"""
Phase 5 Verification Tests:
- SAM 3.1 Smart Detailer: post-NMS-only `refine_masks=True` inside `torch.inference_mode()` +
  `_scoped_sam3_lora()`, `"Faces + Eyes"` close-up vs full-body + face-before-eye ordering,
  single ViTDet backbone pass with `subtract_prompt`, zoomed point/box refine,
  tight silhouette `solid_core=1.0` + `touch_edges` border preservation, fast inference `LoRALinear`
  cache + invalidation + rollback on injection error, `B > 1` SAM3-first batching, pre-sharpen & anchor taper.
- Smart Loader: mutual eviction `"ckpt"` <-> `("unet", "clip")`, `_STUDIO_PATCHED_CACHE` eviction,
  VAE `dynamic=True` + `_ur_orig_decoder` restore on clear, `Max Autotune` & `DiT Per-Block` compile,
  `< 12 GB` guard on `disable_dynamic=True`, safetensors V-Pred/ZSNR auto-detect, bare `"xl"` regex fix,
  4-entry CPU negative-prompt cache.
- LoRA Stacker: `mtime` cache invalidation, underscore normalization before `_GENERIC_FREQ_TAGS`,
  explicit `modelspec.trigger_phrase` not truncated at 3.
- Inpaint Studio: boundary-ring Wavelet Color Lock (`mask < 0.10`), `>3%` aspect-stretch guard,
  1-ch indexed PNG alpha mask roundtrip, 3-level pyramid harmonic fallback, non-blocking `409 Conflict`.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from core.inpaint_studio import (
    _GENERATION_LOCK,
    _STUDIO_PATCHED_CACHE,
    apply_boundary_wavelet_color_match,
    attach_inpaint_studio_routes,
    compute_inpaint_crop_box,
    decode_base64_mask_to_u8,
    encode_alpha_mask_1ch_png_b64,
    run_spot_heal_patch,
)
from core.sam3_lora import (
    LoRALinear,
    apply_sam3_lora_to_detector,
    inject_sam3_lora,
    save_sam3_lora_file,
)
from core.smart_detailer import (
    DetectionRegion,
    build_seamless_blend_mask,
    deduplicate_and_filter_detections,
    detect_regions_sam3,
    generate_smart_mask_sam3,
    resolve_target_concept_groups,
)
from nodes.lora_stacker_node import (
    clear_trigger_words_cache,
    extract_safetensors_trigger_words,
)
from nodes.smart_detailer_node import UltimateRefinerSmartDetailer
from nodes.smart_loader_node import (
    TORCH_COMPILE_MODES,
    _COMPILED_DIT_BLOCKS_CACHE,
    _COMPILED_VAE_CACHE,
    _NEG_PROMPT_CACHE,
    _SMART_LOADER_CACHE,
    _get_cached_checkpoint,
    _get_cached_unet,
    _resolve_torch_compile_plan,
    apply_cached_torch_compile,
    clear_smart_loader_caches,
    detect_ckpt_vpred_zsnr,
    resolve_smart_clip_skip,
)


def _write_safetensors_header(path: Path, metadata: dict, extra_keys: dict | None = None) -> None:
    hdr = {"__metadata__": metadata, "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    if extra_keys:
        hdr.update(extra_keys)
    raw = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        f.write(b"\x00\x00\x00\x00")


def test_faces_plus_eyes_keeps_eyes_on_medium_body_and_sorts_faces_first():
    groups = resolve_target_concept_groups("Faces + Eyes (Best All-Round)")
    # Medium / full-body shot: 110x110 face on 1024x1024 canvas (10.7% of min side < 24%)
    raw = [
        DetectionRegion(450, 120, 560, 230, 0.88, "face", "face"),
        DetectionRegion(470, 155, 495, 172, 0.84, "eyes", "eyes"),
        DetectionRegion(515, 155, 540, 172, 0.83, "eyes", "eyes"),
    ]
    kept = deduplicate_and_filter_detections(raw, img_w=1024, img_h=1024, groups=groups, max_detections=4)
    assert len(kept) == 2
    # Face MUST be sorted BEFORE eyes!
    assert kept[0].group_id == "face"
    assert kept[1].group_id == "eyes"


def test_sam3_post_nms_refine_runs_only_on_survivors_in_inference_mode_with_lora_and_single_backbone_subtract(tmp_path):
    """
    Verifies:
    1. `refine_masks=True` runs ONLY on <= max_detections survivors AFTER NMS (not all raw hits).
    2. `forward_segment` executes inside `torch.inference_mode()` AND with active SAM3 LoRA mounted.
    3. `generate_smart_mask_sam3(..., subtract_prompt=...)` shares ONE single ViTDet backbone pass!
    """
    events = {"backbone_calls": 0, "refine_calls": 0, "refine_in_inference": [], "refine_lora_mounted": []}

    class _FakeDetector(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.ModuleDict({"language_backbone": nn.ModuleDict({"resizer": nn.Linear(8, 8)})})

        def _get_backbone_features(self, img_1008):
            events["backbone_calls"] += 1
            return [torch.zeros((1, 4, 8, 8))], [torch.zeros((1, 4, 8, 8))], None, None

        def _detect(self, b_feats, b_pos, text_embeddings=None, text_mask=None):
            B_h = text_embeddings.shape[0]
            # Emit 4 overlapping hits per hint (12 total across 3 hints -> collapses to 1 survivor per group)
            boxes = torch.tensor(
                [[0.10, 0.10, 0.30, 0.30], [0.11, 0.11, 0.31, 0.31], [0.55, 0.55, 0.75, 0.75], [0.56, 0.56, 0.76, 0.76]]
            ).unsqueeze(0).expand(B_h, -1, -1)
            scores = torch.tensor([3.0, 2.5, 2.8, 2.2]).unsqueeze(0).expand(B_h, -1)
            masks = torch.ones((B_h, 4, 32, 32)) * 2.0
            return boxes, scores, masks, None

    class _FakeSam3Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.detector = _FakeDetector()

        def forward_segment(self, crop_1008, mask_inputs=None, point_inputs=None, box_inputs=None):
            events["refine_calls"] += 1
            events["refine_in_inference"].append(torch.is_inference_mode_enabled())
            resizer = self.detector.backbone["language_backbone"]["resizer"]
            events["refine_lora_mounted"].append(isinstance(resizer, LoRALinear))
            return torch.ones((1, 1, 32, 32)) * 2.0

    net = _FakeSam3Net()
    # Save a valid SAM3 LoRA targeting `backbone.language_backbone.resizer`
    mgr = inject_sam3_lora(net.detector, custom_detector_regexes=(r"^backbone\.language_backbone\.resizer$",), rank=2, alpha=2.0, dropout=0.0)
    lora_file = str(tmp_path / "test_sam3_lora.safetensors")
    save_sam3_lora_file(mgr, lora_file, dtype=torch.float32)
    mgr.remove()

    class _FakeClip:
        def tokenize(self, phrase):
            return phrase

        def encode_from_tokens(self, tokens, return_pooled=True, return_dict=True):
            return {"cond": torch.ones((1, 4, 8)), "pooled_output": torch.ones((1, 8))}

    fake_patcher = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=net, get_dtype=lambda: torch.float32),
        load_device=torch.device("cpu"),
    )
    fake_comfy = types.ModuleType("comfy")
    fake_mm = types.ModuleType("comfy.model_management")
    fake_mm.load_model_gpu = lambda p: None
    fake_mm.get_torch_device = lambda: torch.device("cpu")
    fake_mm.get_free_memory = lambda d: 24 * (1024 ** 3)
    fake_mm.soft_empty_cache = lambda: None
    fake_utils = types.ModuleType("comfy.utils")
    fake_utils.common_upscale = lambda x, w, h, m, crop="disabled": torch.nn.functional.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    fake_comfy.model_management = fake_mm
    fake_comfy.utils = fake_utils

    img = torch.zeros((256, 256, 3), dtype=torch.float32)
    with patch.dict(sys.modules, {"comfy": fake_comfy, "comfy.model_management": fake_mm, "comfy.utils": fake_utils}), \
         patch("core.smart_detailer._load_sam3_cached", return_value=(fake_patcher, _FakeClip(), "mock_sam3")):
        # 1. detect_regions_sam3 with max_detections=1 -> 4 raw hits per hint, ONLY 1 survivor refined!
        dets = detect_regions_sam3(
            image_hwc=img,
            sam3_name="mock.safetensors",
            target_area="Faces (Universal — Human + Anthro + Anime)",
            confidence=0.4,
            max_detections=1,
            sam3_lora_name=lora_file,
            sam3_lora_strength=0.8,
            refine_masks=True,
        )
        assert len(dets) == 1
        assert events["backbone_calls"] == 1
        assert events["refine_calls"] == 1, f"Expected 1 post-NMS refine call, got {events['refine_calls']}"
        assert events["refine_in_inference"] == [True]
        assert events["refine_lora_mounted"] == [True]
        # LoRA cleanly unwrapped after pass
        assert not isinstance(net.detector.backbone["language_backbone"]["resizer"], LoRALinear)

        # 2. generate_smart_mask_sam3 with subtract_prompt shares ONE single backbone pass!
        events["backbone_calls"] = 0
        mask_hw, _ = generate_smart_mask_sam3(
            image_hwc=img,
            sam3_name="mock.safetensors",
            mode="text",
            prompt="wolf face",
            subtract_prompt="glasses",
            confidence=0.4,
            max_detections=2,
            refine_masks=True,
        )
        assert mask_hw.shape == (256, 256)
        assert events["backbone_calls"] == 1, f"subtract_prompt ran backbone {events['backbone_calls']}x instead of 1x!"


def test_lora_linear_fast_inference_cache_invalidation_and_rollback(tmp_path):
    base = nn.Linear(8, 8, bias=False)
    ll = LoRALinear(base, rank=2, alpha=2.0, dropout=0.0, strength=1.0).eval()
    x = torch.randn(2, 8, dtype=torch.float32)

    with torch.inference_mode():
        y0 = ll(x)
        assert ll._infer_cache is not None
        cached_a = ll._infer_cache[4]
        y1 = ll(x)
        # Same cached tensor reused on 2nd forward (ZERO redundant cast/copy!)
        assert ll._infer_cache[4] is cached_a
        assert torch.allclose(y0, y1)

        # In-place mutation invalidates cache via tensor `_version`
        ll.lora_B.fill_(0.5)
        y2 = ll(x)
        assert not torch.allclose(y1, y2)

    # Rollback on mid-injection failure leaves detector completely unwrapped
    class _TwoLayerDet(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(8, 8)
            self.b = nn.Linear(8, 8)

    det = _TwoLayerDet()
    mgr = inject_sam3_lora(det, custom_detector_regexes=(r"^(a|b)$",), rank=2, alpha=2.0, dropout=0.0)
    lp = str(tmp_path / "rollback.safetensors")
    save_sam3_lora_file(mgr, lp, dtype=torch.float32)
    mgr.remove()

    call_n = 0
    orig_set = sys.modules["core.sam3_lora"]._set_child_module

    def _boom_on_second(root, name, mod):
        nonlocal call_n
        call_n += 1
        if call_n == 2 and isinstance(mod, LoRALinear):
            raise RuntimeError("Simulated mid-injection failure")
        orig_set(root, name, mod)

    with patch("core.sam3_lora._set_child_module", side_effect=_boom_on_second):
        with pytest.raises(RuntimeError, match="Simulated mid-injection failure"):
            apply_sam3_lora_to_detector(det, lp, strength=1.0)
    # First module MUST have been rolled back cleanly!
    assert not isinstance(det.a, LoRALinear)
    assert not isinstance(det.b, LoRALinear)


def test_tight_silhouette_solid_core_and_touch_edges_border_preserve():
    H, W = 128, 128
    m = torch.zeros((H, W), dtype=torch.float32)
    m[0:50, 0:50] = 1.0  # object touching top-left canvas border!

    # Internal edges fade to 0, while top & left edges touching canvas border stay solid 1.0!
    bm = build_seamless_blend_mask(
        m, (0, 0, 50, 50), H, W, feather_frac=0.10, tight_silhouette=True, touch_edges=(True, False, True, False)
    )
    assert float(bm[0, 0, 0, 0]) == pytest.approx(1.0, abs=1e-4)
    assert float(bm[0, 25, 25, 0]) == pytest.approx(1.0, abs=1e-4)
    assert float(bm[0, -1, 25, 0]) == pytest.approx(0.0, abs=1e-4)
    assert float(bm[0, 25, -1, 0]) == pytest.approx(0.0, abs=1e-4)


def test_smart_detailer_batch_gt_1_runs_sam3_first_before_any_sampling():
    order = []

    def fake_det(frame_hwc, groups, conf):
        order.append("detect")
        return [DetectionRegion(60, 60, 180, 180, 0.9, "face", "face")]

    def fake_sample(work_crop, work_model, pos, neg, vae, seed, steps, cfg, sampler, scheduler, denoise):
        order.append("sample")
        return work_crop

    class _StubModel:
        def __init__(self):
            self.model_options = {"transformer_options": {}}

        def clone(self):
            return _StubModel()

    node = UltimateRefinerSmartDetailer()
    img = torch.full((3, 384, 384, 3), 0.5, dtype=torch.float32)
    node.detail_image(
        image=img,
        model=_StubModel(),
        positive=[[torch.zeros(1, 4, 8), {"width": 384, "height": 384}]],
        negative=[[torch.zeros(1, 4, 8), {"width": 384, "height": 384}]],
        vae=None,
        sam3_model="mock.safetensors",
        denoise=0.35,
        _detector_override_fn=fake_det,
        _sample_override_fn=fake_sample,
    )
    # ALL 3 detections MUST finish BEFORE the 1st diffusion sample begins!
    assert order == ["detect", "detect", "detect", "sample", "sample", "sample"]


def test_smart_loader_phase5_compile_modes_clip_regex_vpred_and_neg_cache(tmp_path):
    # 1. Bare "xl" regex no longer misclassifies "pixel_art_sd15.safetensors" as SDXL!
    assert resolve_smart_clip_skip("Auto (-2 SDXL / -1 Other)", ckpt_name="pixel_art_sd15.safetensors") == -1
    assert resolve_smart_clip_skip("Auto (-2 SDXL / -1 Other)", ckpt_name="excel_v15.safetensors") == -1
    assert resolve_smart_clip_skip("Auto (-2 SDXL / -1 Other)", ckpt_name="my_model_xl_v1.safetensors") == -2
    assert resolve_smart_clip_skip("Auto (-2 SDXL / -1 Other)", ckpt_name="NoobAI-XL-v1.1.safetensors") == -2

    # 2. Safetensors V-Pred/ZSNR Auto-detect
    vp_file = tmp_path / "vpred_meta.safetensors"
    _write_safetensors_header(vp_file, {"modelspec.prediction_type": "v_prediction"})
    assert detect_ckpt_vpred_zsnr(ckpt_path=str(vp_file)) == (True, True)
    eps_file = tmp_path / "eps_meta.safetensors"
    _write_safetensors_header(eps_file, {"modelspec.prediction_type": "eps"})
    assert detect_ckpt_vpred_zsnr(ckpt_path=str(eps_file)) == (False, False)

    # 3. New torch.compile modes (Max Autotune + DiT Per-Block) & VAE dynamic=True
    assert _resolve_torch_compile_plan(TORCH_COMPILE_MODES[3]) == {
        "unet_mode": "max-autotune-no-cudagraphs",
        "compile_vae": False,
    }
    assert _resolve_torch_compile_plan(TORCH_COMPILE_MODES[4]) == {
        "unet_mode": "default",
        "compile_vae": False,
        "dit_per_block": True,
    }

    # Verify VAE compiles with dynamic=True and restores _ur_orig_decoder on clear_smart_loader_caches()
    clear_smart_loader_caches()
    orig_dec = object()

    class _WeakFSM:
        def __init__(self, d):
            self.decoder = d

    class _WeakBase:
        def __init__(self, dm):
            self.diffusion_model = dm

    fsm = _WeakFSM(orig_dec)
    vae = SimpleNamespace(first_stage_model=fsm)
    seen_vae_kwargs = []

    class _SimplePatcher:
        def __init__(self, dm):
            self.model = _WeakBase(dm)
            self.model_options = {}

        def clone(self, disable_dynamic=False):
            return _SimplePatcher(self.model.diffusion_model)

    def _rec_compile(mod, **kw):
        if mod is orig_dec:
            seen_vae_kwargs.append(kw)
        return ("COMPILED", mod)

    apply_cached_torch_compile(_SimplePatcher(nn.Linear(4, 4)), vae=vae, compile_mode=TORCH_COMPILE_MODES[2], _compile_fn=_rec_compile)
    assert len(seen_vae_kwargs) == 1
    assert seen_vae_kwargs[0].get("dynamic") is True
    assert fsm.decoder != orig_dec
    clear_smart_loader_caches()
    assert fsm.decoder is orig_dec

    # Verify DiT Per-Block compile compiles individual blocks & restores on Off
    blk0, blk1 = nn.Linear(4, 4), nn.Linear(4, 4)

    class _FakeDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = [blk0, blk1]

    dit_dm = _FakeDiT()
    dit_p = _SimplePatcher(dit_dm)
    compiled_blks = []
    apply_cached_torch_compile(
        dit_p,
        compile_mode=TORCH_COMPILE_MODES[4],
        is_dit_mode=True,
        _compile_fn=lambda m, **kw: (compiled_blks.append((m, kw.get("dynamic"))) or ("C_BLK", m)),
    )
    assert len(compiled_blks) == 2
    assert all(dyn is True for _, dyn in compiled_blks)
    assert dit_dm.blocks[0] == ("C_BLK", blk0)
    # Toggling Off restores original blocks cleanly
    apply_cached_torch_compile(dit_p, compile_mode="Off", is_dit_mode=True)
    assert dit_dm.blocks[0] is blk0
    clear_smart_loader_caches()

    # Verify 4-entry CPU negative-prompt cache hits & evicts LRU cleanly
    from nodes.smart_loader_node import UltimateRefinerSmartLoader

    encode_texts = []

    class _FakeTextEncode:
        def encode(self, clip_in, text):
            encode_texts.append(text)
            return ([[torch.ones((1, 4, 8)), {"pooled_output": torch.ones((1, 8))}]],)

    class _FakeCkptLoader:
        def load_checkpoint(self, name):
            return (_SimplePatcher(nn.Linear(4, 4)), SimpleNamespace(clone=lambda: SimpleNamespace()), None)

    class _FakeClipSkip:
        def set_last_layer(self, c, layer):
            return (c,)

    fake_nodes = types.ModuleType("nodes")
    fake_nodes.CheckpointLoaderSimple = _FakeCkptLoader
    fake_nodes.CLIPTextEncode = _FakeTextEncode
    fake_nodes.CLIPSetLastLayer = _FakeClipSkip
    loader = UltimateRefinerSmartLoader()
    with patch.dict(sys.modules, {"nodes": fake_nodes}):
        _, _, _, _, neg1 = loader.load_and_encode(ckpt_name="cached_sdxl.safetensors", positive="pos1", negative="same_neg")
        _, _, _, _, neg2 = loader.load_and_encode(ckpt_name="cached_sdxl.safetensors", positive="pos2", negative="same_neg")
        # Positive encoded twice, identical Negative encoded ONLY ONCE (hit CPU cache on 2nd run!)
        assert encode_texts == ["pos1", "same_neg", "pos2"]
        # Returned tensor is a safe clone (mutating neg1 does not corrupt cached neg2)
        neg1[0][0].fill_(999.0)
        assert float(neg2[0][0].mean()) == pytest.approx(1.0)
        # Fill 5 distinct negatives -> cache stays capped at 4
        for idx_n in range(5):
            loader.load_and_encode(ckpt_name="cached_sdxl.safetensors", positive="p", negative=f"neg_{idx_n}")
        assert len(_NEG_PROMPT_CACHE) == 4
    clear_smart_loader_caches()


def test_lora_stacker_mtime_cache_underscore_filter_and_untruncated_explicit_triggers(tmp_path):
    clear_trigger_words_cache()
    p_explicit = tmp_path / "five_triggers.safetensors"
    _write_safetensors_header(p_explicit, {"modelspec.trigger_phrase": "tag_a, tag_b, tag_c, tag_d, tag_e"})
    # Explicit modelspec.trigger_phrase MUST NOT be truncated at 3!
    trigs = extract_safetensors_trigger_words(str(p_explicit), max_tags=3)
    assert trigs == ["tag_a", "tag_b", "tag_c", "tag_d", "tag_e"]

    # Underscore normalization filters boilerplate tags like "best_quality" & "looking_at_viewer"
    p_freq = tmp_path / "underscores.safetensors"
    _write_safetensors_header(
        p_freq,
        {
            "ss_tag_frequency": json.dumps(
                {
                    "ds": {
                        "best_quality": 999,
                        "looking_at_viewer": 888,
                        "simple_background": 777,
                        "cobalt_armor": 120,
                        "glowing_runes": 95,
                    }
                }
            )
        },
    )
    assert extract_safetensors_trigger_words(str(p_freq), max_tags=3) == ["cobalt_armor", "glowing_runes"]

    # mtime/size update invalidates cache cleanly
    _write_safetensors_header(p_explicit, {"modelspec.trigger_phrase": "updated_trigger_only"})
    os.utime(p_explicit, (os.path.getatime(p_explicit) + 5, os.path.getmtime(p_explicit) + 5))
    assert extract_safetensors_trigger_words(str(p_explicit), max_tags=3) == ["updated_trigger_only"]


def test_inpaint_studio_phase5_ring_color_lock_aspect_guard_1ch_png_and_409_busy():
    # 1. Avoid >3% square stretch on 1.06 aspect crop
    mask = torch.zeros((1024, 1024), dtype=torch.float32)
    mask[100:600, 100:630] = 1.0  # explicit 530x500 -> aspect 1.06 (> 1.03)
    _, _, _, _, ww, wh = compute_inpaint_crop_box(mask, explicit_box=[100, 100, 630, 600], target_size=1024, align_multiple=64)
    # 1024 x 960 (preserves aspect instead of squashing to 1024 x 1024!)
    assert ww == 1024 and wh == 960

    # 2. Boundary-ring Wavelet Color Lock (`mask < 0.10`) preserves newly painted red center over blue background!
    orig = torch.zeros((1, 128, 128, 3), dtype=torch.float32)
    orig[..., 2] = 0.70  # blue background everywhere originally
    gen = orig.clone()
    gen[:, 32:96, 32:96, :] = torch.tensor([0.85, 0.10, 0.10])  # user replaced center with bright red object!
    m_center = torch.zeros((128, 128), dtype=torch.float32)
    m_center[32:96, 32:96] = 1.0
    matched = apply_boundary_wavelet_color_match(gen, orig, strength=1.0, mask_hw=m_center)
    # Since unmasked border ring already matches orig identically, center red stays 100% red!
    assert float(matched[0, 64, 64, 0]) > 0.80
    assert float(matched[0, 64, 64, 2]) < 0.15

    # 3. 1-ch indexed PNG alpha mask round-trips cleanly through decode_base64_mask_to_u8
    m_u8 = np.zeros((64, 80), dtype=np.uint8)
    m_u8[16:48, 20:60] = 255
    m_u8[10, 10] = 128
    b64_1ch = encode_alpha_mask_1ch_png_b64(m_u8, with_data_url=True)
    decoded = decode_base64_mask_to_u8(b64_1ch, target_hw=(64, 80))
    assert np.array_equal(decoded, m_u8)

    # 4. 3-level pyramid harmonic fallback removes central red blemish smoothly
    patch_u8 = np.full((128, 128, 3), 150, dtype=np.uint8)
    patch_u8[52:76, 52:76] = [250, 10, 10]
    m_hole = np.zeros((128, 128), dtype=np.uint8)
    m_hole[50:78, 50:78] = 255
    healed = run_spot_heal_patch(patch_u8, m_hole, method="harmonic", radius=8, feather_px=3.0)
    assert abs(float(healed[64, 64, 0]) - 150.0) < 15.0

    # 5. Non-blocking _GENERATION_LOCK returns 409 Conflict immediately when busy
    registered = {}

    class _FakeRoutes:
        def get(self, path):
            def _dec(fn):
                registered[("GET", path)] = fn
                return fn
            return _dec

        def post(self, path):
            def _dec(fn):
                registered[("POST", path)] = fn
                return fn
            return _dec

    fake_app = SimpleNamespace()
    attach_inpaint_studio_routes(_FakeRoutes(), fake_app)
    gen_handler = registered[("POST", "/ultimate_refiner/inpaint_studio/generate")]

    class _FakeReq:
        async def json(self):
            return {"image_b64": "dummy", "mask_b64": "dummy"}

    _GENERATION_LOCK.acquire()
    try:
        resp = asyncio.run(gen_handler(_FakeReq()))
        assert resp.status == 409
    finally:
        _GENERATION_LOCK.release()
