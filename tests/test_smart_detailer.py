import weakref
import torch

from __init__ import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from core.smart_detailer import (
    CROP_SIZE_PRESETS,
    DETAILER_TARGET_PRESETS,
    SAM3_AUTO_DOWNLOAD_CHOICE,
    SAM3_DEFAULT_FILENAME,
    SAM3_DEFAULT_HF_URL,
    SAM3_NONE_CHOICE,
    DetectionRegion,
    build_seamless_blend_mask,
    compute_context_crop_box,
    deduplicate_and_filter_detections,
    detections_from_mask,
    discover_sam3_checkpoints,
    download_sam3_checkpoint,
    parse_custom_sam3_hints,
    render_detection_preview,
    resolve_crop_size_px,
    resolve_sam3_checkpoint_path,
    resolve_target_concept_groups,
)
from nodes.smart_detailer_node import UltimateRefinerSmartDetailer


def test_smart_detailer_registered_and_tooltips():
    assert "UltimateRefinerSmartDetailer" in NODE_CLASS_MAPPINGS
    assert NODE_DISPLAY_NAME_MAPPINGS["UltimateRefinerSmartDetailer"] == "Ultimate Refiner - Smart Detailer (SAM3)"
    cls = NODE_CLASS_MAPPINGS["UltimateRefinerSmartDetailer"]
    assert cls.CATEGORY == "Hydra's Refiner Nodes"
    assert cls.ESSENTIALS_CATEGORY == "Hydra's Refiner Nodes"
    assert len(cls.SEARCH_ALIASES) > 0
    assert cls.DESCRIPTION

    inp = cls.INPUT_TYPES()
    for section in ("required", "optional"):
        for name, spec in inp[section].items():
            assert isinstance(spec[1], dict) and spec[1].get("tooltip"), f"Missing tooltip on {section}.{name}"


def test_target_presets_and_custom_hint_parsing():
    # Universal Faces expands into multi-hint anthro + human + anime concepts
    g_face = resolve_target_concept_groups("Faces (Universal — Human + Anthro + Anime)")
    assert len(g_face) == 1
    assert "face" in g_face[0].hints
    assert "animal head" in g_face[0].hints

    g_anthro = resolve_target_concept_groups("Anthro / Furry Head & Muzzle")
    assert len(g_anthro) == 1
    assert "animal head" in g_anthro[0].hints
    assert "muzzle" in g_anthro[0].hints

    # Multi-area combo includes faces + hands + feet/hooves in 1 pass
    g_all = resolve_target_concept_groups("Faces + Hands / Paws + Feet / Hooves")
    assert [g.group_id for g in g_all] == ["face", "hands", "feet"]
    assert "tail" in g_all[1].exclude_hints
    assert "hoof" in g_all[2].hints and "hooves" in g_all[2].hints
    assert "tail" in g_all[2].exclude_hints and "hand" in g_all[2].exclude_hints

    # Custom :N count syntax
    parsed = parse_custom_sam3_hints("wolf face:2, paw:4, dragon eye")
    assert parsed == [("wolf face", 2), ("paw", 4), ("dragon eye", 4)]
    g_custom = resolve_target_concept_groups("Custom Hint (SAM3 Text)", "wolf face:2, eye:2")
    assert len(g_custom) == 2
    assert g_custom[0].max_per_hint == 2
    assert g_custom[1].pair_nearby is True

    assert resolve_crop_size_px("768 (Ultra Fast — 0.6s/region)") == 768
    assert resolve_crop_size_px("896 (Fast — Balanced)") == 896
    assert resolve_crop_size_px("1024 (SDXL Native Square — Recommended)") == 1024


def test_nms_merges_overlapping_anthro_and_human_face_hits():
    groups = resolve_target_concept_groups("Faces (Universal — Human + Anthro + Anime)")
    H, W = 1024, 1024
    m1 = torch.zeros(H, W)
    m1[100:300, 200:400] = 1.0
    m2 = torch.zeros(H, W)
    m2[110:310, 210:420] = 1.0

    raw = [
        DetectionRegion(200, 100, 400, 300, 0.85, "face", "face", mask=m1),
        DetectionRegion(210, 110, 420, 310, 0.78, "face", "face", mask=m2),
        # Tiny 10x10 noise speck -> should be filtered out
        DetectionRegion(10, 10, 20, 20, 0.99, "face", "face"),
        # Oversized 900x900 box (>58% canvas) -> should be skipped since Highres Fix already handled it
        DetectionRegion(50, 50, 950, 950, 0.95, "face", "face"),
    ]
    kept = deduplicate_and_filter_detections(raw, img_w=W, img_h=H, groups=groups, max_detections=4)
    assert len(kept) == 1
    assert kept[0].x1 == 200 and kept[0].x2 == 420
    assert kept[0].score == 0.85
    assert kept[0].mask is not None and float(kept[0].mask[305, 410]) == 1.0


def test_eye_pair_grouping_merges_nearby_eyes_and_skips_inside_face():
    # 1. Eyes Only mode: left & right eye close together merge into 1 symmetrical pair crop
    g_eyes = resolve_target_concept_groups("Eyes Only (Paired Symmetry)")
    raw_eyes = [
        DetectionRegion(300, 240, 360, 280, 0.82, "eyes", "eyes"),
        DetectionRegion(410, 244, 470, 284, 0.80, "eyes", "eyes"),
    ]
    kept_eyes = deduplicate_and_filter_detections(raw_eyes, img_w=1024, img_h=1024, groups=g_eyes, max_detections=4)
    assert len(kept_eyes) == 1
    assert kept_eyes[0].x1 == 300 and kept_eyes[0].x2 == 470

    # 2. Faces + Eyes mode: eye pair fully inside a kept face crop is suppressed (no double-detailing)
    g_both = resolve_target_concept_groups("Faces + Eyes (Best All-Round)")
    raw_both = [
        DetectionRegion(240, 160, 520, 440, 0.90, "face", "face"),
        DetectionRegion(300, 240, 360, 280, 0.82, "eyes", "eyes"),
        DetectionRegion(410, 244, 470, 284, 0.80, "eyes", "eyes"),
    ]
    kept_both = deduplicate_and_filter_detections(raw_both, img_w=1024, img_h=1024, groups=g_both, max_detections=4)
    assert len(kept_both) == 1
    assert kept_both[0].group_id == "face"


def test_tail_and_hand_exclusions_eliminate_false_positives():
    groups = resolve_target_concept_groups("Faces + Hands / Paws + Feet / Hooves")
    raw = [
        # Genuine wolf hand at (300, 500, 400, 585)
        DetectionRegion(300, 500, 400, 585, 0.88, "hands", "hand/paw"),
        # Fluffy tail falsely tagged as paw (0.62) and hoof (0.75)
        DetectionRegion(10, 700, 85, 800, 0.62, "hands", "hand/paw"),
        DetectionRegion(12, 702, 84, 798, 0.75, "feet", "foot/hoof"),
        # Genuine hoof at bottom of frame (not overlapping tail or hand)
        DetectionRegion(420, 820, 510, 920, 0.81, "feet", "foot/hoof"),
        # Hand falsely tagged as foot with lower score than hand
        DetectionRegion(302, 502, 398, 584, 0.60, "feet", "foot/hoof"),
    ]
    excl = {
        "tail": [DetectionRegion(10, 700, 86, 802, 0.90, "_excl_tail", "tail")],
        "hand": [DetectionRegion(300, 500, 400, 585, 0.88, "_excl_hand", "hand")],
    }
    kept = deduplicate_and_filter_detections(
        raw, img_w=1024, img_h=1024, groups=groups, max_detections=6, exclusion_boxes=excl
    )
    labels_boxes = [(d.group_id, int(d.x1), int(d.y1)) for d in kept]
    assert ("hands", 300, 500) in labels_boxes
    assert ("feet", 420, 820) in labels_boxes
    assert len(kept) == 2, f"Expected only genuine hand + genuine hoof, got: {labels_boxes}"


    # Also verify pixel-mask-accurate tail exclusion: a real hand hanging near a big diagonal
    # tail bounding box MUST be kept when its pixel mask does not overlap the tail pixels!
    H_m, W_m = 256, 256
    tail_mask = torch.zeros(H_m, W_m)
    tail_mask[140:240, 20:160] = 1.0  # lower diagonal tail
    hand_near_tail_mask = torch.zeros(H_m, W_m)
    hand_near_tail_mask[100:135, 30:70] = 1.0  # hanging hand just above tail pixels, inside tail's loose bbox
    paw_on_tail_mask = torch.zeros(H_m, W_m)
    paw_on_tail_mask[160:210, 40:90] = 1.0  # false paw right on top of the tail pixels

    raw_mask_case = [
        DetectionRegion(30, 100, 70, 135, 0.84, "hands", "hand/paw", mask=hand_near_tail_mask),
        DetectionRegion(40, 160, 90, 210, 0.72, "hands", "hand/paw", mask=paw_on_tail_mask),
    ]
    excl_mask_case = {
        "tail": [DetectionRegion(20, 100, 160, 240, 0.91, "_excl_tail", "tail", mask=tail_mask)],
    }
    kept_mask_case = deduplicate_and_filter_detections(
        raw_mask_case, img_w=W_m, img_h=H_m, groups=groups, max_detections=4, exclusion_boxes=excl_mask_case
    )
    assert len(kept_mask_case) == 1
    assert int(kept_mask_case[0].y1) == 100


def test_context_crop_and_seamless_blend_mask_zero_at_borders():
    det = DetectionRegion(200, 180, 380, 340, 0.88, "face", "face")
    x1, y1, x2, y2, work_w, work_h = compute_context_crop_box(
        det, img_w=1280, img_h=1600, crop_padding=1.35, target_long_side=1024, align_multiple=32
    )
    assert 0 <= x1 < x2 <= 1280
    assert 0 <= y1 < y2 <= 1600
    # Fixed 1:1 square bucket prevents torch.compile Inductor recompilations across varying detections!
    assert (work_w, work_h) == (1024, 1024)

    # Even a rectangular hand/paw detection expands symmetrically into a 1:1 square 1024x1024 bucket!
    rect_det = DetectionRegion(500, 1000, 580, 1140, 0.90, "hands", "hand/paw")
    rx1, ry1, rx2, ry2, rw, rh = compute_context_crop_box(
        rect_det, img_w=1568, img_h=2016, crop_padding=1.35, target_long_side=1024, align_multiple=32
    )
    assert (rw, rh) == (1024, 1024)
    assert abs((rx2 - rx1) - (ry2 - ry1)) <= 2

    crop_h, crop_w = y2 - y1, x2 - x1
    full_ones = torch.ones(crop_h, crop_w)
    blend = build_seamless_blend_mask(full_ones, (det.x1 - x1, det.y1 - y1, det.x2 - x1, det.y2 - y1), crop_h, crop_w)
    assert tuple(blend.shape) == (1, crop_h, crop_w, 1)
    # All 4 border edges MUST fade strictly to 0.0 so a rectangular seam can never show!
    assert float(blend[0, 0, :, 0].max()) == 0.0
    assert float(blend[0, -1, :, 0].max()) == 0.0
    assert float(blend[0, :, 0, 0].max()) == 0.0
    assert float(blend[0, :, -1, 0].max()) == 0.0
    assert float(blend[0, crop_h // 2, crop_w // 2, 0]) > 0.9


def test_smart_detailer_end_to_end_mock_mask_and_zero_ref_cycles():
    class _StubModel:
        def __init__(self):
            self.model_options = {"transformer_options": {"patches": {"output_block_patch": ["x"]}}}

        def clone(self):
            c = _StubModel()
            c.model_options = {"transformer_options": {"patches": {"output_block_patch": ["x"]}}}
            return c

    node = UltimateRefinerSmartDetailer()
    img = torch.full((2, 512, 512, 3), 0.4, dtype=torch.float32)
    mask = torch.zeros((2, 512, 512), dtype=torch.float32)
    mask[:, 150:280, 180:310] = 1.0

    calls = []

    def fake_sample(work_crop, work_model, pos, neg, vae, seed, steps, cfg, sampler, scheduler, denoise):
        calls.append((tuple(work_crop.shape), work_model.model_options.get("_ur_in_tiled_upscaler")))
        return (work_crop + 0.15).clamp(0.0, 1.0)

    m = _StubModel()
    m_weak = weakref.ref(m)
    out_img, out_mask, out_prev = node.detail_image(
        image=img,
        model=m,
        positive=[[torch.zeros(1, 4, 8), {"width": 512, "height": 512}]],
        negative=[[torch.zeros(1, 4, 8), {"width": 512, "height": 512}]],
        vae=None,
        sam3_model=SAM3_NONE_CHOICE,
        crop_size="768 (Fast)",
        denoise=0.35,
        color_lock=0.50,
        mask_opt=mask,
        _sample_override_fn=fake_sample,
    )
    del m
    assert m_weak() is None, "SmartDetailer retained a reference to input model!"

    assert len(calls) == 2
    assert all(flag is True for _, flag in calls)
    assert tuple(out_img.shape) == (2, 512, 512, 3)
    assert tuple(out_mask.shape) == (2, 512, 512)
    assert tuple(out_prev.shape) == (2, 512, 512, 3)
    # Center of mask was detailed while far corner remained untouched
    assert float((out_img[0, 215, 245] - img[0, 215, 245]).abs().max()) > 0.01
    assert float((out_img[0, 5, 5] - img[0, 5, 5]).abs().max()) == 0.0


def test_large_highres_faces_detail_at_768_896_and_1024_without_skipping():
    """
    Large faces after Highres Fix (e.g. 750x750 face inside a 2016x1568 landscape image) must NOT
    be skipped when crop_size is 768, 896, or 1024, and excess padding should taper cleanly instead
    of ballooning the crop to the entire frame height.
    """
    big_face = DetectionRegion(
        x1=600, y1=200, x2=1350, y2=950, score=0.92, group_id="face", label="face", padding_mult=1.15
    )
    for target in (768, 896, 1024):
        cx1, cy1, cx2, cy2, ww, wh = compute_context_crop_box(
            big_face, img_w=2016, img_h=1568, crop_padding=1.40, target_long_side=target, align_multiple=32
        )
        assert ww == target and wh == target
        crop_side = cx2 - cx1
        # Tapered padding keeps crop tight (~885-1024px) rather than ballooning to 750 * 1.61 = 1208px
        assert crop_side >= 750
        assert crop_side <= max(target, int(750 * 1.20)) + 4

    # Verify real non-override skip logic only skips degenerate >=85% full-frame boxes
    node_src = open("nodes/smart_detailer_node.py", "r", encoding="utf-8").read()
    assert "det_area_frac >= 0.85" in node_src
    assert "already >= %dpx target" not in node_src


def test_sam3_auto_download_choice_and_atomic_download(tmp_path):
    """Auto-download option must be exposed, use ungated Comfy-Org/sam3.1 URL, download atomically, and skip if already present."""
    import io

    choices = discover_sam3_checkpoints()
    assert SAM3_AUTO_DOWNLOAD_CHOICE in choices
    assert SAM3_NONE_CHOICE in choices
    assert "huggingface.co/Comfy-Org/sam3.1/" in SAM3_DEFAULT_HF_URL

    payload = b"SAM3_TEST_BYTES" * 128
    calls = []

    class _FakeResp(io.BytesIO):
        def __init__(self, data):
            super().__init__(data)
            self.headers = {"Content-Length": str(len(data))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_urlopen(req, timeout=60):
        calls.append(req.full_url)
        return _FakeResp(payload)

    dest = download_sam3_checkpoint(
        dest_dir=str(tmp_path),
        url=SAM3_DEFAULT_HF_URL,
        filename=SAM3_DEFAULT_FILENAME,
        min_bytes=1024,
        _urlopen_fn=_fake_urlopen,
    )
    assert len(calls) == 1
    assert open(dest, "rb").read() == payload
    assert not (tmp_path / (SAM3_DEFAULT_FILENAME + ".part")).exists()

    # Second call sees existing file and skips download cleanly
    dest2 = download_sam3_checkpoint(
        dest_dir=str(tmp_path),
        url=SAM3_DEFAULT_HF_URL,
        filename=SAM3_DEFAULT_FILENAME,
        min_bytes=1024,
        _urlopen_fn=_fake_urlopen,
    )
    assert dest2 == dest
    assert len(calls) == 1

    # resolve_sam3_checkpoint_path delegates to download_fn when Auto-Download is selected
    dl_triggered = []
    resolved = resolve_sam3_checkpoint_path(
        SAM3_AUTO_DOWNLOAD_CHOICE,
        allow_auto_download=True,
        _download_fn=lambda: (dl_triggered.append(True) or dest),
    )
    assert resolved == dest
    assert dl_triggered == [True]
