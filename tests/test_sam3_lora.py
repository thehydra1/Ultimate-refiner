"""Unit tests for the runtime ComfyUI SAM 3.1 LoRA loader (`core/sam3_lora.py`) & Smart Detailer integration."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from core.sam3_lora import (
    LoRALinear,
    apply_sam3_lora_to_detector,
    inject_sam3_lora,
    load_sam3_lora_file,
    save_sam3_lora_file,
)
from core.smart_detailer import SAM3_LORA_NONE_CHOICE, _sync_active_sam3_lora, clear_sam3_detailer_caches
from nodes.smart_detailer_node import UltimateRefinerSmartDetailer


class _MockSplitMHA(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class _MockEncoderLayer(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.self_attn = _MockSplitMHA(d)
        self.cross_attn_image = _MockSplitMHA(d)
        self.linear1 = nn.Linear(d, d * 2)
        self.linear2 = nn.Linear(d * 2, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(torch.relu(self.linear1(self.self_attn(x) + self.cross_attn_image(x))))


class _MockViTBlock(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(d, d * 3)
        self.attn.proj = nn.Linear(d, d)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(d, d * 2)
        self.mlp.fc2 = nn.Linear(d * 2, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.attn.qkv(x)[..., : x.shape[-1]]
        return self.mlp.fc2(torch.relu(self.mlp.fc1(self.attn.proj(q))))


class _MockSAM3Detector(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        vb = nn.Module()
        vb.trunk = nn.Module()
        vb.trunk.blocks = nn.ModuleList([_MockViTBlock(d) for _ in range(32)])
        self.backbone = nn.ModuleDict(
            {
                "vision_backbone": vb,
                "language_backbone": nn.ModuleDict({"resizer": nn.Linear(d, d)}),
            }
        )
        self.transformer = nn.Module()
        self.transformer.encoder = nn.Module()
        self.transformer.encoder.layers = nn.ModuleList([_MockEncoderLayer(d) for _ in range(2)])
        self.transformer.decoder = nn.Module()
        self.transformer.decoder.layers = nn.ModuleList([_MockEncoderLayer(d) for _ in range(2)])
        self.dot_prod_scoring = nn.Module()
        self.dot_prod_scoring.hs_proj = nn.Linear(d, d)
        self.dot_prod_scoring.prompt_proj = nn.Linear(d, d)
        self.segmentation_head = nn.Module()
        self.segmentation_head.cross_attend_prompt = _MockSplitMHA(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone["vision_backbone"].trunk.blocks[31](x)
        h = self.backbone["language_backbone"]["resizer"](h)
        h = self.transformer.encoder.layers[0](h)
        h = self.dot_prod_scoring.hs_proj(h)
        h = self.segmentation_head.cross_attend_prompt(h)
        return h


def test_sam3_lora_save_apply_strength_and_remove(tmp_path: Path) -> None:
    torch.manual_seed(0)
    det = _MockSAM3Detector(d=16)
    x = torch.randn(2, 4, 16)
    with torch.no_grad():
        base_out = det(x).clone()

    mgr = inject_sam3_lora(det, preset="grounding+vision_top", rank=4, alpha=4.0, dropout=0.0)
    with torch.no_grad():
        assert torch.allclose(det(x), base_out, atol=1e-6)
        for m in mgr.detector_modules.values():
            m.lora_B.fill_(0.15)
        lora_out = det(x).clone()
    assert not torch.allclose(lora_out, base_out, atol=1e-5)

    lora_path = str(tmp_path / "sam3_runtime_test.safetensors")
    save_sam3_lora_file(mgr, lora_path, dtype=torch.float32)
    sd, meta = load_sam3_lora_file(lora_path)
    assert meta["format"] == "ultimate_refiner_sam3_lora" and len(sd) > 0

    mgr.remove()
    assert not isinstance(det.backbone["language_backbone"]["resizer"], LoRALinear)

    reloaded = apply_sam3_lora_to_detector(det, lora_path, strength=0.0)
    with torch.no_grad():
        assert torch.allclose(det(x), base_out, atol=1e-6)
    reloaded.set_strength(1.0)
    with torch.no_grad():
        assert torch.allclose(det(x), lora_out, atol=1e-5)
    reloaded.remove()


def test_smart_detailer_optional_sam3_lora_inputs_and_sync(tmp_path: Path) -> None:
    inputs = UltimateRefinerSmartDetailer.INPUT_TYPES()
    assert "sam3_lora_opt" in inputs["optional"]
    assert "sam3_lora_strength_opt" in inputs["optional"]
    assert inputs["optional"]["sam3_lora_opt"][1]["default"] == SAM3_LORA_NONE_CHOICE

    det = _MockSAM3Detector(d=16)
    x = torch.randn(1, 4, 16)
    with torch.no_grad():
        base_out = det(x).clone()

    mgr = inject_sam3_lora(det, preset="grounding", rank=4, alpha=4.0, dropout=0.0)
    with torch.no_grad():
        for m in mgr.detector_modules.values():
            m.lora_B.fill_(0.25)
    lora_file = str(tmp_path / "furry_test.safetensors")
    save_sam3_lora_file(mgr, lora_file, dtype=torch.float32)
    mgr.remove()

    _sync_active_sam3_lora(det, lora_file, 1.0)
    with torch.no_grad():
        assert not torch.allclose(det(x), base_out, atol=1e-5)

    _sync_active_sam3_lora(det, SAM3_LORA_NONE_CHOICE, 1.0)
    with torch.no_grad():
        assert torch.allclose(det(x), base_out, atol=1e-6)
    clear_sam3_detailer_caches()


def test_tight_silhouette_blend_mask_and_smart_detailer_mode() -> None:
    from core.smart_detailer import build_seamless_blend_mask
    from nodes.smart_detailer_node import DETAILER_MASK_MODES

    inputs = UltimateRefinerSmartDetailer.INPUT_TYPES()
    assert "mask_mode_opt" in inputs["optional"]
    assert inputs["optional"]["mask_mode_opt"][0] == DETAILER_MASK_MODES

    # Tight silhouette mask must stay noticeably tighter around a central object than soft context mode
    H, W = 128, 128
    obj_mask = torch.zeros((H, W), dtype=torch.float32)
    obj_mask[44:84, 44:84] = 1.0
    soft_m = build_seamless_blend_mask(obj_mask, (44, 44, 84, 84), H, W, feather_frac=0.15, tight_silhouette=False)
    tight_m = build_seamless_blend_mask(obj_mask, (44, 44, 84, 84), H, W, feather_frac=0.10, tight_silhouette=True)
    # Interior stays strong (>0.9), while outer spill stays strictly smaller in tight mode
    assert float(tight_m[0, 64, 64, 0]) > 0.92
    assert float(tight_m.sum()) < float(soft_m.sum())
    # Both stay 0.0 at crop edges
    assert float(tight_m[0, 0, :, 0].max()) == 0.0
    assert float(tight_m[0, -1, :, 0].max()) == 0.0


def test_inpaint_studio_smart_mask_backend_and_catalog() -> None:
    from core.inpaint_studio import (
        decode_base64_mask_to_u8,
        get_inpaint_studio_catalog,
        run_inpaint_studio_smart_mask,
    )

    cat = get_inpaint_studio_catalog()
    assert "sam3_models" in cat and "sam3_loras" in cat

    img = torch.zeros((96, 128, 3), dtype=torch.float32)

    def _mock_smart_mask(**kwargs):
        m = torch.zeros((96, 128), dtype=torch.float32)
        m[20:60, 30:90] = 1.0
        return m, [{"label": kwargs["prompt"] or kwargs["mode"], "score": 0.91, "box": [30, 20, 90, 60]}]

    res = run_inpaint_studio_smart_mask(
        image_hwc=img,
        mode="text",
        prompt="dragon wings",
        sam3_lora="sam3_furry_pilot_v1.safetensors",
        sam3_lora_strength=0.75,
        _override_fn=_mock_smart_mask,
    )
    assert res["ok"] is True
    assert res["count"] == 1
    assert res["coverage_pct"] > 10.0
    assert res["mask_rgba_b64"].startswith("data:image/png;base64,")
    decoded = decode_base64_mask_to_u8(res["mask_rgba_b64"], target_hw=(96, 128))
    assert decoded[40, 60] == 255 and decoded[5, 5] == 0


def test_sam3_lora_header_only_metadata_and_120_concept_scaling(tmp_path) -> None:
    from core.sam3_lora import (
        embed_sam3_lora_metadata,
        inject_sam3_lora,
        load_sam3_lora_file,
        parse_sam3_lora_tag_metadata,
        read_safetensors_header_metadata,
        read_sam3_lora_metadata,
        save_sam3_lora_file,
    )

    det = _MockSAM3Detector()
    mgr = inject_sam3_lora(det, preset="grounding", rank=4, alpha=4.0)
    lora_path = str(tmp_path / "large_concepts_lora.safetensors")
    save_sam3_lora_file(mgr, lora_path)

    # Before embedding: no tags
    empty_meta = read_sam3_lora_metadata(lora_path)
    assert empty_meta["has_embedded_tags"] is False
    assert empty_meta["concepts"] == []

    # Embed 120 synthetic concepts across 4 categories + aliases + quick pills + strength
    concepts = [f"part_{i:03d}" for i in range(120)]
    groups = {
        "Group A": concepts[:30],
        "Group B": concepts[30:60],
        "Group C": concepts[60:90],
        "Group D": concepts[90:120],
    }
    pills = [
        {"label": "Primary", "prompt": "part_000, part_001"},
        {"label": "Secondary", "prompt": "part_030"},
    ]
    counts = {c: 200 - i for i, c in enumerate(concepts)}
    aliases = {"part_000": ["alias_alpha", "alias_beta"]}

    before_sd, _ = load_sam3_lora_file(lora_path)
    embed_sam3_lora_metadata(
        lora_path,
        concepts=concepts,
        concept_groups=groups,
        quick_pills=pills,
        concept_counts=counts,
        aliases=aliases,
        recommended_strength=0.75,
    )
    after_sd, _ = load_sam3_lora_file(lora_path)
    for k in before_sd:
        assert torch.equal(before_sd[k], after_sd[k])

    raw_hdr = read_safetensors_header_metadata(lora_path)
    assert "sam3_concepts" in raw_hdr
    parsed = read_sam3_lora_metadata(lora_path)
    assert parsed["has_embedded_tags"] is True
    assert len(parsed["concepts"]) == 120
    assert list(parsed["groups"].keys()) == ["Group A", "Group B", "Group C", "Group D"]
    assert parsed["quick_pills"][0] == {"label": "Primary", "prompt": "part_000, part_001"}
    assert parsed["aliases"]["part_000"] == ["alias_alpha", "alias_beta"]
    assert parsed["counts"]["part_000"] == 200
    assert parsed["recommended_strength"] == 0.75

    # Community fallback keys (CSV, JSON list, nested ss_tag_frequency)
    fb_csv = parse_sam3_lora_tag_metadata({"tags": "alpha, beta, gamma"})
    assert fb_csv["has_embedded_tags"] is True
    assert fb_csv["concepts"] == ["alpha", "beta", "gamma"]
    assert len(fb_csv["quick_pills"]) == 3

    fb_freq = parse_sam3_lora_tag_metadata(
        {"ss_tag_frequency": '{"ds": {"rare_item": 5, "common_item": 42}}'}
    )
    assert fb_freq["concepts"] == ["common_item", "rare_item"]
    assert fb_freq["counts"]["common_item"] == 42


def test_sam3_lora_tags_info_and_separate_group_queries(tmp_path, monkeypatch) -> None:
    import core.smart_detailer as sd_mod
    from core.sam3_lora import embed_sam3_lora_metadata, inject_sam3_lora, save_sam3_lora_file

    # 1. Base default fallback when no LoRA is selected
    base_info = sd_mod.get_sam3_lora_tags_info(sd_mod.SAM3_LORA_NONE_CHOICE)
    assert base_info["has_embedded_tags"] is False
    assert base_info["source"] == "base_default"
    assert len(base_info["quick_pills"]) >= 4

    # 2. Embedded tags loaded dynamically from file path
    det = _MockSAM3Detector()
    mgr = inject_sam3_lora(det, preset="grounding", rank=4, alpha=4.0)
    lora_path = str(tmp_path / "custom_tags_lora.safetensors")
    save_sam3_lora_file(mgr, lora_path)
    embed_sam3_lora_metadata(
        lora_path,
        concepts=["tag_one", "tag_two", "tag_three"],
        concept_groups={"Category X": ["tag_one", "tag_two"], "Category Y": ["tag_three"]},
        quick_pills=[{"label": "Pair", "prompt": "tag_one, tag_two"}],
        recommended_strength=0.8,
    )
    info = sd_mod.get_sam3_lora_tags_info(lora_path)
    assert info["has_embedded_tags"] is True
    assert info["concepts"] == ["tag_one", "tag_two", "tag_three"]
    assert info["recommended_strength"] == 0.8

    # 3. Verify comma-separated pill prompts & explicit group lists query each member separately and union masks
    seen_custom_hints = []
    seen_max_dets = []

    def _fake_detect_regions(**kwargs):
        seen_custom_hints.append(kwargs["custom_hint"])
        seen_max_dets.append(kwargs["max_detections"])
        groups = sd_mod.resolve_target_concept_groups(kwargs["target_area"], kwargs["custom_hint"])
        # Confirm every member is its own separate single-hint ConceptGroup (never collapsed into one query)
        assert all(len(g.hints) == 1 for g in groups)
        out = []
        for idx, g in enumerate(groups):
            m = torch.zeros((64, 64), dtype=torch.float32)
            y0 = min(48, idx * 12)
            m[y0 : y0 + 10, 10:30] = 1.0
            out.append(
                sd_mod.DetectionRegion(
                    x1=10.0, y1=float(y0), x2=30.0, y2=float(y0 + 10),
                    score=0.9, group_id=g.group_id, label=g.hints[0], mask=m,
                )
            )
        return out

    monkeypatch.setattr(sd_mod, "detect_regions_sam3", _fake_detect_regions)
    img = torch.zeros((64, 64, 3), dtype=torch.float32)
    mask_hw, meta = sd_mod.generate_smart_mask_sam3(
        image_hwc=img,
        sam3_name="mock_sam3.safetensors",
        mode="text",
        prompts=["tag_one", "tag_two", "tag_three", "tag_four"],
        confidence=0.4,
    )
    assert seen_custom_hints == ["tag_one, tag_two, tag_three, tag_four"]
    assert seen_max_dets[0] >= 16
    assert [r["label"] for r in meta] == ["tag_one", "tag_two", "tag_three", "tag_four"]
    # Union covers all 4 disjoint bands
    assert float(mask_hw[4, 20]) == 1.0 and float(mask_hw[40, 20]) == 1.0
