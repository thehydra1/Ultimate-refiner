import gc
import os
import weakref

import numpy as np
import pytest
import torch

from core.inpaint_studio import (
    _STUDIO_PATCHED_CACHE,
    apply_differential_diffusion_patch,
    build_step_based_inpaint_sigmas,
    build_stitch_alpha_mask,
    clear_inpaint_studio_caches,
    compute_effective_inpaint_steps,
    compute_inpaint_crop_box,
    decode_base64_image_to_tensor,
    decode_base64_mask_to_tensor,
    encode_tensor_to_png_b64,
    encode_u8_to_png_b64,
    load_custom_styles_file,
    process_inpaint_mask,
    run_inpaint_generation,
    run_spot_heal_patch,
    save_custom_styles_file,
    save_image_to_comfy_output,
)


class _DummyModelSampling:
    sigma_min = torch.tensor(0.029)

    def timestep(self, sigma):
        return sigma * 100.0


class _DummyInnerModel:
    def __init__(self):
        self.model_sampling = _DummyModelSampling()


class _StubPatcher:
    def __init__(self):
        self.model = _DummyInnerModel()
        self.inner_model = self.model
        self.model_options = {}

    def clone(self):
        c = _StubPatcher()
        c.model = self.model
        c.inner_model = self.inner_model
        c.model_options = dict(self.model_options)
        return c

    def set_model_denoise_mask_function(self, fn):
        self.model_options["denoise_mask_function"] = fn


def test_base64_rgb_and_alpha_mask_roundtrip():
    img = torch.linspace(0.0, 1.0, 64 * 48 * 3).reshape(48, 64, 3)
    b64 = encode_tensor_to_png_b64(img, with_data_url=True)
    dec = decode_base64_image_to_tensor(b64)
    assert dec.shape == (48, 64, 3)
    assert torch.allclose(dec, img, atol=1.0 / 255.0 + 1e-4)

    # Simulate HTML5 transparent canvas where purple brush stroke encodes mask via alpha
    rgba = np.zeros((48, 64, 4), dtype=np.uint8)
    rgba[10:25, 20:40, 0] = 192
    rgba[10:25, 20:40, 1] = 132
    rgba[10:25, 20:40, 2] = 252
    rgba[10:25, 20:40, 3] = 255
    mask_b64 = encode_u8_to_png_b64(rgba, with_data_url=True)
    m = decode_base64_mask_to_tensor(mask_b64, target_hw=(48, 64))
    assert m.shape == (48, 64)
    assert float(m[15, 30]) > 0.99
    assert float(m[0, 0]) < 0.01


def test_process_inpaint_mask_solid_core_and_outward_feather():
    # Thin 16px stroke: outward-feathered solid-core mask must preserve 1.0 in core while tapering smoothly outside!
    mask = torch.zeros((128, 128), dtype=torch.float32)
    mask[56:72, 56:72] = 1.0

    grown = process_inpaint_mask(mask, grow_px=6, feather_px=0.0)
    shrunk = process_inpaint_mask(mask, grow_px=-4, feather_px=0.0)
    feathered = process_inpaint_mask(mask, grow_px=0, feather_px=14.0)

    assert float(grown.sum()) > float(mask.sum())
    assert float(shrunk.sum()) < float(mask.sum())
    # Painted interior stays strictly 1.0 (never crushed below 1.0 by Gaussian blur!)
    assert float(feathered[56:72, 56:72].min()) == pytest.approx(1.0, abs=1e-5)
    # Outward feathered ramp creates smooth intermediate values strictly outside the core
    mid = ((feathered > 0.05) & (feathered < 0.95)).sum().item()
    assert mid > 50
    # Small-feature spill protection: pixels far (>14px) from a 16px mask must stay ~0.0
    assert float(feathered[38, 64]) < 0.02


def test_step_based_inpaint_strength_and_sigma_slicing():
    assert compute_effective_inpaint_steps(24, 0.35) == 8
    assert compute_effective_inpaint_steps(24, 0.60) == 14
    assert compute_effective_inpaint_steps(24, 1.00) == 24
    assert compute_effective_inpaint_steps(28, 0.30) == 8

    ms = _DummyModelSampling()
    full_24 = torch.linspace(14.0, 0.0, steps=25)
    sigs_35 = build_step_based_inpaint_sigmas(ms, "normal", 24, 0.35, _calc_sigmas_fn=lambda *_: full_24)
    assert sigs_35 is not None
    assert len(sigs_35) == 9  # 8 actual steps + terminal 0
    assert torch.allclose(sigs_35, full_24[-9:])


def test_auto_smart_region_resolution_avoids_blowing_up_small_eye():
    # 60x60 eye mask on 1024x1024 image should get wide context (~448px) and sweet-spot 640x640 (NOT 1024x1024!)
    mask = torch.zeros((1024, 1024), dtype=torch.float32)
    mask[300:360, 420:480] = 1.0
    x1, y1, x2, y2, ww, wh = compute_inpaint_crop_box(mask, context_padding=1.65, target_size="auto")
    assert (x2 - x1) >= 440 and (y2 - y1) >= 440
    assert ww == 640 and wh == 640

    # Large 800x800 region on 1024x1024 image smoothly scales up to 1024x1024
    big_mask = torch.zeros((1024, 1024), dtype=torch.float32)
    big_mask[100:900, 100:900] = 1.0
    _, _, _, _, bww, bwh = compute_inpaint_crop_box(big_mask, context_padding=1.65, target_size="auto")
    assert bww == 1024 and bwh == 1024


@pytest.mark.parametrize("H,W", [(1024, 1024), (1152, 896), (896, 1152)])
def test_compute_inpaint_crop_box_alignment_and_bounds(H, W):
    mask = torch.zeros((H, W), dtype=torch.float32)
    mask[100:260, 120:280] = 1.0

    x1, y1, x2, y2, ww, wh = compute_inpaint_crop_box(
        mask, context_padding=1.6, target_size=1024, align_multiple=64
    )
    assert 0 <= x1 < x2 <= W
    assert 0 <= y1 < y2 <= H
    assert x1 <= 120 and x2 >= 280
    assert y1 <= 100 and y2 >= 260
    assert ww % 64 == 0 and wh % 64 == 0
    assert max(ww, wh) == 1024

    # Explicit crop box clamped cleanly to image bounds
    ex1, ey1, ex2, ey2, eww, ewh = compute_inpaint_crop_box(
        mask, explicit_box=[-50, 10, 400, 600], target_size=896, align_multiple=64
    )
    assert ex1 == 0 and ey1 == 10 and ex2 == 400 and ey2 == 600
    assert eww % 64 == 0 and ewh % 64 == 0


def test_build_stitch_alpha_mask_interior_fade_and_border_preserve():
    # Interior crop: all 4 edges must taper to 0.0
    ones = torch.ones((128, 128), dtype=torch.float32)
    alpha_inner = build_stitch_alpha_mask(ones, crop_box=(100, 100, 228, 228), full_hw=(512, 512), feather_px=16.0)
    assert float(alpha_inner[0, 64]) == pytest.approx(0.0, abs=1e-5)
    assert float(alpha_inner[-1, 64]) == pytest.approx(0.0, abs=1e-5)
    assert float(alpha_inner[64, 0]) == pytest.approx(0.0, abs=1e-5)
    assert float(alpha_inner[64, -1]) == pytest.approx(0.0, abs=1e-5)
    assert float(alpha_inner[64, 64]) == pytest.approx(1.0, abs=1e-5)

    # Top-left image boundary crop: top & left edges stay 1.0 while interior bottom & right fade to 0.0
    alpha_corner = build_stitch_alpha_mask(ones, crop_box=(0, 0, 128, 128), full_hw=(512, 512), feather_px=16.0)
    assert float(alpha_corner[0, 0]) == pytest.approx(1.0, abs=1e-5)
    assert float(alpha_corner[0, 64]) == pytest.approx(1.0, abs=1e-5)
    assert float(alpha_corner[64, 0]) == pytest.approx(1.0, abs=1e-5)
    assert float(alpha_corner[-1, 64]) == pytest.approx(0.0, abs=1e-5)
    assert float(alpha_corner[64, -1]) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("method", ["telea", "ns", "harmonic"])
def test_spot_heal_patch_removes_blemish(method):
    # Smooth uniform skin/fur patch with a bright red blemish in the center
    patch = np.full((96, 96, 3), 140, dtype=np.uint8)
    patch[44:52, 44:52] = [255, 10, 10]
    mask = np.zeros((96, 96), dtype=np.uint8)
    mask[42:54, 42:54] = 255

    healed = run_spot_heal_patch(patch, mask, method=method, radius=6, feather_px=3.0)
    assert healed.shape == (96, 96, 4)
    assert healed.dtype == np.uint8
    # Center pixel should now closely match surrounding gray (140) instead of bright red (255, 10, 10)
    center_rgb = healed[48, 48, :3].astype(np.float32)
    assert abs(float(center_rgb[0]) - 140.0) < 15.0
    assert abs(float(center_rgb[1]) - 140.0) < 15.0
    assert abs(float(center_rgb[2]) - 140.0) < 15.0
    # Alpha should be opaque in healed core and transparent far outside
    assert int(healed[48, 48, 3]) >= 250
    assert int(healed[2, 2, 3]) == 0


def test_differential_diffusion_patch_zero_circular_refs_and_threshold():
    base = _StubPatcher()
    patched = apply_differential_diffusion_patch(base)
    fn = patched.model_options["denoise_mask_function"]
    assert callable(fn)

    # Check threshold math at start vs mid vs end sigma
    sigmas = torch.tensor([10.0, 5.0, 0.029])
    mask = torch.tensor([[[[0.0, 0.4, 0.8, 1.0]]]])
    extra = {"model": patched, "sigmas": sigmas}
    m_start = fn(torch.tensor([10.0]), mask, extra)
    m_mid = fn(torch.tensor([5.0]), mask, extra)
    m_end = fn(torch.tensor([0.029]), mask, extra)
    assert m_start[0, 0, 0].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert m_mid[0, 0, 0].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert m_end[0, 0, 0].tolist() == [1.0, 1.0, 1.0, 1.0]

    # Verify zero circular references (immediate refcount release without cyclic GC)
    wref = weakref.ref(patched)
    del fn, extra, patched
    assert wref() is None


def test_run_inpaint_generation_clean_loras_vpred_and_batch():
    calls = {"ckpt": [], "sampling": [], "clip_skip": [], "loras": [], "sample_seeds": [], "diff_flags": []}

    def fake_ckpt_loader(name):
        calls["ckpt"].append(name)
        return _StubPatcher(), object(), object()

    def fake_sampling_patch(model, samp, zsnr):
        calls["sampling"].append((samp, zsnr))
        return model.clone()

    def fake_clip_skip(clip, layer):
        calls["clip_skip"].append(layer)
        return clip

    def fake_lora_loader(m, c, name, sm, sc):
        calls["loras"].append((name, sm, sc))
        return m.clone(), c

    def fake_encode(clip, text):
        return [[torch.zeros((1, 4, 8)), {"pooled_output": torch.zeros((1, 8)), "width": 512, "height": 512}]]

    def fake_sample(**kwargs):
        calls["sample_seeds"].append(kwargs["seed"])
        calls["diff_flags"].append(kwargs["differential_diffusion"])
        # Return tinted crop to verify end-to-end RGBA patch encoding
        return torch.clamp(kwargs["work_crop"] * 0.5 + 0.25, 0.0, 1.0)

    img = torch.full((512, 512, 3), 0.5, dtype=torch.float32)
    mask = torch.zeros((512, 512), dtype=torch.float32)
    mask[180:320, 180:320] = 1.0

    res = run_inpaint_generation(
        image_hwc=img,
        mask_hw=mask,
        ckpt_name="3wolfmondaiSDG_v10.safetensors",
        positive_prompt="masterpiece, best quality, newest, safe",
        negative_prompt="worst quality, bad quality",
        sampling_type="V-Prediction + ZSNR",
        clip_skip="-2 (SDXL / Pony / NoobAI / Illustrious)",
        loras=[
            {"name": "Google/NovelGen4.2.safetensors", "strength_model": 0.8, "strength_clip": 0.8, "enabled": True},
            {"name": "Google/FluffyFur_v2.2.safetensors", "strength_model": 0.5, "strength_clip": 0.5, "enabled": False},
        ],
        inpaint_mode="Differential Diffusion (Recommended)",
        denoise=0.65,
        steps=20,
        cfg=5.5,
        seed=42,
        batch_count=2,
        target_size=1024,
        _ckpt_loader_fn=fake_ckpt_loader,
        _sampling_patch_fn=fake_sampling_patch,
        _clip_skip_fn=fake_clip_skip,
        _lora_loader_fn=fake_lora_loader,
        _encode_fn=fake_encode,
        _sample_override_fn=fake_sample,
    )

    assert res["ok"] is True
    assert res["actual_steps"] == 13  # 65% of 20 base steps -> 13 actual steps!
    assert len(res["candidates"]) == 2
    assert calls["ckpt"] == ["3wolfmondaiSDG_v10.safetensors"]
    assert calls["sampling"] == [("v_prediction", True)]
    assert calls["clip_skip"] == [-2]
    # Only enabled Studio LoRA applied; disabled LoRA skipped
    assert calls["loras"] == [("Google/NovelGen4.2.safetensors", 0.8, 0.8)]
    assert calls["sample_seeds"] == [42, 43]
    assert calls["diff_flags"] == [True, True]
    for cand in res["candidates"]:
        assert cand["patch_rgba_b64"].startswith("data:image/png;base64,")
        assert len(cand["crop_box"]) == 4

    clear_inpaint_studio_caches()
    assert len(_STUDIO_PATCHED_CACHE) == 0


def test_run_inpaint_generation_rejects_empty_mask():
    img = torch.zeros((256, 256, 3), dtype=torch.float32)
    mask = torch.zeros((256, 256), dtype=torch.float32)
    with pytest.raises(ValueError, match="Mask is empty"):
        run_inpaint_generation(img, mask, ckpt_name="dummy.safetensors")


def test_save_image_to_comfy_output_explicit_and_safe(tmp_path):
    arr = np.full((64, 96, 3), 200, dtype=np.uint8)
    r1 = save_image_to_comfy_output(arr, filename_prefix="InpaintStudio", subfolder="", output_dir=str(tmp_path))
    r2 = save_image_to_comfy_output(arr, filename_prefix="InpaintStudio", subfolder="", output_dir=str(tmp_path))

    assert r1["ok"] is True and r1["filename"] == "InpaintStudio_00001_.png"
    assert r2["ok"] is True and r2["filename"] == "InpaintStudio_00002_.png"
    assert r1["width"] == 96 and r1["height"] == 64
    assert os.path.isfile(tmp_path / r1["filename"])
    assert os.path.isfile(tmp_path / r2["filename"])

    # Path traversal sanitized safely inside tmp_path
    r3 = save_image_to_comfy_output(arr, filename_prefix="../../evil", subfolder="../escape", output_dir=str(tmp_path))
    assert r3["ok"] is True
    saved_files = list(tmp_path.rglob("*.png"))
    assert len(saved_files) == 3


def test_custom_styles_file_roundtrip_and_sanitization(tmp_path):
    styles_path = str(tmp_path / "user_data" / "inpaint_studio_styles.json")
    assert load_custom_styles_file(styles_path) == {"styles": [], "active_style_id": ""}

    res = save_custom_styles_file(
        styles_path,
        styles=[
            {
                "id": "custom_hydra",
                "name": "Hydra",
                "prefix": "masterpiece, best quality, digital media \\(artwork\\)",
                "suffix": "",
                "negative": "worst quality, bad quality",
                "loras": [
                    {"name": "Google/NovelGen4.2.safetensors", "strength_model": 0.85, "strength_clip": 0.85, "enabled": True},
                    {"name": "", "strength_model": 1.0, "enabled": True},
                ],
            },
            {"id": "", "name": "invalid_missing_id"},
        ],
        active_style_id="custom_hydra",
    )
    assert res["ok"] is True
    assert len(res["styles"]) == 1
    assert len(res["styles"][0]["loras"]) == 1

    loaded = load_custom_styles_file(styles_path)
    assert loaded["active_style_id"] == "custom_hydra"
    assert loaded["styles"][0]["name"] == "Hydra"
    assert loaded["styles"][0]["loras"][0]["name"] == "Google/NovelGen4.2.safetensors"
    assert loaded["styles"][0]["loras"][0]["strength_model"] == pytest.approx(0.85)
