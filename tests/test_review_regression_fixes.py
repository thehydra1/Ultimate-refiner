"""
Regression tests for production bugs caught during independent review & live RTX 5090 / Chrome CDP audit:
1. `_SIGMAS_CPU_CACHE` multi-element `torch.Tensor` lookup (`_TensorIdentityWeakKeyDict` avoids `Tensor.__eq__` RuntimeError).
2. `_resolve_step_info_cached` & `_compute_wrapper_step_state` reject stale `_ur_step_info` when `transformer_options` is reused.
3. `_ur_wrapped_unload_all_models` fires cleanup callbacks BEFORE `orig_unload_all_models` and flushes `soft_empty_cache`.
4. Smart Loader `torch.compile` preserves `state_dict()` keys via in-place `nn.Module.compile` and passes `guard_filter_fn` on Max Autotune.
5. SDXL Regional `_extract_progress_from_extra_options` caches per step instead of 70x/step `.item()` syncs.
6. `_call_vae_encode_tiled` does not double-divide `tile_t`/`overlap_t` on 3D VAEs.
7. `validate_download_url` blocks IPv4-mapped IPv6 and RFC 6598 CGNAT addresses.
8. `attach_web_extension_routes` deduplicates duplicate `/extensions` entries (e.g. `ultimate-refiner` + `Ultimate Refiner`).
9. `tag_autocomplete_ui.js` avoids eager startup CSV fetch in `Source.onChange` and avoids `{ once: true }` on `focusin`.
"""

import asyncio
import gc
import json
import os
import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from core.autocomplete_routes import validate_download_url
from core.detail_daemon import (
    _SIGMAS_CPU_CACHE,
    _get_cached_sigmas_cpu,
    clear_detail_daemon_caches,
    estimate_step_progress_from_sigma,
    is_partial_denoise_schedule,
)
from core.patchers import _compute_wrapper_step_state, _resolve_step_info_cached
from core.regional_engine import _extract_progress_from_extra_options
from core.template_routes import attach_web_extension_routes
from core.upscale_utils import _call_vae_encode_tiled
from nodes.smart_loader_node import (
    TORCH_COMPILE_MODES,
    _apply_dit_per_block_compile,
    _skip_transformer_options_guards,
    apply_cached_torch_compile,
    clear_smart_loader_caches,
)


def test_sigmas_cpu_cache_multi_element_tensors_never_raise_tensor_eq_error():
    clear_detail_daemon_caches()
    # Non-float32 multi-element tensors force the WeakKeyDictionary lookup path (just like CUDA float32/float16)
    s1 = torch.linspace(14.614642, 0.0, 21, dtype=torch.float16)
    s2 = torch.linspace(14.614642, 0.0, 21, dtype=torch.float16)  # Equal values, distinct tensor!
    s_part = torch.linspace(2.5, 0.0, 11, dtype=torch.float16)

    # Repeated calls with FRESH transformer_options dicts (bypassing _ur_sigmas_cpu) must hit cache cleanly!
    c1a = _get_cached_sigmas_cpu(s1, transformer_options={})
    c1b = _get_cached_sigmas_cpu(s1, transformer_options={})
    assert c1a is c1b
    assert c1a.dtype == torch.float32

    # Looking up a second equal-valued multi-element tensor must NOT trigger Tensor.__eq__ RuntimeError
    c2a = _get_cached_sigmas_cpu(s2, transformer_options={})
    c2b = _get_cached_sigmas_cpu(s2, transformer_options={})
    assert c2a is c2b
    assert c2a is not c1a

    # Verify partial-denoise detection & progress estimation work cleanly across repeated steps!
    assert is_partial_denoise_schedule(s1, s_max=14.614642, is_flow_matching=False, transformer_options={}) is False
    assert is_partial_denoise_schedule(s_part, s_max=14.614642, is_flow_matching=False, transformer_options={}) is True
    # Step index 7 out of 20 active steps (indices 0..19) -> exact 7/19 ≈ 0.3684, NOT log(sigma) fallback!
    t_step7 = estimate_step_progress_from_sigma(
        float(s1[7]), is_flow_matching=False, sample_sigmas=s1, s_max=14.614642, s_min=0.0291675, transformer_options={}
    )
    assert abs(t_step7 - (7.0 / 19.0)) < 1e-4

    del s1, s2, s_part, c1a, c1b, c2a, c2b
    gc.collect()
    assert len(_SIGMAS_CPU_CACHE) == 0


def test_step_info_cache_invalidates_when_reused_transformer_options_changes_sigmas():
    sample_sigs = torch.linspace(14.614642, 0.0, 21, dtype=torch.float32)
    shared_to = {"sample_sigmas": sample_sigs}
    slot = [None, 0, None]

    sig0 = sample_sigs[0:1].clone()
    shared_to["sigmas"] = sig0
    info0 = _resolve_step_info_cached(shared_to, 14.614642, 0.0291675, False, slot)
    assert info0 is not None and abs(info0[1] - 0.0) < 1e-4

    # Reusing the exact same transformer_options dict with step 15's sigma MUST recompute!
    sig15 = sample_sigs[15:16].clone()
    shared_to["sigmas"] = sig15
    info15 = _resolve_step_info_cached(shared_to, 14.614642, 0.0291675, False, slot)
    assert info15 is not None and abs(info15[1] - (15.0 / 19.0)) < 1e-4

    # Same check for _compute_wrapper_step_state
    sig18 = sample_sigs[18:19].clone()
    shared_to["sigmas"] = sig18
    t18, is_part, has_s = _compute_wrapper_step_state(None, sig18, shared_to, False, 14.614642, 0.0291675)
    assert has_s and not is_part and abs(t18 - (18.0 / 19.0)) < 1e-4


def test_unload_hook_runs_cleanup_before_unload_all_models_and_flushes_cache(monkeypatch):
    from nodes import smart_loader_node as sl

    events = []
    fake_mm = types.ModuleType("comfy.model_management")

    def orig_unload():
        events.append("orig_unload")

    def soft_empty(force=False):
        events.append(("soft_empty", force))

    fake_mm.unload_all_models = orig_unload
    fake_mm.soft_empty_cache = soft_empty

    fake_comfy = sys.modules.get("comfy") or types.ModuleType("comfy")
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)
    monkeypatch.setattr(fake_comfy, "model_management", fake_mm, raising=False)

    cb_marker = lambda: events.append("ur_cleanup")
    monkeypatch.setattr(sl, "_UNLOAD_CLEANUP_CALLBACKS", [cb_marker])
    sl._install_comfy_unload_hook()

    fake_mm.unload_all_models()
    assert events[0] == "ur_cleanup"
    assert "orig_unload" in events
    assert events.index("ur_cleanup") < events.index("orig_unload")
    assert events[-1] == ("soft_empty", True)


def test_smart_loader_dit_per_block_preserves_state_dict_keys_and_max_autotune_keeps_guard_filter():
    clear_smart_loader_caches()

    # 1. Max Autotune must pass guard_filter_fn via options (not bare mode= without guard_filter_fn)
    seen_kw = {}

    class _Base:
        def __init__(self, dm):
            self.diffusion_model = dm

    class _Patcher:
        def __init__(self, dm):
            self.model = _Base(dm)
            self.model_options = {}

        def clone(self, disable_dynamic=False):
            return _Patcher(self.model.diffusion_model)

    def _cap_compile(mod, **kw):
        seen_kw.update(kw)
        return mod

    apply_cached_torch_compile(
        _Patcher(nn.Linear(4, 4)),
        compile_mode=TORCH_COMPILE_MODES[3],
        _compile_fn=_cap_compile,
    )
    assert "options" in seen_kw
    assert seen_kw["options"].get("max_autotune") is True
    assert seen_kw["options"].get("coordinate_descent_tuning") is True
    assert seen_kw["options"].get("guard_filter_fn") is _skip_transformer_options_guards
    assert "mode" not in seen_kw

    # 2. In-place nn.Module.compile preserves exact state_dict() keys (zero `_orig_mod` prefix!)
    class _ToyDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])

    dm = _ToyDiT()
    orig_keys = list(dm.state_dict().keys())
    orig_b0 = dm.blocks[0]
    n_comp = _apply_dit_per_block_compile(dm, torch.compile, use_in_place_module_compile=True)
    assert n_comp == 2
    assert dm.blocks[0] is orig_b0
    assert list(dm.state_dict().keys()) == orig_keys
    assert all("_orig_mod" not in k for k in dm.state_dict().keys())
    # Clearing restores _compiled_call_impl to None cleanly
    clear_smart_loader_caches()
    assert getattr(orig_b0, "_compiled_call_impl", None) is None


def test_regional_extract_progress_caches_per_step():
    sample_sigs = torch.linspace(14.614642, 0.0, 21, dtype=torch.float32)
    sig5 = sample_sigs[5:6].clone()
    eo = {"sigmas": sig5, "sample_sigmas": sample_sigs}
    p1 = _extract_progress_from_extra_options(eo, 14.614642, 0.0291675)
    assert abs(p1 - (5.0 / 19.0)) < 1e-4
    assert "_ur_reg_step_prog" in eo
    # Second call reuses cached value; changing sigmas recomputes!
    p2 = _extract_progress_from_extra_options(eo, 14.614642, 0.0291675)
    assert p2 == p1
    eo["sigmas"] = sample_sigs[14:15].clone()
    p3 = _extract_progress_from_extra_options(eo, 14.614642, 0.0291675)
    assert abs(p3 - (14.0 / 19.0)) < 1e-4


def test_call_vae_encode_tiled_does_not_double_divide_temporal_tiles():
    seen = []

    class _Mock3DVAE:
        def temporal_compression_encode(self):
            return 4

        def encode_tiled(self, x, **kw):
            seen.append(kw)
            return x

    vae = _Mock3DVAE()
    # Single-image B=1 must omit tile_t / overlap_t (no double-division!)
    _call_vae_encode_tiled(vae, torch.zeros((1, 512, 512, 3)))
    assert "tile_t" not in seen[-1] and "overlap_t" not in seen[-1]
    # Multi-frame video uses frame-space 64 / 8 (not 64//4, 8//4)
    _call_vae_encode_tiled(vae, torch.zeros((8, 512, 512, 3)))
    assert seen[-1].get("tile_t") == 64 and seen[-1].get("overlap_t") == 8


def test_validate_download_url_blocks_ipv4_mapped_ipv6_and_cgnat():
    for bad in (
        "http://[::ffff:127.0.0.1]/tags.csv",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://[::ffff:10.0.0.1]/secret.csv",
        "http://100.64.0.1/cgnat.csv",
    ):
        with pytest.raises(ValueError):
            validate_download_url(bad)
    assert validate_download_url("https://8.8.8.8/tags.csv") == "https://8.8.8.8/tags.csv"


def test_web_extension_routes_deduplicates_duplicate_extensions_entries(tmp_path):
    aiohttp_web = pytest.importorskip("aiohttp.web")
    web_dir = tmp_path / "web"
    js_dir = web_dir / "js"
    js_dir.mkdir(parents=True)
    (js_dir / "a.js").write_text("console.log(1);\n", encoding="utf-8")
    (js_dir / "b.js").write_text("console.log(2);\n", encoding="utf-8")

    routes = aiohttp_web.RouteTableDef()
    app = aiohttp_web.Application()
    assert attach_web_extension_routes(routes, app, "Ultimate Refiner", str(web_dir)) is True
    assert len(app.middlewares) == 1
    mw = app.middlewares[0]

    # Case 1: Both slug and spaced entries present -> deduplicate to clean slug only!
    fake_req = SimpleNamespace(method="GET", path="/extensions")

    async def _handler_dup(_req):
        body = json.dumps([
            "/extensions/other-pack/foo.js",
            "/extensions/ultimate-refiner/js/a.js",
            "/extensions/ultimate-refiner/js/b.js",
            "/extensions/Ultimate%20Refiner/js/a.js",
            "/extensions/Ultimate%20Refiner/js/b.js",
        ])
        return SimpleNamespace(status=200, text=body)

    resp1 = asyncio.run(mw(fake_req, _handler_dup))
    data1 = json.loads(resp1.text)
    assert data1 == [
        "/extensions/other-pack/foo.js",
        "/extensions/ultimate-refiner/js/a.js",
        "/extensions/ultimate-refiner/js/b.js",
    ]

    # Case 2: Only spaced entry present (older ComfyUI) -> preserve untouched!
    async def _handler_single(_req):
        body = json.dumps([
            "/extensions/other-pack/foo.js",
            "/extensions/Ultimate%20Refiner/js/a.js",
            "/extensions/Ultimate%20Refiner/js/b.js",
        ])
        return SimpleNamespace(status=200, text=body)

    resp2 = asyncio.run(mw(fake_req, _handler_single))
    data2 = json.loads(resp2.text)
    assert "/extensions/Ultimate%20Refiner/js/a.js" in data2
    assert len(data2) == 3


def test_dit_per_block_compile_uses_non_dynamic_delegate():
    from nodes.smart_loader_node import _COMPILED_DIT_BLOCKS_CACHE

    class _FakeDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(2)])

    dyn_dm = _FakeDiT()
    nondyn_dm = _FakeDiT()
    nondyn_base = SimpleNamespace(diffusion_model=nondyn_dm)
    nondyn_mp = SimpleNamespace(model=nondyn_base, model_options={}, is_dynamic=lambda: False)

    class _DynMP:
        def __init__(self):
            self.model = SimpleNamespace(diffusion_model=dyn_dm)
            self.non_dynamic_delegate_model = nondyn_base
            self.model_options = {}

        def is_dynamic(self):
            return True

        def get_non_dynamic_delegate(self):
            return nondyn_mp

    mp = _DynMP()
    compiled_objs = []

    def _mock_compile(mod, **kwargs):
        compiled_objs.append(mod)
        return mod

    out_m, _ = apply_cached_torch_compile(
        mp,
        None,
        compile_mode="Inductor (DiT Per-Block — Safe Offload)",
        is_dit_mode=True,
        _compile_fn=_mock_compile,
    )
    assert out_m is nondyn_mp
    assert len(compiled_objs) == 2
    assert all(obj in list(nondyn_dm.blocks) for obj in compiled_objs)
    assert nondyn_dm in _COMPILED_DIT_BLOCKS_CACHE
    assert dyn_dm not in _COMPILED_DIT_BLOCKS_CACHE

    # Switching back to Off clears delegate cache cleanly
    apply_cached_torch_compile(mp, None, compile_mode="Off", is_dit_mode=True)
    assert nondyn_dm not in _COMPILED_DIT_BLOCKS_CACHE



def test_tag_autocomplete_js_no_eager_source_onchange_and_no_once_focusin():
    js_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "web",
        "js",
        "tag_autocomplete_ui.js",
    )
    src = open(js_path, "r", encoding="utf-8").read()
    assert "if (changed && tagStore.hasWords())" in src
    assert "onFirstTextareaFocus" in src
    assert "{ capture: true, once: true }" not in src


def test_split_brain_and_dit_freeu_use_pre_run_callbacks_and_fast_guidance_strips_ur_wrappers():
    """
    Regression test for CPython 3.12 frame-chunk thrashing when PAG + Split-Brain (or DiT FreeU)
    run together under ComfyUI ModelPatcher:
    1. Patchers supporting `add_callback` must register `on_pre_run`/`on_cleanup` (zero `outer_sample`
       wrapper stack frames!), keep persistent hooks across all steps (torch.compile-safe), survive
       cloning + GC of the original patcher, and cleanly remove hooks on cleanup.
    2. `_make_fast_guidance_options` must strip Ultimate Refiner's `_ur_skip_on_fast_guidance`
       `diffusion_model` wrappers without mutating `model_options` or removing external wrappers.
    """
    from core.patchers import (
        _make_fast_guidance_options,
        apply_dit_freeu,
        apply_split_brain_timestep,
    )

    class _CallbackPatcher:
        def __init__(self, dm, s_max=14.614642, s_min=0.0291675):
            ms = SimpleNamespace(sigma_max=torch.tensor(s_max), sigma_min=torch.tensor(s_min))
            self.model = SimpleNamespace(diffusion_model=dm, model_sampling=ms, model_config=None)
            self.model_options = {"transformer_options": {}}
            self.wrappers = {}
            self.callbacks = {}

        def clone(self):
            c = _CallbackPatcher(self.model.diffusion_model)
            c.model.model_sampling = self.model.model_sampling
            c.wrappers = {k: list(v) for k, v in self.wrappers.items()}
            c.callbacks = {k: list(v) for k, v in self.callbacks.items()}
            return c

        def get_model_object(self, name):
            if name == "model_sampling":
                return self.model.model_sampling
            if name == "diffusion_model":
                return self.model.diffusion_model
            return None

        def add_wrapper(self, key, fn):
            self.wrappers.setdefault(key, []).append(fn)

        def add_callback(self, key, fn):
            self.callbacks.setdefault(key, []).append(fn)

        def pre_run(self):
            for cb in self.callbacks.get("on_pre_run", []):
                cb(self)

        def cleanup(self):
            for cb in self.callbacks.get("on_cleanup", []):
                cb(self)

    # 1. Split-Brain on a callback-capable ModelPatcher
    reg_count = [0]

    class _ResBlk(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb_layers = nn.Linear(8, 8)
            self.skip_t_emb = False

        def register_forward_pre_hook(self, hook, *a, **kw):
            reg_count[0] += 1
            return super().register_forward_pre_hook(hook, *a, **kw)

        def forward(self, h, emb):
            return h + emb.mean()

    class _ToyUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.model_channels = 8
            self.lin = nn.Linear(8, 8)
            self.input_blocks = nn.ModuleList([nn.Sequential(_ResBlk()) for _ in range(2)])
            self.output_blocks = nn.ModuleList([nn.Sequential(_ResBlk()) for _ in range(2)])

        def time_embed(self, t_emb):
            return self.lin(t_emb)

    unet = _ToyUNet()
    orig_mp = _CallbackPatcher(unet)
    apply_split_brain_timestep(
        orig_mp, enabled=True, tilt=0.14, start_pct=0.2, end_pct=0.8, is_unet=True, is_flow_matching=False
    )
    # Zero outer_sample wrappers! Lifecycle is on on_pre_run / on_cleanup callbacks!
    assert "outer_sample" not in orig_mp.wrappers
    assert len(orig_mp.callbacks.get("on_pre_run", [])) == 1
    assert len(orig_mp.callbacks.get("on_cleanup", [])) == 1
    sb_wrap = orig_mp.wrappers["diffusion_model"][0]
    assert getattr(sb_wrap, "_ur_skip_on_fast_guidance", False) is True

    # Clone and GC the original patcher to verify callbacks never depend on a stale weakref!
    cloned_mp = orig_mp.clone()
    del orig_mp
    gc.collect()

    class _UnetExec:
        class_obj = unet

        def __call__(self, x, t, transformer_options=None):
            emb = torch.zeros((x.shape[0], 8))
            h = x
            for blk in list(unet.input_blocks) + list(unet.output_blocks):
                for sub in blk:
                    h = sub(h, emb)
            return h

    cloned_mp.pre_run()
    try:
        x = torch.randn((2, 4, 8, 8))
        sigs = torch.linspace(14.0, 0.0, 7)
        for i in range(6):
            sb_wrap(_UnetExec(), x, torch.full((2,), 500.0), transformer_options={"sigmas": sigs[i : i + 1], "sample_sigmas": sigs})
        # Installed ONCE in pre_run across all 6 steps (4 ResBlocks total)
        assert reg_count[0] == 4
    finally:
        cloned_mp.cleanup()
    for mod in unet.modules():
        assert len(mod._forward_pre_hooks) == 0

    # 2. DiT FreeU on a callback-capable ModelPatcher
    dit_regs = [0]

    class _TrackedId(nn.Identity):
        def register_forward_hook(self, hook, *a, **kw):
            dit_regs[0] += 1
            return super().register_forward_hook(hook, *a, **kw)

    class _ToyDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_size = 2
            self.blocks = nn.ModuleList()
            for _ in range(4):
                b = nn.Module()
                b.self_attn = _TrackedId()
                b.mlp = _TrackedId()
                self.blocks.append(b)

    dit = _ToyDiT()
    dit_mp = _CallbackPatcher(dit, s_max=1.0, s_min=0.001)
    apply_dit_freeu(
        dit_mp, enabled=True, attn_boost=1.08, mlp_dampen=0.85, mlp_hf_boost=1.04,
        start_pct=0.2, end_pct=0.8, is_unet=False, is_flow_matching=True,
    )
    assert "outer_sample" not in dit_mp.wrappers
    assert len(dit_mp.callbacks.get("on_pre_run", [])) == 1
    assert len(dit_mp.callbacks.get("on_cleanup", [])) == 1
    dit_wrap = dit_mp.wrappers["diffusion_model"][0]
    assert getattr(dit_wrap, "_ur_skip_on_fast_guidance", False) is True
    dit_mp.pre_run()
    assert dit_regs[0] == 4
    dit_mp.cleanup()
    for mod in dit.modules():
        assert len(mod._forward_hooks) == 0

    # 3. _make_fast_guidance_options strips ONLY _ur_skip_on_fast_guidance wrappers without mutating input
    ext_wrapper = lambda ex, *a, **kw: ex(*a, **kw)
    orig_opts = {
        "transformer_options": {
            "wrappers": {
                "diffusion_model": {
                    None: [sb_wrap, ext_wrapper, dit_wrap],
                    "ur_only": [sb_wrap],
                }
            }
        }
    }
    fast_opts = _make_fast_guidance_options(orig_opts)
    # Input dict untouched
    assert orig_opts["transformer_options"]["wrappers"]["diffusion_model"][None] == [sb_wrap, ext_wrapper, dit_wrap]
    assert orig_opts["transformer_options"]["wrappers"]["diffusion_model"]["ur_only"] == [sb_wrap]
    # Fast options stripped UR wrappers and kept external wrapper!
    fast_dm_w = fast_opts["transformer_options"]["wrappers"]["diffusion_model"]
    assert fast_dm_w == {None: [ext_wrapper]}

    # When only UR wrappers exist, diffusion_model key is dropped completely (zero WrapperExecutor frames!)
    orig_opts_ur_only = {
        "transformer_options": {"wrappers": {"diffusion_model": {None: [sb_wrap]}}}
    }
    fast_opts_ur_only = _make_fast_guidance_options(orig_opts_ur_only)
    assert "diffusion_model" not in fast_opts_ur_only["transformer_options"]["wrappers"]


def test_split_brain_apply_model_wrapper_refcount_orig_mod_and_fast_guidance():
    """
    Regression:
    1. When `model.model` exposes ComfyUI's `BaseModel` interface (`apply_model`, `model_sampling`,
       `get_dtype_inference`), `apply_split_brain_timestep` registers on `apply_model` (OUTSIDE
       `torch.compile(diffusion_model)`) so `UNetModel.forward()` has zero `diffusion_model` wrappers
       and never hits Dynamo `WrapperExecutor.execute` reconstruction failures.
    2. `_make_fast_guidance_options` strips `_ur_skip_on_fast_guidance` wrappers from `apply_model`
       too, while preserving ComfyUI/SmartLoader `torch.compile` `apply_model` wrappers.
    3. Overlapping/nested `pre_run` / `cleanup` calls across cloned patchers sharing the same `dm`
       are refcounted so inner `cleanup` never prematurely strips hooks mid-run.
    4. `OptimizedModule`-style `_orig_mod` wrappers unwrap to raw `dm` so `id(dm)` always matches
       `installed_handles` without installing duplicate hooks (which would double Split-Brain tilt).
    """
    from types import SimpleNamespace
    from core.patchers import (
        _make_fast_guidance_options,
        _unwrap_diffusion_model,
        apply_dit_freeu,
        apply_split_brain_timestep,
    )

    reg_count = [0]

    class _ResBlk(nn.Module):
        def __init__(self, ch=8):
            super().__init__()
            self.emb_layers = nn.Linear(ch, ch)
            self.skip_t_emb = False
            self.conv = nn.Conv2d(ch, ch, 3, padding=1)

        def register_forward_pre_hook(self, hook, *a, **kw):
            reg_count[0] += 1
            return super().register_forward_pre_hook(hook, *a, **kw)

        def forward(self, h, emb):
            return self.conv(h) + self.emb_layers(emb)[:, :, None, None]

    class _ToyUNet(nn.Module):
        def __init__(self, ch=8):
            super().__init__()
            self.model_channels = ch
            self.time_embed = nn.Sequential(nn.Linear(ch, ch), nn.SiLU(), nn.Linear(ch, ch))
            self.input_blocks = nn.ModuleList([nn.Sequential(_ResBlk(ch)) for _ in range(2)])
            self.output_blocks = nn.ModuleList([nn.Sequential(_ResBlk(ch)) for _ in range(2)])

        def forward(self, x, timesteps, transformer_options=None):
            t_emb = torch.ones((x.shape[0], self.model_channels), dtype=x.dtype) * timesteps[:, None] * 0.001
            emb = self.time_embed(t_emb)
            h = x
            for blk in list(self.input_blocks) + list(self.output_blocks):
                for sub in blk:
                    h = sub(h, emb)
            return h

    class _FakeBaseModel:
        def __init__(self, dm):
            self.diffusion_model = dm
            self.model_sampling = SimpleNamespace(
                sigma_max=torch.tensor(14.0),
                sigma_min=torch.tensor(0.03),
                multiplier=1000.0,
                timestep=lambda s: s * 70.0,
            )

        def get_dtype_inference(self):
            return torch.float32

        def process_timestep(self, timestep, **kwargs):
            return timestep

        def apply_model(self, x, sigma, transformer_options=None, **kwargs):
            t = self.process_timestep(self.model_sampling.timestep(sigma).float(), x=x)
            return self.diffusion_model(x.to(self.get_dtype_inference()), t, transformer_options=transformer_options or {})

    class _FakeOptimizedModule:
        def __init__(self, orig):
            self._orig_mod = orig

        def __call__(self, *a, **kw):
            return self._orig_mod(*a, **kw)

    class _BaseModelPatcher:
        def __init__(self, base_model):
            self.model = base_model
            self.model_options = {"transformer_options": {}}
            self.callbacks = {}
            self.wrappers = {}

        def clone(self):
            c = _BaseModelPatcher(self.model)
            c.callbacks = {k: list(v) for k, v in self.callbacks.items()}
            c.wrappers = {k: list(v) for k, v in self.wrappers.items()}
            return c

        def get_model_object(self, name):
            if name == "model_sampling":
                return self.model.model_sampling
            if name == "diffusion_model":
                return self.model.diffusion_model
            return None

        def add_callback(self, call_type, cb):
            self.callbacks.setdefault(call_type, []).append(cb)

        def add_wrapper(self, wtype, fn):
            self.wrappers.setdefault(wtype, []).append(fn)

        def pre_run(self):
            for cb in self.callbacks.get("on_pre_run", []):
                cb(self)

        def cleanup(self):
            for cb in self.callbacks.get("on_cleanup", []):
                cb(self)

    torch.manual_seed(7)
    unet = _ToyUNet(8)
    base_m = _FakeBaseModel(unet)
    mp1 = _BaseModelPatcher(base_m)

    apply_split_brain_timestep(
        mp1, enabled=True, tilt=0.20, start_pct=0.2, end_pct=0.8, is_unet=True, is_flow_matching=False
    )

    # Attached on apply_model (OUTSIDE diffusion_model / torch.compile boundary!)
    assert "apply_model" in mp1.wrappers and len(mp1.wrappers["apply_model"]) == 1
    assert "diffusion_model" not in mp1.wrappers
    assert "outer_sample" not in mp1.wrappers
    sb_apply_wrap = mp1.wrappers["apply_model"][0]
    assert getattr(sb_apply_wrap, "_ur_skip_on_fast_guidance", False) is True

    # Fast guidance strips sb_apply_wrap from apply_model while preserving torch.compile wrapper!
    fake_compile_wrap = lambda ex, *a, **kw: ex(*a, **kw)
    orig_opts = {
        "transformer_options": {
            "wrappers": {
                "apply_model": {
                    "torch.compile": [fake_compile_wrap],
                    None: [sb_apply_wrap],
                }
            }
        }
    }
    fast_opts = _make_fast_guidance_options(orig_opts)
    assert fast_opts["transformer_options"]["wrappers"]["apply_model"] == {"torch.compile": [fake_compile_wrap]}
    assert orig_opts["transformer_options"]["wrappers"]["apply_model"][None] == [sb_apply_wrap]

    # Refcounted nested pre_run / cleanup across cloned patchers sharing `unet`
    mp2 = mp1.clone()
    mp1.pre_run()
    assert reg_count[0] == 4  # 4 ResBlocks registered once
    mp2.pre_run()
    assert reg_count[0] == 4  # Refcount incremented, ZERO duplicate registrations!
    mp2.cleanup()
    # Outer mp1 is STILL active -> all 4 hooks must remain attached!
    assert sum(len(m._forward_pre_hooks) for m in unet.modules()) == 4

    # Even if diffusion_model is swapped to an OptimizedModule wrapper during apply_model,
    # `_unwrap_diffusion_model` resolves to raw `unet` -> zero temp duplicate hooks!
    opt_unet = _FakeOptimizedModule(unet)
    assert _unwrap_diffusion_model(opt_unet) is unet
    base_m.diffusion_model = opt_unet

    class _ApplyExec:
        def __init__(self, bm):
            self.class_obj = bm

        def __call__(self, *a, **kw):
            return self.class_obj.apply_model(*a, **kw)

    x = torch.randn(2, 8, 4, 4)
    sigs = torch.linspace(14.0, 0.03, 7)
    to_mid = {"sigmas": sigs[3:4], "sample_sigmas": sigs}
    with torch.no_grad():
        out_with_opt = sb_apply_wrap(_ApplyExec(base_m), x, sigs[3:4].expand(2), transformer_options=to_mid)
        base_m.diffusion_model = unet
        out_raw = sb_apply_wrap(_ApplyExec(base_m), x, sigs[3:4].expand(2), transformer_options=to_mid)
    assert reg_count[0] == 4, "OptimizedModule must NOT trigger duplicate temp hook registration!"
    assert torch.allclose(out_with_opt, out_raw, atol=1e-6)

    # Outer cleanup brings refcount to 0 and removes every hook cleanly
    mp1.cleanup()
    assert sum(len(m._forward_pre_hooks) for m in unet.modules()) == 0

    # Verify DiT FreeU refcount + _orig_mod unwrapping as well
    dit_regs = [0]

    class _TrackedId(nn.Identity):
        def register_forward_hook(self, hook, *a, **kw):
            dit_regs[0] += 1
            return super().register_forward_hook(hook, *a, **kw)

    class _ToyDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_size = 2
            self.blocks = nn.ModuleList()
            for _ in range(4):
                b = nn.Module()
                b.self_attn = _TrackedId()
                b.mlp = _TrackedId()
                self.blocks.append(b)

    dit = _ToyDiT()
    dit_base = _FakeBaseModel(dit)
    dit_mp1 = _BaseModelPatcher(dit_base)
    apply_dit_freeu(
        dit_mp1, enabled=True, attn_boost=1.08, mlp_dampen=0.85, mlp_hf_boost=1.04,
        start_pct=0.2, end_pct=0.8, is_unet=False, is_flow_matching=True,
    )
    dit_mp2 = dit_mp1.clone()
    dit_mp1.pre_run()
    dit_mp2.pre_run()
    assert dit_regs[0] == 4
    dit_mp2.cleanup()
    assert sum(len(m._forward_hooks) for m in dit.modules()) == 4
    dit_mp1.cleanup()
    assert sum(len(m._forward_hooks) for m in dit.modules()) == 0
