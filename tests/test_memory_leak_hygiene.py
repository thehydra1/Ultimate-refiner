import gc
import types
import weakref
import torch

from core.patchers import (
    _attach_diffusion_model_wrapper,
    apply_dit_freeu,
    apply_split_brain_timestep,
)
from core.hybrid_hires import (
    attach_frequency_structure_anchor,
    attach_highres_cfg_decay,
)
from core.dit_regional_engine import apply_dit_regional_attention_patch
from nodes.smart_loader_node import (
    _COMPILED_MODEL_CACHE,
    _COMPILED_VAE_CACHE,
    _SMART_LOADER_CACHE,
    _get_cached_checkpoint,
    _get_cached_patched_model_clip,
    apply_cached_torch_compile,
    clear_smart_loader_caches,
)


class _DummyBaseModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = torch.nn.Linear(4, 4)


class _StubModelPatcher:
    """Minimal ComfyUI-like ModelPatcher supporting weakref, clone(), wrappers, and model_options."""

    def __init__(self, base_model=None, parent=None):
        self.model = base_model if base_model is not None else _DummyBaseModel()
        self.parent = parent
        self.model_options = {"transformer_options": {}}
        self.wrappers = {}

    def clone(self, disable_dynamic=False):
        if disable_dynamic and getattr(self, "_spawn_new_base_on_disable_dynamic", False):
            cloned = _StubModelPatcher(base_model=_DummyBaseModel(), parent=self)
        else:
            cloned = _StubModelPatcher(base_model=self.model, parent=self)
        cloned.model_options = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in self.model_options.items()
        }
        cloned.wrappers = {k: list(v) for k, v in self.wrappers.items()}
        return cloned

    def get_model_object(self, name):
        if name == "model":
            return self.model
        return None

    def add_wrapper(self, key, fn):
        self.wrappers.setdefault(key, []).append(fn)

    def add_wrapper_with_key(self, outer_key, inner_key, fn):
        self.wrappers.setdefault(outer_key, []).append((inner_key, fn))

    def remove_wrappers_with_key(self, outer_key, inner_key):
        if outer_key in self.wrappers:
            self.wrappers[outer_key] = [
                item for item in self.wrappers[outer_key]
                if not (isinstance(item, tuple) and item[0] == inner_key)
            ]

    def set_model_sampler_cfg_function(self, fn):
        self.model_options["sampler_cfg_function"] = fn

    def set_model_sampler_post_cfg_function(self, fn):
        self.model_options.setdefault("sampler_post_cfg_function", []).append(fn)

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn


def test_patcher_wrappers_have_zero_circular_references():
    """
    Deleting patched ModelPatcher clones must release them immediately via reference
    counting (without needing cyclic gc.collect()), preventing ComfyUI's
    `LoadedModel.is_dead()` memory-leak warnings during multi-pass workflows.
    """
    base = _StubModelPatcher()

    # 1. Split-Brain Timestep + DiT FreeU (wrapper path)
    m_ref = base.clone()
    m_ref = apply_split_brain_timestep(m_ref, enabled=True, tilt=0.14)
    m_ref = apply_dit_freeu(m_ref, enabled=True, attn_boost=1.08, mlp_dampen=0.95)

    # 2. Hybrid Highres Fix CFG Decay + Frequency Structure Anchor
    w1 = m_ref.clone()
    w1 = attach_highres_cfg_decay(w1, cfg_decay=0.15)
    w1 = attach_frequency_structure_anchor(w1, z_ref=torch.zeros(1, 4, 8, 8), anchor_strength=0.45)

    m_ref_weak = weakref.ref(m_ref)
    w1_weak = weakref.ref(w1)

    del w1
    del m_ref

    # Immediate refcount deallocation — NO gc.collect() needed!
    assert w1_weak() is None, "HybridHires work_model leaked via circular reference!"
    assert m_ref_weak() is None, "UltimateRefiner patched model leaked via circular reference!"


def test_fallback_unet_wrapper_has_zero_circular_references():
    """Fallback `_attach_diffusion_model_wrapper` path (no add_wrapper) must not form a cycle."""
    class _FallbackPatcher:
        def __init__(self):
            self.model = _DummyBaseModel()
            self.model_options = {"transformer_options": {}}

        def set_model_unet_function_wrapper(self, fn):
            self.model_options["model_function_wrapper"] = fn

    p = _FallbackPatcher()
    _attach_diffusion_model_wrapper(p, lambda ex, *a, **kw: ex(*a, **kw))
    p_weak = weakref.ref(p)
    del p
    assert p_weak() is None, "_attach_diffusion_model_wrapper leaked via circular reference!"


def test_dit_regional_wrappers_have_zero_circular_references():
    """Both Cross-Attention and Joint-Attention DiT regional wrappers must not form ModelPatcher cycles."""
    class _CrossDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.patch_spatial = 2

    class _JointDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.double_blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.single_blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.patch_size = 2

    for dm_cls, backend_kind in ((_CrossDiT, "cross_attn_predict2"), (_JointDiT, "joint_flux")):
        base_inner = _DummyBaseModel()
        base_inner.diffusion_model = dm_cls()
        base = _StubModelPatcher(base_model=base_inner)

        cond_base = [[torch.zeros(1, 4, 8), {}]]
        cond_r1 = [[torch.ones(1, 4, 8), {}]]
        plan = {
            "backend_kind": backend_kind,
            "active_regions": [{"name": "R1", "weight": 1.0, "start_step": 0.0, "end_step": 0.85}],
            "region_masks": [torch.ones(8, 8)],
            "pos_conds": [cond_r1],
            "neg_conds": [None],
            "base_pos_cond": cond_base,
            "has_any_custom_negative": False,
            "hooked_fingerprints": [],
            "joint_token_spans": [(0, 4), (4, 8)],
            "joint_total_txt_len": 8,
            "joint_pad_mask": None,
        }
        patched = apply_dit_regional_attention_patch(
            model=base,
            plan=plan,
            studio_state={"base_weight": 0.25, "anti_bleed_strength": 0.30},
        )
        patched_weak = weakref.ref(patched)
        del patched
        assert patched_weak() is None, f"DiT regional patcher ({backend_kind}) leaked via circular reference!"


def test_smart_loader_cache_evicts_before_loading_new_checkpoint():
    """Switching checkpoints in SmartLoader must release the old checkpoint before loading the new one."""
    clear_smart_loader_caches()
    old_base_weak = None
    saw_old_released_before_new_load = False

    def fake_loader(name):
        nonlocal saw_old_released_before_new_load
        if name == "ckpt_b.safetensors" and old_base_weak is not None:
            saw_old_released_before_new_load = (old_base_weak() is None)
        return (_StubModelPatcher(), _StubModelPatcher(), None)

    m_a, c_a, _ = _get_cached_checkpoint("ckpt_a.safetensors", fake_loader)
    old_base_weak = weakref.ref(_SMART_LOADER_CACHE["ckpt"][1][0])
    del m_a, c_a
    gc.collect()

    m_b, c_b, _ = _get_cached_checkpoint("ckpt_b.safetensors", fake_loader)
    assert saw_old_released_before_new_load, "Old cached checkpoint was not released before loading new checkpoint!"

    del m_b, c_b
    clear_smart_loader_caches()


def test_apply_cached_torch_compile_keys_post_clone_base_model():
    """When clone(disable_dynamic=True) spawns a non-dynamic BaseModel delegate, compile must key that delegate."""
    base = _StubModelPatcher()
    base._spawn_new_base_on_disable_dynamic = True

    compiled_targets = []

    def fake_compile(dm, **kwargs):
        compiled_targets.append(dm)
        return dm

    out_m, _ = apply_cached_torch_compile(
        base,
        vae=None,
        compile_mode="Inductor (Default — Balanced & Hook-Safe)",
        is_dit_mode=False,
        _compile_fn=fake_compile,
    )
    assert out_m.model is not base.model
    assert compiled_targets == [out_m.model.diffusion_model]
    assert out_m.model in _COMPILED_MODEL_CACHE
    assert base.model not in _COMPILED_MODEL_CACHE
    clear_smart_loader_caches()
    assert len(_COMPILED_MODEL_CACHE) == 0
    assert len(_COMPILED_VAE_CACHE) == 0


def test_apply_cached_torch_compile_prefers_non_dynamic_delegate():
    """On ModelPatcherDynamic, torch.compile should reuse get_non_dynamic_delegate() instead of spawning a new BaseModel every run."""
    delegate_base = _DummyBaseModel()

    class _DynamicStub(_StubModelPatcher):
        def __init__(self):
            super().__init__()
            self.delegate_calls = 0

        def is_dynamic(self):
            return True

        def get_non_dynamic_delegate(self):
            self.delegate_calls += 1
            return _StubModelPatcher(base_model=delegate_base, parent=self)

    dyn = _DynamicStub()
    compiled_targets = []

    def fake_compile(dm, **kwargs):
        compiled_targets.append(dm)
        return dm

    out1, _ = apply_cached_torch_compile(
        dyn, compile_mode="Inductor (Default — Balanced & Hook-Safe)", _compile_fn=fake_compile
    )
    out2, _ = apply_cached_torch_compile(
        dyn, compile_mode="Inductor (Default — Balanced & Hook-Safe)", _compile_fn=fake_compile
    )
    assert dyn.delegate_calls == 2
    assert out1.model is delegate_base
    assert out2.model is delegate_base
    # Compiled only ONCE across both Smart Loader executions!
    assert len(compiled_targets) == 1
    clear_smart_loader_caches()


def test_post_lora_patched_cache_reuses_uuid_and_evicts_cleanly():
    """
    Prompt edits with identical LoRAs must reuse the cached post-LoRA patcher (preserving patches_uuid
    for 0.00s GPU re-patching), while adding a 2nd LoRA must immediately release the old patched clone.
    """
    clear_smart_loader_caches()
    base_m = _StubModelPatcher()
    base_c = _StubModelPatcher()
    apply_calls = 0

    def _apply(lora_tag):
        nonlocal apply_calls
        apply_calls += 1
        pm = base_m.clone()
        pc = base_c.clone()
        pm.patches_uuid = f"uuid_{lora_tag}_{apply_calls}"
        pc.patches_uuid = f"clip_{lora_tag}_{apply_calls}"
        return pm, pc

    key1 = (id(base_m.model), id(base_c.model), "Auto", "-2", "Off", (("loraA", 0.8, 0.8),))
    m1, c1 = _get_cached_patched_model_clip(key1, lambda: _apply("1lora"))
    m1_again, c1_again = _get_cached_patched_model_clip(key1, lambda: _apply("1lora"))

    assert apply_calls == 1, "Same LoRA stack should hit post-LoRA cache without re-patching!"
    assert m1.parent is m1_again.parent, "Both prompt runs should clone from the same patched parent!"

    old_patched_weak = weakref.ref(_SMART_LOADER_CACHE["patched"][1][0])
    del m1, c1, m1_again, c1_again

    # Now add a 2nd LoRA -> must evict the old 1-LoRA patched clone cleanly!
    key2 = (id(base_m.model), id(base_c.model), "Auto", "-2", "Off", (("loraA", 0.8, 0.8), ("loraB", 0.7, 0.7)))
    m2, c2 = _get_cached_patched_model_clip(key2, lambda: _apply("2loras"))
    assert apply_calls == 2
    assert old_patched_weak() is None, "Old post-LoRA patched clone was not released when adding a 2nd LoRA!"

    del m2, c2
    clear_smart_loader_caches()


def test_smart_loader_mutual_eviction_and_studio_cache_invalidation():
    """
    Switching between SDXL ckpt and DiT unet/clip must mutually evict the opposite cache slot,
    and switching checkpoints must also evict Inpaint Studio's `_STUDIO_PATCHED_CACHE`.
    """
    from core.inpaint_studio import _STUDIO_PATCHED_CACHE
    from nodes.smart_loader_node import _get_cached_clip, _get_cached_unet

    clear_smart_loader_caches()
    m_ckpt, c_ckpt, _ = _get_cached_checkpoint("sdxl_a.safetensors", lambda n: (_StubModelPatcher(), _StubModelPatcher(), None))
    _STUDIO_PATCHED_CACHE["studio_patched"] = (("sdxl_a.safetensors",), (m_ckpt, c_ckpt))
    ckpt_wref = weakref.ref(_SMART_LOADER_CACHE["ckpt"][1][0])
    del m_ckpt, c_ckpt

    # Loading a DiT UNet must evict SDXL ckpt AND clear Studio patched cache!
    m_unet = _get_cached_unet("anima.safetensors", "default", lambda n, d: _StubModelPatcher())
    assert "ckpt" not in _SMART_LOADER_CACHE
    assert "studio_patched" not in _STUDIO_PATCHED_CACHE
    assert ckpt_wref() is None

    c_dit = _get_cached_clip(("clip", "qwen.safetensors", "qwen_image", "std"), lambda: _StubModelPatcher())
    unet_wref = weakref.ref(_SMART_LOADER_CACHE["unet"][1])
    clip_wref = weakref.ref(_SMART_LOADER_CACHE["clip"][1])
    del m_unet, c_dit

    # Switching back to an SDXL ckpt must mutually evict BOTH unet and clip!
    m_ckpt2, c_ckpt2, _ = _get_cached_checkpoint("sdxl_b.safetensors", lambda n: (_StubModelPatcher(), _StubModelPatcher(), None))
    assert "unet" not in _SMART_LOADER_CACHE
    assert "clip" not in _SMART_LOADER_CACHE
    assert unet_wref() is None
    assert clip_wref() is None
    del m_ckpt2, c_ckpt2
    clear_smart_loader_caches()


def test_low_vram_guard_preserves_dynamic_offloading_on_compile(monkeypatch):
    """On < 12 GB GPUs, apply_cached_torch_compile must NOT call clone(disable_dynamic=True)."""
    clear_smart_loader_caches()
    seen_disable_flags = []

    class _TrackDynamicPatcher(_StubModelPatcher):
        def clone(self, disable_dynamic=False):
            seen_disable_flags.append(bool(disable_dynamic))
            return super().clone(disable_dynamic=disable_dynamic)

    monkeypatch.setattr("nodes.smart_loader_node._has_sufficient_vram_for_disable_dynamic", lambda min_total_gb=12.0: False)
    p = _TrackDynamicPatcher()
    apply_cached_torch_compile(
        p,
        compile_mode="Inductor (Default — Balanced & Hook-Safe)",
        _compile_fn=lambda dm, **kw: dm,
    )
    assert seen_disable_flags == [False]
    clear_smart_loader_caches()
