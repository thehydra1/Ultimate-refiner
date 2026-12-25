"""
Ultimate Refiner - Smart Loader (`UltimateRefinerSmartLoader`)

Unified Efficiency-style Model, LoRA Stack, Trigger Word, and Positive/Negative CLIP Loader
for BOTH SDXL (EPS & V-Prediction ZSNR) and Flow-Matching DiT models (Anima, Flux, Qwen, Lumina, Wan, etc.):
- SDXL mode: loads Checkpoint + optional V-Pred ZSNR + Baked/External VAE + Clip Skip.
- DiT mode: loads Diffusion Model (UNETLoader + dtype) + Single/Dual CLIP (CLIPLoader/DualCLIPLoader) + VAE.
- Accepts `LORA_STACK` from `Ultimate Refiner - LoRA Stacker` (1 wire) and optional `trigger_words_opt` STRING.
- Applies LoRA weights to BOTH MODEL & CLIP *before* encoding Positive/Negative prompts, and cleanly
  merges deduplicated LoRA trigger words without ever overwriting your Positive prompt box.
"""

import gc
import json
import logging
import os
import re
import struct
import threading
import weakref
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from ..core.regional_engine import _load_lora_file_cached
except ImportError:
    from core.regional_engine import _load_lora_file_cached


CATEGORY_NAME = "Hydra's Refiner Nodes"

SMART_LOADER_SEARCH_ALIASES = [
    "Hydra's Refiner Nodes",
    "Hydras Refiner Nodes",
    "Ultimate Refiner",
    "Smart Loader",
    "Efficient Loader",
    "Efficiency Loader",
    "Checkpoint Loader",
    "DiT Loader",
    "CLIP Text Encode",
    "Prompt Encoder",
]

MODEL_MODES = [
    "SDXL Checkpoint (All-in-One)",
    "DiT / Separate Loaders (Anima, Flux, Qwen)",
]

SAMPLING_TYPES = [
    "Auto (Checkpoint Default)",
    "V-Prediction + ZSNR",
    "EPS (Standard SDXL)",
]

CLIP_SKIP_MODES = [
    "Auto (-2 SDXL / -1 Other)",
    "-2 (SDXL / Pony / NoobAI / Illustrious)",
    "-1 (None / Last Layer)",
    "-3",
    "-4",
]

WEIGHT_DTYPES = [
    "default",
    "fp8_e4m3fn",
    "fp8_e4m3fn_fast",
    "fp8_e5m2",
]

TRIGGER_WORD_MODES = [
    "Prepend to Positive (Auto)",
    "Append to Positive (Auto)",
    "Off (Manual Only)",
]

TORCH_COMPILE_MODES = [
    "Off",
    "Inductor (Default — Balanced & Hook-Safe)",
    "Inductor (UNet + VAE — Maximum Speed)",
    "Inductor (Max Autotune — Blackwell / Fast Repeat)",
    "Inductor (DiT Per-Block — Safe Offload)",
]

_UR_COMPILE_KEY = "ur_torch_compile"
_LOADER_CACHE_LOCK = threading.RLock()
_LOADER_CACHE_GEN = 0
_COMPILED_MODEL_CACHE: "weakref.WeakKeyDictionary[Any, Dict[Tuple[Any, ...], Any]]" = weakref.WeakKeyDictionary()
_COMPILED_VAE_CACHE: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_COMPILED_DIT_BLOCKS_CACHE: "weakref.WeakKeyDictionary[Any, List[Tuple[Any, str, int, Any]]]" = weakref.WeakKeyDictionary()

# 1-slot in-memory loader caches (max 1 active entry per loader type so switching checkpoints
# immediately drops the previous model with zero VRAM leak, while editing prompts or LoRAs
# reuses the exact same BaseModel object — avoiding disk reloads AND preserving torch.compile!).
_SMART_LOADER_CACHE: Dict[str, Tuple[Any, Any]] = {}
_NEG_PROMPT_CACHE: "OrderedDict[Tuple[Any, ...], Any]" = OrderedDict()
_NEG_PROMPT_CACHE_MAX = 4
_SAFETENSORS_META_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
_UNLOAD_CLEANUP_CALLBACKS: List[Callable[[], None]] = []
_MODEL_SWITCH_CALLBACKS: List[Callable[[], None]] = []


def _restore_compiled_vaes_and_dit_blocks() -> None:
    for fsm in list(_COMPILED_VAE_CACHE.keys()):
        try:
            orig_dec = getattr(fsm, "_ur_orig_decoder", None)
            if orig_dec is not None:
                if getattr(orig_dec, "_compiled_call_impl", None) is not None:
                    setattr(orig_dec, "_compiled_call_impl", None)
                setattr(fsm, "decoder", orig_dec)
        except Exception:
            pass
    for dm, saved in list(_COMPILED_DIT_BLOCKS_CACHE.items()):
        for entry in saved:
            try:
                container, attr, idx, orig_blk = entry[:4]
                in_place = bool(entry[4]) if len(entry) >= 5 else False
                if in_place:
                    if getattr(orig_blk, "_compiled_call_impl", None) is not None:
                        setattr(orig_blk, "_compiled_call_impl", None)
                else:
                    container[idx] = orig_blk
            except Exception:
                pass


def _notify_model_switch() -> None:
    for cb in list(_MODEL_SWITCH_CALLBACKS):
        try:
            cb()
        except Exception:
            pass


def register_model_switch_callback(cb: Callable[[], None]) -> None:
    if cb not in _MODEL_SWITCH_CALLBACKS:
        _MODEL_SWITCH_CALLBACKS.append(cb)


def clear_smart_loader_caches() -> None:
    global _LOADER_CACHE_GEN
    with _LOADER_CACHE_LOCK:
        _LOADER_CACHE_GEN += 1
        _restore_compiled_vaes_and_dit_blocks()
        _SMART_LOADER_CACHE.clear()
        _COMPILED_MODEL_CACHE.clear()
        _COMPILED_VAE_CACHE.clear()
        _COMPILED_DIT_BLOCKS_CACHE.clear()
        _NEG_PROMPT_CACHE.clear()
        _SAFETENSORS_META_CACHE.clear()


def _install_comfy_unload_hook() -> None:
    """
    Idempotently hooks ComfyUI's `comfy.model_management.unload_all_models()` so clicking
    'Unload Models / Free Memory' (or OOM recovery) releases our 1-slot loader caches
    cleanly right after GPU unload, while keeping 0.00s cache hits across prompt/LoRA edits.
    """
    try:
        import comfy.model_management as mm  # type: ignore
    except Exception:
        return
    orig_fn = getattr(mm, "unload_all_models", None)
    if orig_fn is None or getattr(orig_fn, "_ur_unload_hook_installed", False):
        return

    def _ur_wrapped_unload_all_models(*args, **kwargs):
        # Clear Ultimate Refiner caches (SmartLoader, SAM3, Inpaint Studio, GPU masks) BEFORE
        # orig_fn() so ComfyUI unloads and reclaims 100% of VRAM on the very FIRST /free!
        for cb in list(_UNLOAD_CLEANUP_CALLBACKS):
            try:
                cb()
            except Exception:
                pass
        try:
            return orig_fn(*args, **kwargs)
        finally:
            for cb in list(_UNLOAD_CLEANUP_CALLBACKS):
                try:
                    cb()
                except Exception:
                    pass
            gc.collect()
            try:
                mm.soft_empty_cache(force=True)
            except TypeError:
                try:
                    mm.soft_empty_cache()
                except Exception:
                    pass
            except Exception:
                pass

    setattr(_ur_wrapped_unload_all_models, "_ur_unload_hook_installed", True)
    setattr(_ur_wrapped_unload_all_models, "_ur_orig_unload_all_models", orig_fn)
    mm.unload_all_models = _ur_wrapped_unload_all_models


def register_unload_cleanup_callback(cb: Callable[[], None]) -> None:
    if cb not in _UNLOAD_CLEANUP_CALLBACKS:
        _UNLOAD_CLEANUP_CALLBACKS.append(cb)
    _install_comfy_unload_hook()


register_unload_cleanup_callback(clear_smart_loader_caches)


def _clone_if_possible(obj: Any) -> Any:
    if obj is not None and hasattr(obj, "clone") and callable(obj.clone):
        try:
            return obj.clone()
        except Exception:
            return obj
    return obj


def _get_cached_checkpoint(ckpt_name: str, loader_fn: Callable[[str], Tuple[Any, Any, Any]]) -> Tuple[Any, Any, Any]:
    global _LOADER_CACHE_GEN
    _install_comfy_unload_hook()
    key = ("ckpt", str(ckpt_name))
    with _LOADER_CACHE_LOCK:
        cached = _SMART_LOADER_CACHE.get("ckpt")
        if cached is not None and cached[0] == key:
            ld_m, ld_c, ld_v = cached[1]
            return _clone_if_possible(ld_m), _clone_if_possible(ld_c), ld_v
        cached = None
        # Mutually evict DiT unet/clip + patched + negative prompt caches + Studio cache BEFORE loading!
        had_any = any(k in _SMART_LOADER_CACHE for k in ("ckpt", "unet", "clip", "patched"))
        _SMART_LOADER_CACHE.pop("patched", None)
        _SMART_LOADER_CACHE.pop("ckpt", None)
        _SMART_LOADER_CACHE.pop("unet", None)
        _SMART_LOADER_CACHE.pop("clip", None)
        _NEG_PROMPT_CACHE.clear()
        _notify_model_switch()
        if had_any:
            gc.collect()
        loaded = loader_fn(ckpt_name)
        _LOADER_CACHE_GEN += 1
        _SMART_LOADER_CACHE["ckpt"] = (key, loaded)
        ld_m, ld_c, ld_v = loaded
        return _clone_if_possible(ld_m), _clone_if_possible(ld_c), ld_v


def _get_cached_unet(unet_name: str, weight_dtype: str, loader_fn: Callable[[str, str], Any]) -> Any:
    global _LOADER_CACHE_GEN
    _install_comfy_unload_hook()
    key = ("unet", str(unet_name), str(weight_dtype))
    with _LOADER_CACHE_LOCK:
        cached = _SMART_LOADER_CACHE.get("unet")
        if cached is not None and cached[0] == key:
            return _clone_if_possible(cached[1])
        cached = None
        # Mutually evict SDXL ckpt + patched + Studio cache BEFORE loading new DiT UNET!
        had_any = any(k in _SMART_LOADER_CACHE for k in ("unet", "ckpt", "patched"))
        _SMART_LOADER_CACHE.pop("patched", None)
        _SMART_LOADER_CACHE.pop("unet", None)
        _SMART_LOADER_CACHE.pop("ckpt", None)
        _notify_model_switch()
        if had_any:
            gc.collect()
        loaded = loader_fn(unet_name, weight_dtype)
        _LOADER_CACHE_GEN += 1
        _SMART_LOADER_CACHE["unet"] = (key, loaded)
        return _clone_if_possible(loaded)


def _get_cached_clip(cache_key: Tuple[Any, ...], loader_fn: Callable[[], Any]) -> Any:
    global _LOADER_CACHE_GEN
    _install_comfy_unload_hook()
    with _LOADER_CACHE_LOCK:
        cached = _SMART_LOADER_CACHE.get("clip")
        if cached is not None and cached[0] == cache_key:
            return _clone_if_possible(cached[1])
        cached = None
        # Mutually evict SDXL ckpt + patched + neg prompt + Studio cache BEFORE loading new CLIP!
        had_any = any(k in _SMART_LOADER_CACHE for k in ("clip", "ckpt", "patched"))
        _SMART_LOADER_CACHE.pop("patched", None)
        _SMART_LOADER_CACHE.pop("clip", None)
        _SMART_LOADER_CACHE.pop("ckpt", None)
        _NEG_PROMPT_CACHE.clear()
        _notify_model_switch()
        if had_any:
            gc.collect()
        loaded = loader_fn()
        _LOADER_CACHE_GEN += 1
        _SMART_LOADER_CACHE["clip"] = (cache_key, loaded)
        return _clone_if_possible(loaded)


def _get_cached_vae(vae_name: str, loader_fn: Callable[[str], Any]) -> Any:
    _install_comfy_unload_hook()
    key = ("vae", str(vae_name))
    with _LOADER_CACHE_LOCK:
        cached = _SMART_LOADER_CACHE.get("vae")
        if cached is not None and cached[0] == key:
            return cached[1]
        cached = None
        if "vae" in _SMART_LOADER_CACHE:
            _SMART_LOADER_CACHE.pop("vae", None)
            gc.collect()
        loaded = loader_fn(vae_name)
        _SMART_LOADER_CACHE["vae"] = (key, loaded)
        return loaded


def _get_cached_patched_model_clip(
    cache_key: Tuple[Any, ...],
    apply_fn: Callable[[], Tuple[Any, Any]],
) -> Tuple[Any, Any]:
    """
    1-slot post-LoRA cache for internally-loaded Smart Loader models/CLIPs.
    Preserves exact `patches_uuid` across prompt-only edits so ComfyUI never unpatches
    and re-patches 4.9 GB of SDXL + 1.5 GB of CLIP weights when only prompt text changes.
    Immediately evicts the previous patched clone on any LoRA/weight/checkpoint change.
    """
    _install_comfy_unload_hook()
    with _LOADER_CACHE_LOCK:
        cached = _SMART_LOADER_CACHE.get("patched")
        if cached is not None and cached[0] == cache_key:
            pm, pc = cached[1]
            return _clone_if_possible(pm), _clone_if_possible(pc)
        cached = None
        if "patched" in _SMART_LOADER_CACHE:
            _SMART_LOADER_CACHE.pop("patched", None)
            _NEG_PROMPT_CACHE.clear()
            gc.collect()
        pm, pc = apply_fn()
        _SMART_LOADER_CACHE["patched"] = (cache_key, (pm, pc))
        return _clone_if_possible(pm), _clone_if_possible(pc)


def _skip_transformer_options_guards(guard_entries):
    return [("transformer_options" not in entry.name) for entry in guard_entries]


def _resolve_torch_compile_plan(compile_mode: str) -> Optional[Dict[str, Any]]:
    s = str(compile_mode or "Off").strip()
    low = s.lower()
    if not low or "inductor" not in low:
        return None
    if "dit per-block" in low or "per-block" in low:
        return {"unet_mode": "default", "compile_vae": False, "dit_per_block": True}
    if "max autotune" in low or "max-autotune" in low:
        return {"unet_mode": "max-autotune-no-cudagraphs", "compile_vae": False}
    if "unet + vae" in low:
        return {"unet_mode": "default", "compile_vae": True}
    return {"unet_mode": "default", "compile_vae": False}


def _ur_apply_cached_compile_wrapper(executor, *args, **kwargs):
    base_model = getattr(executor, "class_obj", None)
    if base_model is None:
        return executor(*args, **kwargs)
    cache_key = getattr(base_model, "_ur_active_compile_key", None)
    per_model = _COMPILED_MODEL_CACHE.get(base_model)
    compiled_dm = per_model.get(cache_key) if (per_model is not None and cache_key is not None) else None
    if compiled_dm is None:
        return executor(*args, **kwargs)

    orig_dm = getattr(base_model, "diffusion_model", None)
    if orig_dm is None:
        return executor(*args, **kwargs)
    try:
        setattr(base_model, "diffusion_model", compiled_dm)
        return executor(*args, **kwargs)
    finally:
        setattr(base_model, "diffusion_model", orig_dm)


def _is_dit_diffusion_model(model: Any) -> bool:
    """
    Returns True if `model` wraps a DiT / MMDiT / Video Transformer rather than an SDXL/SD1.5 UNet.
    Used as a backend failsafe so built-in whole-model `torch_compile` never runs on large DiTs
    (where monolithic compilation breaks per-block VRAM offloading and can spike RAM/VRAM).
    """
    if model is None:
        return False
    base = getattr(model, "model", None)
    dm = getattr(base, "diffusion_model", None) if base is not None else None
    if dm is not None:
        # Classic SDXL / SD1.5 UNet always exposes input_blocks + output_blocks
        has_unet_blocks = hasattr(dm, "input_blocks") and hasattr(dm, "output_blocks")
        if has_unet_blocks:
            return False
        dit_attrs = (
            "double_blocks",
            "single_blocks",
            "double_layers",
            "single_layers",
            "double_stream_blocks",
            "single_stream_blocks",
            "joint_blocks",
            "transformer_blocks",
            "blocks",
            "layers",
            "visual_transformer_blocks",
        )
        if any(hasattr(dm, attr) for attr in dit_attrs):
            return True

    mcfg = getattr(base, "model_config", None) if base is not None else None
    names = " ".join(
        [
            type(model).__name__,
            type(base).__name__ if base is not None else "",
            type(dm).__name__ if dm is not None else "",
            type(mcfg).__name__ if mcfg is not None else "",
        ]
    ).lower()
    if "sdxl" in names or "unetmodel" in names:
        return False
    dit_tokens = ("flux", "anima", "cosmos", "wan", "qwen", "lumina", "ltx", "sd3", "hunyuan", "hidream", "aura", "mmdit", "dit")
    return any(tok in names for tok in dit_tokens)


def _has_sufficient_vram_for_disable_dynamic(min_total_gb: float = 12.0) -> bool:
    """Returns True when total GPU VRAM >= `min_total_gb` (or outside ComfyUI in unit tests)."""
    try:
        import comfy.model_management as mm  # type: ignore

        dev = mm.get_torch_device()
        total_bytes = float(mm.get_total_memory(dev))
        return total_bytes >= float(min_total_gb) * (1024.0 ** 3)
    except Exception:
        return True


def _apply_dit_per_block_compile(
    dm: Any,
    compile_fn: Callable,
    unet_mode: str = "default",
    use_in_place_module_compile: bool = False,
) -> int:
    """
    Compiles repeated DiT transformer blocks INDIVIDUALLY so ComfyUI's per-block VRAM
    offloading stays 100% functional while accelerating attention + MLP blocks via Inductor.
    When `use_in_place_module_compile=True` (real PyTorch `nn.Module.compile()`), compiles
    `orig_blk` in place so `state_dict()` keys never gain `._orig_mod.` prefixes (preserving
    100% ComfyUI LoRA patching and `aimdo` dynamic VRAM weight lookup!).
    """
    if dm is None:
        return 0
    if dm in _COMPILED_DIT_BLOCKS_CACHE:
        return len(_COMPILED_DIT_BLOCKS_CACHE[dm])

    block_attrs = (
        "double_blocks",
        "single_blocks",
        "double_layers",
        "single_layers",
        "double_stream_blocks",
        "single_stream_blocks",
        "joint_blocks",
        "transformer_blocks",
        "blocks",
        "layers",
    )
    saved: List[Tuple[Any, ...]] = []
    compile_kwargs: Dict[str, Any] = {
        "backend": "inductor",
        "fullgraph": False,
        "dynamic": True,
    }
    if unet_mode == "max-autotune-no-cudagraphs":
        compile_kwargs["options"] = {
            "max_autotune": True,
            "coordinate_descent_tuning": True,
            "guard_filter_fn": _skip_transformer_options_guards,
        }
    elif unet_mode != "default":
        compile_kwargs["mode"] = unet_mode
    else:
        compile_kwargs["options"] = {"guard_filter_fn": _skip_transformer_options_guards}

    for attr in block_attrs:
        container = getattr(dm, attr, None)
        if container is None or not hasattr(container, "__len__") or not hasattr(container, "__setitem__"):
            continue
        try:
            n_blks = len(container)
        except Exception:
            continue
        if n_blks == 0:
            continue
        for idx in range(n_blks):
            orig_blk = container[idx]
            try:
                if use_in_place_module_compile and callable(getattr(orig_blk, "compile", None)):
                    orig_blk.compile(**compile_kwargs)
                    saved.append((container, attr, idx, orig_blk, True))
                else:
                    compiled_blk = compile_fn(orig_blk, **compile_kwargs)
                    container[idx] = compiled_blk
                    saved.append((container, attr, idx, orig_blk, False))
            except Exception:
                continue

    if saved:
        _COMPILED_DIT_BLOCKS_CACHE[dm] = saved
    return len(saved)


def apply_cached_torch_compile(
    model: Any,
    vae: Any = None,
    compile_mode: str = "Off",
    is_dit_mode: bool = False,
    _compile_fn: Optional[Callable] = None,
) -> Tuple[Any, Any]:
    """
    LoRA-safe, WeakKeyDictionary-cached `torch.compile` wrapper for `Ultimate Refiner - Smart Loader`.
    - Whole-model Inductor modes (`Default`, `UNet + VAE`, `Max Autotune`) are strictly SDXL-only
      to protect VRAM, CPU RAM, and ComfyUI's per-block offloading.
    - Explicit `"Inductor (DiT Per-Block — Safe Offload)"` compiles individual DiT blocks so
      per-block VRAM offloading keeps working seamlessly.
    - Enables `torch._inductor.config.fx_graph_cache = True` for persistent disk graph reuse,
      uses `dynamic=True` on VAE decoder to eliminate multi-resolution Highres Fix recompiles,
      and guards `disable_dynamic=True` behind `>= 12 GB` VRAM.
    """
    plan = _resolve_torch_compile_plan(compile_mode)
    is_dit_per_block = bool(plan and plan.get("dit_per_block", False))
    is_dit_actual = bool(is_dit_mode or _is_dit_diffusion_model(model))
    if plan is not None and is_dit_actual and not is_dit_per_block:
        logging.info(
            "[Ultimate Refiner Smart Loader] Skipping whole-model torch_compile for DiT model "
            "(use 'Inductor (DiT Per-Block — Safe Offload)' for DiT compilation)."
        )
        plan = None
    if plan is None:
        if model is not None and hasattr(model, "remove_wrappers_with_key"):
            try:
                from comfy.patcher_extension import WrappersMP  # type: ignore

                model.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, _UR_COMPILE_KEY)
            except Exception:
                try:
                    model.remove_wrappers_with_key("apply_model", _UR_COMPILE_KEY)
                except Exception:
                    pass
        if model is not None:
            for m_cand in (
                getattr(model, "model", None),
                getattr(model, "non_dynamic_delegate_model", None),
            ):
                dm_m = getattr(m_cand, "diffusion_model", None) if m_cand is not None else None
                if dm_m is not None and dm_m in _COMPILED_DIT_BLOCKS_CACHE:
                    for entry in _COMPILED_DIT_BLOCKS_CACHE.pop(dm_m, []):
                        try:
                            container, _attr, idx, orig_blk = entry[:4]
                            in_place = bool(entry[4]) if len(entry) >= 5 else False
                            if in_place:
                                if getattr(orig_blk, "_compiled_call_impl", None) is not None:
                                    setattr(orig_blk, "_compiled_call_impl", None)
                            else:
                                container[idx] = orig_blk
                        except Exception:
                            pass
        if vae is not None:
            fsm = getattr(vae, "first_stage_model", None)
            orig_dec = getattr(fsm, "_ur_orig_decoder", None) if fsm is not None else None
            if fsm is not None and orig_dec is not None:
                if getattr(orig_dec, "_compiled_call_impl", None) is not None:
                    setattr(orig_dec, "_compiled_call_impl", None)
                setattr(fsm, "decoder", orig_dec)
        return model, vae

    if model is None:
        return model, vae

    import torch

    compile_fn = _compile_fn if _compile_fn is not None else getattr(torch, "compile", None)
    if compile_fn is None:
        return model, vae

    try:
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            if int(getattr(torch._dynamo.config, "cache_size_limit", 8)) < 64:
                torch._dynamo.config.cache_size_limit = 64
        if hasattr(torch, "_inductor") and hasattr(torch._inductor, "config"):
            if hasattr(torch._inductor.config, "fx_graph_cache"):
                torch._inductor.config.fx_graph_cache = True
    except Exception:
        pass

    unet_mode = plan["unet_mode"]
    out_model = model
    pre_base = getattr(model, "model", None)
    pre_dm = getattr(pre_base, "diffusion_model", None) if pre_base is not None else None

    # Explicit DiT Per-Block compilation (offload-safe & state_dict/LoRA-key preserving!)
    # Note: ComfyUI's ModelPatcherDynamic (`aimdo` vbar) traces CastBiasWeightContext/pin_memory
    # inside torch._dynamo and can hit recompile limits or corrupt weight views on reload; use
    # standard ModelPatcher (non-dynamic delegate, which still supports per-block lowvram offload).
    if is_dit_per_block and pre_dm is not None:
        try:
            dit_model = model
            if getattr(model, "is_dynamic", lambda: False)():
                if hasattr(model, "get_non_dynamic_delegate"):
                    dit_model = model.get_non_dynamic_delegate()
                elif hasattr(model, "clone"):
                    try:
                        dit_model = model.clone(disable_dynamic=True)
                    except TypeError:
                        dit_model = model.clone()
            elif hasattr(model, "clone"):
                dit_model = model.clone()
            dit_base = getattr(dit_model, "model", None) or pre_base
            dit_dm = getattr(dit_base, "diffusion_model", None) or pre_dm
            with _LOADER_CACHE_LOCK:
                n_comp = _apply_dit_per_block_compile(
                    dit_dm,
                    compile_fn,
                    unet_mode=unet_mode,
                    use_in_place_module_compile=(_compile_fn is None),
                )
            out_model = dit_model
            if hasattr(out_model, "model_options") and isinstance(out_model.model_options, dict):
                out_model.model_options["ur_torch_compile_mode"] = "dit_per_block"
            logging.info("[Ultimate Refiner Smart Loader] DiT per-block torch.compile active on %d blocks.", n_comp)
        except Exception as exc:
            logging.warning("[Ultimate Refiner Smart Loader] DiT per-block torch.compile skipped: %s", exc)
        return out_model, vae

    if pre_base is not None and pre_dm is not None and hasattr(model, "clone"):
        try:
            can_disable_dyn = _has_sufficient_vram_for_disable_dynamic(min_total_gb=12.0)
            if can_disable_dyn and getattr(model, "is_dynamic", lambda: False)() and hasattr(model, "get_non_dynamic_delegate"):
                out_model = model.get_non_dynamic_delegate()
            elif can_disable_dyn:
                try:
                    out_model = model.clone(disable_dynamic=True)
                except TypeError:
                    out_model = model.clone()
            else:
                out_model = model.clone()

            # Resolve BaseModel & diffusion_model from out_model *after* clone(disable_dynamic=True)
            # so dynamic-VRAM delegates compile and key the exact BaseModel instance executed by KSampler.
            base_model = getattr(out_model, "model", None) or pre_base
            dm = getattr(base_model, "diffusion_model", None) or pre_dm

            cache_key = ("inductor", unet_mode, False)
            with _LOADER_CACHE_LOCK:
                per_model = _COMPILED_MODEL_CACHE.get(base_model)
                if per_model is None:
                    per_model = {}
                    _COMPILED_MODEL_CACHE[base_model] = per_model

                if cache_key not in per_model:
                    compile_kwargs: Dict[str, Any] = {
                        "backend": "inductor",
                        "fullgraph": False,
                        "dynamic": False,
                    }
                    if unet_mode == "max-autotune-no-cudagraphs":
                        compile_kwargs["options"] = {
                            "max_autotune": True,
                            "coordinate_descent_tuning": True,
                            "guard_filter_fn": _skip_transformer_options_guards,
                        }
                    elif unet_mode != "default":
                        compile_kwargs["mode"] = unet_mode
                    else:
                        compile_kwargs["options"] = {"guard_filter_fn": _skip_transformer_options_guards}
                    per_model[cache_key] = compile_fn(dm, **compile_kwargs)

            setattr(base_model, "_ur_active_compile_key", cache_key)

            if hasattr(out_model, "add_wrapper_with_key"):
                try:
                    from comfy.patcher_extension import WrappersMP  # type: ignore

                    out_model.remove_wrappers_with_key(WrappersMP.APPLY_MODEL, _UR_COMPILE_KEY)
                    out_model.add_wrapper_with_key(
                        WrappersMP.APPLY_MODEL,
                        _UR_COMPILE_KEY,
                        _ur_apply_cached_compile_wrapper,
                    )
                except Exception:
                    # Fallback for mocked/minimal ModelPatcher in tests
                    out_model.add_wrapper_with_key("apply_model", _UR_COMPILE_KEY, _ur_apply_cached_compile_wrapper)
            if hasattr(out_model, "model_options") and isinstance(out_model.model_options, dict):
                out_model.model_options["ur_torch_compile_mode"] = unet_mode
        except Exception as exc:
            logging.warning("[Ultimate Refiner Smart Loader] torch.compile model wrap skipped: %s", exc)
            out_model = model

    # Optional VAE decoder compilation (`dynamic=True` prevents multi-res Highres Fix recompiles!)
    if vae is not None:
        fsm = getattr(vae, "first_stage_model", None)
        if fsm is not None:
            if plan["compile_vae"]:
                dec = getattr(fsm, "_ur_orig_decoder", None) or getattr(fsm, "decoder", None)
                if dec is not None:
                    try:
                        if not hasattr(fsm, "_ur_orig_decoder"):
                            setattr(fsm, "_ur_orig_decoder", dec)
                        with _LOADER_CACHE_LOCK:
                            if fsm not in _COMPILED_VAE_CACHE:
                                if _compile_fn is None and callable(getattr(dec, "compile", None)):
                                    # In-place nn.Module.compile preserves VAE state_dict() keys (no _orig_mod prefix!)
                                    dec.compile(
                                        backend="inductor",
                                        mode="default",
                                        fullgraph=False,
                                        dynamic=True,
                                    )
                                    _COMPILED_VAE_CACHE[fsm] = dec
                                else:
                                    _COMPILED_VAE_CACHE[fsm] = compile_fn(
                                        dec,
                                        backend="inductor",
                                        mode="default",
                                        fullgraph=False,
                                        dynamic=True,
                                    )
                            setattr(fsm, "decoder", _COMPILED_VAE_CACHE[fsm])
                    except Exception as exc:
                        logging.warning("[Ultimate Refiner Smart Loader] torch.compile VAE skipped: %s", exc)
            elif hasattr(fsm, "_ur_orig_decoder"):
                orig_d = getattr(fsm, "_ur_orig_decoder")
                if getattr(orig_d, "_compiled_call_impl", None) is not None:
                    setattr(orig_d, "_compiled_call_impl", None)
                setattr(fsm, "decoder", orig_d)

    return out_model, vae


def normalize_lora_stack_entries(lora_stack: Any) -> List[Dict[str, Any]]:
    """
    Normalizes both `Ultimate Refiner - LoRA Stacker` dict stacks and third-party tuple/list stacks
    (e.g., `EasyLoraStack` / Efficiency Nodes `(name, strength_model, strength_clip)` tuples)
    into a unified list of dicts.
    """
    if not isinstance(lora_stack, (list, tuple)):
        return []
    out: List[Dict[str, Any]] = []
    for entry in lora_stack:
        if isinstance(entry, dict):
            if not entry.get("enabled", True):
                continue
            name = str(entry.get("name") or "").strip()
            if not name or name.lower() == "none":
                continue
            sm = float(entry.get("strength_model", 1.0))
            sc = float(entry.get("strength_clip", sm))
            out.append(
                {
                    "name": name,
                    "strength_model": sm,
                    "strength_clip": sc,
                    "enabled": True,
                    "trigger_words": entry.get("trigger_words"),
                }
            )
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            name = str(entry[0] or "").strip()
            if not name or name.lower() == "none":
                continue
            try:
                sm = float(entry[1])
                sc = float(entry[2]) if len(entry) >= 3 and entry[2] is not None else sm
            except (TypeError, ValueError):
                continue
            out.append(
                {
                    "name": name,
                    "strength_model": sm,
                    "strength_clip": sc,
                    "enabled": True,
                    "trigger_words": None,
                }
            )
    return out

_FALLBACK_CLIP_TYPES = [
    "moss_image",
    "qwen_image",
    "stable_diffusion",
    "flux",
    "flux2",
    "ideogram4",
    "krea2",
    "sd3",
    "lumina2",
    "wan",
    "cosmos",
    "ltxv",
    "hidream",
    "hunyuan_image",
]


def _get_checkpoint_choices() -> List[str]:
    try:
        import folder_paths  # type: ignore

        items = sorted(folder_paths.get_filename_list("checkpoints"))
        return ["None"] + items if items else ["None"]
    except Exception:
        return ["None"]


def _list_folder_with_gguf(primary_key: str, gguf_key: str) -> List[str]:
    """Lists models from `primary_key` plus `.gguf` files from `gguf_key` (ComfyUI-GGUF) if available."""
    items: List[str] = []
    try:
        import folder_paths  # type: ignore

        items.extend(folder_paths.get_filename_list(primary_key))
        fmap = getattr(folder_paths, "folder_names_and_paths", {})
        if gguf_key in fmap:
            items.extend(folder_paths.get_filename_list(gguf_key))
        else:
            for root_dir in folder_paths.get_folder_paths(primary_key):
                if not os.path.isdir(root_dir):
                    continue
                for r, _dirs, files in os.walk(root_dir):
                    for fn in files:
                        if fn.lower().endswith(".gguf"):
                            items.append(os.path.relpath(os.path.join(r, fn), root_dir))
    except Exception:
        pass
    return sorted(set(items))


def _load_unet_smart(unet_name: str, weight_dtype: str = "default") -> Any:
    """Loads `.safetensors`/`.pt` diffusion models via `UNETLoader` or `.gguf` via `ComfyUI-GGUF`."""
    import nodes as comfy_nodes  # type: ignore

    if str(unet_name or "").lower().endswith(".gguf"):
        gguf_cls = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}).get("UnetLoaderGGUF")
        if gguf_cls is None:
            raise RuntimeError(
                "Loading .gguf diffusion models requires ComfyUI-GGUF (`UnetLoaderGGUF`) to be installed."
            )
        return gguf_cls().load_unet(unet_name)[0]
    return comfy_nodes.UNETLoader().load_unet(unet_name, weight_dtype)[0]


def _load_clip_smart(clip_name: str, clip_name_2: str = "None", clip_type: str = "qwen_image") -> Any:
    """Loads single or dual CLIP text encoders (`.safetensors` or `.gguf` via `ComfyUI-GGUF`)."""
    import nodes as comfy_nodes  # type: ignore

    use_dual = bool(clip_name_2 and clip_name_2 not in ("None",))
    is_gguf = str(clip_name or "").lower().endswith(".gguf") or (
        use_dual and str(clip_name_2 or "").lower().endswith(".gguf")
    )
    if use_dual:
        dual_types = comfy_nodes.DualCLIPLoader.INPUT_TYPES()["required"]["type"][0]
        eff_dual_type = clip_type if clip_type in dual_types else ("flux" if "flux" in dual_types else dual_types[0])
        if is_gguf:
            gguf_cls = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}).get("DualCLIPLoaderGGUF")
            if gguf_cls is None:
                raise RuntimeError(
                    "Loading .gguf text encoders requires ComfyUI-GGUF (`DualCLIPLoaderGGUF`) to be installed."
                )
            return gguf_cls().load_clip(clip_name, clip_name_2, eff_dual_type)[0]
        return comfy_nodes.DualCLIPLoader().load_clip(clip_name, clip_name_2, eff_dual_type)[0]

    if is_gguf:
        gguf_cls = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}).get("CLIPLoaderGGUF")
        if gguf_cls is None:
            raise RuntimeError(
                "Loading .gguf text encoders requires ComfyUI-GGUF (`CLIPLoaderGGUF`) to be installed."
            )
        return gguf_cls().load_clip(clip_name, clip_type)[0]
    return comfy_nodes.CLIPLoader().load_clip(clip_name, clip_type)[0]


def _get_diffusion_model_choices() -> List[str]:
    items = _list_folder_with_gguf("diffusion_models", "unet_gguf")
    return ["None"] + items if items else ["None"]


def _get_text_encoder_choices() -> List[str]:
    items = _list_folder_with_gguf("text_encoders", "clip_gguf")
    return ["None"] + items if items else ["None"]


def _get_vae_choices() -> List[str]:
    try:
        import folder_paths  # type: ignore

        items = sorted(folder_paths.get_filename_list("vae"))
        return ["Baked VAE"] + items
    except Exception:
        return ["Baked VAE"]


def _get_weight_dtype_choices() -> List[str]:
    """Dynamically queries ComfyUI `UNETLoader` weight_dtype choices with safe fallback."""
    try:
        import nodes as comfy_nodes  # type: ignore

        dts = list(comfy_nodes.UNETLoader.INPUT_TYPES()["required"]["weight_dtype"][0])
        if dts:
            return dts
    except Exception:
        pass
    return list(WEIGHT_DTYPES)


def _get_clip_type_choices() -> List[str]:
    try:
        import nodes as comfy_nodes  # type: ignore

        types = list(comfy_nodes.CLIPLoader.INPUT_TYPES()["required"]["type"][0])
        if types:
            return types
    except Exception:
        pass
    return list(_FALLBACK_CLIP_TYPES)


def _read_safetensors_meta(file_path: Optional[str]) -> Dict[str, Any]:
    """Reads and mtime-caches `__metadata__` (plus V-Pred/ZSNR key flags) from a `.safetensors` header."""
    if not file_path or not isinstance(file_path, str) or not os.path.isfile(file_path):
        return {}
    if not file_path.lower().endswith(".safetensors"):
        return {}
    abs_path = os.path.abspath(file_path)
    try:
        st = os.stat(abs_path)
        cache_key = (abs_path, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return {}

    with _LOADER_CACHE_LOCK:
        cached = _SAFETENSORS_META_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)

    try:
        with open(abs_path, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return {}
            hlen = struct.unpack("<Q", raw_len)[0]
            if hlen <= 0 or hlen > 32 * 1024 * 1024:
                return {}
            hdr = json.loads(f.read(hlen).decode("utf-8", errors="ignore"))
        raw_meta = hdr.get("__metadata__", {})
        meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        if "v_pred" in hdr:
            meta["_ur_has_v_pred_key"] = "1"
        if "ztsnr" in hdr or "zsnr" in hdr:
            meta["_ur_has_zsnr_key"] = "1"
    except Exception:
        return {}

    with _LOADER_CACHE_LOCK:
        for old_k in [k for k in _SAFETENSORS_META_CACHE if k[0] == abs_path]:
            _SAFETENSORS_META_CACHE.pop(old_k, None)
        if len(_SAFETENSORS_META_CACHE) >= 64:
            _SAFETENSORS_META_CACHE.clear()
        _SAFETENSORS_META_CACHE[cache_key] = meta
    return dict(meta)


def detect_ckpt_vpred_zsnr(
    ckpt_name: Optional[str] = None,
    ckpt_path: Optional[str] = None,
    model: Any = None,
) -> Tuple[bool, bool]:
    """
    Auto-detects `(is_vpred, is_zsnr)` from `.safetensors` header metadata/marker keys
    when a checkpoint declares V-Prediction / ZSNR explicitly.
    """
    full_path = ckpt_path
    if not full_path and ckpt_name and ckpt_name != "None":
        try:
            import folder_paths  # type: ignore

            full_path = folder_paths.get_full_path("checkpoints", ckpt_name)
        except Exception:
            full_path = None
    if not full_path:
        return False, False

    meta = _read_safetensors_meta(full_path)
    if not meta:
        return False, False

    pred_type = str(meta.get("modelspec.prediction_type") or "").strip().lower()
    ss_vpred = str(meta.get("ss_v_parameterization") or "").strip().lower()
    is_vpred = (
        pred_type in ("v", "v_prediction", "v-prediction", "vpred")
        or ss_vpred in ("true", "1", "yes")
        or meta.get("_ur_has_v_pred_key") == "1"
    )
    ss_zsnr = str(meta.get("ss_zero_terminal_snr") or "").strip().lower()
    is_zsnr = (
        is_vpred
        or ss_zsnr in ("true", "1", "yes")
        or meta.get("_ur_has_zsnr_key") == "1"
    )
    return bool(is_vpred), bool(is_zsnr)


def _model_already_uses_vpred(model: Any) -> bool:
    if model is None:
        return False
    inner = getattr(model, "model", None)
    ms = getattr(inner, "model_sampling", None) if inner is not None else None
    if ms is None:
        return False
    cls_low = type(ms).__name__.lower()
    if "v_prediction" in cls_low or "vpred" in cls_low:
        return True
    try:
        import comfy.model_base  # type: ignore

        mtype = getattr(inner, "model_type", None)
        if mtype == getattr(comfy.model_base.ModelType, "V_PREDICTION", object()):
            return True
    except Exception:
        pass
    return False


def resolve_smart_clip_skip(
    clip_skip_setting: Any,
    model: Any = None,
    clip: Any = None,
    ckpt_name: Optional[str] = None,
    ckpt_path: Optional[str] = None,
) -> int:
    """
    Resolves the effective negative `stop_at_clip_layer` integer for ComfyUI `CLIPSetLastLayer`:
    - Explicit modes (`-1`, `-2`, `-3`, `-4`, or legacy ints `< 0`) return that exact negative layer.
    - `Auto (-2 SDXL / -1 Other)` (or `0`):
      1. Honors explicit `ss_clip_skip` / `clip_skip` in the checkpoint's `.safetensors` metadata if present.
      2. Detects SDXL dual-encoder checkpoints (via `clip.cond_stage_model.clip_g`, `SDXL` class/config names,
         or `modelspec.architecture`) and returns `-2`.
      3. Falls back to `-1` for non-SDXL checkpoints (e.g. SD 1.5).
    """
    # Handle legacy integer values cleanly
    if isinstance(clip_skip_setting, int) and not isinstance(clip_skip_setting, bool):
        if clip_skip_setting < 0:
            return int(clip_skip_setting)
        # 0 -> Auto
    else:
        s = str(clip_skip_setting or "").strip()
        if s.startswith("-"):
            head = s.split()[0]
            try:
                return int(head)
            except Exception:
                pass
        elif not s.lower().startswith("auto"):
            try:
                v = int(s)
                if v < 0:
                    return v
            except Exception:
                pass

    # Auto mode: 1. Check checkpoint metadata header if accessible
    full_path = ckpt_path
    if not full_path and ckpt_name and ckpt_name != "None":
        try:
            import folder_paths  # type: ignore

            full_path = folder_paths.get_full_path("checkpoints", ckpt_name)
        except Exception:
            full_path = None

    meta = _read_safetensors_meta(full_path)
    for k in ("ss_clip_skip", "clip_skip"):
        val = meta.get(k)
        if val is not None and str(val).strip() not in ("", "None", "null"):
            try:
                num = int(float(str(val).strip()))
                if num > 0:
                    return -num
                if num < 0:
                    return num
            except Exception:
                pass

    # Auto mode: 2. Detect SDXL from live CLIP / MODEL objects or metadata architecture
    is_sdxl = False
    if clip is not None:
        csm = getattr(clip, "cond_stage_model", None)
        if csm is not None and hasattr(csm, "clip_g") and hasattr(csm, "clip_l"):
            is_sdxl = True
        elif "sdxl" in type(clip).__name__.lower() or (csm is not None and "sdxl" in type(csm).__name__.lower()):
            is_sdxl = True

    if not is_sdxl and model is not None:
        inner = getattr(model, "model", None)
        mcfg = getattr(inner, "model_config", None)
        names = " ".join(
            [
                type(model).__name__,
                type(inner).__name__ if inner is not None else "",
                type(mcfg).__name__ if mcfg is not None else "",
            ]
        ).lower()
        if "sdxl" in names:
            is_sdxl = True

    if not is_sdxl:
        arch = str(meta.get("modelspec.architecture", "")).lower()
        if "sdxl" in arch or re.search(r"(?<![a-z])xl(?![a-z])", arch):
            is_sdxl = True

    if not is_sdxl and ckpt_name:
        low_name = str(ckpt_name).lower()
        if (
            any(tok in low_name for tok in ("sdxl", "noobai", "illustrious", "pony"))
            or re.search(r"(?<![a-z])xl(?![a-z])", low_name) is not None
        ):
            is_sdxl = True

    return -2 if is_sdxl else -1


def merge_prompt_with_triggers(
    positive: str,
    lora_stack: Optional[List[Dict[str, Any]]] = None,
    extra_trigger_words: Optional[str] = None,
    mode: str = "Prepend to Positive (Auto)",
) -> str:
    """
    Merges trigger words from `lora_stack` and optional `extra_trigger_words` into `positive`
    without overwriting the user's prompt and without duplicating tags already present.
    """
    base_pos = str(positive or "").strip()
    if str(mode or "").startswith("Off"):
        return base_pos

    existing_tokens = {tok.strip().lower() for tok in base_pos.split(",") if tok.strip()}
    new_triggers: List[str] = []
    seen = set(existing_tokens)

    def _collect(raw: Any):
        if isinstance(raw, list):
            for item in raw:
                _collect(item)
        elif isinstance(raw, str):
            for part in raw.split(","):
                clean = part.strip().strip(",;")
                if not clean:
                    continue
                low = clean.lower()
                if low not in seen:
                    seen.add(low)
                    new_triggers.append(clean)

    if isinstance(lora_stack, (list, tuple)):
        for entry in lora_stack:
            if isinstance(entry, dict) and entry.get("enabled", True):
                _collect(entry.get("trigger_words"))

    if extra_trigger_words:
        _collect(extra_trigger_words)

    if not new_triggers:
        return base_pos

    trig_str = ", ".join(new_triggers)
    if not base_pos:
        return trig_str
    if str(mode or "").startswith("Append"):
        return f"{base_pos}, {trig_str}"
    return f"{trig_str}, {base_pos}"


def _clone_conditioning_cpu(cond: Any) -> Any:
    """Returns a shallow-safe CPU clone of ComfyUI conditioning `[[tensor, dict], ...]`."""
    if not isinstance(cond, list):
        return cond
    import torch

    out = []
    for item in cond:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            t = item[0]
            meta = item[1]
            t_c = t.detach().cpu().clone() if isinstance(t, torch.Tensor) else t
            if isinstance(meta, dict):
                m_c = {}
                for mk, mv in meta.items():
                    m_c[mk] = mv.detach().cpu().clone() if isinstance(mv, torch.Tensor) else mv
            else:
                m_c = meta
            out.append([t_c, m_c])
        else:
            out.append(item)
    return out


class UltimateRefinerSmartLoader:
    """
    Ultimate Refiner - Smart Loader
    All-in-one SDXL & DiT model loader, LoRA stack applier, trigger-word merger,
    and Positive/Negative CLIP prompt encoder.
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = SMART_LOADER_SEARCH_ALIASES
    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("MODEL", "CLIP", "VAE", "POSITIVE", "NEGATIVE")
    FUNCTION = "load_and_encode"
    DESCRIPTION = (
        "All-in-one Smart Loader for SDXL (EPS & V-Pred ZSNR) and DiT models (Anima, Flux, Qwen, etc.). "
        "Loads Model, CLIP, and VAE, applies an optional LORA_STACK before encoding, cleanly merges "
        "LoRA trigger words without overwriting your prompt, and encodes both Positive and Negative conditioning."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        clip_types = _get_clip_type_choices()
        default_clip_type = "qwen_image" if "qwen_image" in clip_types else clip_types[0]

        return {
            "required": {
                "model_mode": (
                    MODEL_MODES,
                    {
                        "default": MODEL_MODES[0],
                        "tooltip": "Choose 'SDXL Checkpoint' for single-file SDXL/Illustrious/NoobAI/Pony checkpoints, or 'DiT / Separate Loaders' for Anima, Flux, Qwen, Lumina, and Wan.",
                    },
                ),
                # --- SDXL Checkpoint Fields (hidden in DiT mode by smart_loader_ui.js) ---
                "ckpt_name": (
                    _get_checkpoint_choices(),
                    {
                        "default": "None",
                        "tooltip": "SDXL / Illustrious / NoobAI / Pony checkpoint file (used in SDXL Checkpoint mode).",
                    },
                ),
                "sampling_type": (
                    SAMPLING_TYPES,
                    {
                        "default": SAMPLING_TYPES[0],
                        "tooltip": "Checkpoint sampling mode: Auto uses checkpoint defaults; select 'V-Prediction + ZSNR' for V-Pred checkpoints without needing an extra ModelSamplingDiscrete node.",
                    },
                ),
                "clip_skip": (
                    CLIP_SKIP_MODES,
                    {
                        "default": CLIP_SKIP_MODES[0],
                        "tooltip": "CLIP last layer: Auto selects -2 for SDXL / Illustrious / NoobAI / Pony checkpoints (or honors checkpoint metadata) and -1 for SD 1.5; or force -2 / -1 / -3 / -4 manually.",
                    },
                ),
                # --- DiT Separate Loader Fields (hidden in SDXL mode by smart_loader_ui.js) ---
                "unet_name": (
                    _get_diffusion_model_choices(),
                    {
                        "default": "None",
                        "tooltip": "Diffusion model / UNET file for DiT models (.safetensors, INT8/NVFP4, or .gguf via ComfyUI-GGUF).",
                    },
                ),
                "weight_dtype": (
                    _get_weight_dtype_choices(),
                    {
                        "default": "default",
                        "tooltip": "Precision for DiT diffusion model loading (default keeps BF16/INT/NVFP4/GGUF native weights; or cast BF16 -> FP8).",
                    },
                ),
                "clip_name": (
                    _get_text_encoder_choices(),
                    {
                        "default": "None",
                        "tooltip": "Primary text encoder / CLIP file for DiT models (.safetensors or .gguf via ComfyUI-GGUF).",
                    },
                ),
                "clip_name_2": (
                    _get_text_encoder_choices(),
                    {
                        "default": "None",
                        "tooltip": "Optional second text encoder for Dual-CLIP models (Flux / SD3). Leave 'None' for single-CLIP models like Anima/Qwen.",
                    },
                ),
                "clip_type": (
                    clip_types,
                    {
                        "default": default_clip_type,
                        "tooltip": "ComfyUI CLIP loader architecture type (e.g. qwen_image for Anima, flux for Flux, sd3, lumina2, cosmos).",
                    },
                ),
                # --- Shared VAE & Prompt Encoding Fields ---
                "vae_name": (
                    _get_vae_choices(),
                    {
                        "default": "Baked VAE",
                        "tooltip": "Use 'Baked VAE' from your SDXL checkpoint, or pick an external VAE file (required for DiT / Separate Loaders mode).",
                    },
                ),
                "trigger_word_mode": (
                    TRIGGER_WORD_MODES,
                    {
                        "default": TRIGGER_WORD_MODES[0],
                        "tooltip": "How to merge automatic LoRA trigger words (from lora_stack_opt / trigger_words_opt) into your Positive prompt without overwriting your text box.",
                    },
                ),
                "positive": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": True,
                        "default": "masterpiece, best quality, newest, safe",
                        "tooltip": "Positive prompt text (encoded after LoRA CLIP weights and optional trigger words are applied).",
                    },
                ),
                "negative": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": True,
                        "default": "worst quality, bad quality, blurry, watermark, text, extra fingers, bad anatomy",
                        "tooltip": "Negative prompt text.",
                    },
                ),
            },
            "optional": {
                "lora_stack_opt": (
                    "LORA_STACK",
                    {
                        "tooltip": "Optional LORA_STACK from Ultimate Refiner - LoRA Stacker. Applied to both MODEL and CLIP before prompt encoding, with trigger words merged automatically.",
                    },
                ),
                "trigger_words_opt": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Optional extra trigger words STRING to merge into Positive according to trigger_word_mode (never overwrites your Positive text box).",
                    },
                ),
                "model_opt": (
                    "MODEL",
                    {"tooltip": "Optional pre-loaded MODEL override (skips checkpoint/UNET disk load while still applying LoRA Stack and encoding prompts)."},
                ),
                "clip_opt": (
                    "CLIP",
                    {"tooltip": "Optional pre-loaded CLIP override."},
                ),
                "vae_opt": (
                    "VAE",
                    {"tooltip": "Optional pre-loaded VAE override."},
                ),
                "torch_compile": (
                    TORCH_COMPILE_MODES,
                    {
                        "default": TORCH_COMPILE_MODES[0],
                        "tooltip": (
                            "Optional LoRA-safe cached torch.compile (defaults to Off). "
                            "SDXL supports Default, UNet + VAE (dynamic=True), and Max Autotune (Blackwell / Fast Repeat). "
                            "DiT models support 'Inductor (DiT Per-Block — Safe Offload)' for offload-safe per-block Inductor speedups. "
                            "Recommended on Linux / WSL2 with PyTorch Inductor & Triton; NOT suited for <12 GB low-VRAM GPUs."
                        ),
                    },
                ),
                "hide_prompt_boxes": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "Hide Prompts (Loader Only)",
                        "label_off": "Show Prompts (Encode)",
                        "tooltip": "Hide Positive/Negative prompt & trigger boxes and skip Smart Loader CLIP encoding (Loader-Only mode for Kromoss / Regional Prompter Studio / LLM Enhancer workflows).",
                    },
                ),
            },
        }

    def load_and_encode(
        self,
        model_mode: str = MODEL_MODES[0],
        ckpt_name: str = "None",
        sampling_type: str = SAMPLING_TYPES[0],
        clip_skip: Any = CLIP_SKIP_MODES[0],
        unet_name: str = "None",
        weight_dtype: str = "default",
        clip_name: str = "None",
        clip_name_2: str = "None",
        clip_type: str = "qwen_image",
        vae_name: str = "Baked VAE",
        trigger_word_mode: str = TRIGGER_WORD_MODES[0],
        positive: str = "",
        negative: str = "",
        lora_stack_opt: Optional[List[Any]] = None,
        trigger_words_opt: Optional[str] = None,
        model_opt=None,
        clip_opt=None,
        vae_opt=None,
        torch_compile: str = TORCH_COMPILE_MODES[0],
        hide_prompt_boxes: bool = False,
        # Test dependency injection hooks
        _ckpt_loader_fn: Optional[Callable] = None,
        _unet_loader_fn: Optional[Callable] = None,
        _clip_loader_fn: Optional[Callable] = None,
        _dual_clip_loader_fn: Optional[Callable] = None,
        _vae_loader_fn: Optional[Callable] = None,
        _sampling_patch_fn: Optional[Callable] = None,
        _clip_skip_fn: Optional[Callable] = None,
        _lora_loader_fn: Optional[Callable] = None,
        _encode_fn: Optional[Callable] = None,
        _compile_fn: Optional[Callable] = None,
    ) -> Tuple[Any, Any, Any, Any, Any]:
        is_dit_mode = str(model_mode or "").startswith("DiT")
        model = model_opt
        clip = clip_opt
        vae = vae_opt

        # 1. Load Model, CLIP, and VAE according to model_mode (respecting any *_opt overrides)
        if not is_dit_mode:
            if model is None or clip is None or (vae is None and vae_name == "Baked VAE"):
                if not ckpt_name or ckpt_name == "None":
                    if model is None:
                        raise ValueError("Ultimate Refiner - Smart Loader: please select a checkpoint in ckpt_name (or wire model_opt).")
                else:
                    if _ckpt_loader_fn is not None:
                        ld_m, ld_c, ld_v = _ckpt_loader_fn(ckpt_name)
                    else:
                        import nodes as comfy_nodes  # type: ignore

                        ld_m, ld_c, ld_v = _get_cached_checkpoint(
                            ckpt_name,
                            lambda name: comfy_nodes.CheckpointLoaderSimple().load_checkpoint(name),
                        )
                    if model is None:
                        model = ld_m
                    if clip is None:
                        clip = ld_c
                    if vae is None and vae_name == "Baked VAE":
                        vae = ld_v

            # Optional external VAE override
            if vae is None and vae_name and vae_name not in ("Baked VAE", "None"):
                if _vae_loader_fn is not None:
                    vae = _vae_loader_fn(vae_name)
                else:
                    import nodes as comfy_nodes  # type: ignore

                    vae = _get_cached_vae(
                        vae_name,
                        lambda name: comfy_nodes.VAELoader().load_vae(name)[0],
                    )

            # Optional V-Prediction + ZSNR or EPS sampling override (plus Auto safetensors V-Pred detection)
            st = str(sampling_type or "")
            if model is not None:
                if not st.startswith("Auto"):
                    want_vpred = st.startswith("V-Pred")
                    samp_arg = "v_prediction" if want_vpred else "eps"
                    zsnr_arg = bool(want_vpred)
                    if _sampling_patch_fn is not None:
                        model = _sampling_patch_fn(model, samp_arg, zsnr_arg)
                    else:
                        from comfy_extras.nodes_model_advanced import ModelSamplingDiscrete  # type: ignore

                        model = ModelSamplingDiscrete().patch(model, samp_arg, zsnr_arg)[0]
                elif not _model_already_uses_vpred(model):
                    auto_vpred, auto_zsnr = detect_ckpt_vpred_zsnr(ckpt_name=ckpt_name, model=model)
                    if auto_vpred:
                        if _sampling_patch_fn is not None:
                            model = _sampling_patch_fn(model, "v_prediction", bool(auto_zsnr))
                        else:
                            from comfy_extras.nodes_model_advanced import ModelSamplingDiscrete  # type: ignore

                            model = ModelSamplingDiscrete().patch(model, "v_prediction", bool(auto_zsnr))[0]

            # Automatic or manual CLIP skip (-2 for SDXL / Illustrious / NoobAI / Pony, -1 for SD 1.5)
            eff_clip_skip = resolve_smart_clip_skip(
                clip_skip,
                model=model,
                clip=clip,
                ckpt_name=ckpt_name,
            )
            if clip is not None and eff_clip_skip < -1:
                if _clip_skip_fn is not None:
                    clip = _clip_skip_fn(clip, eff_clip_skip)
                else:
                    import nodes as comfy_nodes  # type: ignore

                    clip = comfy_nodes.CLIPSetLastLayer().set_last_layer(clip, eff_clip_skip)[0]
        else:
            # DiT / Separate Loaders mode
            if model is None:
                if not unet_name or unet_name == "None":
                    raise ValueError("Ultimate Refiner - Smart Loader (DiT mode): please select a diffusion model in unet_name (or wire model_opt).")
                if _unet_loader_fn is not None:
                    model = _unet_loader_fn(unet_name, weight_dtype)
                else:
                    eff_dt = "gguf" if str(unet_name or "").lower().endswith(".gguf") else str(weight_dtype)
                    model = _get_cached_unet(
                        unet_name,
                        eff_dt,
                        _load_unet_smart,
                    )

            if clip is None:
                if not clip_name or clip_name == "None":
                    raise ValueError("Ultimate Refiner - Smart Loader (DiT mode): please select a text encoder in clip_name (or wire clip_opt).")
                use_dual = bool(clip_name_2 and clip_name_2 != "None")
                if use_dual:
                    if _dual_clip_loader_fn is not None:
                        clip = _dual_clip_loader_fn(clip_name, clip_name_2, clip_type)
                    else:
                        is_gguf = str(clip_name or "").lower().endswith(".gguf") or str(clip_name_2 or "").lower().endswith(".gguf")
                        clip = _get_cached_clip(
                            ("dual_clip", str(clip_name), str(clip_name_2), str(clip_type), "gguf" if is_gguf else "std"),
                            lambda: _load_clip_smart(clip_name, clip_name_2, clip_type),
                        )
                else:
                    if _clip_loader_fn is not None:
                        clip = _clip_loader_fn(clip_name, clip_type)
                    else:
                        is_gguf = str(clip_name or "").lower().endswith(".gguf")
                        clip = _get_cached_clip(
                            ("clip", str(clip_name), str(clip_type), "gguf" if is_gguf else "std"),
                            lambda: _load_clip_smart(clip_name, "None", clip_type),
                        )

            if vae is None:
                if not vae_name or vae_name in ("Baked VAE", "None"):
                    raise ValueError("Ultimate Refiner - Smart Loader (DiT mode): please select an external VAE in vae_name (or wire vae_opt).")
                if _vae_loader_fn is not None:
                    vae = _vae_loader_fn(vae_name)
                else:
                    import nodes as comfy_nodes  # type: ignore

                    vae = _get_cached_vae(
                        vae_name,
                        lambda name: comfy_nodes.VAELoader().load_vae(name)[0],
                    )

        # 1.5 Optional LoRA-safe cached torch.compile (SDXL-only; runs BEFORE LoRA patching & caches per BaseModel!)
        if model is not None:
            model, vae = apply_cached_torch_compile(
                model,
                vae=vae,
                compile_mode=torch_compile,
                is_dit_mode=is_dit_mode,
                _compile_fn=_compile_fn,
            )

        # 2. Apply LoRA Stack BEFORE prompt encoding so CLIP weights & model weights both take effect
        normalized_loras = normalize_lora_stack_entries(lora_stack_opt)
        active_lora_sig = tuple(
            (
                entry["name"],
                round(float(entry["strength_model"]), 6),
                round(float(entry["strength_clip"]) if clip is not None else 0.0, 6),
            )
            for entry in normalized_loras
            if abs(float(entry["strength_model"])) >= 1e-6
            or (clip is not None and abs(float(entry["strength_clip"])) >= 1e-6)
        )

        def _apply_loras_fresh(cur_m, cur_c):
            for entry in normalized_loras:
                name = entry["name"]
                sm = float(entry["strength_model"])
                sc = float(entry["strength_clip"]) if cur_c is not None else 0.0
                if abs(sm) < 1e-6 and abs(sc) < 1e-6:
                    continue

                if _lora_loader_fn is not None:
                    cur_m, cur_c = _lora_loader_fn(cur_m, cur_c, name, sm, sc)
                    continue

                lora = _load_lora_file_cached(name)
                if lora is None:
                    logging.warning("[Ultimate Refiner Smart Loader] Could not load LoRA '%s'; skipping.", name)
                    continue
                try:
                    import comfy.sd  # type: ignore

                    cur_m, cur_c = comfy.sd.load_lora_for_models(cur_m, cur_c, lora, sm, sc)
                except Exception as exc:
                    logging.warning("[Ultimate Refiner Smart Loader] Failed to apply LoRA '%s': %s", name, exc)
            return cur_m, cur_c

        # Only use the 1-slot post-LoRA cache when Smart Loader owns the base model/CLIP
        # (never retain externally wired `model_opt`/`clip_opt` in module globals).
        can_cache_patched = (
            model_opt is None
            and clip_opt is None
            and _ckpt_loader_fn is None
            and _unet_loader_fn is None
            and _clip_loader_fn is None
            and _dual_clip_loader_fn is None
            and _lora_loader_fn is None
        )
        # Canonical cache key (immune to Python id() ABA reuse after GC!)
        with _LOADER_CACHE_LOCK:
            cur_gen = int(_LOADER_CACHE_GEN)
        canonical_base_key = (
            cur_gen,
            "dit" if is_dit_mode else "sdxl",
            str(ckpt_name) if not is_dit_mode else str(unet_name),
            str(weight_dtype) if is_dit_mode else "",
            str(clip_name) if is_dit_mode else "",
            str(clip_name_2) if is_dit_mode else "",
            str(clip_type) if is_dit_mode else "",
            str(sampling_type),
            str(clip_skip),
            str(torch_compile),
        )
        if active_lora_sig and model is not None:
            if can_cache_patched:
                patched_key = (canonical_base_key, active_lora_sig)
                model, clip = _get_cached_patched_model_clip(
                    patched_key,
                    lambda: _apply_loras_fresh(model, clip),
                )
            else:
                model, clip = _apply_loras_fresh(model, clip)
        elif can_cache_patched and "patched" in _SMART_LOADER_CACHE:
            with _LOADER_CACHE_LOCK:
                _SMART_LOADER_CACHE.pop("patched", None)
                _NEG_PROMPT_CACHE.clear()
            gc.collect()

        if bool(hide_prompt_boxes):
            return (model, clip, vae, None, None)

        # 3. Merge LoRA + optional trigger words cleanly into Positive prompt (never overwrites user text!)
        final_positive = merge_prompt_with_triggers(
            positive=positive,
            lora_stack=normalized_loras,
            extra_trigger_words=trigger_words_opt,
            mode=trigger_word_mode,
        )
        final_negative = str(negative or "")

        # 4. Encode Positive & Negative conditioning (with 4-entry CPU negative-prompt cache!)
        if clip is None:
            raise ValueError("Ultimate Refiner - Smart Loader: CLIP is required to encode positive/negative prompts.")

        if _encode_fn is not None:
            pos_cond = _encode_fn(clip, final_positive)
            neg_cond = _encode_fn(clip, final_negative)
        else:
            import nodes as comfy_nodes  # type: ignore

            enc = comfy_nodes.CLIPTextEncode()
            pos_cond = enc.encode(clip, final_positive)[0]
            neg_cache_key = (canonical_base_key, active_lora_sig, final_negative) if can_cache_patched else None
            neg_cond = None
            if neg_cache_key is not None:
                with _LOADER_CACHE_LOCK:
                    cached_neg = _NEG_PROMPT_CACHE.get(neg_cache_key)
                    if cached_neg is not None:
                        _NEG_PROMPT_CACHE.move_to_end(neg_cache_key)
                        neg_cond = _clone_conditioning_cpu(cached_neg)
            if neg_cond is None:
                neg_cond = enc.encode(clip, final_negative)[0]
                if neg_cache_key is not None:
                    with _LOADER_CACHE_LOCK:
                        _NEG_PROMPT_CACHE[neg_cache_key] = _clone_conditioning_cpu(neg_cond)
                        while len(_NEG_PROMPT_CACHE) > _NEG_PROMPT_CACHE_MAX:
                            _NEG_PROMPT_CACHE.popitem(last=False)

        return (model, clip, vae, pos_cond, neg_cond)
