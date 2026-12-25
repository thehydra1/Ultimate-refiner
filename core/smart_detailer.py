"""
Lightweight Single-Pass SAM 3.1 Open-Vocabulary Detection & Zero-Seam Crop Detailer Engine
for Hydra's Refiner Nodes (`Ultimate Refiner`).

Key engineering optimizations for minimal overhead & strong furry / anthro / anime / human recall:
1. Single Vision Backbone Pass: runs ComfyUI native `SAM3Detector._get_backbone_features()`
   EXACTLY ONCE per image, then queries all multi-hint concept groups (e.g. `face`, `animal face`,
   `furry head`, `hand`, `paw`, `foot`, `eye`) against the cached feature pyramid in milliseconds.
2. Persistent CPU Text-Embedding Cache: encodes each unique concept hint once via `SAM3ClipModel`
   and caches the tiny `[1, <=32, 1024]` tensor in CPU RAM so SAM3's text encoder never reloads.
3. Zero-Overlap VRAM Hygiene: immediately detaches/offloads SAM3 from GPU right after detection
   before SDXL/DiT runs crop denoising, and registers with `unload_all_models()` cleanup.
4. Multi-Hint Class-Aware NMS + Eye-Pair Grouping: merges overlapping multi-hint hits on the same
   subject (e.g. `face` + `animal face` + `furry head`) into one clean union box/mask, and groups
   nearby left/right eyes into a single symmetrical crop.
5. Zero-Seam Paste-Back: combines dilated SAM3 object masks with strict border-faded Gaussian
   feathering and Dual-Scale YCbCr Wavelet Color & Exposure Lock so crop seams never appear.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import re
import threading
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from .patchers import _gaussian_blur_2d
except ImportError:
    from core.patchers import _gaussian_blur_2d


SAM3_NONE_CHOICE = "None (Use Wired Mask Only)"
SAM3_LORA_NONE_CHOICE = "None (Base SAM 3.1)"
SAM3_DEFAULT_FILENAME = "sam3.1_multiplex_fp16.safetensors"
SAM3_DEFAULT_HF_URL = (
    "https://huggingface.co/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors"
)
SAM3_AUTO_DOWNLOAD_CHOICE = (
    "Auto-Download: sam3.1_multiplex_fp16.safetensors (Comfy-Org HF, ~1.62 GB — No Login)"
)

DETAILER_TARGET_PRESETS: List[str] = [
    "Faces (Universal — Human + Anthro + Anime)",
    "Faces + Eyes (Best All-Round)",
    "Eyes Only (Paired Symmetry)",
    "Hands & Paws",
    "Feet, Paws & Hooves",
    "Faces + Hands / Paws",
    "Faces + Hands / Paws + Feet / Hooves",
    "Anthro / Furry Head & Muzzle",
    "Custom Hint (SAM3 Text)",
]

CROP_SIZE_PRESETS: List[str] = [
    "768 (Ultra Fast — 0.6s/region)",
    "896 (Fast — Balanced)",
    "1024 (SDXL Native Square — Recommended)",
]


@dataclass
class ConceptGroup:
    """One semantic target group queried against SAM3 with multiple inclusive hints."""

    group_id: str
    label: str
    hints: Tuple[str, ...]
    max_per_hint: int = 4
    min_area_frac: float = 0.0012
    max_area_frac: float = 0.55
    nms_iou: float = 0.42
    padding_mult: float = 1.0
    pair_nearby: bool = False
    exclude_hints: Tuple[str, ...] = ()
    color_rgb: Tuple[int, int, int] = (92, 225, 230)


@dataclass
class DetectionRegion:
    """Single deduplicated target region (pixel xyxy box + optional full-image float mask)."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    group_id: str
    label: str
    mask: Optional[torch.Tensor] = None  # [H, W] float in [0, 1] on CPU
    padding_mult: float = 1.0
    color_rgb: Tuple[int, int, int] = (92, 225, 230)
    coarse_mask_low: Optional[torch.Tensor] = None  # [Hm, Wm] coarse logits for post-NMS high-res refine

    @property
    def width(self) -> float:
        return max(0.0, float(self.x2 - self.x1))

    @property
    def height(self) -> float:
        return max(0.0, float(self.y2 - self.y1))

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)


# Curated multi-hint groups tuned for high recall across Anthro/Furry, Scalie, Avian, Anime, & Human art
_GROUP_FACE_UNIVERSAL = ConceptGroup(
    group_id="face",
    label="face",
    hints=("face", "animal head"),
    max_per_hint=4,
    min_area_frac=0.0018,
    max_area_frac=0.58,
    nms_iou=0.38,
    padding_mult=1.0,
    pair_nearby=False,
    color_rgb=(80, 220, 255),
)

_GROUP_ANTHRO_HEAD = ConceptGroup(
    group_id="anthro_head",
    label="anthro head",
    hints=("animal head", "animal face", "snout", "muzzle"),
    max_per_hint=4,
    min_area_frac=0.0018,
    max_area_frac=0.60,
    nms_iou=0.35,
    padding_mult=1.05,
    pair_nearby=False,
    color_rgb=(110, 235, 195),
)

_GROUP_EYES = ConceptGroup(
    group_id="eyes",
    label="eyes",
    hints=("eye", "animal eye"),
    max_per_hint=6,
    min_area_frac=0.0003,
    max_area_frac=0.22,
    nms_iou=0.38,
    padding_mult=1.35,
    pair_nearby=True,
    color_rgb=(255, 210, 85),
)

_GROUP_HANDS = ConceptGroup(
    group_id="hands",
    label="hand/paw",
    hints=("hand", "paw"),
    max_per_hint=6,
    min_area_frac=0.0008,
    max_area_frac=0.30,
    nms_iou=0.40,
    padding_mult=1.10,
    pair_nearby=False,
    exclude_hints=("tail",),
    color_rgb=(255, 120, 185),
)

_GROUP_FEET = ConceptGroup(
    group_id="feet",
    label="foot/hoof",
    hints=("foot", "animal foot", "hoof", "hooves"),
    max_per_hint=6,
    min_area_frac=0.0008,
    max_area_frac=0.30,
    nms_iou=0.40,
    padding_mult=1.10,
    pair_nearby=False,
    exclude_hints=("tail", "hand"),
    color_rgb=(180, 140, 255),
)


def parse_custom_sam3_hints(custom_hint: str) -> List[Tuple[str, int]]:
    """
    Parses comma-separated SAM3 text hints with optional `:N` max-count suffix
    (e.g. `wolf face:2, paw:4, glowing eyes:2`).
    """
    raw = str(custom_hint or "").replace("(", "").replace(")", "")
    out: List[Tuple[str, int]] = []
    seen = set()
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        m = re.match(r"^(.+?)\s*:\s*([\d.]+)\s*$", p)
        if m:
            phrase = m.group(1).strip()
            count = max(1, min(12, int(round(float(m.group(2))))))
        else:
            phrase = p
            count = 4
        low = phrase.lower()
        if phrase and low not in seen:
            seen.add(low)
            out.append((phrase, count))
    return out


def resolve_target_concept_groups(target_area: str, custom_hint: str = "") -> List[ConceptGroup]:
    """Resolves the user's `target_area` dropdown + optional `custom_hint` into ConceptGroups."""
    area = str(target_area or DETAILER_TARGET_PRESETS[0]).strip()
    groups: List[ConceptGroup] = []

    if area.startswith("Faces + Hands / Paws + Feet"):
        groups = [_GROUP_FACE_UNIVERSAL, _GROUP_HANDS, _GROUP_FEET]
    elif area.startswith("Faces + Hands / Paws"):
        groups = [_GROUP_FACE_UNIVERSAL, _GROUP_HANDS]
    elif area.startswith("Faces + Eyes"):
        groups = [_GROUP_FACE_UNIVERSAL, _GROUP_EYES]
    elif area.startswith("Faces"):
        groups = [_GROUP_FACE_UNIVERSAL]
    elif area.startswith("Eyes"):
        groups = [_GROUP_EYES]
    elif area.startswith("Hands"):
        groups = [_GROUP_HANDS]
    elif area.startswith("Feet"):
        groups = [_GROUP_FEET]
    elif area.startswith("Anthro"):
        groups = [_GROUP_ANTHRO_HEAD]
    elif area.startswith("Custom"):
        parsed = parse_custom_sam3_hints(custom_hint)
        for idx, (phrase, max_n) in enumerate(parsed):
            groups.append(
                ConceptGroup(
                    group_id=f"custom_{idx}",
                    label=phrase[:18],
                    hints=(phrase,),
                    max_per_hint=max_n,
                    min_area_frac=0.0005,
                    max_area_frac=0.65,
                    nms_iou=0.42,
                    padding_mult=1.05,
                    pair_nearby=("eye" in phrase.lower() and "eyes" not in phrase.lower()),
                    color_rgb=(120, 230, 120),
                )
            )
        return groups
    else:
        groups = [_GROUP_FACE_UNIVERSAL]

    # If the user typed extra hints even on a preset, append them cleanly as an extra group
    extra = parse_custom_sam3_hints(custom_hint)
    if extra:
        for idx, (phrase, max_n) in enumerate(extra):
            groups.append(
                ConceptGroup(
                    group_id=f"extra_{idx}",
                    label=phrase[:18],
                    hints=(phrase,),
                    max_per_hint=max_n,
                    min_area_frac=0.0005,
                    max_area_frac=0.65,
                    nms_iou=0.42,
                    padding_mult=1.05,
                    color_rgb=(120, 230, 120),
                )
            )
    return groups


def resolve_crop_size_px(crop_size_setting: Any) -> int:
    s = str(crop_size_setting or "1024").strip()
    m = re.match(r"^(\d+)", s)
    if m:
        val = int(m.group(1))
        return max(512, min(1536, val))
    return 1024


# ---------------------------------------------------------------------------
# 1-Slot Cached Native ComfyUI SAM 3.1 Loader & Text Embedding Cache
# ---------------------------------------------------------------------------

_SAM3_LOCK = threading.RLock()
_SAM3_CACHE: Dict[str, Any] = {"path": None, "model": None, "clip": None}
_SAM3_LORA_SD_CACHE: Dict[Tuple[str, int, int], Tuple[Dict[str, torch.Tensor], Dict[str, str]]] = {}
_SAM3_TEXT_CACHE: Dict[Tuple[str, str, str], Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}


def clear_sam3_detailer_caches() -> None:
    """Releases cached SAM3 weights, LoRA state dicts & text embeddings cleanly (hooked into unload_all_models)."""
    with _SAM3_LOCK:
        _SAM3_LORA_SD_CACHE.clear()
        _SAM3_CACHE.update({"path": None, "model": None, "clip": None})
        _SAM3_TEXT_CACHE.clear()
        _SAM3_LORA_TAG_CACHE.clear()


def _register_sam3_unload_hook() -> None:
    try:
        from ..nodes.smart_loader_node import register_unload_cleanup_callback
    except ImportError:
        try:
            from nodes.smart_loader_node import register_unload_cleanup_callback
        except ImportError:
            register_unload_cleanup_callback = None
    if register_unload_cleanup_callback is not None:
        register_unload_cleanup_callback(clear_sam3_detailer_caches)


_register_sam3_unload_hook()


def discover_sam3_checkpoints() -> List[str]:
    """
    Discovers SAM 3 / SAM 3.1 checkpoints from BOTH ComfyUI's `sams` folder and
    `checkpoints` folder (filtered to filenames containing `sam3`).
    Always includes the ungated Comfy-Org Hugging Face auto-download option (used as the
    default when no local SAM 3 checkpoint is installed yet) and the wired-mask-only option.
    """
    found: List[str] = []
    seen_low = set()

    try:
        import folder_paths  # type: ignore

        for category in ("sams", "checkpoints"):
            try:
                names = folder_paths.get_filename_list(category)
            except Exception:
                names = []
            for name in sorted(names):
                low = str(name).lower().replace("\\", "/")
                if low.startswith("loras/") or "/loras/" in low or "lora" in os.path.basename(low):
                    continue
                if "sam3" in low and low.endswith((".safetensors", ".pt", ".pth", ".bin")):
                    if low not in seen_low:
                        seen_low.add(low)
                        found.append(str(name))
    except Exception:
        pass

    # Prefer sam3.1_multiplex_fp16 first if present
    found.sort(key=lambda s: (0 if "sam3.1" in s.lower() else 1, s.lower()))
    return found + [SAM3_AUTO_DOWNLOAD_CHOICE, SAM3_NONE_CHOICE]


def _resolve_sam3_lora_dirs() -> List[str]:
    """Returns candidate `models/sams/loras/` folders (strictly isolated from SDXL Lora folders)."""
    dirs: List[str] = []
    seen = set()
    try:
        import folder_paths  # type: ignore

        try:
            sams_paths = list(folder_paths.get_folder_paths("sams"))
        except Exception:
            sams_paths = []
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            sams_paths.append(os.path.join(models_dir, "sams"))
        for sp in sams_paths:
            cand = os.path.join(sp, "loras")
            norm = os.path.normcase(os.path.abspath(cand))
            if norm not in seen:
                seen.add(norm)
                dirs.append(cand)
    except Exception:
        pass
    return dirs


def discover_sam3_loras() -> List[str]:
    """Discovers trained SAM 3.1 LoRA `.safetensors` adapters stored strictly under `models/sams/loras/`."""
    found: List[str] = []
    seen_low = set()
    for d in _resolve_sam3_lora_dirs():
        if not os.path.isdir(d):
            continue
        try:
            for fname in sorted(os.listdir(d)):
                low = fname.lower()
                if low.endswith(".safetensors") and low not in seen_low:
                    seen_low.add(low)
                    found.append(fname)
        except Exception:
            continue
    return [SAM3_LORA_NONE_CHOICE] + found


def resolve_sam3_lora_path(sam3_lora_name: Optional[str]) -> Optional[str]:
    if not sam3_lora_name or sam3_lora_name == SAM3_LORA_NONE_CHOICE:
        return None
    if os.path.isfile(sam3_lora_name):
        return sam3_lora_name
    for d in _resolve_sam3_lora_dirs():
        cand = os.path.join(d, sam3_lora_name)
        if os.path.isfile(cand):
            return cand
    return None


# Default Base SAM 3.1 concept suggestions used when no LoRA is selected or a LoRA has no embedded tags.
BASE_SAM3_DEFAULT_GROUPS: Dict[str, List[str]] = {
    "Heads & Faces": ["face", "animal head", "animal face", "hair"],
    "Sub-Facial": ["eye", "muzzle", "snout", "beak", "ears", "mouth", "horns", "antlers"],
    "Hands & Feet": ["hand", "paw", "foot", "hoof"],
    "Body & Appendages": ["tail", "wings", "shoulders", "torso", "stomach", "arms", "legs"],
    "Clothing & Accessories": ["jacket", "shirt", "pants", "dress", "scarf", "hat", "glasses", "weapon"],
}

BASE_SAM3_DEFAULT_QUICK_PILLS: List[Dict[str, str]] = [
    {"label": "Face", "prompt": "anthro face, face"},
    {"label": "Eyes", "prompt": "eye"},
    {"label": "Muzzle", "prompt": "muzzle, snout, beak"},
    {"label": "Paw", "prompt": "paw, hand"},
    {"label": "Foot", "prompt": "foot, hoof"},
    {"label": "Wings", "prompt": "wings"},
    {"label": "Horns", "prompt": "horns, antlers"},
    {"label": "Tail", "prompt": "tail"},
]

_SAM3_LORA_TAG_CACHE: Dict[Tuple[str, float], Dict[str, Any]] = {}


def _base_sam3_default_tag_info(name: str = SAM3_LORA_NONE_CHOICE) -> Dict[str, Any]:
    concepts = [c for grp in BASE_SAM3_DEFAULT_GROUPS.values() for c in grp]
    return {
        "name": name,
        "has_embedded_tags": False,
        "source": "base_default",
        "format": "",
        "preset": "",
        "rank": None,
        "recommended_strength": None,
        "description": "Base SAM 3.1 open-vocabulary defaults (type any custom concept).",
        "concepts": concepts,
        "groups": {k: list(v) for k, v in BASE_SAM3_DEFAULT_GROUPS.items()},
        "quick_pills": [dict(p) for p in BASE_SAM3_DEFAULT_QUICK_PILLS],
        "counts": {},
        "aliases": {},
    }


def get_sam3_lora_tags_info(sam3_lora_name: Optional[str]) -> Dict[str, Any]:
    """
    Returns embedded concept tags, groups, quick pills, and aliases for a SAM 3.1 LoRA
    (zero weight loading, cached by file mtime). Falls back cleanly to Base SAM 3.1
    open-vocabulary suggestions if the LoRA has no embedded tags or `None` is selected.
    """
    eff_name = str(sam3_lora_name or "").strip() or SAM3_LORA_NONE_CHOICE
    lora_path = resolve_sam3_lora_path(eff_name)
    if lora_path is None:
        return _base_sam3_default_tag_info(eff_name)

    try:
        mtime = float(os.path.getmtime(lora_path))
    except Exception:
        mtime = 0.0
    cache_key = (os.path.abspath(lora_path), mtime)
    cached = _SAM3_LORA_TAG_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached, name=eff_name)

    try:
        from .sam3_lora import read_sam3_lora_metadata
    except ImportError:
        from core.sam3_lora import read_sam3_lora_metadata

    parsed = read_sam3_lora_metadata(lora_path)
    if parsed.get("has_embedded_tags"):
        info = {
            "name": eff_name,
            "source": "lora_metadata",
            **parsed,
        }
    else:
        info = _base_sam3_default_tag_info(eff_name)
        info["source"] = "lora_no_tags_fallback"
        info["format"] = parsed.get("format", "")
        info["preset"] = parsed.get("preset", "")
        info["rank"] = parsed.get("rank")
        info["recommended_strength"] = parsed.get("recommended_strength")

    if len(_SAM3_LORA_TAG_CACHE) >= 64:
        _SAM3_LORA_TAG_CACHE.clear()
    _SAM3_LORA_TAG_CACHE[cache_key] = info
    return dict(info)


def get_all_sam3_lora_tags_map() -> Dict[str, Dict[str, Any]]:
    """Returns a `{lora_name: tag_info}` map for every discovered SAM 3.1 LoRA (including Base)."""
    out: Dict[str, Dict[str, Any]] = {}
    for name in discover_sam3_loras():
        out[name] = get_sam3_lora_tags_info(name)
    return out


def _load_sam3_lora_sd_cached(lora_path: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, str], Tuple[str, int, int]]:
    """Loads a SAM 3.1 LoRA state dict cached by `(abspath, mtime_ns, size)` so disk updates invalidate immediately."""
    try:
        from .sam3_lora import load_sam3_lora_file
    except ImportError:
        from core.sam3_lora import load_sam3_lora_file

    abs_path = os.path.abspath(lora_path)
    try:
        st = os.stat(abs_path)
        cache_key = (abs_path, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        cache_key = (abs_path, 0, 0)

    with _SAM3_LOCK:
        cached = _SAM3_LORA_SD_CACHE.get(cache_key)
        if cached is not None:
            return cached[0], cached[1], cache_key

    loaded = load_sam3_lora_file(lora_path)
    with _SAM3_LOCK:
        # Evict any stale entries for the same file path and cap total entries at 4
        for old_k in [k for k in _SAM3_LORA_SD_CACHE if k[0] == abs_path]:
            _SAM3_LORA_SD_CACHE.pop(old_k, None)
        if len(_SAM3_LORA_SD_CACHE) >= 4:
            _SAM3_LORA_SD_CACHE.clear()
        _SAM3_LORA_SD_CACHE[cache_key] = loaded
    return loaded[0], loaded[1], cache_key


def _has_sam3_clip_lora_keys(sd: Dict[str, torch.Tensor]) -> bool:
    return any(k.startswith("clip.") and k.endswith(".lora_A") for k in sd.keys())


@contextmanager
def _scoped_sam3_lora(
    detector: Any,
    sam3_lora_name: Optional[str],
    sam3_lora_strength: float,
    clip_model: Optional[Any] = None,
):
    """
    Temporarily wraps `detector` (and optional `clip_model` for `clip.*` LoRA keys) with the
    requested SAM 3.1 LoRA for the duration of a single forward pass, then unconditionally
    restores original unwrapped modules in `finally:` so ComfyUI's `ModelPatcher` always sees
    pristine native modules during load/unload/offload.
    Caches the parsed `.safetensors` state dict by `(abspath, mtime_ns, size)`.
    """
    lora_path = resolve_sam3_lora_path(sam3_lora_name)
    if lora_path is None or abs(float(sam3_lora_strength)) < 1e-6:
        yield None
        return

    try:
        from .sam3_lora import (
            LoRALinear,
            SAM3LoRAManager,
            _get_child_module,
            _set_child_module,
        )
    except ImportError:
        from core.sam3_lora import (
            LoRALinear,
            SAM3LoRAManager,
            _get_child_module,
            _set_child_module,
        )

    sd, meta, _ = _load_sam3_lora_sd_cached(lora_path)

    mgr = SAM3LoRAManager(
        detector=detector,
        clip_model=clip_model,
        preset=meta.get("preset", "custom"),
        rank=int(meta.get("rank", 16)),
        alpha=float(meta.get("alpha", 16.0)),
    )
    strength = float(sam3_lora_strength)
    try:
        for k in sd.keys():
            if not k.endswith(".lora_A"):
                continue
            base_k = k[: -len(".lora_A")]
            kb = f"{base_k}.lora_B"
            if kb not in sd:
                continue

            if base_k.startswith("detector.") and detector is not None:
                rel_name = base_k[len("detector.") :]
                target_root = detector
                target_map = mgr.detector_modules
            elif base_k.startswith("clip.") and clip_model is not None:
                rel_name = base_k[len("clip.") :]
                target_root = clip_model
                target_map = mgr.clip_modules
            else:
                continue

            try:
                orig = _get_child_module(target_root, rel_name)
            except AttributeError:
                continue
            if isinstance(orig, LoRALinear):
                orig = orig.base
            a_t, b_t = sd[k], sd[kb]
            alpha_v = float(sd[f"{base_k}.alpha"].item()) if f"{base_k}.alpha" in sd else float(a_t.shape[0])
            wrapped = LoRALinear(orig, rank=int(a_t.shape[0]), alpha=alpha_v, dropout=0.0, strength=strength)
            with torch.no_grad():
                wrapped.lora_A.copy_(a_t.to(device=wrapped.lora_A.device, dtype=wrapped.lora_A.dtype))
                wrapped.lora_B.copy_(b_t.to(device=wrapped.lora_B.device, dtype=wrapped.lora_B.dtype))
            _set_child_module(target_root, rel_name, wrapped)
            target_map[rel_name] = wrapped
        yield mgr
    finally:
        mgr.remove()


def _sync_active_sam3_lora(
    detector: Any,
    sam3_lora_name: Optional[str],
    sam3_lora_strength: float,
) -> Optional[Any]:
    """Legacy helper retained for unit tests; prefer `_scoped_sam3_lora` for ComfyUI ModelPatcher safety."""
    lora_path = resolve_sam3_lora_path(sam3_lora_name)
    if lora_path is None or abs(float(sam3_lora_strength)) < 1e-6:
        try:
            from .sam3_lora import LoRALinear, _set_child_module
        except ImportError:
            from core.sam3_lora import LoRALinear, _set_child_module
        for name, mod in list(detector.named_modules()):
            if name and isinstance(mod, LoRALinear):
                _set_child_module(detector, name, mod.base)
        return None
    try:
        from .sam3_lora import apply_sam3_lora_to_detector
    except ImportError:
        from core.sam3_lora import apply_sam3_lora_to_detector
    return apply_sam3_lora_to_detector(detector, lora_path, strength=float(sam3_lora_strength))


def _resolve_sam3_download_dir(override_dir: Optional[str] = None) -> str:
    """Resolves (and creates if needed) the target directory for auto-downloaded SAM 3.1 weights."""
    if override_dir:
        os.makedirs(override_dir, exist_ok=True)
        return override_dir
    try:
        import folder_paths  # type: ignore

        try:
            sams_paths = folder_paths.get_folder_paths("sams")
        except Exception:
            sams_paths = []
        if sams_paths:
            target = sams_paths[0]
            os.makedirs(target, exist_ok=True)
            return target

        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            target = os.path.join(models_dir, "sams")
            os.makedirs(target, exist_ok=True)
            try:
                folder_paths.add_model_folder_path("sams", target)
            except Exception:
                pass
            return target

        ckpt_paths = folder_paths.get_folder_paths("checkpoints")
        if ckpt_paths:
            os.makedirs(ckpt_paths[0], exist_ok=True)
            return ckpt_paths[0]
    except Exception:
        pass

    fallback = os.path.join(os.getcwd(), "models", "sams")
    os.makedirs(fallback, exist_ok=True)
    return fallback


def download_sam3_checkpoint(
    dest_dir: Optional[str] = None,
    url: str = SAM3_DEFAULT_HF_URL,
    filename: str = SAM3_DEFAULT_FILENAME,
    min_bytes: int = 100 * 1024 * 1024,
    _urlopen_fn: Optional[Callable] = None,
) -> str:
    """
    Atomically downloads the ungated Comfy-Org SAM 3.1 FP16 checkpoint (~1.62 GB, no HF login
    or token required) into ComfyUI's `models/sams/` folder if not already present.
    """
    target_dir = _resolve_sam3_download_dir(override_dir=dest_dir)
    dest_path = os.path.join(target_dir, filename)
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) >= int(min_bytes):
        return dest_path

    part_path = dest_path + ".part"
    opener = _urlopen_fn if _urlopen_fn is not None else urllib.request.urlopen
    logging.info(
        "[Ultimate Refiner Smart Detailer] Auto-downloading ungated SAM 3.1 checkpoint (%s) to %s ...",
        filename,
        dest_path,
    )

    pbar = None
    try:
        import comfy.utils  # type: ignore

        pbar = comfy.utils.ProgressBar(100)
    except Exception:
        pbar = None

    downloaded = 0
    expected_total = 0
    last_pct = -10
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ComfyUI-Ultimate-Refiner/1.0"},
        )
        with opener(req, timeout=60) as resp:
            try:
                cl = resp.headers.get("Content-Length") if hasattr(resp, "headers") and resp.headers else None
                expected_total = int(cl) if cl else 0
            except Exception:
                expected_total = 0

            chunk_size = 4 * 1024 * 1024
            with open(part_path, "wb") as fout:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    fout.write(chunk)
                    downloaded += len(chunk)
                    if expected_total > 0:
                        pct = int((downloaded * 100) // expected_total)
                        if pbar is not None:
                            pbar.update_absolute(min(100, pct), 100)
                        if pct >= last_pct + 10:
                            last_pct = pct
                            logging.info(
                                "[Ultimate Refiner Smart Detailer] Downloading %s: %d%% (%.1f / %.1f MB)",
                                filename,
                                pct,
                                downloaded / (1024.0 * 1024.0),
                                expected_total / (1024.0 * 1024.0),
                            )

        if expected_total > 0 and downloaded != expected_total:
            raise IOError(f"Incomplete download ({downloaded} of {expected_total} bytes received).")
        if downloaded < int(min_bytes):
            raise IOError(f"Downloaded file too small ({downloaded} bytes < {min_bytes} bytes minimum).")

        os.replace(part_path, dest_path)
        logging.info(
            "[Ultimate Refiner Smart Detailer] Downloaded %s successfully (%.1f MB).",
            dest_path,
            downloaded / (1024.0 * 1024.0),
        )
        return dest_path
    except Exception as exc:
        try:
            if os.path.exists(part_path):
                os.remove(part_path)
        except Exception:
            pass
        raise RuntimeError(
            f"Ultimate Refiner Smart Detailer: failed to auto-download '{filename}' from {url}: {exc}. "
            f"You can download it manually (no login required) and place it in models/sams/."
        ) from exc


def resolve_sam3_checkpoint_path(
    sam3_name: str,
    allow_auto_download: bool = True,
    _download_fn: Optional[Callable[[], str]] = None,
) -> Optional[str]:
    if not sam3_name or sam3_name == SAM3_NONE_CHOICE:
        return None
    if sam3_name == SAM3_AUTO_DOWNLOAD_CHOICE:
        # Reuse existing local file immediately if already installed in sams/ or checkpoints/
        existing = resolve_sam3_checkpoint_path(SAM3_DEFAULT_FILENAME, allow_auto_download=False)
        if existing:
            return existing
        if allow_auto_download:
            return _download_fn() if _download_fn is not None else download_sam3_checkpoint()
        return None
    if os.path.isfile(sam3_name):
        return sam3_name
    try:
        import folder_paths  # type: ignore

        for category in ("sams", "checkpoints"):
            try:
                p = folder_paths.get_full_path(category, sam3_name)
                if p and os.path.isfile(p):
                    return p
            except Exception:
                continue
    except Exception:
        pass
    return None


def _load_sam3_cached(sam3_name: str):
    """Loads ComfyUI native SAM3 `(model_patcher, clip)` with thread-safe 1-slot caching."""
    _register_sam3_unload_hook()
    path = resolve_sam3_checkpoint_path(sam3_name)
    if not path:
        raise FileNotFoundError(
            f"Ultimate Refiner Smart Detailer: SAM3 checkpoint '{sam3_name}' not found in "
            "models/sams/ or models/checkpoints/. Download Comfy-Org/sam3.1 "
            "(sam3.1_multiplex_fp16.safetensors) into models/sams/ or models/checkpoints/."
        )

    with _SAM3_LOCK:
        if _SAM3_CACHE["path"] == path and _SAM3_CACHE["model"] is not None and _SAM3_CACHE["clip"] is not None:
            return _SAM3_CACHE["model"], _SAM3_CACHE["clip"], path

        # Evict any previous SAM3 checkpoint BEFORE loading the new one
        _SAM3_CACHE.update({"path": None, "model": None, "clip": None})
        _SAM3_TEXT_CACHE.clear()
        gc.collect()

        import comfy.sd  # type: ignore

        loaded = comfy.sd.load_checkpoint_guess_config(
            path,
            output_vae=False,
            output_clip=True,
            output_clipvision=False,
        )
        sam_model, sam_clip = loaded[0], loaded[1]
        if sam_model is None or sam_clip is None:
            raise RuntimeError(
                f"Checkpoint '{sam3_name}' did not load as a native ComfyUI SAM3 model + SAM3 CLIP. "
                "Make sure ComfyUI is updated (>= v0.37) and use Comfy-Org's sam3.1_multiplex_fp16.safetensors."
            )

        _SAM3_CACHE.update({"path": path, "model": sam_model, "clip": sam_clip})
        return sam_model, sam_clip, path


def _resolve_sam3_clip_lora_namespace(
    sam3_lora_name: Optional[str],
    sam3_lora_strength: float,
) -> Tuple[str, bool]:
    """
    Returns `(lora_clip_sig, has_clip_lora)` so `_SAM3_TEXT_CACHE` is strictly isolated
    whenever a SAM 3.1 LoRA contains `clip.*` text-encoder adapter weights.
    """
    lora_path = resolve_sam3_lora_path(sam3_lora_name)
    if lora_path is None or abs(float(sam3_lora_strength)) < 1e-6:
        return "", False
    sd, _, cache_key = _load_sam3_lora_sd_cached(lora_path)
    if not _has_sam3_clip_lora_keys(sd):
        return "", False
    sig = f"{cache_key[0]}|{cache_key[1]}|{cache_key[2]}|{round(float(sam3_lora_strength), 3)}"
    return sig, True


def _encode_sam3_hint_cached(
    sam_clip: Any,
    cache_namespace: str,
    phrase: str,
    lora_clip_sig: str = "",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Encodes a single SAM3 concept phrase once and caches the tiny CPU tensor (keyed by LoRA clip sig)."""
    key = (str(cache_namespace), str(lora_clip_sig), phrase.strip().lower())
    with _SAM3_LOCK:
        cached = _SAM3_TEXT_CACHE.get(key)
    if cached is not None:
        return cached

    tokens = sam_clip.tokenize(phrase)
    cond, _pooled, extra = _encode_clip_compat(sam_clip, tokens)
    attn_mask = extra.get("attention_mask") if isinstance(extra, dict) else None
    cond_cpu = cond.detach().cpu()
    mask_cpu = attn_mask.detach().cpu() if isinstance(attn_mask, torch.Tensor) else None

    with _SAM3_LOCK:
        if len(_SAM3_TEXT_CACHE) > 256:
            _SAM3_TEXT_CACHE.clear()
        _SAM3_TEXT_CACHE[key] = (cond_cpu, mask_cpu)
    return cond_cpu, mask_cpu


def _encode_clip_compat(sam_clip: Any, tokens: Any) -> Tuple[torch.Tensor, Any, Dict[str, Any]]:
    """Extracts `(cond, pooled, extra_dict)` cleanly across ComfyUI CLIP API versions."""
    out = sam_clip.encode_from_tokens(tokens, return_pooled=True, return_dict=True)
    if isinstance(out, dict):
        cond = out["cond"]
        pooled = out.get("pooled_output")
        extra = {k: v for k, v in out.items() if k not in ("cond", "pooled_output")}
        return cond, pooled, extra
    cond, pooled = out[0], out[1]
    extra = out[2] if len(out) > 2 and isinstance(out[2], dict) else {}
    return cond, pooled, extra


def _offload_patcher_quietly(patcher: Any, min_free_gb_to_keep: float = 0.0) -> None:
    """
    Offloads a ComfyUI ModelPatcher (SAM3 / SAM3Clip) off GPU when VRAM headroom is below
    `min_free_gb_to_keep` (or unconditionally when `min_free_gb_to_keep <= 0`).
    On 16–32 GB GPUs with ample free VRAM, letting ComfyUI keep the tiny 1.47 GB SAM 3.1
    resident eliminates ~1.3s of PCIe reload/offload overhead per image while ComfyUI's own
    smart memory manager still evicts it automatically whenever a larger model needs VRAM.
    """
    if patcher is None:
        return
    try:
        import comfy.model_management as mm  # type: ignore

        if min_free_gb_to_keep > 0.0:
            dev = getattr(patcher, "load_device", None) or mm.get_torch_device()
            free_gb = float(mm.get_free_memory(dev)) / (1024.0 ** 3)
            if free_gb >= float(min_free_gb_to_keep):
                return

        if hasattr(mm, "unload_model_and_clones"):
            mm.unload_model_and_clones(patcher)
        elif hasattr(patcher, "detach"):
            patcher.detach(unpatch_all=False)
        # Clean any zombie LoadedModel wrappers pointing to this patcher or dead weakrefs
        cur_loaded = getattr(mm, "current_loaded_models", None)
        if isinstance(cur_loaded, list):
            for idx in range(len(cur_loaded) - 1, -1, -1):
                lm = cur_loaded[idx]
                try:
                    is_dead = hasattr(lm, "is_dead") and lm.is_dead()
                    same_model = getattr(lm, "model", None) is patcher
                    if is_dead or same_model:
                        lm.model_unload()
                        cur_loaded.pop(idx)
                except Exception:
                    pass
        mm.soft_empty_cache()
    except Exception:
        try:
            if hasattr(patcher, "detach"):
                patcher.detach(unpatch_all=False)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Geometry, IoU NMS, Eye-Pair Grouping & Mask Utilities
# ---------------------------------------------------------------------------

def compute_box_iou(a: DetectionRegion, b: DetectionRegion) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return float(inter / max(1e-6, union))


def compute_mask_overlap_fraction(inner: DetectionRegion, outer: DetectionRegion) -> Optional[float]:
    """
    Returns fraction of `inner.mask` pixels overlapping `outer.mask` when both masks are available.
    Uses actual segmentation silhouettes so a hand hanging in front of a large diagonal tail bbox
    is never falsely suppressed unless its pixels actually overlap the tail itself!
    """
    if inner.mask is None or outer.mask is None:
        return None
    m_in = inner.mask
    m_out = outer.mask
    if m_in.shape != m_out.shape:
        m_out = F.interpolate(
            m_out.detach().float().unsqueeze(0).unsqueeze(0),
            size=m_in.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    b_in = m_in > 0.25
    denom = float(b_in.sum().item())
    if denom < 1.0:
        return None
    b_out = m_out > 0.25
    inter = float((b_in & b_out).sum().item())
    return inter / denom


def _is_suppressed_by_exclusion_item(
    det: DetectionRegion,
    ex: DetectionRegion,
    ex_hint_low: str,
) -> bool:
    mask_ov = compute_mask_overlap_fraction(det, ex)
    if mask_ov is not None:
        if mask_ov < 0.42:
            return False
    else:
        iou = compute_box_iou(det, ex)
        cont = compute_box_containment(det, ex)
        if ex_hint_low == "tail":
            # Require genuine box IoU when no pixel mask exists (a big diagonal tail bbox can contain a nearby hand!)
            if iou < 0.35:
                return False
        elif iou < 0.35 and cont < 0.45:
            return False

    if ex_hint_low == "tail":
        return ex.score >= 0.55 or ex.score >= det.score * 0.80
    return ex.score >= det.score + 0.08


def compute_box_containment(inner: DetectionRegion, outer: DetectionRegion) -> float:
    """Returns fraction of `inner` area that lies inside `outer`."""
    ix1 = max(inner.x1, outer.x1)
    iy1 = max(inner.y1, outer.y1)
    ix2 = min(inner.x2, outer.x2)
    iy2 = min(inner.y2, outer.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return float(inter / max(1e-6, inner.area))


def _merge_two_regions(primary: DetectionRegion, secondary: DetectionRegion, union_boxes: bool = True) -> DetectionRegion:
    if union_boxes:
        x1 = min(primary.x1, secondary.x1)
        y1 = min(primary.y1, secondary.y1)
        x2 = max(primary.x2, secondary.x2)
        y2 = max(primary.y2, secondary.y2)
    else:
        x1, y1, x2, y2 = primary.x1, primary.y1, primary.x2, primary.y2

    merged_mask = primary.mask
    if primary.mask is not None and secondary.mask is not None:
        if primary.mask.shape == secondary.mask.shape:
            merged_mask = torch.maximum(primary.mask, secondary.mask)
        else:
            sec_r = F.interpolate(
                secondary.mask.detach().float().unsqueeze(0).unsqueeze(0),
                size=primary.mask.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            merged_mask = torch.maximum(primary.mask, sec_r)
    elif merged_mask is None:
        merged_mask = secondary.mask

    merged_low = primary.coarse_mask_low
    if primary.coarse_mask_low is not None and secondary.coarse_mask_low is not None:
        if primary.coarse_mask_low.shape == secondary.coarse_mask_low.shape:
            merged_low = torch.maximum(primary.coarse_mask_low, secondary.coarse_mask_low)
        else:
            sec_l = F.interpolate(
                secondary.coarse_mask_low.detach().float().unsqueeze(0).unsqueeze(0),
                size=primary.coarse_mask_low.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            merged_low = torch.maximum(primary.coarse_mask_low, sec_l)
    elif merged_low is None:
        merged_low = secondary.coarse_mask_low

    return DetectionRegion(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        score=max(primary.score, secondary.score),
        group_id=primary.group_id,
        label=primary.label,
        mask=merged_mask,
        padding_mult=max(primary.padding_mult, secondary.padding_mult),
        color_rgb=primary.color_rgb,
        coarse_mask_low=merged_low,
    )


def deduplicate_and_filter_detections(
    raw_detections: Sequence[DetectionRegion],
    img_w: int,
    img_h: int,
    groups: Sequence[ConceptGroup],
    max_detections: int = 4,
    min_box_px: int = 16,
    exclusion_boxes: Optional[Dict[str, Sequence[DetectionRegion]]] = None,
) -> List[DetectionRegion]:
    """
    Cleans raw multi-hint SAM3 detections:
    1. Enforces min pixel size and per-group min/max area guardrails.
    2. Applies negative concept suppression (e.g. rejects fluffy `tail` false positives
       mislabeled as `paw` / `hand` / `hoof`, and rejects `hand` boxes mislabeled as `foot`).
    3. Runs class-aware IoU NMS + union-mask merge within each semantic group (so multi-hint
       hits like `face` + `animal head` become 1 crisp region per subject).
    4. Groups nearby paired eyes (`pair_nearby=True`) into a single symmetrical crop.
    5. When both `face` and `eyes` are active (`Faces + Eyes`), suppresses redundant eye boxes
       that are already fully covered inside a kept face crop.
    6. Ranks by `score * sqrt(area_frac)` and caps at `max_detections`.
    """
    img_area = float(max(1, img_w * img_h))
    group_map = {g.group_id: g for g in groups}
    excl_map = exclusion_boxes or {}

    def _is_suppressed_by_exclusion(det: DetectionRegion, grp: Optional[ConceptGroup]) -> bool:
        if grp is None or not grp.exclude_hints:
            return False
        for ex_hint in grp.exclude_hints:
            exl = ex_hint.lower()
            ex_list = excl_map.get(exl, ())
            for ex in ex_list:
                if _is_suppressed_by_exclusion_item(det, ex, exl):
                    return True
        return False

    # 1. Filter by bounds, size guardrails, and negative concept exclusions per group
    per_group: Dict[str, List[DetectionRegion]] = {}
    for det in raw_detections:
        x1 = max(0.0, min(float(img_w), det.x1))
        y1 = max(0.0, min(float(img_h), det.y1))
        x2 = max(x1, min(float(img_w), det.x2))
        y2 = max(y1, min(float(img_h), det.y2))
        w, h = x2 - x1, y2 - y1
        if w < float(min_box_px) or h < float(min_box_px):
            continue
        area_frac = (w * h) / img_area
        grp = group_map.get(det.group_id)
        min_af = grp.min_area_frac if grp is not None else 0.0005
        max_af = grp.max_area_frac if grp is not None else 0.65
        if area_frac < min_af or area_frac > max_af:
            continue

        clamped = DetectionRegion(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            score=float(det.score),
            group_id=det.group_id,
            label=det.label,
            mask=det.mask,
            padding_mult=det.padding_mult,
            color_rgb=det.color_rgb,
            coarse_mask_low=det.coarse_mask_low,
        )
        if _is_suppressed_by_exclusion(clamped, grp):
            continue
        per_group.setdefault(det.group_id, []).append(clamped)

    # 2. Per-group NMS + union merge (plus optional nearby eye-pair grouping)
    merged_all: List[DetectionRegion] = []
    for gid, items in per_group.items():
        grp = group_map.get(gid)
        iou_thr = grp.nms_iou if grp is not None else 0.40
        items_sorted = sorted(items, key=lambda d: d.score, reverse=True)
        kept: List[DetectionRegion] = []

        for cand in items_sorted:
            merged_idx = None
            for idx, existing in enumerate(kept):
                iou = compute_box_iou(cand, existing)
                cont_a = compute_box_containment(cand, existing)
                cont_b = compute_box_containment(existing, cand)
                if iou >= iou_thr or max(cont_a, cont_b) >= 0.72:
                    merged_idx = idx
                    break
            if merged_idx is not None:
                kept[merged_idx] = _merge_two_regions(kept[merged_idx], cand, union_boxes=True)
            else:
                kept.append(cand)

        # Optional Eye-Pair Grouping: merge two nearby eyes of the same character into 1 symmetrical crop
        if grp is not None and grp.pair_nearby and len(kept) >= 2:
            used = [False] * len(kept)
            paired: List[DetectionRegion] = []
            for i in range(len(kept)):
                if used[i]:
                    continue
                a = kept[i]
                best_j = None
                best_dist = float("inf")
                for j in range(i + 1, len(kept)):
                    if used[j]:
                        continue
                    b = kept[j]
                    avg_w = 0.5 * (a.width + b.width)
                    avg_h = 0.5 * (a.height + b.height)
                    # Similar eye scale (within 2.2x)
                    if max(a.width, b.width) / max(1.0, min(a.width, b.width)) > 2.2:
                        continue
                    dx = abs(a.cx - b.cx)
                    dy = abs(a.cy - b.cy)
                    dist = math.hypot(dx, dy)
                    # Nearby eyes: separated by <= 4.5x eye width and vertically within 1.8x eye height
                    if dist <= 4.5 * max(avg_w, avg_h) and dy <= 1.8 * max(avg_h, avg_w):
                        if dist < best_dist:
                            best_dist = dist
                            best_j = j
                if best_j is not None:
                    used[i] = True
                    used[best_j] = True
                    merged_pair = _merge_two_regions(a, kept[best_j], union_boxes=True)
                    merged_pair.label = "eyes"
                    merged_pair.padding_mult = 1.25
                    paired.append(merged_pair)
                else:
                    used[i] = True
                    paired.append(a)
            kept = paired

        merged_all.extend(kept)

    # 3. Cross-group deduplication:
    #    - Avoid detailing hands & feet on the exact same paw twice (Hands & Feet overlap)
    #    - In "Faces + Eyes", only suppress eyes inside CLOSE-UP faces (where the face crop already
    #      gives eyes plenty of pixel density); keep eyes on medium/full-body faces for a zoomed pass!
    faces_kept = [d for d in merged_all if d.group_id in ("face", "anthro_head")]
    min_img_side = float(max(1, min(img_w, img_h)))
    closeup_faces = [
        f
        for f in faces_kept
        if max(f.width, f.height) >= 0.24 * min_img_side or (f.area / img_area) >= 0.06
    ]
    final_filtered: List[DetectionRegion] = []
    for det in merged_all:
        if det.group_id == "eyes" and closeup_faces:
            if any(compute_box_containment(det, f) >= 0.70 for f in closeup_faces):
                continue
        if det.group_id == "feet":
            hands_existing = [x for x in final_filtered if x.group_id == "hands"]
            if any(compute_box_iou(det, h) >= 0.45 for h in hands_existing):
                continue
        final_filtered.append(det)

    # 4. Rank by prominence (`score * sqrt(area_frac)` with slight priority for faces) and cap
    def _rank_key(d: DetectionRegion) -> float:
        af = max(1e-6, d.area / img_area)
        group_bonus = 1.15 if d.group_id in ("face", "anthro_head") else 1.0
        return d.score * math.sqrt(af) * group_bonus

    final_filtered.sort(key=_rank_key, reverse=True)
    kept_top = final_filtered[: max(1, int(max_detections))]
    # Ensure faces always detail BEFORE eyes so zoomed eye passes refine on top of updated faces
    kept_top.sort(key=lambda d: (0 if d.group_id in ("face", "anthro_head") else (2 if d.group_id == "eyes" else 1)))
    return kept_top


# ---------------------------------------------------------------------------
# Single-Pass SAM 3.1 Inference
# ---------------------------------------------------------------------------

def refine_sam3_mask_highres(
    sam3_net: Any,
    image_hwc: torch.Tensor,
    box_xyxy: Sequence[float],
    coarse_mask_low: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    iterations: int = 1,
) -> torch.Tensor:
    """
    Refines a coarse detector mask (`[Hm, Wm]` logits) on a tight 12%-padded crop around
    `box_xyxy` using SAM 3.1's high-resolution `forward_segment(crop, mask_inputs=...)` head.
    Returns a `[H, W]` float32 mask in `[0, 1]` on CPU.
    """
    H, W = int(image_hwc.shape[0]), int(image_hwc.shape[1])
    fallback = (
        F.interpolate(
            coarse_mask_low.detach().float().cpu().unsqueeze(0).unsqueeze(0),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        > 0.0
    ).float()

    if iterations <= 0 or not hasattr(sam3_net, "forward_segment"):
        return fallback

    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    pad = 0.12
    cx1 = max(0, int(math.floor(x1 - bw * pad)))
    cy1 = max(0, int(math.floor(y1 - bh * pad)))
    cx2 = min(W, int(math.ceil(x2 + bw * pad)))
    cy2 = min(H, int(math.ceil(y2 + bh * pad)))
    crop_w, crop_h = cx2 - cx1, cy2 - cy1
    if crop_w < 16 or crop_h < 16:
        return fallback

    mh, mw = int(coarse_mask_low.shape[-2]), int(coarse_mask_low.shape[-1])
    mx1 = max(0, int(math.floor(cx1 / float(W) * mw)))
    my1 = max(0, int(math.floor(cy1 / float(H) * mh)))
    mx2 = min(mw, max(mx1 + 1, int(math.ceil(cx2 / float(W) * mw))))
    my2 = min(mh, max(my1 + 1, int(math.ceil(cy2 / float(H) * mh))))

    try:
        crop_bchw = image_hwc[cy1:cy2, cx1:cx2, :3].unsqueeze(0).movedim(-1, 1).float()
        crop_1008 = F.interpolate(crop_bchw, size=(1008, 1008), mode="bilinear", align_corners=False).to(
            device=device, dtype=dtype
        )
        mask_logit = coarse_mask_low[my1:my2, mx1:mx2].detach().to(device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
        for _ in range(int(iterations)):
            coarse_in = F.interpolate(mask_logit, size=(1008, 1008), mode="bilinear", align_corners=False)
            mask_logit = sam3_net.forward_segment(crop_1008, mask_inputs=coarse_in)

        refined_crop = F.interpolate(
            mask_logit.float(), size=(crop_h, crop_w), mode="bilinear", align_corners=False
        )[0, 0].cpu()
        out = torch.zeros((H, W), dtype=torch.float32)
        out[cy1:cy2, cx1:cx2] = (refined_crop > 0.0).float()
        # Preserve coarse interior if refinement collapsed on an unusual flat-2D patch
        if float(out.sum()) < 0.25 * float(fallback.sum()):
            return torch.maximum(out, fallback)
        return out
    except Exception:
        return fallback


def detect_regions_sam3(
    image_hwc: torch.Tensor,
    sam3_name: str,
    target_area: str,
    custom_hint: str = "",
    confidence: float = 0.42,
    max_detections: int = 4,
    sam3_lora_name: str = SAM3_LORA_NONE_CHOICE,
    sam3_lora_strength: float = 1.0,
    refine_masks: bool = False,
    keep_resident: bool = False,
    _detector_override_fn: Optional[Callable] = None,
    _subtract_groups: Optional[Sequence[ConceptGroup]] = None,
    _subtract_max_detections: int = 8,
    _subtract_out: Optional[List[DetectionRegion]] = None,
) -> List[DetectionRegion]:
    """
    Runs ONE single SAM 3.1 vision-backbone pass on `image_hwc` (`[H, W, 3]` float in `[0, 1]`),
    queries all concept hints (plus optional `_subtract_groups`) against the cached backbone
    feature pyramid, runs NMS/filtering on coarse masks FIRST, then refines/upsamples ONLY the
    `<= max_detections` survivors inside `torch.inference_mode()` + `_scoped_sam3_lora()`.
    """
    H, W = int(image_hwc.shape[0]), int(image_hwc.shape[1])
    groups = resolve_target_concept_groups(target_area, custom_hint)
    if not groups:
        return []

    if _detector_override_fn is not None:
        raw = _detector_override_fn(image_hwc, groups, float(confidence))
        return deduplicate_and_filter_detections(
            raw, img_w=W, img_h=H, groups=groups, max_detections=max_detections
        )

    sam_model_patcher, sam_clip, sam_path = _load_sam3_cached(sam3_name)
    lora_clip_sig, has_clip_lora = _resolve_sam3_clip_lora_namespace(
        sam3_lora_name, float(sam3_lora_strength)
    )

    # 1. Collect all unique positive + subtract + negative exclusion phrases and encode uncached ones ONCE
    unique_phrases: List[str] = []
    seen_p = set()
    exclusion_phrases: List[str] = []
    seen_ex = set()
    all_query_groups: List[ConceptGroup] = list(groups) + (list(_subtract_groups) if _subtract_groups else [])
    for g in all_query_groups:
        for h in g.hints:
            hl = h.strip().lower()
            if hl and hl not in seen_p:
                seen_p.add(hl)
                unique_phrases.append(h.strip())
        for ex in g.exclude_hints:
            exl = ex.strip().lower()
            if exl and exl not in seen_ex:
                seen_ex.add(exl)
                exclusion_phrases.append(ex.strip())
            if exl and exl not in seen_p:
                seen_p.add(exl)
                unique_phrases.append(ex.strip())

    encoded_hints: Dict[str, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
    with _SAM3_LOCK:
        need_clip_gpu = any(
            (sam_path, lora_clip_sig, p.lower()) not in _SAM3_TEXT_CACHE for p in unique_phrases
        )
    try:
        clip_csm = getattr(sam_clip, "cond_stage_model", None) if has_clip_lora else None
        if need_clip_gpu and clip_csm is not None:
            with torch.inference_mode(), _scoped_sam3_lora(
                None, sam3_lora_name, float(sam3_lora_strength), clip_model=clip_csm
            ):
                for p in unique_phrases:
                    encoded_hints[p.lower()] = _encode_sam3_hint_cached(
                        sam_clip, sam_path, p, lora_clip_sig=lora_clip_sig
                    )
        else:
            for p in unique_phrases:
                encoded_hints[p.lower()] = _encode_sam3_hint_cached(
                    sam_clip, sam_path, p, lora_clip_sig=lora_clip_sig
                )
    finally:
        if need_clip_gpu:
            # SAM3 CLIP is tiny (~250 MB) and cached in CPU text table, so always offload it immediately
            _offload_patcher_quietly(getattr(sam_clip, "patcher", None), min_free_gb_to_keep=0.0)

    # 2. Single-pass Vision Backbone + Batched Multi-Hint GPU Decode (~80ms on RTX 5090!)
    import comfy.model_management as mm  # type: ignore
    import comfy.utils  # type: ignore

    def _collect_coarse_dets(target_groups: Sequence[ConceptGroup]) -> List[DetectionRegion]:
        dets_out: List[DetectionRegion] = []
        for g in target_groups:
            for phrase in g.hints:
                res_p = phrase_results.get(phrase.lower())
                if res_p is None:
                    continue
                k_boxes, k_scores, k_masks_low = res_p
                keep_pos = k_scores >= float(confidence)
                if not bool(keep_pos.any()):
                    continue
                k_boxes = k_boxes[keep_pos]
                k_scores = k_scores[keep_pos]
                k_masks_low = k_masks_low[keep_pos]

                order = k_scores.argsort(descending=True)[: g.max_per_hint]
                k_boxes = k_boxes[order]
                k_scores = k_scores[order]
                k_masks_low = k_masks_low[order]

                for idx_m in range(len(k_scores)):
                    b_xyxy = k_boxes[idx_m].tolist()
                    m_low = k_masks_low[idx_m] if k_masks_low.shape[0] > idx_m else None
                    m_coarse_bin = (m_low > 0.0).float() if m_low is not None else None
                    dets_out.append(
                        DetectionRegion(
                            x1=float(b_xyxy[0]),
                            y1=float(b_xyxy[1]),
                            x2=float(b_xyxy[2]),
                            y2=float(b_xyxy[3]),
                            score=float(k_scores[idx_m]),
                            group_id=g.group_id,
                            label=g.label,
                            mask=m_coarse_bin,
                            padding_mult=g.padding_mult,
                            color_rgb=g.color_rgb,
                            coarse_mask_low=m_low,
                        )
                    )
        return dets_out

    def _finalize_survivor_masks(
        survivors: List[DetectionRegion],
        sam3_net_obj: Any,
        dev: torch.device,
        dt: torch.dtype,
    ) -> None:
        for d in survivors:
            m_low = d.coarse_mask_low
            d.coarse_mask_low = None
            if m_low is None:
                if d.mask is not None and tuple(d.mask.shape[-2:]) != (H, W):
                    d.mask = (
                        F.interpolate(
                            d.mask.detach().float().unsqueeze(0).unsqueeze(0),
                            size=(H, W),
                            mode="bilinear",
                            align_corners=False,
                        )[0, 0]
                        > 0.25
                    ).float()
                continue
            if refine_masks and hasattr(sam3_net_obj, "forward_segment"):
                d.mask = refine_sam3_mask_highres(
                    sam3_net=sam3_net_obj,
                    image_hwc=image_hwc,
                    box_xyxy=(d.x1, d.y1, d.x2, d.y2),
                    coarse_mask_low=m_low,
                    device=dev,
                    dtype=dt,
                    iterations=1,
                )
            elif tuple(m_low.shape[-2:]) != (H, W):
                d.mask = (
                    F.interpolate(
                        m_low.detach().float().unsqueeze(0).unsqueeze(0),
                        size=(H, W),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                    > 0.0
                ).float()
            else:
                d.mask = (m_low > 0.0).float()

    excl_map: Dict[str, List[DetectionRegion]] = {}
    survivors_pos: List[DetectionRegion] = []
    try:
        mm.load_model_gpu(sam_model_patcher)
        device = mm.get_torch_device()
        dtype = sam_model_patcher.model.get_dtype()
        sam3_net = sam_model_patcher.model.diffusion_model
        detector = getattr(sam3_net, "detector", sam3_net)

        img_1008 = comfy.utils.common_upscale(
            image_hwc[..., :3].unsqueeze(0).movedim(-1, 1).float(),
            1008,
            1008,
            "bilinear",
            crop="disabled",
        ).to(device=device, dtype=dtype)

        # Pick safe parallel hint batch size based on free VRAM (full batch on >=8 GB free, chunk=2 on tighter GPUs)
        try:
            free_gb_now = float(mm.get_free_memory(device)) / (1024.0 ** 3)
        except Exception:
            free_gb_now = 8.0
        hint_chunk_size = len(unique_phrases) if free_gb_now >= 7.0 else (2 if free_gb_now >= 3.5 else 1)
        hint_chunk_size = max(1, hint_chunk_size)

        # Run every unique phrase ONCE (shared across positive groups, subtract groups, and exclusion checks)
        phrase_results: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        min_keep_thr = min(float(confidence), 0.35)

        with torch.inference_mode(), _scoped_sam3_lora(detector, sam3_lora_name, float(sam3_lora_strength)):
            if hasattr(detector, "_get_backbone_features") and hasattr(detector, "_detect"):
                features, positions, _, _ = detector._get_backbone_features(img_1008)
                resizer = detector.backbone["language_backbone"]["resizer"]
                scale_vec = torch.tensor([W, H, W, H], device=device, dtype=torch.float32)

                for start_idx in range(0, len(unique_phrases), hint_chunk_size):
                    chunk = unique_phrases[start_idx : start_idx + hint_chunk_size]
                    B_h = len(chunk)
                    max_len = max(encoded_hints[p.lower()][0].shape[1] for p in chunk)
                    emb_list, mask_list = [], []
                    for p in chunk:
                        e_c, m_c = encoded_hints[p.lower()]
                        L = int(e_c.shape[1])
                        if L < max_len:
                            e_c = torch.cat(
                                [e_c, torch.zeros((1, max_len - L, e_c.shape[2]), dtype=e_c.dtype)],
                                dim=1,
                            )
                        emb_list.append(e_c)
                        if m_c is None:
                            m_c = torch.ones((1, L), dtype=torch.bool)
                        else:
                            m_c = m_c.bool()
                        if m_c.shape[1] < max_len:
                            m_c = torch.cat(
                                [m_c, torch.zeros((1, max_len - m_c.shape[1]), dtype=torch.bool)],
                                dim=1,
                            )
                        mask_list.append(m_c)

                    batched_emb = resizer(torch.cat(emb_list, dim=0).to(device=device, dtype=dtype))
                    batched_mask = torch.cat(mask_list, dim=0).to(device=device)
                    b_feats = [f.expand(B_h, -1, -1, -1) for f in features] if B_h > 1 else features
                    b_pos = [po.expand(B_h, -1, -1, -1) for po in positions] if B_h > 1 else positions

                    boxes_norm, scores, masks_low, _ = detector._detect(
                        b_feats, b_pos, text_embeddings=batched_emb, text_mask=batched_mask
                    )

                    for bi, p in enumerate(chunk):
                        probs = scores[bi].float().sigmoid()
                        keep = probs >= min_keep_thr
                        if not bool(keep.any()):
                            continue
                        k_boxes = (boxes_norm[bi][keep].float() * scale_vec).cpu()
                        k_scores = probs[keep].cpu()
                        k_masks_low = masks_low[bi][keep].float().cpu()
                        phrase_results[p.lower()] = (k_boxes, k_scores, k_masks_low)
            else:
                for p in unique_phrases:
                    emb_cpu, tmask_cpu = encoded_hints[p.lower()]
                    emb = emb_cpu.to(device=device, dtype=dtype)
                    tmask = tmask_cpu.to(device=device) if tmask_cpu is not None else None
                    res = sam3_net(
                        img_1008,
                        text_embeddings=emb,
                        text_mask=tmask,
                        threshold=min_keep_thr,
                        orig_size=(H, W),
                    )
                    probs = res["scores"][0].float().sigmoid()
                    keep = probs >= min_keep_thr
                    if not bool(keep.any()):
                        continue
                    phrase_results[p.lower()] = (
                        res["boxes"][0][keep].float().cpu(),
                        probs[keep].cpu(),
                        res["masks"][0][keep].float().cpu(),
                    )

            # Build exclusion regions WITH coarse SAM3 pixel masks so hands near a big diagonal tail bbox stay intact!
            for ex_p in exclusion_phrases:
                res_ex = phrase_results.get(ex_p.lower())
                if res_ex is None:
                    continue
                ex_boxes, ex_scores, ex_masks_low = res_ex
                order = ex_scores.argsort(descending=True)[:6]
                lst: List[DetectionRegion] = []
                for idx_m in order.tolist():
                    b_xyxy = ex_boxes[idx_m].tolist()
                    m_ex = None
                    if ex_masks_low is not None and len(ex_masks_low) > idx_m:
                        m_ex = (ex_masks_low[idx_m] > 0.0).float()
                    lst.append(
                        DetectionRegion(
                            x1=float(b_xyxy[0]),
                            y1=float(b_xyxy[1]),
                            x2=float(b_xyxy[2]),
                            y2=float(b_xyxy[3]),
                            score=float(ex_scores[idx_m]),
                            group_id=f"_excl_{ex_p.lower()}",
                            label=ex_p.lower(),
                            mask=m_ex,
                        )
                    )
                excl_map[ex_p.lower()] = lst

            # Run NMS & filtering on COARSE masks FIRST so high-res refinement runs strictly on <= max_detections
            # survivors — INSIDE torch.inference_mode() + _scoped_sam3_lora()!
            raw_pos = _collect_coarse_dets(groups)
            survivors_pos = deduplicate_and_filter_detections(
                raw_pos,
                img_w=W,
                img_h=H,
                groups=groups,
                max_detections=max_detections,
                exclusion_boxes=excl_map,
            )
            _finalize_survivor_masks(survivors_pos, sam3_net, device, dtype)

            if _subtract_groups and _subtract_out is not None and survivors_pos:
                raw_sub = _collect_coarse_dets(_subtract_groups)
                survivors_sub = deduplicate_and_filter_detections(
                    raw_sub,
                    img_w=W,
                    img_h=H,
                    groups=_subtract_groups,
                    max_detections=int(_subtract_max_detections),
                    exclusion_boxes=excl_map,
                )
                _finalize_survivor_masks(survivors_sub, sam3_net, device, dtype)
                _subtract_out.extend(survivors_sub)
    finally:
        # Smart VRAM-aware offload: keep SAM3 resident (~1.47 GB) when keep_resident=True or >=6 GB VRAM is free
        if not keep_resident:
            _offload_patcher_quietly(sam_model_patcher, min_free_gb_to_keep=6.0)

    return survivors_pos


def generate_smart_mask_sam3(
    image_hwc: torch.Tensor,
    sam3_name: str,
    mode: str = "text",
    prompt: str = "",
    prompts: Optional[Sequence[str]] = None,
    subtract_prompt: str = "",
    point_xy: Optional[Sequence[float]] = None,
    box_xyxy: Optional[Sequence[float]] = None,
    confidence: float = 0.38,
    max_detections: int = 8,
    sam3_lora_name: str = SAM3_LORA_NONE_CHOICE,
    sam3_lora_strength: float = 0.75,
    refine_masks: bool = True,
    grow_px: int = 0,
    _override_fn: Optional[Callable] = None,
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """
    Unified SAM 3.1 Smart Mask generator for interactive Inpaint Studio & targeted masking.
    Supports:
    - `mode="text"`: open-vocabulary concept prompt(s) (+ optional `subtract_prompt` exclusions)
      powered by SAM 3.1 + optional Furry/Fantasy LoRA with high-res mask refinement.
    - `mode="point"`: single `(x, y)` click in image pixel space -> SAM 3.1 `forward_segment`.
    - `mode="box"`: `(x1, y1, x2, y2)` box in image pixel space -> SAM 3.1 `forward_segment`.

    Returns `(mask_hw [H, W] float32 in [0, 1], regions_meta list)`.
    """
    H, W = int(image_hwc.shape[0]), int(image_hwc.shape[1])
    if _override_fn is not None:
        return _override_fn(
            image_hwc=image_hwc,
            mode=mode,
            prompt=prompt,
            subtract_prompt=subtract_prompt,
            point_xy=point_xy,
            box_xyxy=box_xyxy,
            confidence=confidence,
            sam3_lora_name=sam3_lora_name,
            sam3_lora_strength=sam3_lora_strength,
            grow_px=grow_px,
        )

    eff_mode = str(mode or "text").strip().lower()
    union_mask = torch.zeros((H, W), dtype=torch.float32)
    meta: List[Dict[str, Any]] = []

    if eff_mode in ("point", "box"):
        sam_model_patcher, _, _ = _load_sam3_cached(sam3_name)
        import comfy.model_management as mm  # type: ignore

        try:
            mm.load_model_gpu(sam_model_patcher)
            device = mm.get_torch_device()
            dtype = sam_model_patcher.model.get_dtype()
            sam3_net = sam_model_patcher.model.diffusion_model
            detector = getattr(sam3_net, "detector", sam3_net)

            if not hasattr(sam3_net, "forward_segment"):
                raise RuntimeError("Loaded SAM3 checkpoint does not expose forward_segment for point/box masking.")

            img_bchw = image_hwc[..., :3].unsqueeze(0).movedim(-1, 1).float()
            img_1008 = F.interpolate(img_bchw, size=(1008, 1008), mode="bilinear", align_corners=False).to(
                device=device, dtype=dtype
            )

            with torch.inference_mode(), _scoped_sam3_lora(detector, sam3_lora_name, float(sam3_lora_strength)):
                if eff_mode == "point":
                    if not point_xy or len(point_xy) < 2:
                        raise ValueError("Smart Mask point mode requires point_xy=[x, y].")
                    px = max(0.0, min(float(W - 1), float(point_xy[0]))) * (1008.0 / float(max(1, W)))
                    py = max(0.0, min(float(H - 1), float(point_xy[1]))) * (1008.0 / float(max(1, H)))
                    pt_in = {
                        "point_coords": torch.tensor([[[px, py]]], device=device, dtype=torch.float32),
                        "point_labels": torch.tensor([[1]], device=device, dtype=torch.int32),
                    }
                    logits = sam3_net.forward_segment(img_1008, point_inputs=pt_in)
                    label_str = "point"
                else:
                    if not box_xyxy or len(box_xyxy) < 4:
                        raise ValueError("Smart Mask box mode requires box_xyxy=[x1, y1, x2, y2].")
                    bx1 = max(0.0, min(float(W), float(box_xyxy[0]))) * (1008.0 / float(max(1, W)))
                    by1 = max(0.0, min(float(H), float(box_xyxy[1]))) * (1008.0 / float(max(1, H)))
                    bx2 = max(0.0, min(float(W), float(box_xyxy[2]))) * (1008.0 / float(max(1, W)))
                    by2 = max(0.0, min(float(H), float(box_xyxy[3]))) * (1008.0 / float(max(1, H)))
                    if bx2 < bx1:
                        bx1, bx2 = bx2, bx1
                    if by2 < by1:
                        by1, by2 = by2, by1
                    box_in = torch.tensor([[[bx1, by1], [bx2, by2]]], device=device, dtype=torch.float32)
                    logits = sam3_net.forward_segment(img_1008, box_inputs=box_in)
                    label_str = "box"

                coarse_low_2d = logits[0, 0].detach().float().cpu()
                mask_up = F.interpolate(logits.float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0].cpu()
                union_mask = (mask_up > 0.0).float()

                # Zoomed high-res crop refinement around the coarse silhouette bbox!
                if refine_masks and float(union_mask.sum()) > 0:
                    ys_c, xs_c = torch.nonzero(union_mask > 0.5, as_tuple=True)
                    zoom_box = (
                        float(xs_c.min().item()),
                        float(ys_c.min().item()),
                        float(xs_c.max().item()) + 1.0,
                        float(ys_c.max().item()) + 1.0,
                    )
                    union_mask = refine_sam3_mask_highres(
                        sam3_net=sam3_net,
                        image_hwc=image_hwc,
                        box_xyxy=zoom_box,
                        coarse_mask_low=coarse_low_2d,
                        device=device,
                        dtype=dtype,
                        iterations=1,
                    )

                if float(union_mask.sum()) > 0:
                    ys, xs = torch.nonzero(union_mask > 0.5, as_tuple=True)
                    meta.append(
                        {
                            "label": label_str,
                            "score": 1.0,
                            "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                        }
                    )
        finally:
            _offload_patcher_quietly(sam_model_patcher, min_free_gb_to_keep=6.0)
    else:
        # Support either a comma-separated prompt string OR an explicit list of separate prompts
        # (e.g. from a category/group click). Every phrase is queried as its own SAM 3.1 prompt,
        # filtered by confidence, and unioned so mixed categories never collapse into one query.
        if prompts and isinstance(prompts, (list, tuple)):
            raw_parts = [str(p).strip() for p in prompts if str(p or "").strip()]
            pos_prompt = ", ".join(raw_parts)
        else:
            pos_prompt = str(prompt or "").strip()
        if not pos_prompt:
            raise ValueError("Smart Mask text mode requires a non-empty prompt.")
        parsed_phrases = parse_custom_sam3_hints(pos_prompt)
        eff_max_dets = max(int(max_detections), min(64, max(1, len(parsed_phrases)) * 4))

        sub_p = str(subtract_prompt or "").strip()
        sub_dets: List[DetectionRegion] = []
        sub_groups = resolve_target_concept_groups("Custom Hint (SAM3 Text)", sub_p) if sub_p else None

        if sub_groups:
            # Share ONE single ViTDet backbone pass across both positive & subtract prompts!
            try:
                dets = detect_regions_sam3(
                    image_hwc=image_hwc,
                    sam3_name=sam3_name,
                    target_area="Custom Hint (SAM3 Text)",
                    custom_hint=pos_prompt,
                    confidence=float(confidence),
                    max_detections=eff_max_dets,
                    sam3_lora_name=sam3_lora_name,
                    sam3_lora_strength=float(sam3_lora_strength),
                    refine_masks=bool(refine_masks),
                    _subtract_groups=sub_groups,
                    _subtract_max_detections=int(max_detections),
                    _subtract_out=sub_dets,
                )
            except TypeError:
                dets = detect_regions_sam3(
                    image_hwc=image_hwc,
                    sam3_name=sam3_name,
                    target_area="Custom Hint (SAM3 Text)",
                    custom_hint=pos_prompt,
                    confidence=float(confidence),
                    max_detections=eff_max_dets,
                    sam3_lora_name=sam3_lora_name,
                    sam3_lora_strength=float(sam3_lora_strength),
                    refine_masks=bool(refine_masks),
                )
                sub_dets = detect_regions_sam3(
                    image_hwc=image_hwc,
                    sam3_name=sam3_name,
                    target_area="Custom Hint (SAM3 Text)",
                    custom_hint=sub_p,
                    confidence=float(confidence),
                    max_detections=int(max_detections),
                    sam3_lora_name=sam3_lora_name,
                    sam3_lora_strength=float(sam3_lora_strength),
                    refine_masks=bool(refine_masks),
                )
        else:
            dets = detect_regions_sam3(
                image_hwc=image_hwc,
                sam3_name=sam3_name,
                target_area="Custom Hint (SAM3 Text)",
                custom_hint=pos_prompt,
                confidence=float(confidence),
                max_detections=eff_max_dets,
                sam3_lora_name=sam3_lora_name,
                sam3_lora_strength=float(sam3_lora_strength),
                refine_masks=bool(refine_masks),
            )

        for d in dets:
            if d.mask is not None:
                m = d.mask.detach().float().cpu()
                if tuple(m.shape[-2:]) != (H, W):
                    m = F.interpolate(m.unsqueeze(0).unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                union_mask = torch.maximum(union_mask, (m > 0.25).float())
            else:
                x1, y1 = max(0, int(math.floor(d.x1))), max(0, int(math.floor(d.y1)))
                x2, y2 = min(W, int(math.ceil(d.x2))), min(H, int(math.ceil(d.y2)))
                union_mask[y1:y2, x1:x2] = 1.0
            meta.append(
                {
                    "label": d.label,
                    "score": round(float(d.score), 3),
                    "box": [int(round(d.x1)), int(round(d.y1)), int(round(d.x2)), int(round(d.y2))],
                }
            )

        if sub_dets and float(union_mask.sum()) > 0:
            sub_mask = torch.zeros((H, W), dtype=torch.float32)
            for sd in sub_dets:
                if sd.mask is not None:
                    sm = sd.mask.detach().float().cpu()
                    if tuple(sm.shape[-2:]) != (H, W):
                        sm = F.interpolate(sm.unsqueeze(0).unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                    sub_mask = torch.maximum(sub_mask, (sm > 0.25).float())
            union_mask = (union_mask * (1.0 - sub_mask)).clamp(0.0, 1.0)

    # Optional morphological grow (+) or shrink (-)
    gpx = int(grow_px or 0)
    if gpx != 0 and float(union_mask.sum()) > 0:
        rad = min(48, abs(gpx))
        k = 2 * rad + 1
        m4 = union_mask.unsqueeze(0).unsqueeze(0)
        if gpx > 0:
            union_mask = F.max_pool2d(m4, kernel_size=k, stride=1, padding=rad)[0, 0]
        else:
            union_mask = (1.0 - F.max_pool2d(1.0 - m4, kernel_size=k, stride=1, padding=rad))[0, 0]

    return union_mask.clamp(0.0, 1.0), meta


# ---------------------------------------------------------------------------
# External Mask -> DetectionRegion Extractor (Zero-SAM3 Fallback Mode)
# ---------------------------------------------------------------------------

def detections_from_mask(
    mask_hw: torch.Tensor,
    max_detections: int = 4,
    min_box_px: int = 16,
) -> List[DetectionRegion]:
    """
    Splits a user-wired `MASK` (`[H, W]` float in `[0, 1]`) into connected-component
    `DetectionRegion` boxes so the Smart Detailer can also work without SAM3.
    """
    m_cpu = mask_hw.detach().float().cpu().clamp(0.0, 1.0)
    H, W = int(m_cpu.shape[0]), int(m_cpu.shape[1])
    binary = (m_cpu > 0.25).numpy().astype(np.uint8)
    if int(binary.sum()) == 0:
        return []

    regions: List[DetectionRegion] = []
    try:
        import cv2  # type: ignore

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for lbl in range(1, num_labels):
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if w < min_box_px or h < min_box_px:
                continue
            comp_mask = torch.from_numpy((labels == lbl).astype(np.float32)) * m_cpu
            regions.append(
                DetectionRegion(
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + w),
                    y2=float(y + h),
                    score=1.0,
                    group_id="external_mask",
                    label="mask",
                    mask=comp_mask,
                    padding_mult=1.0,
                    color_rgb=(120, 230, 120),
                )
            )
    except Exception:
        # Pure-numpy bounding-box fallback when OpenCV is unavailable
        ys, xs = np.nonzero(binary)
        if len(xs) > 0:
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            if (x2 - x1) >= min_box_px and (y2 - y1) >= min_box_px:
                regions.append(
                    DetectionRegion(
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                        score=1.0,
                        group_id="external_mask",
                        label="mask",
                        mask=m_cpu,
                        padding_mult=1.0,
                        color_rgb=(120, 230, 120),
                    )
                )

    regions.sort(key=lambda r: r.area, reverse=True)
    return regions[: max(1, int(max_detections))]


# ---------------------------------------------------------------------------
# Context-Aware Crop Math, Seamless Feathered Mask & Preview Rendering
# ---------------------------------------------------------------------------

def compute_context_crop_box(
    det: DetectionRegion,
    img_w: int,
    img_h: int,
    crop_padding: float = 1.35,
    target_long_side: int = 1024,
    align_multiple: int = 32,
    min_supersample: float = 1.0,
    max_work_side: int = 1024,
) -> Tuple[int, int, int, int, int, int]:
    """
    Computes a **1:1 square-locked** context crop `(cx1, cy1, cx2, cy2)` in pixel coordinates
    and a **fixed-shape square** diffusion target `(work_w, work_h)` (`target_long_side x target_long_side`):
    - Expanding the source crop to a 1:1 square preserves natural 1:1 aspect ratio with zero
      stretching while guaranteeing EVERY face, eye pair, hand, paw, and hoof hits the EXACT
      same `1024x1024` (or `896x896` / `768x768`) tensor shape — eliminating `torch.compile`
      Inductor recompilations completely and keeping crop latency around ~1.0–1.5s!
    - Only falls back to a rectangular target if the square crop is forced smaller along one
      axis by image dimensions (`img_w` or `img_h`).
    """
    eff_pad = max(1.10, min(2.6, float(crop_padding) * float(det.padding_mult)))
    # Expand symmetrically to a 1:1 square side so resizing to (target, target) has 0% distortion.
    # For already-large close-up detections after Highres Fix, taper excess padding cleanly toward ~1.18x
    # so the crop stays focused on the face/hand instead of ballooning to 1500+ px of background.
    base_side = max(float(det.width), float(det.height))
    raw_side = base_side * eff_pad
    if raw_side > float(target_long_side) and base_side > 0.55 * float(target_long_side):
        tight_side = base_side * min(eff_pad, 1.18)
        side = max(tight_side, min(raw_side, float(target_long_side)))
    else:
        side = raw_side
    pad_w = min(float(img_w), side)
    pad_h = min(float(img_h), side)

    # Keep exact 1:1 square whenever both image dimensions allow it
    sq = min(pad_w, pad_h)
    if sq >= max(float(det.width), float(det.height)):
        pad_w = sq
        pad_h = sq

    cx = det.cx
    cy = det.cy
    x1 = cx - 0.5 * pad_w
    y1 = cy - 0.5 * pad_h
    x2 = x1 + pad_w
    y2 = y1 + pad_h

    # Shift back into image bounds without shrinking the square
    if x1 < 0.0:
        x2 = min(float(img_w), x2 - x1)
        x1 = 0.0
    if y1 < 0.0:
        y2 = min(float(img_h), y2 - y1)
        y1 = 0.0
    if x2 > float(img_w):
        x1 = max(0.0, x1 - (x2 - float(img_w)))
        x2 = float(img_w)
    if y2 > float(img_h):
        y1 = max(0.0, y1 - (y2 - float(img_h)))
        y2 = float(img_h)

    ix1 = max(0, int(math.floor(x1)))
    iy1 = max(0, int(math.floor(y1)))
    ix2 = min(int(img_w), max(ix1 + 16, int(math.ceil(x2))))
    iy2 = min(int(img_h), max(iy1 + 16, int(math.ceil(y2))))

    cw = ix2 - ix1
    ch = iy2 - iy1

    # Lock to exact (target_long_side x target_long_side) square when crop is ~square (<=1.12 ratio)
    # so torch.compile / Inductor hits the cached 1024x1024 graph 100% of the time!
    aligned_target = max(align_multiple * 8, int(round(float(target_long_side) / align_multiple)) * align_multiple)
    aspect = float(max(cw, ch)) / float(max(1, min(cw, ch)))
    if aspect <= 1.12:
        work_w = aligned_target
        work_h = aligned_target
    else:
        scale = float(aligned_target) / float(max(cw, ch))
        work_w = max(align_multiple * 8, int(round((cw * scale) / align_multiple)) * align_multiple)
        work_h = max(align_multiple * 8, int(round((ch * scale) / align_multiple)) * align_multiple)

    return ix1, iy1, ix2, iy2, work_w, work_h


def build_seamless_blend_mask(
    crop_mask_hw: Optional[torch.Tensor],
    det_local_xyxy: Tuple[float, float, float, float],
    crop_h: int,
    crop_w: int,
    feather_frac: float = 0.14,
    tight_silhouette: bool = False,
    touch_edges: Tuple[bool, bool, bool, bool] = (False, False, False, False),
) -> torch.Tensor:
    """
    Builds a `[1, crop_h, crop_w, 1]` float32 blend mask in `[0, 1]` that:
    - Uses SAM3's segmentation mask when available (or a smooth ellipse around `det_local_xyxy`).
    - When `tight_silhouette=True`, preserves a `solid_core=1.0` interior over the exact SAM 3.1
      silhouette while feathering strictly *outward* (`torch.maximum(solid_core, blurred)`) so
      Differential Diffusion never starves thin features and surrounding hair/clothes stay untouched.
    - Multiplies by a smooth border-fade window that reaches `0.0` at internal crop edges, while
      skipping fade on any edge in `touch_edges=(left, right, top, bottom)` touching the full image border.
    """
    H, W = int(crop_h), int(crop_w)
    min_dim = float(max(16, min(H, W)))

    if crop_mask_hw is not None and float(crop_mask_hw.max()) > 0.05:
        m_raw = crop_mask_hw.detach().float().clamp(0.0, 1.0).unsqueeze(0).unsqueeze(0)
        if m_raw.shape[-2:] != (H, W):
            m_raw = F.interpolate(m_raw, size=(H, W), mode="bilinear", align_corners=False)
        solid_core = ((m_raw - 0.15) / 0.35).clamp(0.0, 1.0)
        dilate_frac = 0.012 if tight_silhouette else 0.04
        rad = max(1 if tight_silhouette else 2, min(25, int(round(min_dim * dilate_frac))))
        k = 2 * rad + 1
        m = F.max_pool2d(solid_core if tight_silhouette else m_raw, kernel_size=k, stride=1, padding=rad)
    else:
        # Smooth elliptical mask around the detection box
        lx1, ly1, lx2, ly2 = det_local_xyxy
        cx = 0.5 * (lx1 + lx2)
        cy = 0.5 * (ly1 + ly2)
        scale_r = 0.52 if tight_silhouette else 0.58
        rx = max(4.0, scale_r * (lx2 - lx1))
        ry = max(4.0, scale_r * (ly2 - ly1))
        yy = torch.arange(H, dtype=torch.float32).view(H, 1)
        xx = torch.arange(W, dtype=torch.float32).view(1, W)
        dist2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        m = (dist2 <= 1.0).float().unsqueeze(0).unsqueeze(0)
        solid_core = m

    # Smooth Gaussian feather (solid_core=1.0 + outward feather on tight silhouette mode!)
    if tight_silhouette:
        sigma = max(1.2, min_dim * max(0.012, min(0.06, float(feather_frac) * 0.22)))
        m_blur = _gaussian_blur_2d(m, sigma=sigma).clamp(0.0, 1.0)
        m = torch.maximum(solid_core, m_blur).clamp(0.0, 1.0)
    else:
        sigma = max(2.0, min_dim * max(0.03, min(0.25, float(feather_frac) * 0.45)))
        m = _gaussian_blur_2d(m, sigma=sigma).clamp(0.0, 1.0)

    # Strict border-fade envelope on internal crop edges (skipping edges touching full image boundary!)
    touch_l, touch_r, touch_t, touch_b = (bool(x) for x in touch_edges)
    border_frac = max(0.03, min(0.10, float(feather_frac) * 0.5)) if tight_silhouette else max(0.06, min(0.20, float(feather_frac)))
    border = max(4, int(round(min_dim * border_frac)))
    ramp_x = torch.ones(W, dtype=torch.float32)
    ramp_y = torch.ones(H, dtype=torch.float32)
    if border < W // 2:
        t = torch.linspace(0.0, 1.0, steps=border, dtype=torch.float32)
        t_smooth = 0.5 * (1.0 - torch.cos(math.pi * t))
        if not touch_l:
            ramp_x[:border] = t_smooth
        if not touch_r:
            ramp_x[-border:] = t_smooth.flip(0)
    if border < H // 2:
        t = torch.linspace(0.0, 1.0, steps=border, dtype=torch.float32)
        t_smooth = 0.5 * (1.0 - torch.cos(math.pi * t))
        if not touch_t:
            ramp_y[:border] = t_smooth
        if not touch_b:
            ramp_y[-border:] = t_smooth.flip(0)

    border_env = (ramp_y.view(1, 1, H, 1) * ramp_x.view(1, 1, 1, W)).clamp(0.0, 1.0)
    blended = (m * border_env).clamp(0.0, 1.0)
    return blended.permute(0, 2, 3, 1).contiguous()  # [1, H, W, 1]


def render_detection_preview(
    image_hwc: torch.Tensor,
    detections: Sequence[DetectionRegion],
) -> torch.Tensor:
    """
    Draws clean color-coded bounding boxes, bbox-scoped semi-transparent mask tints, and
    confidence labels onto a copy of `image_hwc` (`[H, W, 3]` float in `[0, 1]`).
    """
    arr = (image_hwc[..., :3].detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    H, W = arr.shape[:2]

    if not detections:
        return torch.from_numpy(arr.astype(np.float32) / 255.0)

    # Bbox-scoped mask tint overlay (avoids full-frame HxWx3 float copies per detection on 4K images!)
    for det in detections:
        if det.mask is not None:
            m = det.mask.detach().float().cpu().numpy()
            if m.shape[:2] == (H, W):
                bx1 = max(0, int(math.floor(det.x1)) - 2)
                by1 = max(0, int(math.floor(det.y1)) - 2)
                bx2 = min(W, int(math.ceil(det.x2)) + 2)
                by2 = min(H, int(math.ceil(det.y2)) + 2)
                if bx2 > bx1 and by2 > by1:
                    sub_m = m[by1:by2, bx1:bx2]
                    hit = sub_m > 0.25
                    if bool(hit.any()):
                        sub_arr = arr[by1:by2, bx1:bx2].astype(np.float32)
                        col = np.array(det.color_rgb, dtype=np.float32).reshape(1, 1, 3)
                        alpha = hit[..., None].astype(np.float32) * 0.22
                        arr[by1:by2, bx1:bx2] = np.clip(
                            sub_arr * (1.0 - alpha) + col * alpha, 0.0, 255.0
                        ).round().astype(np.uint8)

    try:
        from PIL import Image, ImageDraw  # type: ignore

        pil_img = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(pil_img)
        thick = max(2, int(round(min(H, W) / 360.0)))

        for idx, det in enumerate(detections, 1):
            x1, y1, x2, y2 = int(round(det.x1)), int(round(det.y1)), int(round(det.x2)), int(round(det.y2))
            col = det.color_rgb
            for off in range(thick):
                draw.rectangle([x1 - off, y1 - off, x2 + off, y2 + off], outline=col)
            tag = f"#{idx} {det.label} {det.score:.2f}"
            ty = max(2, y1 - 16)
            tx = max(2, x1)
            text_w = max(56, len(tag) * 7 + 8)
            draw.rectangle([tx, ty, min(W - 1, tx + text_w), min(H - 1, ty + 15)], fill=(18, 22, 34))
            draw.text((tx + 4, ty + 2), tag, fill=col)

        arr = np.asarray(pil_img, dtype=np.uint8)
    except Exception:
        pass

    return torch.from_numpy(arr.astype(np.float32) / 255.0)
