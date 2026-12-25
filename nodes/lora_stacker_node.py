"""
Ultimate Refiner - LoRA Stacker (`UltimateRefinerLoraStacker`)

Clean, lightweight drop-in replacement for EasyLoRAStack / chained LoraLoaders:
- Dynamic 1-10 LoRA slots (JS UI shows only `lora_count` slots, default 3)
- Per-slot 1-click mute/unmute toggle without clearing LoRA names or weights
- `link_clip_strength` toggle (locks CLIP strength to Model strength and hides duplicate CLIP sliders)
- `global_strength` master multiplier (0.0 -> instant A/B stack bypass; 0.0-2.0 smooth stack scaling)
- Optional `clip` input (works seamlessly for both SDXL `MODEL+CLIP` and model-only DiT LoRAs)
- Automatic `TRIGGER_WORDS` (`STRING`) extraction from selected `.safetensors` metadata headers
- LRU-cached LoRA loading via `core.regional_engine._load_lora_file_cached`
"""

import json
import logging
import os
import struct
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from ..core.regional_engine import _load_lora_file_cached
    from .smart_loader_node import register_unload_cleanup_callback
except ImportError:
    from core.regional_engine import _load_lora_file_cached
    from nodes.smart_loader_node import register_unload_cleanup_callback


_TRIGGER_WORDS_CACHE: Dict[Tuple[str, int, int, int], List[str]] = {}


def clear_trigger_words_cache() -> None:
    _TRIGGER_WORDS_CACHE.clear()


register_unload_cleanup_callback(clear_trigger_words_cache)


CATEGORY_NAME = "Hydra's Refiner Nodes"
MAX_LORA_SLOTS = 10

LORA_STACKER_SEARCH_ALIASES = [
    "Hydra's Refiner Nodes",
    "Hydras Refiner Nodes",
    "Ultimate Refiner",
    "LoRA Stacker",
    "Lora Stack",
    "EasyLoraStack",
    "LoRA Loader",
    "Trigger Words",
]

# Boilerplate training tags skipped when inferring trigger words from ss_tag_frequency
_GENERIC_FREQ_TAGS = {
    "1girl",
    "1boy",
    "2girls",
    "2boys",
    "solo",
    "female",
    "male",
    "masterpiece",
    "best quality",
    "newest",
    "safe",
    "general",
    "anthro",
    "furry",
    "simple background",
    "white background",
    "looking at viewer",
    "smile",
    "standing",
    "outdoors",
    "indoors",
}


def _get_lora_choices() -> List[str]:
    try:
        import folder_paths  # type: ignore

        loras = sorted(folder_paths.get_filename_list("loras"))
        return ["None"] + loras
    except Exception:
        return ["None"]


def _resolve_lora_full_path(lora_name: str) -> Optional[str]:
    if not lora_name or lora_name.lower() == "none":
        return None
    if os.path.isfile(lora_name):
        return lora_name
    try:
        import folder_paths  # type: ignore

        return folder_paths.get_full_path("loras", lora_name)
    except Exception:
        return None


def extract_safetensors_trigger_words(file_path: Optional[str], max_tags: int = 3) -> List[str]:
    """
    Reads ONLY the lightweight JSON header of a `.safetensors` file (zero weight loading,
    cached by `(abspath, mtime_ns, size)`) and extracts trigger words from standard metadata:
    1. Explicit trigger fields (`modelspec.trigger_phrase`, `trigger_words`, `ss_trigger_word`,
       `trigger_word`, `activation text`) — preserved completely without 3-tag truncation.
    2. Fallback: top `max_tags` highest-frequency non-generic tags from Kohya/AI-Toolkit
       `ss_tag_frequency` (with underscore->space normalization before boilerplate filtering).
    """
    if not file_path or not isinstance(file_path, str) or not os.path.isfile(file_path):
        return []
    if not file_path.lower().endswith(".safetensors"):
        return []

    abs_path = os.path.abspath(file_path)
    try:
        st = os.stat(abs_path)
        cache_key = (abs_path, int(st.st_mtime_ns), int(st.st_size), int(max_tags))
    except OSError:
        return []

    cached = _TRIGGER_WORDS_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    try:
        with open(abs_path, "rb") as f:
            header_len_bytes = f.read(8)
            if len(header_len_bytes) < 8:
                return []
            header_len = struct.unpack("<Q", header_len_bytes)[0]
            # Guard against malformed headers (> 16 MB JSON header is abnormal)
            if header_len <= 0 or header_len > 16 * 1024 * 1024:
                return []
            header_raw = f.read(header_len)
        header = json.loads(header_raw.decode("utf-8", errors="ignore"))
        meta = header.get("__metadata__", {})
        if not isinstance(meta, dict):
            return []
    except Exception:
        return []

    found: List[str] = []
    seen = set()

    def _add_token(tok: str):
        clean = tok.strip().strip(",;")
        if not clean:
            return
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            found.append(clean)

    # 1. Explicit trigger metadata keys (do NOT truncate explicit trigger_phrase at 3!)
    for k in ("modelspec.trigger_phrase", "trigger_words", "ss_trigger_word", "trigger_word", "activation text"):
        val = meta.get(k)
        if isinstance(val, str) and val.strip():
            # Could be JSON list string or comma-separated string
            s = val.strip()
            if s.startswith("["):
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, str):
                                _add_token(item)
                        continue
                except Exception:
                    pass
            for part in s.split(","):
                _add_token(part)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    _add_token(item)

    if found:
        result = found[:24]
    else:
        # 2. Fallback: Kohya / sd-scripts `ss_tag_frequency`
        tag_freq_raw = meta.get("ss_tag_frequency")
        if isinstance(tag_freq_raw, str) and tag_freq_raw.strip():
            try:
                tag_freq = json.loads(tag_freq_raw)
            except Exception:
                tag_freq = None
        elif isinstance(tag_freq_raw, dict):
            tag_freq = tag_freq_raw
        else:
            tag_freq = None

        if isinstance(tag_freq, dict):
            agg: Dict[str, int] = {}
            for sub in tag_freq.values():
                if not isinstance(sub, dict):
                    continue
                for tag, cnt in sub.items():
                    if not isinstance(tag, str):
                        continue
                    t_clean = tag.strip()
                    t_norm = t_clean.lower().replace("_", " ")
                    if not t_clean or t_norm in _GENERIC_FREQ_TAGS:
                        continue
                    try:
                        agg[t_clean] = agg.get(t_clean, 0) + int(cnt)
                    except Exception:
                        pass
            ranked = sorted(agg.items(), key=lambda kv: (-kv[1], kv[0]))
            for tag, _ in ranked[:max_tags]:
                _add_token(tag)
        result = found[:max_tags]

    # Evict stale mtime entries for same path and cap cache size
    for old_k in [k for k in _TRIGGER_WORDS_CACHE if k[0] == abs_path and k[3] == int(max_tags)]:
        _TRIGGER_WORDS_CACHE.pop(old_k, None)
    if len(_TRIGGER_WORDS_CACHE) >= 256:
        _TRIGGER_WORDS_CACHE.clear()
    _TRIGGER_WORDS_CACHE[cache_key] = list(result)
    return list(result)


class UltimateRefinerLoraStacker:
    """
    Ultimate Refiner - LoRA Stacker
    Clean multi-LoRA stack loader with dynamic slot count (1-10), per-slot mute toggles,
    linked CLIP strength mode, master global strength multiplier, optional CLIP (SDXL & DiT),
    and automatic trigger-word extraction.
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = LORA_STACKER_SEARCH_ALIASES
    RETURN_TYPES = ("MODEL", "CLIP", "LORA_STACK")
    RETURN_NAMES = ("MODEL", "CLIP", "LORA_STACK")
    FUNCTION = "apply_lora_stack"
    DESCRIPTION = (
        "Clean multi-LoRA stack loader for SDXL and DiT models. Connect LORA_STACK directly into "
        "Ultimate Refiner - Smart Loader (1 wire — applies LoRAs + CLIP + trigger words before prompt encoding), "
        "or wire MODEL/CLIP directly for standalone patching."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        lora_choices = _get_lora_choices()
        req: Dict[str, Any] = {
            "lora_count": (
                "INT",
                {
                    "default": 3,
                    "min": 1,
                    "max": MAX_LORA_SLOTS,
                    "step": 1,
                    "tooltip": "Number of visible LoRA slots (1-10). Only slots 1 through lora_count are shown and applied.",
                },
            ),
            "global_strength": (
                "FLOAT",
                {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": "Master multiplier scaling all active LoRAs together (1.0 = normal, 0.0 = instant full-stack bypass for A/B comparison).",
                },
            ),
            "link_clip_strength": (
                "BOOLEAN",
                {
                    "default": True,
                    "tooltip": "When enabled, each LoRA's CLIP strength automatically matches its Model strength and hides duplicate CLIP sliders.",
                },
            ),
        }

        for i in range(1, MAX_LORA_SLOTS + 1):
            req[f"lora_{i}_enabled"] = (
                "BOOLEAN",
                {
                    "default": True,
                    "tooltip": f"Toggle LoRA slot {i} on or off without clearing its selected file or weight.",
                },
            )
            req[f"lora_{i}_name"] = (
                lora_choices,
                {
                    "default": "None",
                    "tooltip": f"LoRA file for slot {i}. Leave on 'None' to skip this slot.",
                },
            )
            req[f"lora_{i}_model_strength"] = (
                "FLOAT",
                {
                    "default": 1.0,
                    "min": -5.0,
                    "max": 5.0,
                    "step": 0.05,
                    "tooltip": f"Model (UNet / DiT) weight for LoRA slot {i}.",
                },
            )
            req[f"lora_{i}_clip_strength"] = (
                "FLOAT",
                {
                    "default": 1.0,
                    "min": -5.0,
                    "max": 5.0,
                    "step": 0.05,
                    "tooltip": f"Text encoder (CLIP) weight for LoRA slot {i} (used when link_clip_strength is disabled).",
                },
            )

        return {
            "required": req,
            "optional": {
                "model": (
                    "MODEL",
                    {"tooltip": "Optional MODEL input for standalone LoRA patching (leave unwired when feeding LORA_STACK into Ultimate Refiner - Smart Loader)."},
                ),
                "clip": (
                    "CLIP",
                    {"tooltip": "Optional CLIP input for standalone SDXL patching (leave unwired when feeding LORA_STACK into Smart Loader or using model-only DiT LoRAs)."},
                ),
            },
        }

    def apply_lora_stack(
        self,
        lora_count: int = 3,
        global_strength: float = 1.0,
        link_clip_strength: bool = True,
        model=None,
        clip=None,
        _lora_loader_fn: Optional[Callable] = None,
        _resolve_path_fn: Optional[Callable[[str], Optional[str]]] = None,
        **kwargs,
    ) -> Tuple[Any, Any, List[Dict[str, Any]]]:
        count = max(1, min(MAX_LORA_SLOTS, int(lora_count)))
        g_scale = float(global_strength)
        if abs(g_scale) < 1e-6:
            return (model, clip, [])

        cur_model = model
        cur_clip = clip
        lora_stack: List[Dict[str, Any]] = []

        for i in range(1, count + 1):
            enabled = bool(kwargs.get(f"lora_{i}_enabled", True))
            if not enabled:
                continue
            name = str(kwargs.get(f"lora_{i}_name", "None") or "None").strip()
            if not name or name.lower() == "none":
                continue

            raw_sm = float(kwargs.get(f"lora_{i}_model_strength", 1.0))
            raw_sc = raw_sm if bool(link_clip_strength) else float(kwargs.get(f"lora_{i}_clip_strength", raw_sm))
            sm = raw_sm * g_scale
            sc_stack = raw_sc * g_scale

            if abs(sm) < 1e-6 and abs(sc_stack) < 1e-6:
                continue

            full_path = _resolve_path_fn(name) if _resolve_path_fn is not None else _resolve_lora_full_path(name)
            triggers = extract_safetensors_trigger_words(full_path, max_tags=3)

            lora_stack.append(
                {
                    "name": name,
                    "strength_model": sm,
                    "strength_clip": sc_stack,
                    "trigger_words": triggers,
                    "enabled": True,
                }
            )

            # Only patch MODEL/CLIP immediately when a MODEL is wired in standalone mode
            if cur_model is None:
                continue

            sc_apply = sc_stack if cur_clip is not None else 0.0
            if _lora_loader_fn is not None:
                cur_model, cur_clip = _lora_loader_fn(cur_model, cur_clip, name, sm, sc_apply)
                continue

            lora = _load_lora_file_cached(name)
            if lora is None:
                logging.warning("[Ultimate Refiner LoRA Stacker] Could not load LoRA '%s'; skipping slot %d.", name, i)
                continue
            try:
                import comfy.sd  # type: ignore

                cur_model, cur_clip = comfy.sd.load_lora_for_models(cur_model, cur_clip, lora, sm, sc_apply)
            except Exception as exc:
                logging.warning("[Ultimate Refiner LoRA Stacker] Failed to apply LoRA '%s': %s", name, exc)

        return (cur_model, cur_clip, lora_stack)
