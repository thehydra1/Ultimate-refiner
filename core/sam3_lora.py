"""
Native ComfyUI SAM 3.1 LoRA Adapter Module (`core/sam3_lora.py`).

Zero external dependencies (`torch` + `safetensors` only). Operates directly on ComfyUI's
native `SAM3Detector` (and optional `SAM3ClipModel` top layers) so trained `.safetensors`
LoRAs apply 1:1 inside `Ultimate Refiner - Smart Detailer` with:
- Instant non-destructive strength scaling (`0.0` = exact Base SAM 3.1, `1.0` = full LoRA)
- Zero duplicate VRAM for A/B testing or toggling in ComfyUI
- Clean `.safetensors` serialization with embedded architecture/concept metadata
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SAM3_LORA_FORMAT_VERSION = "1.0"

# Target module presets matched against `detector.named_modules()` relative names.
# All target layers are pure `nn.Linear` modules inside ComfyUI's `SAM3Detector`.
SAM3_LORA_PRESETS: Dict[str, Dict[str, Any]] = {
    "grounding": {
        "description": (
            "Fast concept-grounding & mask-boundary LoRA (~10-20 MB): language resizer, "
            "DETR encoder/decoder, dot-product scoring, and segmentation prompt cross-attention."
        ),
        "include_regexes": (
            r"^backbone\.language_backbone\.resizer$",
            r"^transformer\.encoder\.layers\.\d+\.(self_attn|cross_attn_image)\.(q_proj|k_proj|v_proj|out_proj)$",
            r"^transformer\.encoder\.layers\.\d+\.(linear1|linear2)$",
            r"^transformer\.decoder\.layers\.\d+\.(self_attn|cross_attn|ca_text)\.(q_proj|k_proj|v_proj|out_proj)$",
            r"^transformer\.decoder\.layers\.\d+\.(linear1|linear2)$",
            r"^transformer\.decoder\.(bbox_embed|presence_token_head)\.layers\.\d+$",
            r"^dot_prod_scoring\.(hs_proj|prompt_proj)$",
            r"^dot_prod_scoring\.prompt_mlp\.layers\.\d+$",
            r"^segmentation_head\.cross_attend_prompt\.(q_proj|k_proj|v_proj|out_proj)$",
            r"^segmentation_head\.mask_predictor\.mask_embed\.layers\.\d+$",
        ),
    },
    "grounding+vision_top": {
        "description": (
            "Recommended for flat 2D / anime / cel-shaded furry & fantasy styles (~25-45 MB): "
            "all `grounding` layers PLUS top 8 ViTDet vision blocks (blocks 24..31)."
        ),
        "include_regexes": (
            r"^backbone\.vision_backbone\.trunk\.blocks\.(2[4-9]|3[0-1])\.(attn\.(qkv|proj)|mlp\.(fc1|fc2))$",
            r"^backbone\.language_backbone\.resizer$",
            r"^transformer\.encoder\.layers\.\d+\.(self_attn|cross_attn_image)\.(q_proj|k_proj|v_proj|out_proj)$",
            r"^transformer\.encoder\.layers\.\d+\.(linear1|linear2)$",
            r"^transformer\.decoder\.layers\.\d+\.(self_attn|cross_attn|ca_text)\.(q_proj|k_proj|v_proj|out_proj)$",
            r"^transformer\.decoder\.layers\.\d+\.(linear1|linear2)$",
            r"^transformer\.decoder\.(bbox_embed|presence_token_head)\.layers\.\d+$",
            r"^dot_prod_scoring\.(hs_proj|prompt_proj)$",
            r"^dot_prod_scoring\.prompt_mlp\.layers\.\d+$",
            r"^segmentation_head\.cross_attend_prompt\.(q_proj|k_proj|v_proj|out_proj)$",
            r"^segmentation_head\.mask_predictor\.mask_embed\.layers\.\d+$",
        ),
    },
    "full_detector": {
        "description": (
            "Maximum adaptation (~60-90 MB): all 32 ViTDet vision blocks plus all grounding/mask heads."
        ),
        "include_regexes": (
            r"^backbone\.vision_backbone\.trunk\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(fc1|fc2))$",
            r"^backbone\.language_backbone\.resizer$",
            r"^transformer\.encoder\.layers\.\d+\.(self_attn|cross_attn_image)\.(q_proj|k_proj|v_proj|out_proj)$",
            r"^transformer\.encoder\.layers\.\d+\.(linear1|linear2)$",
            r"^transformer\.decoder\.layers\.\d+\.(self_attn|cross_attn|ca_text)\.(q_proj|k_proj|v_proj|out_proj)$",
            r"^transformer\.decoder\.layers\.\d+\.(linear1|linear2)$",
            r"^transformer\.decoder\.(bbox_embed|presence_token_head)\.layers\.\d+$",
            r"^dot_prod_scoring\.(hs_proj|prompt_proj)$",
            r"^dot_prod_scoring\.prompt_mlp\.layers\.\d+$",
            r"^segmentation_head\.cross_attend_prompt\.(q_proj|k_proj|v_proj|out_proj)$",
            r"^segmentation_head\.mask_predictor\.mask_embed\.layers\.\d+$",
        ),
    },
}

# Optional CLIP text encoder LoRA regexes (matched against `clip_model.named_modules()`).
# Targets only the top 4 transformer layers (resblocks 20..23) to teach novel fandom/fantasy
# words (`protogen`, `sergal`, `avali`, `kobold`) without corrupting base English vocabulary.
CLIP_TEXT_TOP_REGEXES: Tuple[str, ...] = (
    r".*transformer\.resblocks\.(2[0-3])\.(mlp\.(c_fc|c_proj)|attn\.out_proj)$",
)


class LoRALinear(nn.Module):
    """
    Drop-in LoRA wrapper around any `nn.Linear` (including ComfyUI `manual_cast.Linear`).

    Preserves the wrapped `base` module untouched so `strength=0.0` produces bit-identical
    base outputs and unloading simply restores `parent.setattr(name, wrapper.base)`.
    """

    def __init__(
        self,
        base: nn.Module,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
        strength: float = 1.0,
    ) -> None:
        super().__init__()
        if not hasattr(base, "weight") or base.weight.ndim != 2:
            raise TypeError(f"LoRALinear requires a 2D Linear weight, got {type(base).__name__}")

        self.base = base
        out_features, in_features = int(base.weight.shape[0]), int(base.weight.shape[1])
        self.in_features = in_features
        self.out_features = out_features
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.strength = float(strength)
        self.lora_dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        # Keep LoRA parameters in fp32 during training for numerical stability; auto-cast on forward.
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.rank, in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_features, self.rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Freeze base weights by default
        for p in self.base.parameters():
            p.requires_grad_(False)
        # 1-slot inference cast cache: `(device, dtype, ver_A, ver_B, a_cast, b_cast)`
        # Eliminates per-forward FP32->FP16/BF16 GPU copies across ~100-250 SAM3 layers!
        self._infer_cache: Optional[Tuple[torch.device, torch.dtype, int, int, torch.Tensor, torch.Tensor]] = None

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return getattr(self.base, "bias", None)

    def clear_inference_cache(self) -> None:
        self._infer_cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if self.strength == 0.0:
            return base_out

        # Compute LoRA branch on x's device & dtype safely even under ComfyUI manual_cast
        if not self.training and not torch.is_grad_enabled():
            ver_a = int(self.lora_A._version)
            ver_b = int(self.lora_B._version)
            ic = self._infer_cache
            if ic is not None and ic[0] == x.device and ic[1] == x.dtype and ic[2] == ver_a and ic[3] == ver_b:
                a, b = ic[4], ic[5]
            else:
                a = self.lora_A.detach().to(device=x.device, dtype=x.dtype)
                b = self.lora_B.detach().to(device=x.device, dtype=x.dtype)
                self._infer_cache = (x.device, x.dtype, ver_a, ver_b, a, b)
            dropped = x
        else:
            if self._infer_cache is not None:
                self._infer_cache = None
            a = self.lora_A.to(device=x.device, dtype=x.dtype)
            b = self.lora_B.to(device=x.device, dtype=x.dtype)
            dropped = self.lora_dropout(x)

        delta = F.linear(F.linear(dropped, a), b)
        scale = self.scaling * self.strength
        if delta.dtype != base_out.dtype:
            delta = delta.to(base_out.dtype)
        return base_out + delta * scale


def _set_child_module(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _get_child_module(root: nn.Module, dotted_name: str) -> nn.Module:
    cur = root
    for part in dotted_name.split("."):
        cur = getattr(cur, part)
    return cur


def _is_linear_like(mod: nn.Module) -> bool:
    if isinstance(mod, LoRALinear):
        return False
    if isinstance(mod, nn.Linear):
        return True
    # ComfyUI ops.Linear subclasses nn.Linear, but keep duck-typing fallback for mock/custom linears
    w = getattr(mod, "weight", None)
    return isinstance(w, torch.Tensor) and w.ndim == 2 and hasattr(mod, "in_features") and hasattr(mod, "out_features")


def _match_any_regex(name: str, patterns: Sequence[str]) -> bool:
    return any(re.search(pat, name) is not None for pat in patterns)


def find_target_linear_names(
    root: nn.Module,
    include_regexes: Sequence[str],
) -> List[str]:
    """Returns sorted dotted names of linear modules under `root` matching `include_regexes`."""
    matched: List[str] = []
    for name, mod in root.named_modules():
        if not name:
            continue
        if _is_linear_like(mod) and _match_any_regex(name, include_regexes):
            matched.append(name)
    return matched


@dataclass
class SAM3LoRAManager:
    """Tracks injected `LoRALinear` modules on a SAM3 detector (+ optional CLIP text encoder)."""

    detector: nn.Module
    clip_model: Optional[nn.Module] = None
    detector_modules: Dict[str, LoRALinear] = field(default_factory=dict)
    clip_modules: Dict[str, LoRALinear] = field(default_factory=dict)
    preset: str = "grounding+vision_top"
    rank: int = 16
    alpha: float = 16.0
    train_clip_top: bool = False

    def all_lora_modules(self) -> List[Tuple[str, LoRALinear]]:
        out: List[Tuple[str, LoRALinear]] = []
        for k, m in self.detector_modules.items():
            out.append((f"detector.{k}", m))
        for k, m in self.clip_modules.items():
            out.append((f"clip.{k}", m))
        return out

    def trainable_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for _, m in self.all_lora_modules():
            params.append(m.lora_A)
            params.append(m.lora_B)
        return params

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def set_strength(self, strength: float) -> None:
        s = float(strength)
        for _, m in self.all_lora_modules():
            m.strength = s

    def state_dict(self, dtype: torch.dtype = torch.float16) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {}
        for full_key, mod in self.all_lora_modules():
            sd[f"{full_key}.lora_A"] = mod.lora_A.detach().cpu().to(dtype)
            sd[f"{full_key}.lora_B"] = mod.lora_B.detach().cpu().to(dtype)
            sd[f"{full_key}.alpha"] = torch.tensor(float(mod.alpha), dtype=torch.float32)
        return sd

    def load_state_dict(self, sd: Dict[str, torch.Tensor], strict: bool = False) -> Tuple[int, List[str]]:
        loaded = 0
        missing: List[str] = []
        for full_key, mod in self.all_lora_modules():
            ka = f"{full_key}.lora_A"
            kb = f"{full_key}.lora_B"
            kalpha = f"{full_key}.alpha"
            if ka in sd and kb in sd:
                with torch.no_grad():
                    mod.lora_A.copy_(sd[ka].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                    mod.lora_B.copy_(sd[kb].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
                if kalpha in sd:
                    mod.alpha = float(sd[kalpha].item())
                    mod.scaling = mod.alpha / float(mod.rank)
                loaded += 1
            else:
                missing.append(full_key)
        if strict and missing:
            raise KeyError(f"Missing {len(missing)} SAM3 LoRA keys (first 5: {missing[:5]})")
        return loaded, missing

    def remove(self) -> None:
        """Restores original unwrapped modules cleanly (zero residual wrappers)."""
        for name, mod in list(self.detector_modules.items()):
            mod.clear_inference_cache()
            _set_child_module(self.detector, name, mod.base)
        self.detector_modules.clear()
        if self.clip_model is not None:
            for name, mod in list(self.clip_modules.items()):
                mod.clear_inference_cache()
                _set_child_module(self.clip_model, name, mod.base)
        self.clip_modules.clear()


def inject_sam3_lora(
    detector: nn.Module,
    preset: str = "grounding+vision_top",
    rank: int = 16,
    alpha: float = 16.0,
    dropout: float = 0.05,
    clip_model: Optional[nn.Module] = None,
    train_clip_top: bool = False,
    custom_detector_regexes: Optional[Sequence[str]] = None,
) -> SAM3LoRAManager:
    """
    Freezes `detector` (and optional `clip_model`) and injects `LoRALinear` adapters into
    every target linear layer for the chosen preset.
    """
    if preset not in SAM3_LORA_PRESETS and custom_detector_regexes is None:
        raise ValueError(f"Unknown SAM3 LoRA preset '{preset}'. Choose from {sorted(SAM3_LORA_PRESETS)}.")

    for p in detector.parameters():
        p.requires_grad_(False)

    regexes = custom_detector_regexes if custom_detector_regexes is not None else SAM3_LORA_PRESETS[preset]["include_regexes"]
    target_names = find_target_linear_names(detector, regexes)
    if not target_names:
        raise RuntimeError(
            f"No linear layers matched SAM3 LoRA preset '{preset}'. "
            "Ensure you passed ComfyUI's `SAM3Detector` module."
        )

    mgr = SAM3LoRAManager(
        detector=detector,
        clip_model=clip_model if train_clip_top else None,
        preset=preset,
        rank=int(rank),
        alpha=float(alpha),
        train_clip_top=bool(train_clip_top and clip_model is not None),
    )

    for name in target_names:
        orig = _get_child_module(detector, name)
        wrapped = LoRALinear(orig, rank=rank, alpha=alpha, dropout=dropout, strength=1.0)
        _set_child_module(detector, name, wrapped)
        mgr.detector_modules[name] = wrapped

    if train_clip_top and clip_model is not None:
        for p in clip_model.parameters():
            p.requires_grad_(False)
        clip_targets = find_target_linear_names(clip_model, CLIP_TEXT_TOP_REGEXES)
        for name in clip_targets:
            orig = _get_child_module(clip_model, name)
            wrapped = LoRALinear(orig, rank=max(4, rank // 2), alpha=max(4.0, alpha * 0.5), dropout=dropout, strength=1.0)
            _set_child_module(clip_model, name, wrapped)
            mgr.clip_modules[name] = wrapped

    return mgr


def save_sam3_lora_file(
    manager: SAM3LoRAManager,
    output_path: str,
    extra_metadata: Optional[Dict[str, Any]] = None,
    dtype: torch.dtype = torch.float16,
) -> str:
    """Saves SAM 3.1 LoRA weights + structured metadata as a single `.safetensors` file."""
    from safetensors.torch import save_file

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tensors = manager.state_dict(dtype=dtype)
    meta: Dict[str, str] = {
        "format": "ultimate_refiner_sam3_lora",
        "version": SAM3_LORA_FORMAT_VERSION,
        "preset": str(manager.preset),
        "rank": str(manager.rank),
        "alpha": str(manager.alpha),
        "num_detector_layers": str(len(manager.detector_modules)),
        "num_clip_layers": str(len(manager.clip_modules)),
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = v if isinstance(v, str) else json.dumps(v)
    save_file(tensors, output_path, metadata=meta)
    return output_path


def load_sam3_lora_file(lora_path: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    """Loads tensors and header metadata from a SAM 3.1 LoRA `.safetensors` file."""
    from safetensors import safe_open

    if not os.path.isfile(lora_path):
        raise FileNotFoundError(f"SAM 3.1 LoRA file not found: {lora_path}")
    tensors: Dict[str, torch.Tensor] = {}
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        metadata = dict(f.metadata() or {})
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    return tensors, metadata


def apply_sam3_lora_to_detector(
    detector: nn.Module,
    lora_path: str,
    strength: float = 1.0,
    clip_model: Optional[nn.Module] = None,
) -> SAM3LoRAManager:
    """
    Dynamically injects ONLY the exact layers present in `lora_path` onto `detector`
    (and optional `clip_model`), loads their weights, and sets `strength`.
    Safe to call for inference or A/B evaluation without knowing the preset ahead of time.
    """
    sd, meta = load_sam3_lora_file(lora_path)

    det_keys: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]] = {}
    clip_keys: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]] = {}
    for k in sd.keys():
        if not k.endswith(".lora_A"):
            continue
        base_k = k[: -len(".lora_A")]
        kb = f"{base_k}.lora_B"
        if kb not in sd:
            continue
        a_t = sd[k]
        b_t = sd[kb]
        alpha_v = float(sd[f"{base_k}.alpha"].item()) if f"{base_k}.alpha" in sd else float(a_t.shape[0])
        if base_k.startswith("detector."):
            det_keys[base_k[len("detector.") :]] = (a_t, b_t, alpha_v)
        elif base_k.startswith("clip."):
            clip_keys[base_k[len("clip.") :]] = (a_t, b_t, alpha_v)

    mgr = SAM3LoRAManager(
        detector=detector,
        clip_model=clip_model if clip_keys else None,
        preset=meta.get("preset", "custom"),
        rank=int(meta.get("rank", 16)),
        alpha=float(meta.get("alpha", 16.0)),
        train_clip_top=bool(clip_keys and clip_model is not None),
    )

    try:
        for rel_name, (a_t, b_t, alpha_v) in det_keys.items():
            try:
                orig = _get_child_module(detector, rel_name)
            except AttributeError:
                continue
            if isinstance(orig, LoRALinear):
                orig = orig.base
            wrapped = LoRALinear(orig, rank=int(a_t.shape[0]), alpha=alpha_v, dropout=0.0, strength=strength)
            with torch.no_grad():
                wrapped.lora_A.copy_(a_t.to(device=wrapped.lora_A.device, dtype=wrapped.lora_A.dtype))
                wrapped.lora_B.copy_(b_t.to(device=wrapped.lora_B.device, dtype=wrapped.lora_B.dtype))
            _set_child_module(detector, rel_name, wrapped)
            mgr.detector_modules[rel_name] = wrapped

        if clip_model is not None and clip_keys:
            for rel_name, (a_t, b_t, alpha_v) in clip_keys.items():
                try:
                    orig = _get_child_module(clip_model, rel_name)
                except AttributeError:
                    continue
                if isinstance(orig, LoRALinear):
                    orig = orig.base
                wrapped = LoRALinear(orig, rank=int(a_t.shape[0]), alpha=alpha_v, dropout=0.0, strength=strength)
                with torch.no_grad():
                    wrapped.lora_A.copy_(a_t.to(device=wrapped.lora_A.device, dtype=wrapped.lora_A.dtype))
                    wrapped.lora_B.copy_(b_t.to(device=wrapped.lora_B.device, dtype=wrapped.lora_B.dtype))
                _set_child_module(clip_model, rel_name, wrapped)
                mgr.clip_modules[rel_name] = wrapped
    except Exception:
        mgr.remove()
        raise

    return mgr


# ---------------------------------------------------------------------------
# Fast Zero-Weight SAM 3.1 LoRA Metadata & Embedded Concept Tag Support
# ---------------------------------------------------------------------------

SAM3_LORA_TAG_FALLBACK_KEYS: Tuple[str, ...] = (
    "sam3_concepts",
    "sam3_tags",
    "trained_concepts",
    "concepts",
    "tags",
    "classes",
    "class_names",
    "labels",
    "prompts",
    "modelspec.tags",
    "modelspec.trigger_phrase",
)


def read_safetensors_header_metadata(file_path: Optional[str]) -> Dict[str, str]:
    """
    Reads ONLY the JSON `__metadata__` header of a `.safetensors` file without
    mapping or loading any tensor weights (<0.5 ms).
    """
    if not file_path or not isinstance(file_path, str) or not os.path.isfile(file_path):
        return {}
    if not file_path.lower().endswith(".safetensors"):
        return {}
    try:
        with open(file_path, "rb") as f:
            header_len_bytes = f.read(8)
            if len(header_len_bytes) < 8:
                return {}
            header_len = struct.unpack("<Q", header_len_bytes)[0]
            if header_len <= 0 or header_len > 16 * 1024 * 1024:
                return {}
            header_raw = f.read(header_len)
        header = json.loads(header_raw.decode("utf-8", errors="ignore"))
        meta = header.get("__metadata__", {})
        if not isinstance(meta, dict):
            return {}
        return {str(k): str(v) for k, v in meta.items()}
    except Exception:
        return {}


def _try_parse_json(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    s = raw.strip()
    if not s:
        return None
    if s[0] in "[{\"":
        try:
            return json.loads(s)
        except Exception:
            return raw
    return raw


def _normalize_tag_str(val: Any) -> str:
    return re.sub(r"\s+", " ", str(val or "").strip())


def _extract_concepts_and_counts(raw: Any) -> Tuple[List[str], Dict[str, int]]:
    """Parses JSON list, dict (concept->count or nested ss_tag_frequency), or CSV/newline string."""
    parsed = _try_parse_json(raw)
    concepts: List[str] = []
    counts: Dict[str, int] = {}
    seen = set()

    def _add(tag: str, count: Optional[int] = None) -> None:
        t = _normalize_tag_str(tag)
        if not t:
            return
        low = t.lower()
        if count is not None:
            counts[t] = max(counts.get(t, 0), int(count))
        if low not in seen:
            seen.add(low)
            concepts.append(t)

    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                name = item.get("name") or item.get("concept") or item.get("prompt") or item.get("tag") or item.get("label")
                cnt = item.get("count")
                if name:
                    _add(str(name), int(cnt) if isinstance(cnt, (int, float)) else None)
            elif isinstance(item, str):
                _add(item)
    elif isinstance(parsed, dict):
        # Supports {"muzzle": 407, ...} OR Kohya-style {"dataset": {"muzzle": 407, ...}}
        flat_items: List[Tuple[str, int]] = []
        for k, v in parsed.items():
            if isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    if isinstance(sub_v, (int, float)):
                        flat_items.append((str(sub_k), int(sub_v)))
                    else:
                        _add(str(sub_k))
            elif isinstance(v, (int, float)):
                flat_items.append((str(k), int(v)))
            elif isinstance(v, list):
                for sub in v:
                    _add(str(sub))
            else:
                _add(str(k))
        if flat_items:
            flat_items.sort(key=lambda kv: (-kv[1], kv[0].lower()))
            for tag, cnt in flat_items:
                _add(tag, cnt)
    elif isinstance(parsed, str):
        for part in re.split(r"[,;\n|]+", parsed):
            _add(part)

    return concepts, counts


def _make_pill_label(concept: str) -> str:
    words = concept.strip().split()
    if not words:
        return concept
    lbl = " ".join(w.capitalize() for w in words)
    return lbl if len(lbl) <= 18 else (lbl[:17].rstrip() + "…")


def parse_sam3_lora_tag_metadata(raw_meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Normalizes SAM 3.1 LoRA header metadata into a consistent structure for UI pills,
    searchable tickbox menus, and autocomplete (scales cleanly to 100+ concepts).

    Recognizes canonical keys (`sam3_concepts`, `sam3_concept_groups`, `sam3_quick_pills`,
    `sam3_concept_counts`, `sam3_aliases`, `sam3_recommended_strength`) as well as
    common community/third-party metadata keys (`tags`, `concepts`, `classes`, `labels`,
    `modelspec.tags`, `ss_tag_frequency`).
    """
    meta = {str(k): v for k, v in (raw_meta or {}).items()}
    concepts: List[str] = []
    counts: Dict[str, int] = {}
    groups: Dict[str, List[str]] = {}
    aliases: Dict[str, List[str]] = {}
    quick_pills: List[Dict[str, str]] = []
    seen_concepts = set()

    def _add_concept(tag: str) -> Optional[str]:
        t = _normalize_tag_str(tag)
        if not t:
            return None
        low = t.lower()
        if low not in seen_concepts:
            seen_concepts.add(low)
            concepts.append(t)
        return t

    # 1. Explicit counts map (optional)
    if "sam3_concept_counts" in meta:
        c_list, c_counts = _extract_concepts_and_counts(meta["sam3_concept_counts"])
        counts.update(c_counts)
        for c in c_list:
            _add_concept(c)

    # 2. Primary + fallback concept keys
    for key in SAM3_LORA_TAG_FALLBACK_KEYS:
        if key not in meta:
            continue
        c_list, c_counts = _extract_concepts_and_counts(meta[key])
        for k_c, v_c in c_counts.items():
            counts[k_c] = max(counts.get(k_c, 0), v_c)
        for c in c_list:
            _add_concept(c)
        if concepts and key == "sam3_concepts":
            break

    # 3. Kohya/AI-Toolkit ss_tag_frequency fallback if still empty
    if not concepts and "ss_tag_frequency" in meta:
        c_list, c_counts = _extract_concepts_and_counts(meta["ss_tag_frequency"])
        counts.update(c_counts)
        for c in c_list:
            _add_concept(c)

    # 4. Concept groups (for clean categorized browsing when a LoRA has 20-200+ concepts)
    raw_groups = _try_parse_json(meta.get("sam3_concept_groups"))
    if isinstance(raw_groups, dict):
        for g_name, g_items in raw_groups.items():
            gn = _normalize_tag_str(g_name)
            if not gn:
                continue
            g_list, _ = _extract_concepts_and_counts(g_items)
            clean_g: List[str] = []
            for c in g_list:
                norm = _add_concept(c)
                if norm and norm not in clean_g:
                    clean_g.append(norm)
            if clean_g:
                groups[gn] = clean_g

    # Ensure any ungrouped concepts are still visible in the grouped tickbox menu
    if concepts:
        if not groups:
            groups["Trained Concepts"] = list(concepts)
        else:
            grouped_low = {c.lower() for items in groups.values() for c in items}
            extras = [c for c in concepts if c.lower() not in grouped_low]
            if extras:
                groups["Other Concepts"] = extras

    # 5. Aliases map (for autocomplete search)
    raw_aliases = _try_parse_json(meta.get("sam3_aliases"))
    if isinstance(raw_aliases, dict):
        for k, v in raw_aliases.items():
            kn = _normalize_tag_str(k)
            if not kn:
                continue
            al_list, _ = _extract_concepts_and_counts(v)
            if al_list:
                aliases[kn] = al_list

    # 6. Quick pills (compact top toolbar pills; auto-derived from top concepts if omitted)
    raw_pills = _try_parse_json(meta.get("sam3_quick_pills"))
    if isinstance(raw_pills, list):
        for item in raw_pills:
            if isinstance(item, dict):
                prompt = _normalize_tag_str(item.get("prompt") or item.get("concept") or item.get("tag") or item.get("label"))
                label = _normalize_tag_str(item.get("label") or _make_pill_label(prompt))
                if prompt:
                    quick_pills.append({"label": label, "prompt": prompt})
            elif isinstance(item, str):
                prompt = _normalize_tag_str(item)
                if prompt:
                    quick_pills.append({"label": _make_pill_label(prompt), "prompt": prompt})
    elif isinstance(raw_pills, str):
        for p in _extract_concepts_and_counts(raw_pills)[0]:
            quick_pills.append({"label": _make_pill_label(p), "prompt": p})

    if not quick_pills and concepts:
        for c in concepts[:8]:
            quick_pills.append({"label": _make_pill_label(c), "prompt": c})

    rec_strength: Optional[float] = None
    for sk in ("sam3_recommended_strength", "recommended_strength"):
        if sk in meta:
            try:
                rec_strength = round(float(meta[sk]), 3)
                break
            except Exception:
                pass

    rank_val: Optional[int] = None
    if "rank" in meta:
        try:
            rank_val = int(float(meta["rank"]))
        except Exception:
            pass

    return {
        "has_embedded_tags": bool(concepts),
        "format": str(meta.get("format") or ""),
        "preset": str(meta.get("preset") or ""),
        "rank": rank_val,
        "recommended_strength": rec_strength,
        "description": str(meta.get("sam3_description") or meta.get("modelspec.description") or ""),
        "concepts": concepts,
        "groups": groups,
        "quick_pills": quick_pills[:10],
        "counts": counts,
        "aliases": aliases,
    }


def read_sam3_lora_metadata(lora_path: Optional[str]) -> Dict[str, Any]:
    """Reads and parses embedded SAM 3.1 concept tags from a `.safetensors` header."""
    raw = read_safetensors_header_metadata(lora_path)
    return parse_sam3_lora_tag_metadata(raw)


def embed_sam3_lora_metadata(
    lora_path: str,
    concepts: Sequence[str],
    concept_groups: Optional[Dict[str, Sequence[str]]] = None,
    quick_pills: Optional[Sequence[Any]] = None,
    concept_counts: Optional[Dict[str, int]] = None,
    aliases: Optional[Dict[str, Sequence[str]]] = None,
    recommended_strength: Optional[float] = None,
    description: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
    output_path: Optional[str] = None,
) -> str:
    """
    Stamps standardized SAM 3.1 concept-tag metadata into an existing `.safetensors` LoRA
    while keeping all tensor weights bit-identical (writes atomically via `.tmp` + `os.replace`).
    """
    from safetensors.torch import save_file

    tensors, existing_meta = load_sam3_lora_file(lora_path)
    meta: Dict[str, str] = dict(existing_meta)
    clean_concepts = []
    seen = set()
    for c in concepts:
        t = _normalize_tag_str(c)
        if t and t.lower() not in seen:
            seen.add(t.lower())
            clean_concepts.append(t)

    meta["sam3_concepts"] = json.dumps(clean_concepts)
    if concept_groups:
        meta["sam3_concept_groups"] = json.dumps({str(k): list(v) for k, v in concept_groups.items()})
    if quick_pills:
        meta["sam3_quick_pills"] = json.dumps(list(quick_pills))
    if concept_counts:
        meta["sam3_concept_counts"] = json.dumps({str(k): int(v) for k, v in concept_counts.items()})
    if aliases:
        meta["sam3_aliases"] = json.dumps({str(k): list(v) for k, v in aliases.items()})
    if recommended_strength is not None:
        meta["sam3_recommended_strength"] = str(round(float(recommended_strength), 3))
    if description:
        meta["sam3_description"] = str(description)
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = v if isinstance(v, str) else json.dumps(v)

    dest = output_path or lora_path
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    tmp_path = dest + ".tmp"
    save_file(tensors, tmp_path, metadata=meta)
    os.replace(tmp_path, dest)
    return dest
