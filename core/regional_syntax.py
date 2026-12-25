"""
Regional & Split Prompting Schema, Split-Syntax Parser, Built-in Templates,
Mask Rasterizer, Overlap Composition, and Preview Renderer for Hydra's Refiner Nodes.

Designed cleanly around an architecture-agnostic Regional Studio JSON state so
SDXL UNet (v1) and future DiT/MMDiT engines share the exact same GUI and data model.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

INHERITANCE_MODES: Tuple[str, ...] = (
    "Inherit Global Prefix",
    "Pure Separate (Classic)",
    "Global Prefix + Separate Base/BG",
)

ASPECT_RATIO_PRESETS: Dict[str, Tuple[int, int]] = {
    "1:1 (1024x1024)": (1024, 1024),
    "2:3 Portrait (832x1216)": (832, 1216),
    "3:4 Portrait (896x1152)": (896, 1152),
    "9:16 Tall (768x1344)": (768, 1344),
    "3:2 Landscape (1216x832)": (1216, 832),
    "4:3 Landscape (1152x896)": (1152, 896),
    "16:9 Wide (1344x768)": (1344, 768),
    "21:9 Cinema (1536x640)": (1536, 640),
    "Custom": (1024, 1024),
}

REGION_PALETTE: Tuple[str, ...] = (
    "#ff6b6b",  # Coral Red
    "#4ecdc4",  # Teal Cyan
    "#ffd166",  # Warm Gold
    "#a78bfa",  # Soft Violet
    "#38bdf8",  # Sky Blue
    "#fb7185",  # Rose Pink
    "#34d399",  # Emerald
    "#f97316",  # Tangerine
    "#c084fc",  # Orchid
    "#22d3ee",  # Aqua
    "#facc15",  # Sun Yellow
    "#818cf8",  # Indigo
)

DEFAULT_REGION: Dict[str, Any] = {
    "id": "r1",
    "name": "Region 1",
    "color": REGION_PALETTE[0],
    "enabled": True,
    "solo": False,
    "shape": "rect",  # "rect" | "polygon" | "brush"
    "rect": {"x": 0.0, "y": 0.0, "w": 0.5, "h": 1.0},
    "polygon": [],
    "brush_png": "",
    "positive": "",
    "negative": "",
    "weight": 1.0,
    "feather": 0.06,
    "start_step": 0.0,
    "end_step": 0.80,
    "cutout": False,
    "lora_strength": 1.0,
    "loras": [],
    "moss_label": "object",  # "object" | "character" | "text"
    "moss_text": "",
    "moss_tags": [],
    "moss_palette": [],
}

# Built-in 1-click split templates (normalized [0, 1] coordinates)
LAYOUT_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "1 Full Canvas (Single Prompt / No Split)": [
        {"name": "Full Canvas", "shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, "cutout": False},
    ],
    "2 Columns (Left / Right)": [
        {"name": "Left Subject", "shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 0.5, "h": 1.0}, "cutout": False, "moss_label": "character"},
        {"name": "Right Subject", "shape": "rect", "rect": {"x": 0.5, "y": 0.0, "w": 0.5, "h": 1.0}, "cutout": False, "moss_label": "character"},
    ],
    "3 Columns (Left / Center / Right)": [
        {"name": "Left", "shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 0.34, "h": 1.0}, "cutout": False, "moss_label": "character"},
        {"name": "Center", "shape": "rect", "rect": {"x": 0.33, "y": 0.0, "w": 0.34, "h": 1.0}, "cutout": False, "moss_label": "character"},
        {"name": "Right", "shape": "rect", "rect": {"x": 0.66, "y": 0.0, "w": 0.34, "h": 1.0}, "cutout": False, "moss_label": "character"},
    ],
    "2 Rows (Top / Bottom)": [
        {"name": "Upper Half", "shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 0.5}, "cutout": False},
        {"name": "Lower Half", "shape": "rect", "rect": {"x": 0.0, "y": 0.5, "w": 1.0, "h": 0.5}, "cutout": False},
    ],
    "2x2 Grid (4 Quadrants)": [
        {"name": "Top-Left", "shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 0.5, "h": 0.5}, "cutout": False},
        {"name": "Top-Right", "shape": "rect", "rect": {"x": 0.5, "y": 0.0, "w": 0.5, "h": 0.5}, "cutout": False},
        {"name": "Bottom-Left", "shape": "rect", "rect": {"x": 0.0, "y": 0.5, "w": 0.5, "h": 0.5}, "cutout": False},
        {"name": "Bottom-Right", "shape": "rect", "rect": {"x": 0.5, "y": 0.5, "w": 0.5, "h": 0.5}, "cutout": False},
    ],
    "Center Subject + Background (Cutout)": [
        {"name": "Background", "shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, "cutout": False, "feather": 0.06, "moss_label": "object"},
        {"name": "Center Subject", "shape": "rect", "rect": {"x": 0.25, "y": 0.12, "w": 0.50, "h": 0.82}, "cutout": True, "feather": 0.10, "moss_label": "character"},
    ],
    "Two Subjects + Background (Cutout)": [
        {"name": "Background", "shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}, "cutout": False, "feather": 0.06, "moss_label": "object"},
        {"name": "Left Character", "shape": "rect", "rect": {"x": 0.06, "y": 0.14, "w": 0.41, "h": 0.82}, "cutout": True, "feather": 0.10, "moss_label": "character"},
        {"name": "Right Character", "shape": "rect", "rect": {"x": 0.53, "y": 0.14, "w": 0.41, "h": 0.82}, "cutout": True, "feather": 0.10, "moss_label": "character"},
    ],
    "Golden Ratio (Left Focus)": [
        {"name": "Main Focus (Left)", "shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 0.618, "h": 1.0}, "cutout": False},
        {"name": "Secondary (Right)", "shape": "rect", "rect": {"x": 0.618, "y": 0.0, "w": 0.382, "h": 1.0}, "cutout": False},
    ],
    "Golden Ratio (Right Focus)": [
        {"name": "Secondary (Left)", "shape": "rect", "rect": {"x": 0.0, "y": 0.0, "w": 0.382, "h": 1.0}, "cutout": False},
        {"name": "Main Focus (Right)", "shape": "rect", "rect": {"x": 0.382, "y": 0.0, "w": 0.618, "h": 1.0}, "cutout": False},
    ],
}


def make_default_studio_state(width: int = 1024, height: int = 1024) -> Dict[str, Any]:
    """Creates a clean default Regional Studio state with 2-column starter regions."""
    r1 = copy.deepcopy(DEFAULT_REGION)
    r1.update({
        "id": "r1",
        "name": "Left Subject",
        "color": REGION_PALETTE[0],
        "rect": {"x": 0.0, "y": 0.0, "w": 0.5, "h": 1.0},
        "moss_label": "character",
    })
    r2 = copy.deepcopy(DEFAULT_REGION)
    r2.update({
        "id": "r2",
        "name": "Right Subject",
        "color": REGION_PALETTE[1],
        "rect": {"x": 0.5, "y": 0.0, "w": 0.5, "h": 1.0},
        "moss_label": "character",
    })
    return {
        "version": 1,
        "width": int(width),
        "height": int(height),
        "aspect_ratio": "1:1 (1024x1024)",
        "global_positive": "",
        "global_negative": "",
        "base_background_prompt": "",
        "inheritance_mode": INHERITANCE_MODES[0],
        "base_weight": 0.25,
        "anti_bleed_strength": 0.0,
        "anti_bleed_end": 0.35,
        "smooth_release_width": 0.12,
        "global_loras": [],
        "moss_mode": "auto",  # "auto" | "native_bbox" | "attention_masks"
        "moss_canvas": "single",  # "single" | "multi_panel" | "collage"
        "moss_meta": [],
        "moss_palette": [],
        "regions": [r1, r2],
    }


def sanitize_lora_list(raw_list: Any) -> List[Dict[str, Any]]:
    """Sanitizes a LoRA stack list (`global_loras` or per-region `loras`)."""
    out: List[Dict[str, Any]] = []
    if not isinstance(raw_list, list):
        return out
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name or name.lower() == "none":
            continue
        sm = float(max(-5.0, min(5.0, float(item.get("strength_model", 0.8)))))
        sc = float(max(-5.0, min(5.0, float(item.get("strength_clip", sm)))))
        en = bool(item.get("enabled", True))
        out.append({
            "name": name,
            "strength_model": sm,
            "strength_clip": sc,
            "enabled": en,
        })
    return out


def sanitize_region(raw: Dict[str, Any], idx: int = 0) -> Dict[str, Any]:
    """Normalizes a single region dictionary to guarantee safe types and bounds."""
    out = copy.deepcopy(DEFAULT_REGION)
    if isinstance(raw, dict):
        out.update(raw)

    out["id"] = str(out.get("id") or f"r{idx + 1}")
    out["name"] = str(out.get("name") or f"Region {idx + 1}")
    color = str(out.get("color") or REGION_PALETTE[idx % len(REGION_PALETTE)])
    if not re.match(r"^#[0-9a-fA-F]{6}$", color):
        color = REGION_PALETTE[idx % len(REGION_PALETTE)]
    out["color"] = color
    out["enabled"] = bool(out.get("enabled", True))
    out["solo"] = bool(out.get("solo", False))

    shape = str(out.get("shape", "rect")).lower()
    if shape not in ("rect", "polygon", "brush"):
        shape = "rect"
    out["shape"] = shape

    rect = out.get("rect") if isinstance(out.get("rect"), dict) else {}
    rx = float(max(0.0, min(1.0, float(rect.get("x", 0.0)))))
    ry = float(max(0.0, min(1.0, float(rect.get("y", 0.0)))))
    rw = float(max(0.0, min(1.0 - rx, float(rect.get("w", 0.5)))))
    rh = float(max(0.0, min(1.0 - ry, float(rect.get("h", 1.0)))))
    out["rect"] = {"x": rx, "y": ry, "w": rw, "h": rh}

    poly = out.get("polygon")
    clean_poly: List[List[float]] = []
    if isinstance(poly, list):
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                px = float(max(0.0, min(1.0, float(pt[0]))))
                py = float(max(0.0, min(1.0, float(pt[1]))))
                clean_poly.append([px, py])
    out["polygon"] = clean_poly
    out["brush_png"] = str(out.get("brush_png") or "")

    out["positive"] = str(out.get("positive") or "")
    out["negative"] = str(out.get("negative") or "")
    out["weight"] = float(max(0.0, min(5.0, float(out.get("weight", 1.0)))))
    out["feather"] = float(max(0.0, min(0.45, float(out.get("feather", 0.06)))))
    start_s = float(max(0.0, min(1.0, float(out.get("start_step", 0.0)))))
    end_s = float(max(0.0, min(1.0, float(out.get("end_step", 0.80)))))
    if end_s < start_s:
        end_s = start_s
    out["start_step"] = start_s
    out["end_step"] = end_s
    out["cutout"] = bool(out.get("cutout", False))
    out["lora_strength"] = float(max(0.0, min(3.0, float(out.get("lora_strength", 1.0)))))
    out["loras"] = sanitize_lora_list(out.get("loras"))
    moss_lbl = str(out.get("moss_label") or "object").strip().lower()
    if moss_lbl not in ("character", "object", "text"):
        moss_lbl = "object"
    out["moss_label"] = moss_lbl
    out["moss_text"] = str(out.get("moss_text") or "")
    out["moss_tags"] = [str(s).strip() for s in (out.get("moss_tags") or []) if str(s).strip()] if isinstance(out.get("moss_tags"), list) else []
    out["moss_palette"] = [str(s).strip() for s in (out.get("moss_palette") or []) if str(s).strip()] if isinstance(out.get("moss_palette"), list) else []
    return out


def parse_studio_state(raw_json: str | Dict[str, Any]) -> Dict[str, Any]:
    """Parses and sanitizes the Studio JSON string or dict into a valid state object."""
    base = make_default_studio_state()
    data: Dict[str, Any] = {}
    if isinstance(raw_json, dict):
        data = raw_json
    elif isinstance(raw_json, str) and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                data = parsed
        except Exception:
            data = {}

    if not data:
        return base

    out = copy.deepcopy(base)
    out["version"] = int(data.get("version", 1))
    out["width"] = max(64, min(8192, int(data.get("width", 1024))))
    out["height"] = max(64, min(8192, int(data.get("height", 1024))))
    out["aspect_ratio"] = str(data.get("aspect_ratio", "1:1 (1024x1024)"))
    out["global_positive"] = str(data.get("global_positive", ""))
    out["global_negative"] = str(data.get("global_negative", ""))
    out["base_background_prompt"] = str(data.get("base_background_prompt", ""))
    mode = str(data.get("inheritance_mode", INHERITANCE_MODES[0]))
    out["inheritance_mode"] = mode if mode in INHERITANCE_MODES else INHERITANCE_MODES[0]
    out["base_weight"] = float(max(0.0, min(2.0, float(data.get("base_weight", 0.25)))))
    out["anti_bleed_strength"] = float(max(0.0, min(1.0, float(data.get("anti_bleed_strength", 0.0)))))
    out["anti_bleed_end"] = float(max(0.0, min(1.0, float(data.get("anti_bleed_end", 0.35)))))
    out["smooth_release_width"] = float(max(0.0, min(0.5, float(data.get("smooth_release_width", 0.12)))))
    out["global_loras"] = sanitize_lora_list(data.get("global_loras"))

    moss_mode = str(data.get("moss_mode", "auto")).strip().lower()
    out["moss_mode"] = moss_mode if moss_mode in ("auto", "native_bbox", "single_prompt", "attention_masks") else "auto"
    moss_canvas = str(data.get("moss_canvas", "single")).strip().lower()
    out["moss_canvas"] = moss_canvas if moss_canvas in ("single", "multi_panel", "collage") else "single"
    out["moss_meta"] = [str(s).strip() for s in (data.get("moss_meta") or []) if str(s).strip()] if isinstance(data.get("moss_meta"), list) else []
    out["moss_palette"] = [str(s).strip() for s in (data.get("moss_palette") or []) if str(s).strip()] if isinstance(data.get("moss_palette"), list) else []

    raw_regions = data.get("regions")
    if isinstance(raw_regions, list):
        out["regions"] = [sanitize_region(r, idx) for idx, r in enumerate(raw_regions)]
    return out


# ---------------------------------------------------------------------------
# Split-Prompting Syntax Parser (COUPLE / BREAK / ADDCOL / ADDROW / MASK)
# ---------------------------------------------------------------------------

_DELIM_PATTERN = re.compile(
    r"(?:^|\s+)(ADDBASE|GLOBAL|ADDROW|ADDCOL|COUPLE|BREAK)(?:\s+|$)",
    re.IGNORECASE,
)
_MASK_DIRECTIVE = re.compile(
    r"\bMASK\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)",
    re.IGNORECASE,
)
_REGION_DIRECTIVE = re.compile(
    r"\bREGION\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)",
    re.IGNORECASE,
)
_STEP_DIRECTIVE = re.compile(
    r"\bSTEP\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)",
    re.IGNORECASE,
)
_FEATHER_DIRECTIVE = re.compile(
    r"\bFEATHER\(\s*([0-9.]+)\s*\)",
    re.IGNORECASE,
)
_WEIGHT_DIRECTIVE = re.compile(
    r"\bWEIGHT\(\s*([0-9.]+)\s*\)",
    re.IGNORECASE,
)
_NAME_DIRECTIVE = re.compile(
    r"\bNAME\(\s*([^)]+?)\s*\)",
    re.IGNORECASE,
)
_CUTOUT_DIRECTIVE = re.compile(r"\bCUTOUT\b", re.IGNORECASE)
_NEG_SPLIT = re.compile(r"(?:^|\n|\s+)(?:NEG:|--neg\s+)", re.IGNORECASE)


def _extract_region_directives(text: str) -> Tuple[str, str, Dict[str, Any]]:
    """
    Extracts inline directives from a single region prompt chunk:
    - `NEG: ...` or `--neg ...` -> per-region negative prompt
    - `MASK(x1, y1, x2, y2[, weight])` (corners)
    - `REGION(x, y, w, h[, weight])` (origin + size)
    - `STEP(start, end)`
    - `FEATHER(amount)`
    - `WEIGHT(w)`
    - `NAME(label)`
    - `CUTOUT`
    """
    neg_prompt = ""
    pos_text = text

    neg_match = _NEG_SPLIT.search(pos_text)
    if neg_match:
        neg_prompt = pos_text[neg_match.end():].strip()
        pos_text = pos_text[:neg_match.start()].strip()

    meta: Dict[str, Any] = {}

    m = _MASK_DIRECTIVE.search(pos_text)
    if m:
        x1, y1, x2, y2 = float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        meta["rect"] = {"x": x1, "y": y1, "w": max(0.01, x2 - x1), "h": max(0.01, y2 - y1)}
        if m.group(5) is not None:
            meta["weight"] = float(m.group(5))
        pos_text = (pos_text[:m.start()] + " " + pos_text[m.end():]).strip()

    m = _REGION_DIRECTIVE.search(pos_text)
    if m:
        rx, ry, rw, rh = float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
        meta["rect"] = {"x": rx, "y": ry, "w": max(0.01, rw), "h": max(0.01, rh)}
        if m.group(5) is not None:
            meta["weight"] = float(m.group(5))
        pos_text = (pos_text[:m.start()] + " " + pos_text[m.end():]).strip()

    m = _STEP_DIRECTIVE.search(pos_text)
    if m:
        meta["start_step"] = float(m.group(1))
        meta["end_step"] = float(m.group(2))
        pos_text = (pos_text[:m.start()] + " " + pos_text[m.end():]).strip()

    m = _FEATHER_DIRECTIVE.search(pos_text)
    if m:
        meta["feather"] = float(m.group(1))
        pos_text = (pos_text[:m.start()] + " " + pos_text[m.end():]).strip()

    m = _WEIGHT_DIRECTIVE.search(pos_text)
    if m:
        meta["weight"] = float(m.group(1))
        pos_text = (pos_text[:m.start()] + " " + pos_text[m.end():]).strip()

    m = _NAME_DIRECTIVE.search(pos_text)
    if m:
        meta["name"] = m.group(1).strip()
        pos_text = (pos_text[:m.start()] + " " + pos_text[m.end():]).strip()

    if _CUTOUT_DIRECTIVE.search(pos_text):
        meta["cutout"] = True
        pos_text = _CUTOUT_DIRECTIVE.sub("", pos_text).strip()

    pos_text = re.sub(r"[ \t]+", " ", pos_text).strip(" ,\n")
    neg_prompt = re.sub(r"[ \t]+", " ", neg_prompt).strip(" ,\n")
    return pos_text, neg_prompt, meta


def has_split_syntax(prompt: str) -> bool:
    """Returns True if the prompt string contains any Split-Prompting delimiters."""
    if not prompt or not isinstance(prompt, str):
        return False
    return bool(
        _DELIM_PATTERN.search(prompt)
        or _MASK_DIRECTIVE.search(prompt)
        or _REGION_DIRECTIVE.search(prompt)
    )


def parse_split_prompt_syntax(
    prompt: str,
    default_feather: float = 0.06,
    default_end_step: float = 0.80,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Parses a unified Split-Prompting string into `(global_positive, regions)`.

    Supported patterns:
    1. `Global style... ADDBASE Region 1... ADDCOL Region 2...`
    2. `Region 1... COUPLE Region 2... COUPLE Region 3...` (auto-splits columns)
    3. `Row 1 Col 1 ADDCOL Row 1 Col 2 ADDROW Row 2 Col 1 ADDCOL Row 2 Col 2` (2D grid!)
    4. `Global... BREAK MASK(0.0, 0.1, 0.5, 1.0) Left Char... BREAK MASK(0.5, 0.1, 1.0, 1.0) Right Char...`
    5. Inline region controls: `STEP(0.0, 0.75)`, `FEATHER(0.08)`, `WEIGHT(1.2)`, `NAME(Alice)`, `CUTOUT`, `NEG: blue hair`.
    """
    if not prompt or not prompt.strip():
        return "", []

    # Tokenize by delimiters while keeping delimiter tags
    tokens: List[Tuple[str, str]] = []
    pos = 0
    current_tag = "START"
    for m in _DELIM_PATTERN.finditer(prompt):
        chunk = prompt[pos:m.start()].strip()
        if chunk or current_tag != "START":
            tokens.append((current_tag, chunk))
        current_tag = m.group(1).upper()
        pos = m.end()
    tail = prompt[pos:].strip()
    if tail or current_tag != "START":
        tokens.append((current_tag, tail))

    if not tokens:
        return prompt.strip(), []

    global_pos = ""
    # Organize regions into a 2D list of rows -> columns
    rows: List[List[Tuple[str, str, Dict[str, Any]]]] = []
    first_tag, first_text = tokens[0]

    # Decide whether the leading chunk before the first delimiter is Global or Region 1:
    # - If the second token is ADDBASE / GLOBAL -> explicit base block!
    # - If first token is START and next token is ADDBASE -> first is global, ADDBASE is first region (A1111 style)
    # - If first token is GLOBAL -> first is global
    # - If first token is START and next is COUPLE/ADDCOL/ADDROW/BREAK:
    #     * If first_text has explicit MASK/REGION -> it's Region 1
    #     * If next is BREAK and there are >= 3 chunks AND first_text has no MASK while others have MASK -> first is Global
    #     * Otherwise classic Forge Couple / A1111: chunk 0 is Region 1!
    idx = 0
    if first_tag in ("GLOBAL", "ADDBASE"):
        global_pos = first_text
        idx = 1
    elif len(tokens) >= 2 and tokens[1][0] == "ADDBASE":
        # A1111 convention: `<base prompt> ADDBASE <region 1> ADDCOL <region 2>`
        global_pos = first_text
        idx = 1
    elif (
        first_tag == "START"
        and len(tokens) >= 2
        and not _MASK_DIRECTIVE.search(first_text)
        and not _REGION_DIRECTIVE.search(first_text)
        and any(_MASK_DIRECTIVE.search(t[1]) or _REGION_DIRECTIVE.search(t[1]) for t in tokens[1:])
    ):
        # First chunk has no explicit coordinates while subsequent chunks do -> treat first as global
        global_pos = first_text
        idx = 1

    while idx < len(tokens):
        tag, raw_chunk = tokens[idx]
        idx += 1
        if tag == "GLOBAL":
            global_pos = f"{global_pos}, {raw_chunk}".strip(" ,") if global_pos else raw_chunk
            continue
        if not raw_chunk.strip():
            continue

        pos_txt, neg_txt, meta = _extract_region_directives(raw_chunk)
        if not rows:
            rows.append([(pos_txt, neg_txt, meta)])
        elif tag == "ADDROW":
            rows.append([(pos_txt, neg_txt, meta)])
        else:
            # ADDCOL, COUPLE, BREAK, ADDBASE -> add column to current row
            rows[-1].append((pos_txt, neg_txt, meta))

    # Convert 2D grid rows into normalized RegionSpecs
    regions: List[Dict[str, Any]] = []
    num_rows = max(1, len(rows))
    reg_counter = 0
    for r_i, row in enumerate(rows):
        num_cols = max(1, len(row))
        y0 = r_i / num_rows
        rh = 1.0 / num_rows
        for c_i, (pos_txt, neg_txt, meta) in enumerate(row):
            x0 = c_i / num_cols
            rw = 1.0 / num_cols
            rect = meta.get("rect", {"x": x0, "y": y0, "w": rw, "h": rh})
            reg = sanitize_region(
                {
                    "id": f"r{reg_counter + 1}",
                    "name": meta.get("name", f"Region {reg_counter + 1}"),
                    "color": REGION_PALETTE[reg_counter % len(REGION_PALETTE)],
                    "enabled": True,
                    "solo": False,
                    "shape": "rect",
                    "rect": rect,
                    "positive": pos_txt,
                    "negative": neg_txt,
                    "weight": meta.get("weight", 1.0),
                    "feather": meta.get("feather", default_feather),
                    "start_step": meta.get("start_step", 0.0),
                    "end_step": meta.get("end_step", default_end_step),
                    "cutout": meta.get("cutout", False),
                },
                idx=reg_counter,
            )
            regions.append(reg)
            reg_counter += 1

    return global_pos, regions


# ---------------------------------------------------------------------------
# Mask Rasterization, Feathering, Cutout & Normalized Composition
# ---------------------------------------------------------------------------

def _separable_gaussian_blur_2d(mask: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Fast separable 2D Gaussian blur on a `[1, 1, H, W]` or `[N, 1, H, W]` float tensor.
    Uses reflect padding so border edges don't artificially darken.
    """
    if sigma <= 1e-3:
        return mask
    radius = max(1, int(math.ceil(sigma * 3.0)))
    # Clamp radius so reflect padding never exceeds dimension - 1
    h, w = mask.shape[-2], mask.shape[-1]
    max_r = max(1, min(h - 1, w - 1))
    radius = min(radius, max_r)
    if radius <= 0:
        return mask

    coords = torch.arange(-radius, radius + 1, device=mask.device, dtype=torch.float32)
    kernel_1d = torch.exp(-0.5 * (coords / max(sigma, 1e-4)) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    c = mask.shape[1]
    kx = kernel_1d.view(1, 1, 1, -1).expand(c, 1, 1, -1).to(mask.dtype)
    ky = kernel_1d.view(1, 1, -1, 1).expand(c, 1, -1, 1).to(mask.dtype)

    out = F.pad(mask, (radius, radius, 0, 0), mode="reflect")
    out = F.conv2d(out, kx, groups=c)
    out = F.pad(out, (0, 0, radius, radius), mode="reflect")
    out = F.conv2d(out, ky, groups=c)
    return out.clamp(0.0, 1.0)


def _decode_brush_png(brush_png: str, height: int, width: int) -> Optional[torch.Tensor]:
    """Decodes a base64 PNG brush mask (with or without data URL prefix) to `[H, W]` float32 in `[0, 1]`."""
    if not brush_png or not isinstance(brush_png, str):
        return None
    try:
        payload = brush_png
        if "," in payload:
            payload = payload.split(",", 1)[1]
        raw_bytes = base64.b64decode(payload)
        img = Image.open(io.BytesIO(raw_bytes))
        if img.mode in ("RGBA", "LA"):
            # Use alpha channel if present and non-constant, else luminance
            alpha = np.asarray(img.getchannel("A"), dtype=np.float32) / 255.0
            gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
            arr = alpha if (alpha.max() > 0.0 and alpha.min() < 0.99) else gray
        else:
            arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        t = F.interpolate(t, size=(height, width), mode="bilinear", align_corners=False)
        return t[0, 0].clamp(0.0, 1.0)
    except Exception:
        return None


def rasterize_region_mask(
    region: Dict[str, Any],
    height: int,
    width: int,
    external_mask: Optional[torch.Tensor] = None,
    apply_feather: bool = True,
) -> torch.Tensor:
    """
    Rasterizes a single `RegionSpec` (rect, polygon, brush, or external MASK override)
    into a `[H, W]` float32 tensor in `[0.0, 1.0]` with optional Gaussian feathering.
    """
    mask: Optional[torch.Tensor] = None

    if external_mask is not None:
        m = external_mask.detach().float()
        if m.ndim == 3:
            m = m[0]
        elif m.ndim == 4:
            m = m[0, 0]
        if m.shape[-2:] != (height, width):
            m = F.interpolate(m.unsqueeze(0).unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0, 0]
        mask = m.clamp(0.0, 1.0)
    else:
        shape = region.get("shape", "rect")
        if shape == "brush":
            mask = _decode_brush_png(region.get("brush_png", ""), height, width)

        if mask is None and shape == "polygon":
            pts = region.get("polygon") or []
            if len(pts) >= 3:
                img = Image.new("L", (width, height), 0)
                draw = ImageDraw.Draw(img)
                px_pts = [(float(p[0]) * width, float(p[1]) * height) for p in pts]
                draw.polygon(px_pts, fill=255)
                mask = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)

        if mask is None:
            # Default: rectangle
            rect = region.get("rect") or {"x": 0.0, "y": 0.0, "w": 0.5, "h": 1.0}
            x0 = int(round(float(rect.get("x", 0.0)) * width))
            y0 = int(round(float(rect.get("y", 0.0)) * height))
            x1 = int(round((float(rect.get("x", 0.0)) + float(rect.get("w", 0.5))) * width))
            y1 = int(round((float(rect.get("y", 0.0)) + float(rect.get("h", 1.0))) * height))
            x0 = max(0, min(width, x0))
            x1 = max(0, min(width, x1))
            y0 = max(0, min(height, y0))
            y1 = max(0, min(height, y1))
            mask = torch.zeros((height, width), dtype=torch.float32)
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 1.0

    feather = float(region.get("feather", 0.0))
    if apply_feather and feather > 1e-4:
        # Feather radius scales proportionally with the shorter canvas dimension
        sigma_px = feather * float(min(height, width)) * 0.35
        mask = _separable_gaussian_blur_2d(mask.unsqueeze(0).unsqueeze(0), sigma_px)[0, 0]

    return mask.clamp(0.0, 1.0)


def filter_active_regions(regions: List[Dict[str, Any]]) -> List[Tuple[int, Dict[str, Any]]]:
    """
    Applies Mute (`enabled`) and Solo (`solo`) toggles.
    Returns list of `(original_index, region_dict)` for active regions.
    """
    enabled = [(i, r) for i, r in enumerate(regions) if r.get("enabled", True)]
    soloed = [(i, r) for i, r in enabled if r.get("solo", False)]
    return soloed if soloed else enabled


def compose_region_masks(
    regions: List[Dict[str, Any]],
    height: int,
    width: int,
    external_masks: Optional[Dict[int, torch.Tensor]] = None,
    apply_feather: bool = True,
) -> List[torch.Tensor]:
    """
    Rasterizes all given regions (ordered bottom-to-top) and applies per-region
    **Cutout (Occlude Below)**: any region with `cutout=True` smoothly punches
    its mask out of all lower-index regions beneath it (`lower *= (1 - upper)`).

    Returns a list of `[H, W]` float32 tensors in `[0.0, 1.0]`, aligned with `regions`.
    """
    ext = external_masks or {}
    masks: List[torch.Tensor] = [
        rasterize_region_mask(r, height, width, external_mask=ext.get(i), apply_feather=apply_feather)
        for i, r in enumerate(regions)
    ]

    # Top-down Cutout occlusion pass: higher-index cutout regions occlude lower-index regions
    occluder = torch.zeros((height, width), dtype=torch.float32)
    for i in range(len(regions) - 1, -1, -1):
        m = masks[i]
        if occluder.max().item() > 1e-6:
            m = m * (1.0 - occluder).clamp(0.0, 1.0)
            masks[i] = m
        if regions[i].get("cutout", False):
            # Union of upper cutout occluders
            occluder = torch.clamp(occluder + masks[i] - occluder * masks[i], 0.0, 1.0)

    return masks


def compute_normalized_attention_weights(
    region_masks: torch.Tensor,
    region_weights: torch.Tensor,
    region_gates: torch.Tensor,
    base_weight: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes exact partition-of-unity spatial weights for Base + K Regions:
    - `region_masks`: `[K, L]` float tensor in `[0, 1]` (already cutout-occluded & feathered)
    - `region_weights`: `[K]` float tensor >= 0
    - `region_gates`: `[K]` float tensor in `[0, 1]` (timestep window gate)
    - `base_weight`: float >= 0 (base blend inside covered areas)

    Returns `(base_alpha, region_alphas)`:
    - `base_alpha`: `[L]` float tensor
    - `region_alphas`: `[K, L]` float tensor
    Such that `base_alpha + region_alphas.sum(dim=0) == 1.0` everywhere!
    """
    eps = 1e-6
    k_count, seq_len = region_masks.shape
    if k_count == 0:
        return (
            torch.ones((seq_len,), device=region_masks.device, dtype=region_masks.dtype),
            region_masks,
        )

    eff_masks = region_masks * region_gates.view(k_count, 1)  # [K, L]
    # Total spatial coverage of active (gated) regions in [0, 1] via clamped sum so a
    # 50/50 feathered seam between two adjacent regions (`0.5 + 0.5 = 1.0`) stays at
    # coverage=1.0 instead of dropping to max=0.5 and causing a 2.5x base-prompt seam spike!
    coverage = eff_masks.sum(dim=0).clamp(0.0, 1.0)  # [L]
    weighted_regions = eff_masks * region_weights.view(k_count, 1)  # [K, L]

    # Uncovered canvas gets full 1.0 base weight; covered canvas gets `base_weight`
    base_raw = (1.0 - coverage) + coverage * float(max(0.0, base_weight))  # [L]
    total = base_raw + weighted_regions.sum(dim=0) + eps  # [L]

    base_alpha = base_raw / total
    region_alphas = weighted_regions / total.unsqueeze(0)
    return base_alpha, region_alphas


# ---------------------------------------------------------------------------
# Visual Color-Coded Preview Renderer
# ---------------------------------------------------------------------------

def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (255, 107, 107)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def render_region_preview_image(
    regions: List[Dict[str, Any]],
    masks: List[torch.Tensor],
    width: int,
    height: int,
    reference_image: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Renders a clean, color-coded ComfyUI `IMAGE` (`[1, H, W, 3]` float32 in `[0, 1]`)
    visualizing all active regions, soft feathered boundaries, optional reference backdrop,
    and region name labels.
    """
    # Cap preview resolution to <= 1024px on longest edge for speed
    scale = min(1.0, 1024.0 / max(1, max(width, height)))
    pw = max(64, int(round(width * scale)))
    ph = max(64, int(round(height * scale)))

    if reference_image is not None and isinstance(reference_image, torch.Tensor):
        ref = reference_image.detach().cpu().float()
        if ref.ndim == 4:
            ref = ref[0]
        ref_chw = ref.permute(2, 0, 1).unsqueeze(0)
        ref_res = F.interpolate(ref_chw, size=(ph, pw), mode="bilinear", align_corners=False)[0]
        canvas = (ref_res.permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.float32)
        # Slightly darken backdrop so colored masks pop cleanly
        canvas = canvas * 0.62
    else:
        # Clean dark studio checkerboard grid
        canvas = np.full((ph, pw, 3), 24.0, dtype=np.float32)
        grid = 32
        yy, xx = np.mgrid[0:ph, 0:pw]
        checker = (((xx // grid) + (yy // grid)) % 2) == 0
        canvas[checker] = 32.0

    # Blend region masks
    for idx, (reg, mask_t) in enumerate(zip(regions, masks)):
        m = mask_t.detach().cpu().float()
        if m.shape != (ph, pw):
            m = F.interpolate(m.unsqueeze(0).unsqueeze(0), size=(ph, pw), mode="bilinear", align_corners=False)[0, 0]
        m_np = m.clamp(0.0, 1.0).numpy()
        if m_np.max() <= 1e-4:
            continue

        r_c, g_c, b_c = _hex_to_rgb(reg.get("color", REGION_PALETTE[idx % len(REGION_PALETTE)]))
        alpha = (m_np * 0.45)[..., None]
        color_arr = np.array([r_c, g_c, b_c], dtype=np.float32)[None, None, :]
        canvas = canvas * (1.0 - alpha) + color_arr * alpha

        # Crisp contour edge at 0.5 threshold
        binary = (m_np >= 0.45).astype(np.float32)
        grad_x = np.abs(np.diff(binary, axis=1, prepend=binary[:, :1]))
        grad_y = np.abs(np.diff(binary, axis=0, prepend=binary[:1, :]))
        edge = np.clip(grad_x + grad_y, 0.0, 1.0)
        edge_mask = edge > 0.1
        canvas[edge_mask] = color_arr[0, 0]

    pil_img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil_img)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    # Draw region badges at mask centroids
    for idx, (reg, mask_t) in enumerate(zip(regions, masks)):
        m = mask_t.detach().cpu().float()
        if m.shape != (ph, pw):
            m = F.interpolate(m.unsqueeze(0).unsqueeze(0), size=(ph, pw), mode="bilinear", align_corners=False)[0, 0]
        m_np = m.numpy()
        ys, xs = np.where(m_np >= 0.35)
        if len(xs) == 0:
            continue
        cx = int(np.mean(xs))
        cy = int(np.mean(ys))
        label = f"R{idx + 1}: {reg.get('name', f'Region {idx + 1}')}"
        if reg.get("cutout", False):
            label += " [Cutout]"
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        bx0 = max(4, min(pw - tw - 12, cx - tw // 2 - 4))
        by0 = max(4, min(ph - th - 10, cy - th // 2 - 3))
        r_c, g_c, b_c = _hex_to_rgb(reg.get("color", REGION_PALETTE[idx % len(REGION_PALETTE)]))
        draw.rounded_rectangle([bx0, by0, bx0 + tw + 10, by0 + th + 6], radius=4, fill=(18, 20, 26), outline=(r_c, g_c, b_c), width=2)
        draw.text((bx0 + 5, by0 + 3), label, fill=(245, 247, 252), font=font)

    out_np = np.asarray(pil_img, dtype=np.float32) / 255.0
    return torch.from_numpy(out_np).unsqueeze(0)
