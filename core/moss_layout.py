"""
MOSS-Image / Kromoss Native BBox Layout Compiler, Converter, Repair & Enhancer Specs.

Clean-room Python implementation compatible with OpenMOSS/MOSS-Image's
`moss-image-prompt-enhancer` schema & ComfyUI's native `MOSSImageLayoutPrompt` format:
  - Authoring draft format: `abs` / `xyxy` top-left pixel coordinates `[x1, y1, x2, y2]`
    with explicit `width` and `height` (positive multiples of 16).
  - Compiled model format: compact single-line JSON with `abs_centralized` / `yxyx`
    integer boxes `[y1_c, x1_c, y2_c, x2_c]` centered on `(W // 2, H // 2)` and
    canvas dimensions omitted.
"""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple


MOSS_ALLOWED_LABELS = ("character", "object", "text")
MOSS_ALLOWED_CANVAS = ("single", "multi_panel", "collage")
MOSS_MODES = ("auto", "native_bbox", "single_prompt", "attention_masks")


# ---------------------------------------------------------------------------
# System Prompts (Adapted from OpenMOSS moss-image-prompt-enhancer spec)
# ---------------------------------------------------------------------------

MOSS_ENHANCE_LOCKED_BOXES_SYSTEM_PROMPT = """You are a MOSS-Image / Kromoss visual prompt director.
You will receive a JSON Layout draft containing a global scene `summary`, a `width`/`height` canvas, and a list of spatial `items` with fixed `label` and `bbox` (`[x1, y1, x2, y2]` top-left pixel coordinates).

Your job is to enrich and rewrite `summary.caption` and each item's `caption` into vivid, concrete, cohesive visual prose tailored for MOSS-Image / Kromoss, while STRICTLY preserving the user's spatial layout and intent.

Rules:
1. Return ONLY a single valid JSON object matching the exact input schema (`width`, `height`, `bbox_coord_space`: "abs", `bbox_format`: "xyxy", `summary`, `items`). Do NOT output markdown fences, explanations, or commentary.
2. NEVER change `width`, `height`, `bbox_coord_space`, `bbox_format`, item count, item order, or any item's `bbox` or `label`.
3. For any item with `label == "text"` that already has a `text` string, preserve its exact literal `text` characters verbatim (including capitalization, punctuation, and line breaks). Describe only its typography, surface material, color, and finish inside `caption`.
4. Describe visible choices concretely: subject appearance, clothing/pose/action, setting, lighting, materials, camera/framing, palette, and mood. Keep all regions visually unified in style and lighting.
5. Never invent quality-tag spam ("masterpiece, best quality, 8k"), never mention JSON or bounding boxes inside `caption` fields, and never add unknown fields (`id`, `name`, `children`, `parent`)."""


MOSS_AUTO_LAYOUT_SYSTEM_PROMPT = """You are a MOSS-Image / Kromoss prompt and spatial layout designer.
Turn the user's request into a concrete UTF-8 JSON prompt draft for MOSS-Image / Kromoss.

Choose the output format:
- Use a Caption JSON `{"caption": "..."}` for ordinary single-subject scenes, portraits, or illustrations where explicit box placement is unnecessary.
- Use a Layout JSON when specific text placement, posters, multi-character positioning, split panels, or controlled spatial relationships benefit from bounding boxes.

When writing a Caption JSON:
- Output strictly `{"caption": "..."}` with cohesive, concrete visual prose describing subject, action, appearance, setting, camera/framing, medium, lighting, materials, and palette. Quote any visible wording verbatim.

When writing a Layout JSON:
- Output strictly a JSON object with keys: `width`, `height`, `bbox_coord_space` ("abs"), `bbox_format` ("xyxy"), `summary`, and `items`.
- `summary` has `caption` (required global visual description), and optional `meta` (array of medium/genre tags), `canvas` ("single", "multi_panel", or "collage"), and `palette`.
- `items` is a flat non-empty array. Each item has:
  - `label`: strictly one of `"character"`, `"object"`, or `"text"`
  - `caption`: concrete visible description (for `"text"`, describe typography, color, alignment, and surface finish)
  - `bbox`: `[x_min, y_min, x_max, y_max]` in actual top-left pixels within `0..width` and `0..height` (do NOT center or normalize coordinates!)
  - `text`: REQUIRED when `label == "text"`, containing exact literal characters (`\\n` for line breaks).
- Optional item keys: `tags` (string array), `palette` (string array). Do NOT add `id`, `name`, `children`, `parent`, or notes.
- Preserve every subject, count, relationship, medium, and exact text requested by the user. Avoid redundant quality-tag spam and never mention JSON or boxes inside `caption` fields.
- Output ONLY valid JSON with no surrounding prose or markdown."""


MOSS_FORCE_LAYOUT_SYSTEM_PROMPT = """You are a MOSS-Image / Kromoss spatial layout designer.
Convert the user's request into a concrete Pixel Layout JSON draft using `abs` / `xyxy` coordinates (`[x_min, y_min, x_max, y_max]` from top-left `(0, 0)` within `0..width` and `0..height`).

Required JSON structure:
{
  "width": <int multiple of 16>,
  "height": <int multiple of 16>,
  "bbox_coord_space": "abs",
  "bbox_format": "xyxy",
  "summary": {
    "caption": "<rich global description of scene, medium, lighting, palette, composition>",
    "canvas": "single"
  },
  "items": [
    {
      "label": "character" | "object" | "text",
      "caption": "<rich visible description of this element>",
      "bbox": [x1, y1, x2, y2]
    }
  ]
}

Rules:
1. Do NOT center coordinates or convert to `yxyx`; always use top-left pixel `[x1, y1, x2, y2]` in `0..width` and `0..height`.
2. Every `label == "text"` item MUST include `"text"` with exact visible characters (`\\n` for line breaks) and `"caption"` describing typography/color/finish.
3. Optional fields: `summary.meta`, `summary.palette`, `items[i].tags`, `items[i].palette`. NEVER add `id`, `name`, `children`, or `parent`.
4. Never mention JSON, boxes, or quality-tag spam inside `caption`. Output ONLY the raw JSON object."""


MOSS_FORCE_CAPTION_SYSTEM_PROMPT = """You are a MOSS-Image / Kromoss prompt enhancer.
Expand the user's request into a vivid, cohesive MOSS-Image caption in natural English prose (preserving any quoted visible text verbatim in its original language).

Describe visible details concretely: subject and pose/action, clothing/appearance, setting, camera/framing, medium, lighting, materials, textures, color palette, and mood. Avoid comma-separated quality-tag spam ("masterpiece, best quality, 8k") and avoid mentioning JSON or coordinates.

Output strictly a single UTF-8 JSON object:
{"caption": "..."}
with no extra keys and no surrounding text."""


PROMPT_KNOWLEDGE_MODES = [
    "Auto (Full for External / Compact for Embedded)",
    "Full MOSS/Kromoss Skill + Examples",
    "Compact MOSS Schema Only",
    "Off (Custom System Prompt Only)",
]


MOSS_FULL_KNOWLEDGE_ADDENDUM = """### Full MOSS-Image / Kromoss Prompting Knowledge & Examples

1. **Caption vs Layout Selection Rules:**
   - Emit `{"caption": "..."}` for single-subject portraits, landscapes, creatures, or simple illustrations where prose positioning suffices.
   - Emit a Layout JSON (`width`, `height`, `bbox_coord_space`: "abs", `bbox_format`: "xyxy", `summary`, `items`) when the scene calls for explicit signage/typography, multi-character left/right/center blocking, split panels (`canvas: "multi_panel"`), or collages (`canvas: "collage"`).

2. **Prose & Visual Cohesiveness:**
   - Write natural, concrete descriptive prose — never Danbooru/e621 tag lists (`1girl`, `masterpiece`, `best quality`, `8k`, `highly detailed`), and never mention JSON, prompts, or bounding boxes inside captions.
   - Unify style, camera lens/angle, lighting direction/color temperature, textures, and color palette across `summary.caption` and all `items`.
   - Specify clear, modest wardrobe and clean framing whenever human or anthropomorphic characters appear.

3. **Spatial Box Budgeting (`abs` / `xyxy` Pixel Space):**
   - Use top-left pixel coordinates `[x1, y1, x2, y2]` strictly inside `0..width` and `0..height` with `x1 < x2` and `y1 < y2`.
   - Leave clean outer margins (>=4% of canvas edge) unless an item intentionally bleeds to frame edge; keep distinct subjects well separated with realistic proportions.
   - Place `"text"` boxes in clean signage, banner, sky, or negative-space zones so they do not cover faces or key focal details. For `"multi_panel"` / `"collage"`, leave thin gutters between panels.

4. **Literal Typography (`label: "text"`):**
   - Every `"text"` item MUST include `"text"` with the exact characters to render (`\\n` for explicit line breaks) and `"caption"` describing lettering style, material, color, and alignment.

5. **Valid Reference Examples (SFW):**
   - **Example Caption JSON:**
     ```json
     {"caption": "Warm editorial watercolor and ink illustration of a red fox botanist wearing a olive canvas apron and spectacles while pressing dried ferns inside a sunlit conservatory, diffused morning light streaming through arched iron-framed glass panes onto terracotta pots and moss-covered stone tables."}
     ```
   - **Example Layout JSON (1216x832 canvas):**
     ```json
     {
       "width": 1216,
       "height": 832,
       "bbox_coord_space": "abs",
       "bbox_format": "xyxy",
       "summary": {
         "caption": "Warm painterly storybook poster of an antique timber library at dusk lit by amber sconces and twilight arched windows, rich mahogany and brass palette.",
         "meta": ["storybook illustration", "poster"],
         "canvas": "single"
       },
       "items": [
         {
           "label": "text",
           "text": "THE LANTERN ARCHIVE",
           "caption": "Embossed antique gold serif title lettering centered across a dark walnut header plaque at the top.",
           "bbox": [216, 48, 1000, 152]
         },
         {
           "label": "character",
           "caption": "Left-side scholar owl in a tailored navy wool coat and brass monocle turning pages of a leather folio.",
           "bbox": [96, 200, 560, 784]
         },
         {
           "label": "character",
           "caption": "Right-side traveler hound in a russet satchel jacket holding up a glowing brass oil lantern toward the shelves.",
           "bbox": [656, 200, 1120, 784]
         }
       ]
     }
     ```"""


def build_moss_system_prompt(
    base_mode_prompt: str,
    prompt_knowledge: str = PROMPT_KNOWLEDGE_MODES[0],
    custom_system_prompt: str = "",
    llm_backend: str = "",
) -> str:
    """
    Assembles the effective system prompt sent to either Embedded Qwen3.5-9B CLIP
    or External OpenAI-compatible LLMs (`llama.cpp`, Ollama, OpenRouter, OpenAI, etc.).
    """
    pk = str(prompt_knowledge or PROMPT_KNOWLEDGE_MODES[0]).strip()
    custom = str(custom_system_prompt or "").strip()
    if pk.startswith("Off"):
        return custom

    is_external = str(llm_backend or "").startswith("External")
    use_full = pk.startswith("Full") or (pk.startswith("Auto") and is_external)

    parts = [str(base_mode_prompt or "").strip()]
    if use_full:
        parts.append(MOSS_FULL_KNOWLEDGE_ADDENDUM.strip())
    if custom:
        parts.append(
            "Additional User System Instructions (follow these while strictly preserving the required JSON output format):\n"
            + custom
        )
    return "\n\n".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Coordinate Conversion & Exact OpenMOSS Compiler
# ---------------------------------------------------------------------------

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_fields(value: Any, allowed: set, required: set, location: str) -> None:
    _require(isinstance(value, dict), f"{location} must be an object")
    unknown = set(value.keys()) - allowed
    missing = required - set(value.keys())
    _require(not unknown, f"{location}: unknown fields {sorted(unknown)}")
    _require(not missing, f"{location}: missing fields {sorted(missing)}")


def _check_nonempty_text(value: Any, location: str) -> None:
    _require(isinstance(value, str) and bool(value.strip()), f"{location} must be nonempty text")


def _check_string_list(value: Any, location: str) -> None:
    _require(isinstance(value, list), f"{location} must be an array")
    for idx, item in enumerate(value):
        _check_nonempty_text(item, f"{location}[{idx}]")


def abs_xyxy_to_centered_yxyx(
    box: List[float],
    width: int,
    height: int,
    location: str = "bbox",
) -> List[int]:
    """
    Converts top-left pixel `[x1, y1, x2, y2]` to MOSS-Image / Kromoss centered
    integer `[y1_c, x1_c, y2_c, x2_c]`, enclosing fractional pixel edges with
    `floor` (top/left) and `ceil` (bottom/right) before subtracting `(H // 2, W // 2)`.
    Matches OpenMOSS `compile_prompt.py` and ComfyUI `MOSSImageLayoutPrompt` 1:1.
    """
    _require(
        type(width) is int and width > 0 and width % 16 == 0,
        f"width ({width}) must be a positive integer multiple of 16",
    )
    _require(
        type(height) is int and height > 0 and height % 16 == 0,
        f"height ({height}) must be a positive integer multiple of 16",
    )
    _require(isinstance(box, (list, tuple)) and len(box) == 4, f"{location} must be [x1,y1,x2,y2]")
    _require(
        all(type(v) in (int, float) and math.isfinite(v) for v in box),
        f"{location} must contain four finite numbers",
    )
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    _require(x1 < x2 and y1 < y2, f"{location} must have positive width and height")
    _require(
        0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height,
        f"{location} ({[x1, y1, x2, y2]}) exceeds the {width}x{height} canvas",
    )
    result = [
        math.floor(round(y1, 9)) - height // 2,
        math.floor(round(x1, 9)) - width // 2,
        math.ceil(round(y2, 9)) - height // 2,
        math.ceil(round(x2, 9)) - width // 2,
    ]
    _require(result[0] < result[2] and result[1] < result[3], f"{location} is too small at export precision")
    return result


def centered_yxyx_to_abs_xyxy(
    box: List[float],
    width: int,
    height: int,
) -> List[float]:
    """
    Inverse helper converting MOSS centered `[y1_c, x1_c, y2_c, x2_c]` back into
    top-left pixel `[x1, y1, x2, y2]` clamped within `[0, width] x [0, height]`.
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return [0.0, 0.0, float(width), float(height)]
    y1_c, x1_c, y2_c, x2_c = [float(v) for v in box]
    x1 = max(0.0, min(float(width - 1), x1_c + (width // 2)))
    y1 = max(0.0, min(float(height - 1), y1_c + (height // 2)))
    x2 = max(x1 + 1.0, min(float(width), x2_c + (width // 2)))
    y2 = max(y1 + 1.0, min(float(height), y2_c + (height // 2)))
    return [x1, y1, x2, y2]


def compile_moss_layout_draft(draft: Dict[str, Any]) -> str:
    """
    Validates a MOSS-Image / Kromoss caption or `abs`/`xyxy` layout draft and
    compiles it into either plain caption text or single-line `abs_centralized`/`yxyx` JSON.
    """
    _require(isinstance(draft, dict), "Draft must be a JSON object")
    if "caption" in draft:
        _check_fields(draft, {"caption"}, {"caption"}, "Caption draft")
        _check_nonempty_text(draft["caption"], "caption")
        return str(draft["caption"]).strip()

    root_fields = {"width", "height", "bbox_coord_space", "bbox_format", "summary", "items"}
    _check_fields(draft, root_fields, root_fields, "Layout draft")
    width, height = draft["width"], draft["height"]
    _require(type(width) is int and width > 0 and width % 16 == 0,
             "width must be a positive integer multiple of 16")
    _require(type(height) is int and height > 0 and height % 16 == 0,
             "height must be a positive integer multiple of 16")
    _require(draft["bbox_coord_space"] == "abs", "Draft bbox_coord_space must be abs")
    _require(draft["bbox_format"] == "xyxy", "Draft bbox_format must be xyxy")

    summary = draft["summary"]
    _check_fields(summary, {"caption", "meta", "canvas", "palette"}, {"caption"}, "summary")
    _check_nonempty_text(summary["caption"], "summary.caption")
    if "canvas" in summary:
        _require(summary["canvas"] in MOSS_ALLOWED_CANVAS,
                 "summary.canvas must be single, multi_panel or collage")
    for key in ("meta", "palette"):
        if key in summary:
            _check_string_list(summary[key], f"summary.{key}")

    items = draft["items"]
    _require(isinstance(items, list) and bool(items), "items must be a nonempty flat array")
    compiled_items: List[Dict[str, Any]] = []
    for idx, item in enumerate(items):
        loc = f"items[{idx}]"
        _check_fields(item, {"label", "caption", "bbox", "text", "tags", "palette"},
                      {"label", "caption", "bbox"}, loc)
        _require(item["label"] in ("object", "character", "text"),
                 f"{loc}.label must be object, character or text")
        _check_nonempty_text(item["caption"], f"{loc}.caption")
        if item["label"] == "text":
            _require("text" in item, f"{loc}: text items require literal text")
        if "text" in item:
            _check_nonempty_text(item["text"], f"{loc}.text")
        for key in ("tags", "palette"):
            if key in item:
                _check_string_list(item[key], f"{loc}.{key}")

        compiled_item: Dict[str, Any] = {}
        for key, value in item.items():
            if key == "bbox":
                compiled_item[key] = abs_xyxy_to_centered_yxyx(value, width, height, f"{loc}.bbox")
            else:
                compiled_item[key] = value
        compiled_items.append(compiled_item)

    result = {
        "summary": summary,
        "items": compiled_items,
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


# ---------------------------------------------------------------------------
# Regional Studio State <-> MOSS Draft Converters
# ---------------------------------------------------------------------------

def _clean_str_list(raw: Any) -> List[str]:
    if isinstance(raw, str):
        return [s.strip() for s in raw.split(",") if s.strip()]
    if isinstance(raw, list):
        return [str(s).strip() for s in raw if isinstance(s, (str, int, float)) and str(s).strip()]
    return []


def extract_region_bbox_px(
    region: Dict[str, Any],
    width: int,
    height: int,
    region_mask: Optional[Any] = None,
    has_external_mask: bool = False,
) -> List[int]:
    """
    Extracts tight `[x1, y1, x2, y2]` pixel bounding box from a Studio region
    (`rect`, `polygon`, `brush`, or an external SAM2/custom 2D `region_mask` tensor).
    Guaranteed to lie within `[0, width] x [0, height]` with >= 2px size.
    """
    w_px = _align_dim_16(int(width))
    h_px = _align_dim_16(int(height))

    shape = str(region.get("shape", "rect")).lower()
    x1_n, y1_n, x2_n, y2_n = None, None, None, None

    # 0. External SAM2 / custom mask takes top priority over rect/polygon defaults!
    use_mask_bbox = (
        region_mask is not None
        and (
            bool(has_external_mask)
            or shape == "brush"
            or shape not in ("rect", "polygon")
            or ("rect" not in region and "polygon" not in region)
        )
    )
    if use_mask_bbox:
        try:
            m = region_mask.detach().cpu()
            if m.ndim > 2:
                m = m.reshape(-1, m.shape[-2], m.shape[-1])[0]
            mh, mw = int(m.shape[0]), int(m.shape[1])
            thresh = 0.20 if has_external_mask else 0.05
            nz = (m > thresh).nonzero(as_tuple=False)
            if nz.numel() == 0 and thresh > 0.05:
                nz = (m > 0.05).nonzero(as_tuple=False)
            if nz.numel() > 0:
                y_min = float(nz[:, 0].min().item()) / float(max(1, mh))
                y_max = float(nz[:, 0].max().item() + 1) / float(max(1, mh))
                x_min = float(nz[:, 1].min().item()) / float(max(1, mw))
                x_max = float(nz[:, 1].max().item() + 1) / float(max(1, mw))
                x1_n, y1_n, x2_n, y2_n = x_min, y_min, x_max, y_max
        except Exception:
            pass

    # 1. Tight bbox from polygon vertices when shape is polygon
    if (x1_n is None) and shape == "polygon":
        poly = region.get("polygon") or []
        if isinstance(poly, list) and len(poly) >= 3:
            xs = [float(p[0]) for p in poly if isinstance(p, (list, tuple)) and len(p) >= 2]
            ys = [float(p[1]) for p in poly if isinstance(p, (list, tuple)) and len(p) >= 2]
            if xs and ys:
                x1_n, x2_n = min(xs), max(xs)
                y1_n, y2_n = min(ys), max(ys)

    # 2. Fallback / standard rect
    if x1_n is None:
        rc = region.get("rect") if isinstance(region.get("rect"), dict) else {}
        rx = float(rc.get("x", 0.0))
        ry = float(rc.get("y", 0.0))
        rw = float(rc.get("w", 0.5))
        rh = float(rc.get("h", 1.0))
        x1_n, y1_n = rx, ry
        x2_n, y2_n = rx + rw, ry + rh

    x1_n = max(0.0, min(1.0, x1_n))
    y1_n = max(0.0, min(1.0, y1_n))
    x2_n = max(0.0, min(1.0, x2_n))
    y2_n = max(0.0, min(1.0, y2_n))

    x1 = int(round(x1_n * w_px))
    y1 = int(round(y1_n * h_px))
    x2 = int(round(x2_n * w_px))
    y2 = int(round(y2_n * h_px))

    x1 = max(0, min(w_px - 2, x1))
    y1 = max(0, min(h_px - 2, y1))
    x2 = max(x1 + 2, min(w_px, x2))
    y2 = max(y1 + 2, min(h_px, y2))
    return [x1, y1, x2, y2]


def _align_dim_16(v: int) -> int:
    return max(16, int(round(float(v) / 16.0)) * 16)


def studio_state_to_moss_draft(
    state: Dict[str, Any],
    width: Optional[int] = None,
    height: Optional[int] = None,
    active_regions: Optional[List[Dict[str, Any]]] = None,
    region_masks: Optional[List[Any]] = None,
    external_mask_indices: Optional[set] = None,
) -> Dict[str, Any]:
    """
    Converts a Regional Studio state dictionary into a MOSS-Image `abs`/`xyxy`
    draft dict (or `{"caption": ...}` if no valid regional items exist).
    """
    eff_w = _align_dim_16(width if width is not None else int(state.get("width", 1024)))
    eff_h = _align_dim_16(height if height is not None else int(state.get("height", 1024)))

    global_pos = str(state.get("global_positive") or "").strip()
    base_bg = str(state.get("base_background_prompt") or "").strip()
    if global_pos and base_bg and base_bg.lower() not in global_pos.lower():
        summary_caption = f"{global_pos.rstrip('. ')}. {base_bg}"
    else:
        summary_caption = global_pos or base_bg

    if active_regions is None:
        raw_regions = state.get("regions") or []
        solos = [r for r in raw_regions if r.get("enabled", True) and r.get("solo", False)]
        regions_to_use = solos if solos else [r for r in raw_regions if r.get("enabled", True)]
    else:
        regions_to_use = active_regions

    items: List[Dict[str, Any]] = []
    for idx, reg in enumerate(regions_to_use):
        pos_txt = str(reg.get("positive") or "").strip()
        lbl = str(reg.get("moss_label") or "object").strip().lower()
        if lbl not in MOSS_ALLOWED_LABELS:
            lbl = "object"
        lit_text = str(reg.get("moss_text") or "").strip()

        if lbl == "text":
            if not lit_text and not pos_txt:
                continue
            if not lit_text:
                lit_text = pos_txt
            if not pos_txt:
                pos_txt = f'Crisp legible display lettering reading "{lit_text}".'
        elif not pos_txt:
            continue

        mask_t = region_masks[idx] if (region_masks is not None and idx < len(region_masks)) else None
        is_ext_mask = bool(external_mask_indices and idx in external_mask_indices)
        bbox_px = extract_region_bbox_px(reg, eff_w, eff_h, region_mask=mask_t, has_external_mask=is_ext_mask)
        item: Dict[str, Any] = {
            "label": lbl,
            "caption": pos_txt,
            "bbox": bbox_px,
        }
        if lbl == "text":
            item["text"] = lit_text
        tags = _clean_str_list(reg.get("moss_tags"))
        if tags:
            item["tags"] = tags
        pal = _clean_str_list(reg.get("moss_palette"))
        if pal:
            item["palette"] = pal
        items.append(item)

    if not items:
        return {"caption": summary_caption or "A richly detailed illustration."}

    if not summary_caption:
        summary_caption = "A cohesive scene featuring " + ", ".join(
            str(r.get("name") or f"subject {i + 1}") for i, r in enumerate(regions_to_use[:4])
        ) + "."

    summary: Dict[str, Any] = {"caption": summary_caption}
    canvas = str(state.get("moss_canvas") or "single").strip().lower()
    if canvas in MOSS_ALLOWED_CANVAS and canvas != "single":
        summary["canvas"] = canvas
    elif "moss_canvas" in state and canvas in MOSS_ALLOWED_CANVAS:
        summary["canvas"] = canvas
    meta = _clean_str_list(state.get("moss_meta"))
    if meta:
        summary["meta"] = meta
    g_pal = _clean_str_list(state.get("moss_palette"))
    if g_pal:
        summary["palette"] = g_pal

    return {
        "width": eff_w,
        "height": eff_h,
        "bbox_coord_space": "abs",
        "bbox_format": "xyxy",
        "summary": summary,
        "items": items,
    }


def compile_studio_state_to_moss_prompt(
    state: Dict[str, Any],
    width: Optional[int] = None,
    height: Optional[int] = None,
    active_regions: Optional[List[Dict[str, Any]]] = None,
    region_masks: Optional[List[Any]] = None,
    external_mask_indices: Optional[set] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Builds a MOSS `abs`/`xyxy` draft from Studio state and compiles it to model-ready text/JSON."""
    draft = studio_state_to_moss_draft(
        state=state,
        width=width,
        height=height,
        active_regions=active_regions,
        region_masks=region_masks,
        external_mask_indices=external_mask_indices,
    )
    compiled = compile_moss_layout_draft(draft)
    return compiled, draft


def moss_draft_or_compiled_to_studio_state(
    raw_json_or_dict: Any,
    width: int = 1024,
    height: int = 1024,
    base_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Imports either a MOSS `abs`/`xyxy` draft OR a compiled `abs_centralized`/`yxyx`
    JSON string/dict (or `{"caption": ...}`) into a Regional Studio state dict.
    """
    state = copy.deepcopy(base_state) if isinstance(base_state, dict) else {}
    eff_w = _align_dim_16(width)
    eff_h = _align_dim_16(height)

    data: Optional[Dict[str, Any]] = None
    if isinstance(raw_json_or_dict, dict):
        data = raw_json_or_dict
    elif isinstance(raw_json_or_dict, str) and raw_json_or_dict.strip():
        try:
            parsed = json.loads(raw_json_or_dict.strip())
            if isinstance(parsed, dict):
                data = parsed
        except Exception:
            state["width"] = eff_w
            state["height"] = eff_h
            state["global_positive"] = raw_json_or_dict.strip()
            return state

    if not data:
        return state

    if "caption" in data and "items" not in data:
        state["width"] = eff_w
        state["height"] = eff_h
        state["global_positive"] = str(data.get("caption") or "").strip()
        return state

    if isinstance(data.get("width"), int) and data["width"] >= 16:
        eff_w = _align_dim_16(int(data["width"]))
    if isinstance(data.get("height"), int) and data["height"] >= 16:
        eff_h = _align_dim_16(int(data["height"]))

    state["width"] = eff_w
    state["height"] = eff_h

    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    if summary.get("caption"):
        state["global_positive"] = str(summary["caption"]).strip()
    if summary.get("canvas") in MOSS_ALLOWED_CANVAS:
        state["moss_canvas"] = summary["canvas"]
    if "meta" in summary:
        state["moss_meta"] = _clean_str_list(summary.get("meta"))
    if "palette" in summary:
        state["moss_palette"] = _clean_str_list(summary.get("palette"))

    coord_space = str(data.get("bbox_coord_space") or "abs").lower()
    bbox_fmt = str(data.get("bbox_format") or "xyxy").lower()
    is_centered_yxyx = (coord_space == "abs_centralized" or bbox_fmt == "yxyx")

    palette_colors = (
        "#ff6b6b", "#4ecdc4", "#ffd166", "#a78bfa",
        "#38bdf8", "#fb7185", "#34d399", "#f97316",
        "#c084fc", "#22d3ee", "#facc15", "#818cf8",
    )

    regions: List[Dict[str, Any]] = []
    for idx, item in enumerate(data.get("items") or []):
        if not isinstance(item, dict):
            continue
        raw_box = item.get("bbox")
        if is_centered_yxyx:
            x1, y1, x2, y2 = centered_yxyx_to_abs_xyxy(raw_box, eff_w, eff_h)
        elif isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            x1, y1, x2, y2 = [float(v) for v in raw_box]
            # Auto-detect normalized 0..1 boxes if someone pasted normalized coords
            if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.05 and x2 > x1 and y2 > y1:
                x1, x2 = x1 * eff_w, x2 * eff_w
                y1, y2 = y1 * eff_h, y2 * eff_h
        else:
            x1, y1, x2, y2 = 0.0, 0.0, float(eff_w), float(eff_h)

        rx = max(0.0, min(1.0, x1 / float(eff_w)))
        ry = max(0.0, min(1.0, y1 / float(eff_h)))
        rw = max(0.01, min(1.0 - rx, (x2 - x1) / float(eff_w)))
        rh = max(0.01, min(1.0 - ry, (y2 - y1) / float(eff_h)))

        lbl = str(item.get("label") or "character").lower()
        if lbl not in MOSS_ALLOWED_LABELS:
            lbl = "object"
        lbl_title = {"character": "Character", "object": "Object", "text": "Text"}.get(lbl, "Region")

        regions.append({
            "id": f"r{idx + 1}",
            "name": f"{lbl_title} {idx + 1}",
            "color": palette_colors[idx % len(palette_colors)],
            "enabled": True,
            "solo": False,
            "shape": "rect",
            "rect": {"x": round(rx, 4), "y": round(ry, 4), "w": round(rw, 4), "h": round(rh, 4)},
            "polygon": [],
            "brush_png": "",
            "positive": str(item.get("caption") or "").strip(),
            "negative": "",
            "weight": 1.0,
            "feather": 0.06,
            "start_step": 0.0,
            "end_step": 0.80,
            "cutout": False,
            "lora_strength": 1.0,
            "loras": [],
            "moss_label": lbl,
            "moss_text": str(item.get("text") or "").strip(),
            "moss_tags": _clean_str_list(item.get("tags")),
            "moss_palette": _clean_str_list(item.get("palette")),
        })

    if regions:
        state["regions"] = regions
    return state


def build_moss_hires_global_caption(source: Any) -> str:
    """
    Synthesizes a **coordinate-free** natural-language prompt for `DiT Highres Fix`
    and `Smart Detailer (SAM3)` from either a MOSS draft/compiled dict/JSON or a
    Regional Studio state dict. Ensures upscaled passes (1.5x-2x) and face/hand
    crops never receive stale 1024px JSON bounding boxes!
    """
    data: Optional[Dict[str, Any]] = None
    if isinstance(source, dict):
        data = source
    elif isinstance(source, str):
        s = source.strip()
        if not s:
            return ""
        if s.startswith("{"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                return s
        else:
            return s

    if not data:
        return ""

    if "caption" in data and "items" not in data and "regions" not in data:
        return str(data.get("caption") or "").strip()

    parts: List[str] = []
    if "summary" in data or "items" in data:
        summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
        sc = str(summary.get("caption") or "").strip()
        if sc:
            parts.append(sc.rstrip(". ") + ".")
        for item in data.get("items") or []:
            if not isinstance(item, dict):
                continue
            cap = str(item.get("caption") or "").strip()
            lbl = str(item.get("label") or "").lower()
            lit = str(item.get("text") or "").strip()
            if lbl == "text" and lit:
                if lit not in cap:
                    if cap:
                        parts.append(f'{cap.rstrip(". ")} reading "{lit}".')
                    else:
                        parts.append(f'Visible text reading "{lit}".')
                elif cap:
                    parts.append(cap.rstrip(". ") + ".")
            elif cap:
                parts.append(cap.rstrip(". ") + ".")
    else:
        # Studio state dict
        gp = str(data.get("global_positive") or "").strip()
        bg = str(data.get("base_background_prompt") or "").strip()
        if gp:
            parts.append(gp.rstrip(". ") + ".")
        if bg and bg.lower() not in gp.lower():
            parts.append(bg.rstrip(". ") + ".")
        raw_regions = data.get("regions") or []
        solos = [r for r in raw_regions if r.get("enabled", True) and r.get("solo", False)]
        regs = solos if solos else [r for r in raw_regions if r.get("enabled", True)]
        for reg in regs:
            pos = str(reg.get("positive") or "").strip()
            lbl = str(reg.get("moss_label") or "").lower()
            lit = str(reg.get("moss_text") or "").strip()
            if lbl == "text" and lit:
                if lit not in pos:
                    if pos:
                        parts.append(f'{pos.rstrip(". ")} reading "{lit}".')
                    else:
                        parts.append(f'Visible text reading "{lit}".')
                elif pos:
                    parts.append(pos.rstrip(". ") + ".")
            elif pos:
                parts.append(pos.rstrip(". ") + ".")

    return " ".join(p for p in parts if p).strip()


# ---------------------------------------------------------------------------
# Resilient LLM Output Parser, Repairer & Locked-Box Enforcer
# ---------------------------------------------------------------------------

def _strip_think_and_fences(raw_text: str) -> Tuple[str, str]:
    """Separates any `<think>...</think>` trace and strips markdown code fences."""
    txt = str(raw_text or "").strip()
    thinking = ""
    if "</think>" in txt:
        head, _, tail = txt.partition("</think>")
        thinking = head.replace("<think>", "", 1).strip()
        txt = tail.strip()
    elif txt.lstrip().startswith("<think>"):
        # Unclosed think tag; preserve content as thinking if no JSON follows
        thinking = txt.replace("<think>", "", 1).strip()
        if "{" not in txt:
            return "", thinking

    # Strip ```json ... ``` or ``` ... ```
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", txt, re.IGNORECASE)
    if fence_match:
        txt = fence_match.group(1).strip()
    return txt, thinking


_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _try_loads_json_dict(text: str) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    try:
        cleaned = _TRAILING_COMMA_RE.sub(r"\1", text)
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return None


def _extract_json_object(text_in: str) -> Optional[Dict[str, Any]]:
    """Extracts the first valid balanced JSON object from `text_in` (tolerating trailing commas & leading prose)."""
    s = str(text_in or "").strip()
    if not s:
        return None
    direct = _try_loads_json_dict(s)
    if direct is not None:
        return direct

    search_from = 0
    while True:
        start = s.find("{", search_from)
        if start < 0:
            return None
        depth = 0
        in_str = False
        esc = False
        matched = False
        for i in range(start, len(s)):
            ch = s[i]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = s[start : i + 1]
                    parsed = _try_loads_json_dict(candidate)
                    if parsed is not None:
                        return parsed
                    search_from = i + 1
                    matched = True
                    break
        if not matched:
            return None


def _normalize_label(raw_label: Any) -> str:
    s = str(raw_label or "").strip().lower()
    if s in MOSS_ALLOWED_LABELS:
        return s
    if s in ("person", "human", "girl", "boy", "woman", "man", "subject", "figure", "animal", "anthro", "creature"):
        return "character"
    if s in ("title", "headline", "heading", "subtitle", "copy", "label", "typography", "sign", "caption_text"):
        return "text"
    return "object"


def _clamp_abs_box(raw_box: Any, width: int, height: int) -> List[float]:
    if isinstance(raw_box, dict):
        if all(k in raw_box for k in ("x1", "y1", "x2", "y2")):
            raw_box = [raw_box["x1"], raw_box["y1"], raw_box["x2"], raw_box["y2"]]
        elif all(k in raw_box for k in ("x_min", "y_min", "x_max", "y_max")):
            raw_box = [raw_box["x_min"], raw_box["y_min"], raw_box["x_max"], raw_box["y_max"]]
        elif all(k in raw_box for k in ("x", "y", "w", "h")):
            try:
                rx, ry = float(raw_box["x"]), float(raw_box["y"])
                raw_box = [rx, ry, rx + float(raw_box["w"]), ry + float(raw_box["h"])]
            except Exception:
                raw_box = None
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return [0.0, 0.0, float(width), float(height)]
    vals: List[float] = []
    for v in raw_box:
        try:
            fv = float(v)
            vals.append(fv if math.isfinite(fv) else 0.0)
        except Exception:
            vals.append(0.0)
    x1, y1, x2, y2 = vals
    # Auto-detect normalized 0..1 coordinates if all <= 1.05
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.05 and x2 > x1 and y2 > y1:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    x1 = max(0.0, min(float(width - 2), x1))
    y1 = max(0.0, min(float(height - 2), y1))
    x2 = max(x1 + 2.0, min(float(width), x2))
    y2 = max(y1 + 2.0, min(float(height), y2))
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def parse_and_repair_llm_moss_output(
    raw_text: str,
    width: int = 1024,
    height: int = 1024,
    locked_draft: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Optional[Dict[str, Any]], List[str]]:
    """
    Parses and repairs raw LLM output into a strictly schema-valid MOSS-Image
    prompt (either plain caption or compiled single-line `abs_centralized`/`yxyx` JSON).

    When `locked_draft` is supplied (`Enhance Studio Regions (Lock Boxes)` mode),
    deterministically locks `width`, `height`, item count, and every item's exact
    `bbox`, `label`, and verbatim `text` while accepting the LLM's enriched captions!

    Returns `(compiled_prompt, repaired_draft_dict_or_None, diagnostics_notes)`.
    """
    eff_w = _align_dim_16(width)
    eff_h = _align_dim_16(height)
    notes: List[str] = []

    clean_txt, _ = _strip_think_and_fences(raw_text)
    obj = _extract_json_object(clean_txt)

    if obj is None:
        if locked_draft is not None:
            notes.append("LLM did not emit valid JSON; fell back to original Studio draft.")
            return compile_moss_layout_draft(locked_draft), copy.deepcopy(locked_draft), notes
        fallback = clean_txt.strip() or str(raw_text or "").strip()
        notes.append("LLM emitted plain text without JSON; using caption directly.")
        return fallback, ({"caption": fallback} if fallback else None), notes

    # Caption-only JSON
    if "caption" in obj and "items" not in obj and locked_draft is None:
        cap = str(obj.get("caption") or "").strip()
        if not cap:
            raise ValueError("LLM caption JSON was empty.")
        repaired = {"caption": cap}
        return compile_moss_layout_draft(repaired), repaired, notes

    # If locked_draft is a caption-only draft
    if locked_draft is not None and "caption" in locked_draft and "items" not in locked_draft:
        new_cap = str(
            obj.get("caption")
            or (obj.get("summary") or {}).get("caption", "")
            or locked_draft["caption"]
        ).strip()
        repaired = {"caption": new_cap}
        return compile_moss_layout_draft(repaired), repaired, notes

    # Layout JSON repair
    if locked_draft is not None:
        eff_w = _align_dim_16(int(locked_draft["width"]))
        eff_h = _align_dim_16(int(locked_draft["height"]))

    raw_summary = obj.get("summary") if isinstance(obj.get("summary"), dict) else {}
    sum_cap = str(raw_summary.get("caption") or obj.get("caption") or "").strip()
    if not sum_cap and locked_draft is not None:
        sum_cap = str(locked_draft["summary"]["caption"]).strip()
        notes.append("Restored empty summary.caption from locked draft.")
    if not sum_cap:
        sum_cap = "A detailed, visually cohesive scene."
        notes.append("Synthesized missing summary.caption.")

    repaired_summary: Dict[str, Any] = {"caption": sum_cap}
    if locked_draft is not None:
        for k in ("meta", "canvas", "palette"):
            if k in locked_draft.get("summary", {}):
                repaired_summary[k] = copy.deepcopy(locked_draft["summary"][k])
    else:
        if raw_summary.get("canvas") in MOSS_ALLOWED_CANVAS:
            repaired_summary["canvas"] = raw_summary["canvas"]
        for k in ("meta", "palette"):
            vals = _clean_str_list(raw_summary.get(k))
            if vals:
                repaired_summary[k] = vals

    raw_items = obj.get("items") if isinstance(obj.get("items"), list) else []
    repaired_items: List[Dict[str, Any]] = []

    if locked_draft is not None:
        # Strict box, label, and verbatim text lock!
        locked_items = locked_draft.get("items") or []
        for idx, l_item in enumerate(locked_items):
            llm_item = raw_items[idx] if (idx < len(raw_items) and isinstance(raw_items[idx], dict)) else {}
            new_cap = str(llm_item.get("caption") or "").strip() or str(l_item["caption"]).strip()
            merged: Dict[str, Any] = {
                "label": l_item["label"],
                "caption": new_cap,
                "bbox": list(l_item["bbox"]),
            }
            if l_item["label"] == "text":
                merged["text"] = l_item["text"]
            for k in ("tags", "palette"):
                if k in l_item:
                    merged[k] = list(l_item[k])
                elif k in llm_item:
                    vals = _clean_str_list(llm_item.get(k))
                    if vals:
                        merged[k] = vals
            repaired_items.append(merged)
        if len(raw_items) != len(locked_items):
            notes.append(f"Locked item count to {len(locked_items)} (LLM returned {len(raw_items)}).")
    else:
        # Freeform LLM layout: repair unknown keys, labels, and out-of-bounds boxes
        is_centered = (
            str(obj.get("bbox_coord_space") or "").lower() == "abs_centralized"
            or str(obj.get("bbox_format") or "").lower() == "yxyx"
        )
        allowed_item_keys = {"label", "caption", "bbox", "text", "tags", "palette"}
        for idx, raw_it in enumerate(raw_items):
            if not isinstance(raw_it, dict):
                continue
            extra_keys = set(raw_it.keys()) - allowed_item_keys
            if extra_keys:
                notes.append(f"Stripped unsupported keys {sorted(extra_keys)} from items[{idx}].")

            lbl = _normalize_label(raw_it.get("label"))
            cap = str(raw_it.get("caption") or "").strip()
            lit = str(raw_it.get("text") or "").strip()
            if lbl == "text":
                if not lit:
                    lit = cap or f"Text {idx + 1}"
                if not cap:
                    cap = f'Legible typography reading "{lit}".'
            elif not cap:
                cap = f"{lbl.capitalize()} element {idx + 1}."

            raw_box = raw_it.get("bbox")
            if is_centered and isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
                box_abs = centered_yxyx_to_abs_xyxy(list(raw_box), eff_w, eff_h)
                box_abs = [round(v, 2) for v in box_abs]
            else:
                box_abs = _clamp_abs_box(raw_box, eff_w, eff_h)

            clean_it: Dict[str, Any] = {
                "label": lbl,
                "caption": cap,
                "bbox": box_abs,
            }
            if lbl == "text":
                clean_it["text"] = lit
            for k in ("tags", "palette"):
                vals = _clean_str_list(raw_it.get(k))
                if vals:
                    clean_it[k] = vals
            repaired_items.append(clean_it)

    if not repaired_items:
        notes.append("No valid layout items parsed; compiled as summary caption.")
        repaired_cap = {"caption": sum_cap}
        return compile_moss_layout_draft(repaired_cap), repaired_cap, notes

    repaired_draft: Dict[str, Any] = {
        "width": eff_w,
        "height": eff_h,
        "bbox_coord_space": "abs",
        "bbox_format": "xyxy",
        "summary": repaired_summary,
        "items": repaired_items,
    }
    compiled = compile_moss_layout_draft(repaired_draft)
    return compiled, repaired_draft, notes
