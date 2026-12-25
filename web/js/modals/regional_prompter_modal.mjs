import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

/**
 * ComfyUI Ultimate Refiner — Regional & Split Prompter Studio UI Extension
 *
 * Provides:
 * 1. Compact interactive mini-canvas right on `UltimateRefinerRegionalPrompter` (SDXL) and
 *    `UltimateRefinerDiTRegionalPrompter` (Flow-Matching DiT) nodes (drag & resize boxes directly
 *    on the graph, quick split buttons, live reference backdrop).
 * 2. Full-screen Pop-Out Regional Studio Modal with:
 *    - Rectangles, Freeform Polygons/Lasso (editable vertices), and Brush/Eraser mask painting
 *    - Live Feather edge preview, Cutout occlusion visualization, Undo/Redo (Ctrl+Z / Ctrl+Y)
 *    - Per-region Positive/Negative prompt editors, Mute/Solo toggles, Z-order layering
 *    - Global & Attention Engine controls (Inheritance mode, Base Weight, Anti-Bleed, Smooth Release)
 *    - Dual-mode Split Syntax parser & exporter (ADDBASE / ADDCOL / ADDROW / COUPLE / BREAK / MASK)
 *    - Built-in + Custom saved layout presets (persisted via server API + localStorage fallback)
 *    - Live Reference Image backdrop (auto-fetched from wired reference_image or drag-and-drop/paste)
 */

const NODE_TYPE_STUDIO = "UltimateRefinerRegionalPrompter";
const NODE_TYPE_DIT_STUDIO = "UltimateRefinerDiTRegionalPrompter";
const STUDIO_NODE_TYPES = new Set([NODE_TYPE_STUDIO, NODE_TYPE_DIT_STUDIO]);
const STORAGE_CUSTOM_PRESETS_KEY = "ur_regional_custom_presets_v1";

const REGION_PALETTE = [
    "#ff6b6b", "#4ecdc4", "#ffd166", "#a78bfa",
    "#38bdf8", "#fb7185", "#34d399", "#f97316",
    "#c084fc", "#22d3ee", "#facc15", "#818cf8",
];

const INHERITANCE_MODES = [
    "Inherit Global Prefix",
    "Pure Separate (Classic)",
    "Global Prefix + Separate Base/BG",
];

const ASPECT_RATIO_PRESETS = {
    "1:1 (1024x1024)": [1024, 1024],
    "2:3 Portrait (832x1216)": [832, 1216],
    "3:4 Portrait (896x1152)": [896, 1152],
    "9:16 Tall (768x1344)": [768, 1344],
    "3:2 Landscape (1216x832)": [1216, 832],
    "4:3 Landscape (1152x896)": [1152, 896],
    "16:9 Wide (1344x768)": [1344, 768],
    "21:9 Cinema (1536x640)": [1536, 640],
    "Match Reference": [1024, 1024],
    "Custom": [1024, 1024],
};

const BUILTIN_TEMPLATES = {
    "1 Full Canvas (Single Prompt / No Split)": [
        { name: "Full Canvas", shape: "rect", rect: { x: 0.0, y: 0.0, w: 1.0, h: 1.0 }, cutout: false },
    ],
    "2 Columns (Left / Right)": [
        { name: "Left Subject", shape: "rect", rect: { x: 0.0, y: 0.0, w: 0.5, h: 1.0 }, cutout: false },
        { name: "Right Subject", shape: "rect", rect: { x: 0.5, y: 0.0, w: 0.5, h: 1.0 }, cutout: false },
    ],
    "3 Columns (Left / Center / Right)": [
        { name: "Left", shape: "rect", rect: { x: 0.0, y: 0.0, w: 0.34, h: 1.0 }, cutout: false },
        { name: "Center", shape: "rect", rect: { x: 0.33, y: 0.0, w: 0.34, h: 1.0 }, cutout: false },
        { name: "Right", shape: "rect", rect: { x: 0.66, y: 0.0, w: 0.34, h: 1.0 }, cutout: false },
    ],
    "2 Rows (Top / Bottom)": [
        { name: "Upper Half", shape: "rect", rect: { x: 0.0, y: 0.0, w: 1.0, h: 0.5 }, cutout: false },
        { name: "Lower Half", shape: "rect", rect: { x: 0.0, y: 0.5, w: 1.0, h: 0.5 }, cutout: false },
    ],
    "2x2 Grid (4 Quadrants)": [
        { name: "Top-Left", shape: "rect", rect: { x: 0.0, y: 0.0, w: 0.5, h: 0.5 }, cutout: false },
        { name: "Top-Right", shape: "rect", rect: { x: 0.5, y: 0.0, w: 0.5, h: 0.5 }, cutout: false },
        { name: "Bottom-Left", shape: "rect", rect: { x: 0.0, y: 0.5, w: 0.5, h: 0.5 }, cutout: false },
        { name: "Bottom-Right", shape: "rect", rect: { x: 0.5, y: 0.5, w: 0.5, h: 0.5 }, cutout: false },
    ],
    "Center Subject + Background (Cutout)": [
        { name: "Background", shape: "rect", rect: { x: 0.0, y: 0.0, w: 1.0, h: 1.0 }, cutout: false, feather: 0.04 },
        { name: "Center Subject", shape: "rect", rect: { x: 0.25, y: 0.12, w: 0.50, h: 0.82 }, cutout: true, feather: 0.07 },
    ],
    "Two Subjects + Background (Cutout)": [
        { name: "Background", shape: "rect", rect: { x: 0.0, y: 0.0, w: 1.0, h: 1.0 }, cutout: false, feather: 0.04 },
        { name: "Left Character", shape: "rect", rect: { x: 0.06, y: 0.14, w: 0.41, h: 0.82 }, cutout: true, feather: 0.07, moss_label: "character" },
        { name: "Right Character", shape: "rect", rect: { x: 0.53, y: 0.14, w: 0.41, h: 0.82 }, cutout: true, feather: 0.07, moss_label: "character" },
    ],
    "Golden Ratio (Left Focus)": [
        { name: "Main Focus (Left)", shape: "rect", rect: { x: 0.0, y: 0.0, w: 0.618, h: 1.0 }, cutout: false },
        { name: "Secondary (Right)", shape: "rect", rect: { x: 0.618, y: 0.0, w: 0.382, h: 1.0 }, cutout: false },
    ],
    "Golden Ratio (Right Focus)": [
        { name: "Secondary (Left)", shape: "rect", rect: { x: 0.0, y: 0.0, w: 0.382, h: 1.0 }, cutout: false },
        { name: "Main Focus (Right)", shape: "rect", rect: { x: 0.382, y: 0.0, w: 0.618, h: 1.0 }, cutout: false },
    ],
};

// ---------------------------------------------------------------------------
// State Helpers & Split-Syntax JS Mirror
// ---------------------------------------------------------------------------

function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
}

function deepClone(obj) {
    return JSON.parse(JSON.stringify(obj));
}

function makeRegion(idx, overrides = {}) {
    return {
        id: overrides.id || `r${Date.now().toString(36)}_${idx}`,
        name: overrides.name || `Region ${idx + 1}`,
        color: overrides.color || REGION_PALETTE[idx % REGION_PALETTE.length],
        enabled: overrides.enabled !== undefined ? !!overrides.enabled : true,
        solo: !!overrides.solo,
        shape: overrides.shape || "rect",
        rect: overrides.rect ? { ...overrides.rect } : { x: 0.15, y: 0.15, w: 0.4, h: 0.7 },
        polygon: Array.isArray(overrides.polygon) ? deepClone(overrides.polygon) : [],
        brush_png: overrides.brush_png || "",
        positive: overrides.positive || "",
        negative: overrides.negative || "",
        weight: overrides.weight !== undefined ? Number(overrides.weight) : 1.0,
        feather: overrides.feather !== undefined ? Number(overrides.feather) : 0.06,
        start_step: overrides.start_step !== undefined ? Number(overrides.start_step) : 0.0,
        end_step: overrides.end_step !== undefined ? Number(overrides.end_step) : 0.80,
        cutout: !!overrides.cutout,
        lora_strength: overrides.lora_strength !== undefined ? Number(overrides.lora_strength) : 1.0,
        loras: Array.isArray(overrides.loras) ? deepClone(overrides.loras) : [],
        moss_label: ["character", "object", "text"].includes(String(overrides.moss_label || "").toLowerCase())
            ? String(overrides.moss_label).toLowerCase()
            : "object",
        moss_text: overrides.moss_text || "",
        moss_tags: Array.isArray(overrides.moss_tags) ? [...overrides.moss_tags] : [],
        moss_palette: Array.isArray(overrides.moss_palette) ? [...overrides.moss_palette] : [],
    };
}

function makeDefaultState() {
    return {
        version: 1,
        width: 1024,
        height: 1024,
        aspect_ratio: "1:1 (1024x1024)",
        global_positive: "",
        global_negative: "",
        base_background_prompt: "",
        inheritance_mode: INHERITANCE_MODES[0],
        base_weight: 0.25,
        anti_bleed_strength: 0.0,
        anti_bleed_end: 0.35,
        smooth_release_width: 0.12,
        global_loras: [],
        moss_mode: "auto",
        moss_canvas: "single",
        moss_meta: [],
        moss_palette: [],
        regions: [
            makeRegion(0, { id: "r1", name: "Left Subject", rect: { x: 0.0, y: 0.0, w: 0.5, h: 1.0 } }),
            makeRegion(1, { id: "r2", name: "Right Subject", rect: { x: 0.5, y: 0.0, w: 0.5, h: 1.0 } }),
        ],
    };
}

function parseState(raw) {
    const def = makeDefaultState();
    if (!raw) return def;
    try {
        const obj = typeof raw === "string" ? JSON.parse(raw) : raw;
        if (!obj || typeof obj !== "object") return def;
        const merged = { ...def, ...obj };
        merged.global_loras = Array.isArray(obj.global_loras) ? deepClone(obj.global_loras) : [];
        merged.moss_mode = ["auto", "native_bbox", "single_prompt", "attention_masks"].includes(String(obj.moss_mode || "").toLowerCase())
            ? String(obj.moss_mode).toLowerCase()
            : "auto";
        merged.moss_canvas = ["single", "multi_panel", "collage"].includes(String(obj.moss_canvas || "").toLowerCase())
            ? String(obj.moss_canvas).toLowerCase()
            : "single";
        merged.moss_meta = Array.isArray(obj.moss_meta) ? [...obj.moss_meta] : [];
        merged.moss_palette = Array.isArray(obj.moss_palette) ? [...obj.moss_palette] : [];
        if (Array.isArray(obj.regions)) {
            merged.regions = obj.regions.map((r, i) => makeRegion(i, r));
        }
        return merged;
    } catch {
        return def;
    }
}

function align16(v) {
    return Math.max(16, Math.floor((Number(v) || 1024) / 16) * 16);
}

function exportStateToMossDraftJS(state) {
    const W = align16(state.width);
    const H = align16(state.height);
    const active = getActiveRegions(state.regions || []);
    const items = [];
    for (const reg of active) {
        const lbl = ["character", "object", "text"].includes(reg.moss_label) ? reg.moss_label : "object";
        let cap = (reg.positive || "").trim();
        let lit = (reg.moss_text || "").trim();
        if (lbl === "text") {
            if (!lit && !cap) continue;
            if (!lit) lit = cap;
            if (!cap) cap = `Crisp legible typography reading "${lit}".`;
        } else if (!cap) {
            continue;
        }
        let x1n, y1n, x2n, y2n;
        if (reg.shape === "polygon" && Array.isArray(reg.polygon) && reg.polygon.length >= 3) {
            const xs = reg.polygon.map((p) => Number(p[0]) || 0);
            const ys = reg.polygon.map((p) => Number(p[1]) || 0);
            x1n = Math.min(...xs); x2n = Math.max(...xs);
            y1n = Math.min(...ys); y2n = Math.max(...ys);
        } else {
            const rc = reg.rect || { x: 0, y: 0, w: 0.5, h: 1.0 };
            x1n = Number(rc.x) || 0; y1n = Number(rc.y) || 0;
            x2n = x1n + (Number(rc.w) || 0.5); y2n = y1n + (Number(rc.h) || 1.0);
        }
        const x1 = clamp(Math.round(x1n * W), 0, W - 2);
        const y1 = clamp(Math.round(y1n * H), 0, H - 2);
        const x2 = clamp(Math.round(x2n * W), x1 + 2, W);
        const y2 = clamp(Math.round(y2n * H), y1 + 2, H);
        const item = { label: lbl, caption: cap, bbox: [x1, y1, x2, y2] };
        if (lbl === "text") item.text = lit;
        if (Array.isArray(reg.moss_tags) && reg.moss_tags.length) item.tags = [...reg.moss_tags];
        if (Array.isArray(reg.moss_palette) && reg.moss_palette.length) item.palette = [...reg.moss_palette];
        items.push(item);
    }
    const gPos = (state.global_positive || "").trim();
    const bBg = (state.base_background_prompt || "").trim();
    const sumCap = (gPos && bBg && !gPos.toLowerCase().includes(bBg.toLowerCase()))
        ? `${gPos.replace(/[. ]+$/, "")}. ${bBg}`
        : (gPos || bBg || "A cohesive detailed scene.");
    if (!items.length) return { caption: sumCap };
    const summary = { caption: sumCap };
    if (state.moss_canvas && ["single", "multi_panel", "collage"].includes(state.moss_canvas)) {
        summary.canvas = state.moss_canvas;
    }
    if (Array.isArray(state.moss_meta) && state.moss_meta.length) summary.meta = [...state.moss_meta];
    if (Array.isArray(state.moss_palette) && state.moss_palette.length) summary.palette = [...state.moss_palette];
    return { width: W, height: H, bbox_coord_space: "abs", bbox_format: "xyxy", summary, items };
}

function compileMossDraftJS(draft) {
    if (!draft || typeof draft !== "object") return "";
    if ("caption" in draft && !("items" in draft)) return String(draft.caption || "").trim();
    const W = align16(draft.width);
    const H = align16(draft.height);
    const items = (draft.items || []).map((it) => {
        const [x1, y1, x2, y2] = (it.bbox || [0, 0, W, H]).map(Number);
        const centered = [
            Math.floor(Number(y1.toFixed(9))) - Math.floor(H / 2),
            Math.floor(Number(x1.toFixed(9))) - Math.floor(W / 2),
            Math.ceil(Number(y2.toFixed(9))) - Math.floor(H / 2),
            Math.ceil(Number(x2.toFixed(9))) - Math.floor(W / 2),
        ];
        const out = { label: it.label || "object", caption: it.caption || "", bbox: centered };
        if (it.label === "text") out.text = it.text || "";
        if (Array.isArray(it.tags) && it.tags.length) out.tags = [...it.tags];
        if (Array.isArray(it.palette) && it.palette.length) out.palette = [...it.palette];
        return out;
    });
    return JSON.stringify({
        summary: draft.summary || { caption: "" },
        items,
        bbox_coord_space: "abs_centralized",
        bbox_format: "yxyx",
    });
}

function importMossJsonToStateJS(rawText, curState) {
    const parsed = JSON.parse(String(rawText || "").trim());
    if (!parsed || typeof parsed !== "object") throw new Error("Expected JSON object");
    if ("caption" in parsed && !("items" in parsed)) {
        return { global_positive: String(parsed.caption || "").trim(), regions: null };
    }
    const W = align16(parsed.width || curState.width || 1024);
    const H = align16(parsed.height || curState.height || 1024);
    const isYxyx = parsed.bbox_coord_space === "abs_centralized" || parsed.bbox_format === "yxyx";
    const sum = parsed.summary || {};
    const regions = (parsed.items || []).map((it, idx) => {
        const b = Array.isArray(it.bbox) && it.bbox.length === 4 ? it.bbox.map(Number) : [0, 0, W, H];
        let x1, y1, x2, y2;
        if (isYxyx) {
            y1 = clamp(b[0] + Math.floor(H / 2), 0, H - 1);
            x1 = clamp(b[1] + Math.floor(W / 2), 0, W - 1);
            y2 = clamp(b[2] + Math.floor(H / 2), y1 + 1, H);
            x2 = clamp(b[3] + Math.floor(W / 2), x1 + 1, W);
        } else {
            [x1, y1, x2, y2] = b;
            if (Math.max(Math.abs(x1), Math.abs(y1), Math.abs(x2), Math.abs(y2)) <= 1.05 && x2 > x1 && y2 > y1) {
                x1 *= W; x2 *= W; y1 *= H; y2 *= H;
            }
            x1 = clamp(x1, 0, W - 1); y1 = clamp(y1, 0, H - 1);
            x2 = clamp(x2, x1 + 1, W); y2 = clamp(y2, y1 + 1, H);
        }
        const lbl = ["character", "object", "text"].includes(String(it.label || "").toLowerCase())
            ? String(it.label).toLowerCase()
            : "object";
        const lblName = lbl === "character" ? "Character" : lbl === "text" ? "Text" : "Object";
        return makeRegion(idx, {
            id: `r${idx + 1}`,
            name: `${lblName} ${idx + 1}`,
            shape: "rect",
            rect: {
                x: Number((x1 / W).toFixed(4)),
                y: Number((y1 / H).toFixed(4)),
                w: Number(((x2 - x1) / W).toFixed(4)),
                h: Number(((y2 - y1) / H).toFixed(4)),
            },
            positive: String(it.caption || "").trim(),
            moss_label: lbl,
            moss_text: String(it.text || "").trim(),
            moss_tags: Array.isArray(it.tags) ? it.tags : [],
            moss_palette: Array.isArray(it.palette) ? it.palette : [],
        });
    });
    return {
        width: parsed.width ? W : curState.width,
        height: parsed.height ? H : curState.height,
        global_positive: String(sum.caption || "").trim() || curState.global_positive,
        moss_canvas: ["single", "multi_panel", "collage"].includes(sum.canvas) ? sum.canvas : curState.moss_canvas,
        moss_meta: Array.isArray(sum.meta) ? sum.meta : curState.moss_meta,
        moss_palette: Array.isArray(sum.palette) ? sum.palette : curState.moss_palette,
        regions,
    };
}

function getActiveRegions(regions) {
    const enabled = regions.filter((r) => r.enabled !== false);
    const soloed = enabled.filter((r) => !!r.solo);
    return soloed.length > 0 ? soloed : enabled;
}

function hexToRgba(hex, alpha) {
    const h = (hex || "#ff6b6b").replace("#", "");
    if (h.length !== 6) return `rgba(255,107,107,${alpha})`;
    const r = parseInt(h.slice(0, 2), 16);
    const g = parseInt(h.slice(2, 4), 16);
    const b = parseInt(h.slice(4, 6), 16);
    return `rgba(${r},${g},${b},${alpha})`;
}

/**
 * Parses Split-Prompting syntax (ADDBASE / GLOBAL / ADDCOL / ADDROW / COUPLE / BREAK / MASK / STEP / FEATHER / CUTOUT / NEG:)
 * into `{ global_positive, regions }`.
 */
function parseSplitSyntaxJS(promptText) {
    const text = (promptText || "").trim();
    if (!text) return { global_positive: "", regions: [] };

    const delimRe = /(?:^|\s+)(ADDBASE|GLOBAL|ADDROW|ADDCOL|COUPLE|BREAK)(?:\s+|$)/gi;
    const tokens = [];
    let pos = 0;
    let curTag = "START";
    let m;
    while ((m = delimRe.exec(text)) !== null) {
        const chunk = text.slice(pos, m.index).trim();
        if (chunk || curTag !== "START") {
            tokens.push([curTag, chunk]);
        }
        curTag = m[1].toUpperCase();
        pos = m.index + m[0].length;
    }
    const tail = text.slice(pos).trim();
    if (tail || curTag !== "START") {
        tokens.push([curTag, tail]);
    }
    if (!tokens.length) return { global_positive: text, regions: [] };

    const maskRe = /\bMASK\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)/i;
    const regRe = /\bREGION\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)/i;
    const stepRe = /\bSTEP\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)/i;
    const featherRe = /\bFEATHER\(\s*([0-9.]+)\s*\)/i;
    const weightRe = /\bWEIGHT\(\s*([0-9.]+)\s*\)/i;
    const nameRe = /\bNAME\(\s*([^)]+?)\s*\)/i;
    const cutoutRe = /\bCUTOUT\b/i;
    const negRe = /(?:^|\n|\s+)(?:NEG:|--neg\s+)/i;

    function extractDirectives(raw) {
        let posTxt = raw;
        let negTxt = "";
        const nm = negRe.exec(posTxt);
        if (nm) {
            negTxt = posTxt.slice(nm.index + nm[0].length).trim();
            posTxt = posTxt.slice(0, nm.index).trim();
        }
        const meta = {};
        let mm = maskRe.exec(posTxt);
        if (mm) {
            const x1 = Math.min(+mm[1], +mm[3]);
            const x2 = Math.max(+mm[1], +mm[3]);
            const y1 = Math.min(+mm[2], +mm[4]);
            const y2 = Math.max(+mm[2], +mm[4]);
            meta.rect = { x: clamp(x1, 0, 1), y: clamp(y1, 0, 1), w: clamp(x2 - x1, 0.01, 1), h: clamp(y2 - y1, 0.01, 1) };
            if (mm[5] !== undefined) meta.weight = +mm[5];
            posTxt = posTxt.replace(maskRe, " ");
        }
        mm = regRe.exec(posTxt);
        if (mm) {
            meta.rect = { x: clamp(+mm[1], 0, 1), y: clamp(+mm[2], 0, 1), w: clamp(+mm[3], 0.01, 1), h: clamp(+mm[4], 0.01, 1) };
            if (mm[5] !== undefined) meta.weight = +mm[5];
            posTxt = posTxt.replace(regRe, " ");
        }
        mm = stepRe.exec(posTxt);
        if (mm) {
            meta.start_step = clamp(+mm[1], 0, 1);
            meta.end_step = clamp(+mm[2], 0, 1);
            posTxt = posTxt.replace(stepRe, " ");
        }
        mm = featherRe.exec(posTxt);
        if (mm) {
            meta.feather = clamp(+mm[1], 0, 0.45);
            posTxt = posTxt.replace(featherRe, " ");
        }
        mm = weightRe.exec(posTxt);
        if (mm) {
            meta.weight = clamp(+mm[1], 0, 5);
            posTxt = posTxt.replace(weightRe, " ");
        }
        mm = nameRe.exec(posTxt);
        if (mm) {
            meta.name = mm[1].trim();
            posTxt = posTxt.replace(nameRe, " ");
        }
        if (cutoutRe.test(posTxt)) {
            meta.cutout = true;
            posTxt = posTxt.replace(cutoutRe, " ");
        }
        posTxt = posTxt.replace(/[ \t]+/g, " ").replace(/^[\s,]+|[\s,]+$/g, "");
        negTxt = negTxt.replace(/[ \t]+/g, " ").replace(/^[\s,]+|[\s,]+$/g, "");
        return { posTxt, negTxt, meta };
    }

    let globalPos = "";
    let idx = 0;
    const [firstTag, firstText] = tokens[0];
    if (firstTag === "GLOBAL" || firstTag === "ADDBASE") {
        globalPos = firstText;
        idx = 1;
    } else if (tokens.length >= 2 && tokens[1][0] === "ADDBASE") {
        globalPos = firstText;
        idx = 1;
    } else if (
        firstTag === "START" &&
        tokens.length >= 2 &&
        !maskRe.test(firstText) &&
        !regRe.test(firstText) &&
        tokens.slice(1).some((t) => maskRe.test(t[1]) || regRe.test(t[1]))
    ) {
        globalPos = firstText;
        idx = 1;
    }

    const rows = [];
    while (idx < tokens.length) {
        const [tag, chunk] = tokens[idx++];
        if (tag === "GLOBAL") {
            globalPos = globalPos ? `${globalPos}, ${chunk}` : chunk;
            continue;
        }
        if (!chunk.trim()) continue;
        const parsed = extractDirectives(chunk);
        if (!rows.length || tag === "ADDROW") {
            rows.push([parsed]);
        } else {
            rows[rows.length - 1].push(parsed);
        }
    }

    const regions = [];
    const numRows = Math.max(1, rows.length);
    let rCounter = 0;
    for (let r = 0; r < rows.length; r++) {
        const row = rows[r];
        const numCols = Math.max(1, row.length);
        for (let c = 0; c < row.length; c++) {
            const { posTxt, negTxt, meta } = row[c];
            const rect = meta.rect || { x: c / numCols, y: r / numRows, w: 1 / numCols, h: 1 / numRows };
            regions.push(makeRegion(rCounter, {
                name: meta.name || `Region ${rCounter + 1}`,
                shape: "rect",
                rect,
                positive: posTxt,
                negative: negTxt,
                weight: meta.weight ?? 1.0,
                feather: meta.feather ?? 0.06,
                start_step: meta.start_step ?? 0.0,
                end_step: meta.end_step ?? 0.80,
                cutout: !!meta.cutout,
            }));
            rCounter++;
        }
    }
    return { global_positive: globalPos, regions };
}

function exportStateToSplitSyntax(state) {
    const lines = [];
    if (state.global_positive && state.global_positive.trim()) {
        lines.push(state.global_positive.trim());
        lines.push("ADDBASE");
    }
    state.regions.forEach((r, idx) => {
        if (idx > 0) lines.push("COUPLE");
        const parts = [];
        const rc = r.rect || { x: 0, y: 0, w: 0.5, h: 1.0 };
        parts.push(`MASK(${rc.x.toFixed(2)}, ${rc.y.toFixed(2)}, ${(rc.x + rc.w).toFixed(2)}, ${(rc.y + rc.h).toFixed(2)})`);
        if (r.name) parts.push(`NAME(${r.name})`);
        if (Math.abs((r.weight ?? 1) - 1) > 0.01) parts.push(`WEIGHT(${r.weight.toFixed(2)})`);
        if (Math.abs((r.feather ?? 0.06) - 0.06) > 0.005) parts.push(`FEATHER(${r.feather.toFixed(2)})`);
        if ((r.start_step ?? 0) > 0.005 || Math.abs((r.end_step ?? 0.8) - 0.8) > 0.005) {
            parts.push(`STEP(${(r.start_step ?? 0).toFixed(2)}, ${(r.end_step ?? 0.8).toFixed(2)})`);
        }
        if (r.cutout) parts.push("CUTOUT");
        let line = `${parts.join(" ")} ${(r.positive || "").trim()}`.trim();
        if (r.negative && r.negative.trim()) {
            line += ` NEG: ${r.negative.trim()}`;
        }
        lines.push(line);
    });
    return lines.join("\n");
}

// ---------------------------------------------------------------------------
// Custom Presets Persistence (Server API + localStorage fallback)
// ---------------------------------------------------------------------------

async function fetchCustomPresets() {
    try {
        const res = await api.fetchApi("/ultimate_refiner/regional_presets");
        if (res.ok) {
            const data = await res.json();
            if (data && typeof data.custom === "object") {
                try { localStorage.setItem(STORAGE_CUSTOM_PRESETS_KEY, JSON.stringify(data.custom)); } catch {}
                return data.custom;
            }
        }
    } catch {}
    try {
        return JSON.parse(localStorage.getItem(STORAGE_CUSTOM_PRESETS_KEY) || "{}");
    } catch {
        return {};
    }
}

async function saveCustomPreset(name, regions) {
    const cleanRegions = regions.map((r) => ({
        name: r.name,
        color: r.color,
        shape: r.shape,
        rect: r.rect,
        polygon: r.polygon,
        brush_png: r.brush_png,
        weight: r.weight,
        feather: r.feather,
        start_step: r.start_step,
        end_step: r.end_step,
        cutout: r.cutout,
        lora_strength: r.lora_strength,
    }));
    try {
        const res = await api.fetchApi("/ultimate_refiner/regional_presets", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "save", name, regions: cleanRegions }),
        });
        if (res.ok) {
            const data = await res.json();
            if (data && data.custom) {
                try { localStorage.setItem(STORAGE_CUSTOM_PRESETS_KEY, JSON.stringify(data.custom)); } catch {}
                return data.custom;
            }
        }
    } catch {}
    const local = await fetchCustomPresets();
    local[name] = cleanRegions;
    try { localStorage.setItem(STORAGE_CUSTOM_PRESETS_KEY, JSON.stringify(local)); } catch {}
    return local;
}

async function deleteCustomPreset(name) {
    try {
        const res = await api.fetchApi("/ultimate_refiner/regional_presets", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "delete", name }),
        });
        if (res.ok) {
            const data = await res.json();
            if (data && data.custom) {
                try { localStorage.setItem(STORAGE_CUSTOM_PRESETS_KEY, JSON.stringify(data.custom)); } catch {}
                return data.custom;
            }
        }
    } catch {}
    const local = await fetchCustomPresets();
    delete local[name];
    try { localStorage.setItem(STORAGE_CUSTOM_PRESETS_KEY, JSON.stringify(local)); } catch {}
    return local;
}

let _cachedAvailableLoras = null;

async function fetchAvailableLoras(forceRefresh = false) {
    if (_cachedAvailableLoras && !forceRefresh) return _cachedAvailableLoras;
    try {
        const res = await api.fetchApi("/ultimate_refiner/loras");
        if (res.ok) {
            const data = await res.json();
            if (Array.isArray(data?.loras)) {
                _cachedAvailableLoras = data.loras;
                return _cachedAvailableLoras;
            }
        }
    } catch {}
    // Fallback to ComfyUI's built-in LoraLoader object_info so LoRAs always load
    try {
        const res = await api.fetchApi("/object_info/LoraLoader");
        if (res.ok) {
            const info = await res.json();
            const list = info?.LoraLoader?.input?.required?.lora_name?.[0];
            if (Array.isArray(list)) {
                _cachedAvailableLoras = list.slice().sort();
                return _cachedAvailableLoras;
            }
        }
    } catch {}
    return _cachedAvailableLoras || [];
}

function countEnabledLoras(state) {
    let n = (state.global_loras || []).filter((l) => l && l.enabled !== false && l.name).length;
    for (const r of (state.regions || [])) {
        if (r.enabled === false) continue;
        n += (r.loras || []).filter((l) => l && l.enabled !== false && l.name).length;
    }
    return n;
}

// ---------------------------------------------------------------------------
// Optional pysssss (ComfyUI-Custom-Scripts) E621 / Danbooru Tag Autocomplete
// ---------------------------------------------------------------------------

let _pysssssAutoCompleteCtor = null;
let _pysssssExtensionsList = null;
let _pysssssHydrated = false;

async function _hydratePysssssWordsIfEmpty(Ctor) {
    if (!Ctor || _pysssssHydrated) return;
    const existingCount = Object.keys(Ctor.globalWords || {}).length;
    if (existingCount > 0) return;
    _pysssssHydrated = true;
    try {
        const res = await api.fetchApi("/pysssss/autocomplete", { cache: "no-store" });
        if (!res || !res.ok) return;
        const text = await res.text();
        if (!text || !text.trim()) return;
        const words = {};
        for (const rawLine of text.split(/\r?\n/)) {
            const line = rawLine.trim();
            if (!line) continue;
            const parts = line.split(",");
            const tag = (parts[0] || "").trim().replace(/^"|"$/g, "");
            if (!tag) continue;
            const prio = parts.length > 2 ? Number(parts[2]) : (parts.length === 2 ? Number(parts[1]) : 0);
            words[tag] = { text: tag, priority: Number.isFinite(prio) ? prio : 0 };
        }
        if (Object.keys(words).length > 0 && typeof Ctor.updateWords === "function") {
            Ctor.updateWords("pysssss.customwords", words);
            if (!Ctor.globalSeparator) {
                Ctor.globalSeparator = localStorage.getItem("pysssss.AutoCompleter.AutoSeparate") ?? ", ";
            }
        }
    } catch {}
}

async function getPysssssAutoCompleteCtor() {
    if (_pysssssAutoCompleteCtor && Object.keys(_pysssssAutoCompleteCtor.globalWords || {}).length > 0) {
        return _pysssssAutoCompleteCtor;
    }

    const candidates = [];
    const addCandidate = (u) => {
        if (!u || typeof u !== "string") return;
        if (!candidates.includes(u)) candidates.push(u);
    };

    // 1. Priority 1: Discover the EXACT already-loaded ES module URL (including folder name,
    //    ComfyUI Desktop / proxy base path, AND any cache-busting query string!) so dynamic
    //    `import()` returns the exact same singleton instance where `globalWords` is populated.
    try {
        const entries = performance?.getEntriesByType?.("resource") || [];
        for (const entry of entries) {
            const name = entry?.name || "";
            if (!name) continue;
            if (/\/common\/autocomplete\.js(?:[?#].*)?$/i.test(name)) {
                addCandidate(name);
            } else if (/\/autocompleter\.js(?:[?#].*)?$/i.test(name)) {
                addCandidate(name.replace(/autocompleter\.js([?#].*)?$/i, "common/autocomplete.js$1"));
            }
        }
    } catch {}

    // 2. Priority 2: Query ComfyUI's live `/extensions` list (works regardless of custom_nodes
    //    folder name such as ComfyUI-Custom-Scripts-main, Registry names, etc. — ComfyUI v1+
    //    loads extensions via ES import(), not <script src> tags!).
    try {
        if (_pysssssExtensionsList === null) {
            const res = await api.fetchApi("/extensions");
            _pysssssExtensionsList = res && res.ok ? await res.json() : [];
        }
        if (Array.isArray(_pysssssExtensionsList)) {
            for (const ext of _pysssssExtensionsList) {
                if (typeof ext !== "string") continue;
                if (/\/common\/autocomplete\.js$/i.test(ext)) {
                    addCandidate(api.apiURL(ext));
                    addCandidate(ext);
                } else if (/\/autocompleter\.js$/i.test(ext)) {
                    const derived = ext.replace(/autocompleter\.js$/i, "common/autocomplete.js");
                    addCandidate(api.apiURL(derived));
                    addCandidate(derived);
                }
            }
        }
    } catch {}

    // 3. Priority 3: Legacy <script src> check + standard hardcoded fallbacks
    try {
        for (const s of document.querySelectorAll("script[src]")) {
            const src = s.getAttribute("src") || "";
            if (src.includes("autocompleter.js")) {
                addCandidate(src.replace(/autocompleter\.js.*$/, "common/autocomplete.js"));
            }
        }
    } catch {}
    for (const rel of [
        "/extensions/ComfyUI-Custom-Scripts/js/common/autocomplete.js",
        "/extensions/comfyui-custom-scripts/js/common/autocomplete.js",
        "/extensions/ComfyUI-Custom-Scripts-main/js/common/autocomplete.js",
    ]) {
        try { addCandidate(api.apiURL(rel)); } catch {}
        addCandidate(rel);
    }

    let fallbackCtor = _pysssssAutoCompleteCtor;
    for (const url of candidates) {
        try {
            const mod = await import(/* @vite-ignore */ url);
            if (mod && typeof mod.TextAreaAutoComplete === "function") {
                const Ctor = mod.TextAreaAutoComplete;
                if (Object.keys(Ctor.globalWords || {}).length > 0) {
                    _pysssssAutoCompleteCtor = Ctor;
                    return Ctor;
                }
                if (!fallbackCtor) fallbackCtor = Ctor;
            }
        } catch {}
    }

    if (fallbackCtor) {
        _pysssssAutoCompleteCtor = fallbackCtor;
        await _hydratePysssssWordsIfEmpty(fallbackCtor);
        return fallbackCtor;
    }
    return null;
}

function attachPromptAutocomplete(textarea, onValueSync) {
    if (!textarea || textarea._urAcAttached) return;
    textarea._urAcAttached = true;
    textarea.classList.add("comfy-multiline-input");

    if (typeof onValueSync === "function") {
        textarea.addEventListener("input", () => onValueSync(textarea.value));
        textarea.addEventListener("change", () => onValueSync(textarea.value));
    }

    const tryAttach = async () => {
        if (textarea._urAcInstance || !textarea.isConnected) return;

        // 1. Prefer Ultimate Refiner's built-in fast Tag Autocomplete when enabled & local tag CSVs exist
        try {
            const urAc = window.__urTagAutocomplete;
            if (urAc && urAc.getConfig?.().enabled) {
                await urAc.ensureLoaded?.();
                if (urAc.hasWords?.() && textarea.isConnected && !textarea._urAcInstance) {
                    textarea._urAcInstance = urAc.attach(textarea, onValueSync, true);
                    return;
                }
            }
        } catch {}

        // 2. Fallback to ComfyUI-Custom-Scripts (pysssss) if user hasn't downloaded local CSVs yet
        getPysssssAutoCompleteCtor().then((Ctor) => {
            if (!Ctor || textarea._urAcInstance || !textarea.isConnected) return;
            try {
                const ac = new Ctor(textarea);
                textarea._urAcInstance = ac;
                // Modal textareas render at native 1x viewport scale (not LiteGraph canvas zoom)
                if (ac && ac.helper) {
                    ac.helper.getScale = () => 1.0;
                }
                if (ac && ac.dropdown) {
                    ac.dropdown.style.zIndex = "11050";
                    if (typeof onValueSync === "function") {
                        ac.dropdown.addEventListener("click", () => {
                            setTimeout(() => onValueSync(textarea.value), 60);
                        });
                    }
                }
                // Ensure mouse-click / Tab / Enter tag insertions always sync back to Studio state
                if (typeof onValueSync === "function") {
                    textarea.addEventListener("keyup", () => onValueSync(textarea.value));
                    textarea.addEventListener("blur", () => {
                        setTimeout(() => onValueSync(textarea.value), 180);
                    });
                }
            } catch {}
        });
    };

    tryAttach();
    // Retry on focus if Custom-Scripts finished initializing after the modal opened
    textarea.addEventListener("focus", tryAttach);
}

// ---------------------------------------------------------------------------
// Canvas Rendering Engine (Shared by Inline Node Preview & Full Studio Modal)
// ---------------------------------------------------------------------------

const _brushImageCache = new Map();

function getBrushImage(dataUrl, onLoad) {
    if (!dataUrl) return null;
    const cached = _brushImageCache.get(dataUrl);
    if (cached) {
        return cached.complete ? cached : null;
    }
    const img = new Image();
    img.onload = () => { if (onLoad) onLoad(); };
    img.src = dataUrl;
    _brushImageCache.set(dataUrl, img);
    if (_brushImageCache.size > 64) {
        const firstKey = _brushImageCache.keys().next().value;
        _brushImageCache.delete(firstKey);
    }
    return img.complete ? img : null;
}

const _checkerTileCache = new Map();

function drawCheckerboard(ctx, w, h, cell = 14) {
    let tile = _checkerTileCache.get(cell);
    if (!tile) {
        tile = document.createElement("canvas");
        tile.width = cell * 2;
        tile.height = cell * 2;
        const tctx = tile.getContext("2d");
        tctx.fillStyle = "#141720";
        tctx.fillRect(0, 0, cell * 2, cell * 2);
        tctx.fillStyle = "#1c202c";
        tctx.fillRect(0, 0, cell, cell);
        tctx.fillRect(cell, cell, cell, cell);
        _checkerTileCache.set(cell, tile);
    }
    if (!ctx._urCheckerPatterns) ctx._urCheckerPatterns = new Map();
    let pat = ctx._urCheckerPatterns.get(cell);
    if (!pat) {
        pat = ctx.createPattern(tile, "repeat");
        ctx._urCheckerPatterns.set(cell, pat);
    }
    ctx.fillStyle = pat || "#141720";
    ctx.fillRect(0, 0, w, h);
}

function drawRegionShapePath(ctx, reg, w, h) {
    if (reg.shape === "polygon" && Array.isArray(reg.polygon) && reg.polygon.length >= 3) {
        ctx.beginPath();
        reg.polygon.forEach((pt, idx) => {
            const px = pt[0] * w;
            const py = pt[1] * h;
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        });
        ctx.closePath();
        return true;
    }
    if (reg.shape === "rect") {
        const rc = reg.rect || { x: 0, y: 0, w: 0.5, h: 1.0 };
        ctx.beginPath();
        ctx.rect(rc.x * w, rc.y * h, rc.w * w, rc.h * h);
        return true;
    }
    return false;
}

function getRegionCentroid(reg, w, h) {
    if (reg.shape === "polygon" && reg.polygon && reg.polygon.length >= 3) {
        let sx = 0, sy = 0;
        for (const p of reg.polygon) { sx += p[0]; sy += p[1]; }
        return [(sx / reg.polygon.length) * w, (sy / reg.polygon.length) * h];
    }
    if (reg.shape === "rect") {
        const rc = reg.rect || { x: 0, y: 0, w: 0.5, h: 1.0 };
        return [(rc.x + rc.w * 0.5) * w, (rc.y + rc.h * 0.5) * h];
    }
    return [w * 0.5, h * 0.5];
}

function renderRegionalCanvas(canvas, state, opts = {}) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const {
        selectedId = null,
        refImage = null,
        refOpacity = 0.55,
        showFeather = false,
        isDragging = false,
        showHandles = false,
        inProgressPoly = null,
        brushCursor = null,
        liveBrush = null,
        compact = false,
        isDitStudio = false,
        onRedraw = null,
    } = opts;

    ctx.clearRect(0, 0, w, h);
    drawCheckerboard(ctx, w, h, compact ? 10 : 16);

    // Reference image backdrop
    if (refImage && refImage.complete && refImage.naturalWidth > 0) {
        ctx.save();
        ctx.globalAlpha = clamp(refOpacity, 0, 1);
        ctx.drawImage(refImage, 0, 0, w, h);
        ctx.restore();
    }

    const activeSet = new Set(getActiveRegions(state.regions).map((r) => r.id));

    // Reused per-canvas offscreen layer for tinted brush masks & cutout preview
    let layerCanvas = canvas._urLayerCanvas;
    if (!layerCanvas) {
        layerCanvas = document.createElement("canvas");
        canvas._urLayerCanvas = layerCanvas;
    }
    if (layerCanvas.width !== w) layerCanvas.width = w;
    if (layerCanvas.height !== h) layerCanvas.height = h;
    const lctx = layerCanvas.getContext("2d");

    // Draw regions bottom-to-top
    state.regions.forEach((reg, idx) => {
        const isActive = activeSet.has(reg.id);
        const isSelected = reg.id === selectedId;
        const fillAlpha = !isActive ? 0.08 : isSelected ? 0.42 : 0.28;
        const strokeAlpha = !isActive ? 0.25 : isSelected ? 1.0 : 0.78;
        const blurPx = (showFeather && !isDragging && reg.feather > 0.002)
            ? Math.max(1, reg.feather * Math.min(w, h) * 0.35)
            : 0;
        const brushSrc = reg.shape === "brush"
            ? ((liveBrush && liveBrush.id === reg.id && liveBrush.canvas) ? liveBrush.canvas : getBrushImage(reg.brush_png, onRedraw))
            : null;

        // If this region is a Cutout and active, punch out a subtle dark backing before painting
        if (reg.cutout && isActive) {
            ctx.save();
            if (blurPx > 0) ctx.filter = `blur(${blurPx.toFixed(1)}px)`;
            if (reg.shape === "brush") {
                if (brushSrc) {
                    lctx.clearRect(0, 0, w, h);
                    lctx.drawImage(brushSrc, 0, 0, w, h);
                    lctx.globalCompositeOperation = "source-in";
                    lctx.fillStyle = "rgba(15, 18, 26, 0.55)";
                    lctx.fillRect(0, 0, w, h);
                    lctx.globalCompositeOperation = "source-over";
                    ctx.drawImage(layerCanvas, 0, 0);
                }
            } else if (drawRegionShapePath(ctx, reg, w, h)) {
                ctx.fillStyle = "rgba(15, 18, 26, 0.55)";
                ctx.fill();
            }
            ctx.restore();
        }

        // Fill region shape or brush
        ctx.save();
        if (blurPx > 0) ctx.filter = `blur(${blurPx.toFixed(1)}px)`;

        if (reg.shape === "brush") {
            if (brushSrc) {
                lctx.clearRect(0, 0, w, h);
                lctx.drawImage(brushSrc, 0, 0, w, h);
                lctx.globalCompositeOperation = "source-in";
                lctx.fillStyle = hexToRgba(reg.color, Math.min(0.75, fillAlpha + 0.15));
                lctx.fillRect(0, 0, w, h);
                lctx.globalCompositeOperation = "source-over";
                ctx.drawImage(layerCanvas, 0, 0);
            }
        } else if (drawRegionShapePath(ctx, reg, w, h)) {
            ctx.fillStyle = hexToRgba(reg.color, fillAlpha);
            ctx.fill();
        }
        ctx.restore();

        // Crisp border outline (unblurred)
        if (reg.shape !== "brush" && drawRegionShapePath(ctx, reg, w, h)) {
            ctx.save();
            ctx.strokeStyle = hexToRgba(reg.color, strokeAlpha);
            ctx.lineWidth = isSelected ? (compact ? 2.2 : 2.8) : (compact ? 1.2 : 1.6);
            if (!isActive) ctx.setLineDash([4, 4]);
            else if (reg.cutout) ctx.setLineDash([7, 3]);
            ctx.stroke();
            ctx.restore();
        }

        // Badge label
        if (isActive || isSelected) {
            const [cx, cy] = getRegionCentroid(reg, w, h);
            let tag = compact ? `R${idx + 1}` : `R${idx + 1}: ${reg.name}${reg.cutout ? " ✂" : ""}`;
            if (isDitStudio) {
                if (compact) {
                    tag = reg.moss_label === "text" ? `R${idx + 1}·TXT` : reg.moss_label === "character" ? `R${idx + 1}·CHAR` : `R${idx + 1}`;
                } else if (reg.moss_label === "text" && reg.moss_text) {
                    const q = reg.moss_text.replace(/\s+/g, " ").trim().slice(0, 18);
                    tag = `R${idx + 1} [TXT] "${q}${reg.moss_text.length > 18 ? "…" : ""}"`;
                } else if (reg.moss_label === "character") {
                    tag = `R${idx + 1} [CHAR]: ${reg.name}${reg.cutout ? " ✂" : ""}`;
                } else {
                    tag = `R${idx + 1}: ${reg.name}${reg.cutout ? " ✂" : ""}`;
                }
            }
            ctx.save();
            ctx.font = compact ? "600 10px Inter, system-ui, sans-serif" : "600 12px Inter, system-ui, sans-serif";
            const tw = ctx.measureText(tag).width;
            const padX = compact ? 5 : 8;
            const bh = compact ? 16 : 22;
            const bx = clamp(cx - tw * 0.5 - padX, 4, Math.max(4, w - tw - padX * 2 - 4));
            const by = clamp(cy - bh * 0.5, 4, Math.max(4, h - bh - 4));

            ctx.fillStyle = "rgba(13, 16, 24, 0.84)";
            ctx.strokeStyle = reg.color;
            ctx.lineWidth = isSelected ? 2 : 1.2;
            ctx.beginPath();
            ctx.roundRect(bx, by, tw + padX * 2, bh, 5);
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = "#f1f5f9";
            ctx.textBaseline = "middle";
            ctx.fillText(tag, bx + padX, by + bh * 0.5 + 0.5);
            ctx.restore();
        }

        // Selection handles
        if (showHandles && isSelected) {
            if (reg.shape === "rect") {
                const rc = reg.rect;
                const corners = [
                    [rc.x * w, rc.y * h],
                    [(rc.x + rc.w) * w, rc.y * h],
                    [rc.x * w, (rc.y + rc.h) * h],
                    [(rc.x + rc.w) * w, (rc.y + rc.h) * h],
                    [(rc.x + rc.w * 0.5) * w, rc.y * h],
                    [(rc.x + rc.w * 0.5) * w, (rc.y + rc.h) * h],
                    [rc.x * w, (rc.y + rc.h * 0.5) * h],
                    [(rc.x + rc.w) * w, (rc.y + rc.h * 0.5) * h],
                ];
                ctx.save();
                corners.forEach(([hx, hy]) => {
                    ctx.fillStyle = "#ffffff";
                    ctx.strokeStyle = reg.color;
                    ctx.lineWidth = 2;
                    ctx.beginPath();
                    ctx.arc(hx, hy, compact ? 3.5 : 5, 0, Math.PI * 2);
                    ctx.fill();
                    ctx.stroke();
                });
                ctx.restore();
            } else if (reg.shape === "polygon" && reg.polygon) {
                ctx.save();
                reg.polygon.forEach(([px, py], pIdx) => {
                    ctx.fillStyle = pIdx === 0 ? reg.color : "#ffffff";
                    ctx.strokeStyle = reg.color;
                    ctx.lineWidth = 2;
                    ctx.beginPath();
                    ctx.arc(px * w, py * h, 5.5, 0, Math.PI * 2);
                    ctx.fill();
                    ctx.stroke();
                });
                ctx.restore();
            }
        }
    });

    // In-progress polygon drawing preview
    if (inProgressPoly && inProgressPoly.length > 0) {
        ctx.save();
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        inProgressPoly.forEach(([px, py], i) => {
            if (i === 0) ctx.moveTo(px * w, py * h);
            else ctx.lineTo(px * w, py * h);
        });
        ctx.stroke();
        ctx.setLineDash([]);
        inProgressPoly.forEach(([px, py], i) => {
            ctx.fillStyle = i === 0 ? "#38bdf8" : "#ffffff";
            ctx.strokeStyle = "#0f172a";
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(px * w, py * h, i === 0 ? 6 : 4, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
        });
        ctx.restore();
    }

    // Live Brush/Eraser cursor ring
    if (brushCursor) {
        ctx.save();
        ctx.strokeStyle = brushCursor.erase ? "#fb7185" : "#38bdf8";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(brushCursor.x * w, brushCursor.y * h, brushCursor.radiusPx, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
    }
}

// ---------------------------------------------------------------------------
// Global Studio CSS Injection (Once)
// ---------------------------------------------------------------------------

function injectStudioStyles() {
    if (document.getElementById("ur-regional-studio-css")) return;
    const style = document.createElement("style");
    style.id = "ur-regional-studio-css";
    style.textContent = `
        .ur-node-widget {
            display: flex; flex-direction: column; gap: 6px; padding: 6px;
            background: #141722; border: 1px solid #2b3245; border-radius: 8px;
            font-family: Inter, system-ui, -apple-system, sans-serif; color: #e2e8f0;
            box-sizing: border-box; width: 100%; user-select: none;
        }
        .ur-node-hdr {
            display: flex; align-items: center; justify-content: space-between; gap: 6px;
        }
        .ur-node-meta {
            font-size: 11px; color: #94a3b8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
        }
        .ur-btn {
            background: #23293a; color: #e2e8f0; border: 1px solid #384158; border-radius: 5px;
            padding: 4px 8px; font-size: 11px; font-weight: 600; cursor: pointer;
            transition: background 0.12s, border-color 0.12s; white-space: nowrap;
        }
        .ur-btn:hover { background: #2f374d; border-color: #64748b; }
        .ur-btn.primary {
            background: linear-gradient(135deg, #4f46e5, #6366f1); border-color: #818cf8; color: #fff;
        }
        .ur-btn.primary:hover { background: linear-gradient(135deg, #4338ca, #4f46e5); }
        .ur-btn.active { background: #3b82f6; border-color: #60a5fa; color: #fff; }
        .ur-btn.danger { background: #4c1d24; border-color: #9f1239; color: #fda4af; }
        .ur-btn.danger:hover { background: #6b212d; }
        .ur-btn.sm { padding: 2px 6px; font-size: 10px; }
        .ur-node-canvas-wrap {
            display: flex; align-items: center; justify-content: center;
            background: #0d1017; border: 1px solid #262c3d; border-radius: 6px;
            padding: 4px; overflow: hidden; cursor: grab;
        }
        .ur-node-quickbar {
            display: flex; flex-wrap: wrap; gap: 4px;
        }
        .ur-node-prompts {
            background: #0d1018; border: 1px solid #242b3d; border-radius: 6px;
            padding: 6px 7px; font-size: 10.5px; line-height: 1.4; color: #cbd5e1;
            max-height: 92px; overflow-y: auto; display: flex; flex-direction: column; gap: 4px;
            cursor: pointer;
        }
        .ur-node-prompt-line {
            display: flex; align-items: baseline; gap: 5px;
            overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
        }
        .ur-node-prompt-tag {
            font-weight: 700; font-size: 9.5px; padding: 0px 4px; border-radius: 3px;
            flex-shrink: 0; background: #1e293b; color: #94a3b8;
        }
        .ur-node-prompt-txt {
            overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #cbd5e1;
        }

        /* Modal Overlay */
        .ur-modal-backdrop {
            position: fixed; inset: 0; z-index: 9500;
            background: rgba(8, 10, 16, 0.88); backdrop-filter: blur(6px);
            display: flex; align-items: center; justify-content: center;
            font-family: Inter, system-ui, -apple-system, sans-serif; color: #e2e8f0;
            pointer-events: auto !important;
            user-select: none; -webkit-user-select: none;
        }
        .ur-modal-backdrop input, .ur-modal-backdrop textarea {
            user-select: text; -webkit-user-select: text;
        }
        .pysssss-autocomplete {
            z-index: 11050 !important;
        }
        .ur-modal {
            width: min(1540px, 96vw); height: min(940px, 94vh);
            background: #12151f; border: 1px solid #2d3548; border-radius: 12px;
            box-shadow: 0 24px 70px rgba(0,0,0,0.7);
            display: flex; flex-direction: column; overflow: hidden;
        }
        .ur-modal-topbar {
            display: flex; align-items: center; flex-wrap: wrap; gap: 8px;
            padding: 10px 14px; background: #171b27; border-bottom: 1px solid #283044;
        }
        .ur-modal-title {
            font-size: 14px; font-weight: 700; color: #f8fafc; margin-right: 6px;
            display: flex; align-items: center; gap: 6px;
        }
        .ur-tool-group {
            display: flex; align-items: center; gap: 4px; padding: 3px;
            background: #0f121b; border: 1px solid #252c3f; border-radius: 6px;
        }
        .ur-select, .ur-input, .ur-textarea {
            background: #0f131d; color: #e2e8f0; border: 1px solid #2e374d;
            border-radius: 5px; padding: 4px 7px; font-size: 12px; outline: none;
            box-sizing: border-box;
        }
        .ur-select:focus, .ur-input:focus, .ur-textarea:focus { border-color: #6366f1; }
        .ur-textarea {
            width: 100%; resize: vertical; font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
            font-size: 12px; line-height: 1.45; min-height: 76px;
        }

        .ur-modal-body {
            flex: 1; display: grid; grid-template-columns: 240px 1fr 420px;
            min-height: 0; overflow: hidden;
        }
        .ur-col-left {
            background: #151926; border-right: 1px solid #262e42;
            display: flex; flex-direction: column; min-height: 0;
        }
        .ur-col-header {
            padding: 10px 12px; border-bottom: 1px solid #242c3e;
            display: flex; align-items: center; justify-content: space-between;
            font-size: 12px; font-weight: 700; color: #cbd5e1;
        }
        .ur-layer-list {
            flex: 1; overflow-y: auto; padding: 8px; display: flex; flex-direction: column; gap: 6px;
        }
        .ur-layer-card {
            background: #1b2030; border: 1px solid #2b3348; border-radius: 7px;
            padding: 7px 8px; cursor: pointer; display: flex; flex-direction: column; gap: 5px;
            transition: border-color 0.12s, background 0.12s;
        }
        .ur-layer-card.selected { border-color: #818cf8; background: #222940; }
        .ur-layer-card.muted { opacity: 0.48; }
        .ur-layer-row {
            display: flex; align-items: center; gap: 6px;
        }
        .ur-color-dot {
            width: 14px; height: 14px; border-radius: 4px; border: 1px solid rgba(255,255,255,0.3);
            flex-shrink: 0; cursor: pointer; padding: 0; background: none;
        }
        .ur-layer-name {
            flex: 1; font-size: 12px; font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
        }
        .ur-pill {
            font-size: 9px; font-weight: 700; padding: 1px 5px; border-radius: 99px;
            background: #283149; color: #93c5fd; text-transform: uppercase;
        }
        .ur-pill.cutout { background: #4c1d95; color: #ddd6fe; }
        .ur-pill.lora { background: #78350f; color: #fde68a; }
        .ur-lora-stack {
            display: flex; flex-direction: column; gap: 6px; padding: 8px;
            background: #101420; border: 1px solid #262f45; border-radius: 7px;
        }
        .ur-lora-card {
            display: flex; flex-direction: column; gap: 5px; padding: 6px 7px;
            background: #181e2e; border: 1px solid #2b354d; border-radius: 6px;
        }
        .ur-lora-card.disabled { opacity: 0.48; }
        .ur-lora-row { display: flex; align-items: center; gap: 5px; }
        .ur-lora-num { width: 58px; padding: 2px 5px; font-size: 11px; }
        .ur-lora-ac-wrap { position: relative; display: flex; gap: 4px; align-items: center; }
        .ur-lora-ac-dropdown {
            position: absolute; left: 0; right: 0; top: calc(100% + 3px); z-index: 10200;
            background: #0d111c; border: 1px solid #3b4764; border-radius: 6px;
            box-shadow: 0 10px 28px rgba(0,0,0,0.72); max-height: 230px; overflow-y: auto;
            display: none; flex-direction: column;
        }
        .ur-lora-ac-dropdown.open { display: flex; }
        .ur-lora-ac-item {
            display: flex; align-items: center; gap: 6px; padding: 5px 8px;
            cursor: pointer; font-size: 11.5px; color: #e2e8f0;
            border-left: 3px solid transparent; border-bottom: 1px solid rgba(51,65,85,0.35);
        }
        .ur-lora-ac-item:hover, .ur-lora-ac-item.selected {
            background: #1d263b; border-left-color: #38bdf8;
        }
        .ur-lora-ac-name {
            flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
        }
        .ur-lora-ac-hl {
            font-weight: 700; color: #7dd3fc; text-decoration: underline; text-decoration-color: #38bdf8;
        }
        .ur-lora-ac-tick {
            background: #14532d; color: #86efac; border: 1px solid #22c55e;
            border-radius: 4px; padding: 1px 6px; font-size: 11px; font-weight: 700;
            cursor: pointer; flex-shrink: 0;
        }
        .ur-lora-ac-tick:hover { background: #166534; color: #ffffff; }

        .ur-col-center {
            display: flex; flex-direction: column; background: #0c0f17; min-height: 0; position: relative;
        }
        .ur-stage-subbar {
            display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
            padding: 7px 12px; background: #131722; border-bottom: 1px solid #22293b; font-size: 11px;
        }
        .ur-stage-viewport {
            flex: 1; display: flex; align-items: center; justify-content: center;
            padding: 16px; overflow: hidden; position: relative;
        }
        .ur-stage-canvas {
            box-shadow: 0 12px 40px rgba(0,0,0,0.65); border: 1px solid #334155; border-radius: 4px;
            touch-action: none;
        }
        .ur-stage-footer {
            padding: 6px 12px; background: #131722; border-top: 1px solid #22293b;
            font-size: 11px; color: #94a3b8; display: flex; justify-content: space-between;
        }

        .ur-col-right {
            background: #151926; border-left: 1px solid #262e42;
            display: flex; flex-direction: column; min-height: 0;
        }
        .ur-tabs {
            display: flex; border-bottom: 1px solid #262e42; background: #111520;
        }
        .ur-tab {
            flex: 1; text-align: center; padding: 10px 6px; font-size: 12px; font-weight: 600;
            color: #94a3b8; cursor: pointer; border-bottom: 2px solid transparent;
        }
        .ur-tab.active { color: #f8fafc; border-bottom-color: #6366f1; background: #171c2b; }
        .ur-inspector-scroll {
            flex: 1; overflow-y: auto; overflow-x: hidden; padding: 12px; display: flex; flex-direction: column; gap: 10px;
        }
        .ur-field { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
        .ur-inspector-scroll .ur-select, .ur-inspector-scroll .ur-input {
            width: 100%; min-width: 0; max-width: 100%;
        }
        .ur-field-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
        .ur-label { font-size: 11px; font-weight: 600; color: #cbd5e1; }
        .ur-sublabel { font-size: 10px; color: #94a3b8; }
        .ur-grid2 { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 8px; }
        .ur-grid4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 5px; }
        .ur-step-bar {
            height: 8px; background: #0f131d; border-radius: 4px; border: 1px solid #2c354b;
            position: relative; overflow: hidden; margin-top: 2px;
        }
        .ur-step-fill { position: absolute; top: 0; bottom: 0; border-radius: 3px; }
        .ur-divider { height: 1px; background: #262e42; margin: 4px 0; }
    `;
    document.head.appendChild(style);
}

// ---------------------------------------------------------------------------
// Pop-Out Regional Studio Modal
// ---------------------------------------------------------------------------

export function openRegionalStudioModal(initialState, initialRefUrl, onCommit, isDitStudio = false) {
    injectStudioStyles();

    const GLOBAL_LAYER_ID = "__GLOBAL__";
    let state = deepClone(initialState);
    let selectedId = GLOBAL_LAYER_ID;
    let activeTool = "select"; // "select" | "rect" | "polygon" | "brush" | "eraser"
    let activeTab = "region";  // "region" (Prompt) | "loras" | "global" (Settings) | "syntax"
    let brushSizeNorm = 0.06;
    let showFeather = true;
    let refOpacity = 0.55;
    let refImg = null;
    let refUrl = initialRefUrl || "";
    let customPresets = {};
    let availableLoras = _cachedAvailableLoras || [];

    // Undo / Redo stacks
    const undoStack = [];
    const redoStack = [];
    function pushUndo() {
        undoStack.push(deepClone(state));
        if (undoStack.length > 40) undoStack.shift();
        redoStack.length = 0;
    }

    function loadRefFromUrl(url) {
        refUrl = url || "";
        if (!refUrl) {
            refImg = null;
            redrawStage();
            return;
        }
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => {
            refImg = img;
            redrawStage();
        };
        img.src = refUrl;
    }

    // Offscreen persistent brush canvas (256x256) for fast synchronous painting
    const BRUSH_RES = 256;
    const brushBuf = document.createElement("canvas");
    brushBuf.width = BRUSH_RES;
    brushBuf.height = BRUSH_RES;
    const brushCtx = brushBuf.getContext("2d");
    let brushBufRegionId = null;

    function loadRegionBrushIntoBuf(reg) {
        brushBufRegionId = reg ? reg.id : null;
        brushCtx.clearRect(0, 0, BRUSH_RES, BRUSH_RES);
        if (reg && reg.brush_png) {
            const targetId = reg.id;
            const img = getBrushImage(reg.brush_png, () => {
                if (brushBufRegionId !== targetId) return;
                brushCtx.clearRect(0, 0, BRUSH_RES, BRUSH_RES);
                brushCtx.drawImage(img, 0, 0, BRUSH_RES, BRUSH_RES);
                redrawStage();
            });
            if (img) brushCtx.drawImage(img, 0, 0, BRUSH_RES, BRUSH_RES);
        }
    }

    function flushBrushBufToRegion(reg) {
        if (!reg) return;
        reg.shape = "brush";
        reg.brush_png = brushBuf.toDataURL("image/png");
        getBrushImage(reg.brush_png, redrawStage);
    }

    // Create Modal DOM
    const backdrop = document.createElement("div");
    backdrop.className = "ur-modal-backdrop";
    backdrop.setAttribute("role", "dialog");
    backdrop.setAttribute("aria-modal", "true");
    backdrop.tabIndex = -1;

    const modal = document.createElement("div");
    modal.className = "ur-modal";
    backdrop.appendChild(modal);

    // ---- Top Toolbar ----
    const topbar = document.createElement("div");
    topbar.className = "ur-modal-topbar";
    modal.appendChild(topbar);

    const titleEl = document.createElement("div");
    titleEl.className = "ur-modal-title";
    titleEl.innerHTML = `<span style="color:#818cf8">◆</span> Regional Prompter Studio`;
    topbar.appendChild(titleEl);

    // Drawing tools group
    const toolGroup = document.createElement("div");
    toolGroup.className = "ur-tool-group";
    const toolDefs = [
        ["select", "Move (V)"],
        ["rect", "Rect (R)"],
        ["polygon", "Poly (P)"],
        ["brush", "Brush (B)"],
        ["eraser", "Erase (E)"],
    ];
    const toolButtons = {};
    toolDefs.forEach(([id, label]) => {
        const b = document.createElement("button");
        b.className = `ur-btn sm ${id === activeTool ? "active" : ""}`;
        b.textContent = label;
        b.onclick = () => setTool(id);
        toolButtons[id] = b;
        toolGroup.appendChild(b);
    });
    topbar.appendChild(toolGroup);

    // Aspect Ratio + WxH controls
    const aspectSelect = document.createElement("select");
    aspectSelect.className = "ur-select";
    Object.keys(ASPECT_RATIO_PRESETS).forEach((k) => {
        const opt = document.createElement("option");
        opt.value = k;
        opt.textContent = k;
        aspectSelect.appendChild(opt);
    });
    aspectSelect.value = ASPECT_RATIO_PRESETS[state.aspect_ratio] ? state.aspect_ratio : "Custom";
    topbar.appendChild(aspectSelect);

    const wInput = document.createElement("input");
    wInput.type = "number"; wInput.min = 64; wInput.max = 4096; wInput.step = 64;
    wInput.className = "ur-input"; wInput.style.width = "64px";
    wInput.value = state.width;
    const xSep = document.createElement("span");
    xSep.textContent = "×"; xSep.style.fontSize = "11px"; xSep.style.color = "#64748b";
    const hInput = document.createElement("input");
    hInput.type = "number"; hInput.min = 64; hInput.max = 4096; hInput.step = 64;
    hInput.className = "ur-input"; hInput.style.width = "64px";
    hInput.value = state.height;
    topbar.append(wInput, xSep, hInput);

    // Templates & Custom Presets Dropdown
    const presetSelect = document.createElement("select");
    presetSelect.className = "ur-select";
    presetSelect.style.maxWidth = "190px";
    topbar.appendChild(presetSelect);

    const savePresetBtn = document.createElement("button");
    savePresetBtn.className = "ur-btn sm";
    savePresetBtn.textContent = "Save Preset";
    topbar.appendChild(savePresetBtn);

    const delPresetBtn = document.createElement("button");
    delPresetBtn.className = "ur-btn sm danger";
    delPresetBtn.textContent = "Del";
    delPresetBtn.title = "Delete selected custom preset";
    delPresetBtn.style.display = "none";
    topbar.appendChild(delPresetBtn);

    // Spacer + Undo/Redo + Done
    const spacer = document.createElement("div");
    spacer.style.flex = "1";
    topbar.appendChild(spacer);

    const tagsMgrBtn = document.createElement("button");
    tagsMgrBtn.className = "ur-btn sm";
    tagsMgrBtn.textContent = "Tags";
    tagsMgrBtn.title = "Download or manage Danbooru / e621 / custom CSV tag lists for autocomplete";
    tagsMgrBtn.onclick = () => {
        if (window.__urTagAutocomplete?.openManager) {
            window.__urTagAutocomplete.openManager();
        }
    };
    const undoBtn = document.createElement("button");
    undoBtn.className = "ur-btn sm"; undoBtn.textContent = "↶ Undo";
    const redoBtn = document.createElement("button");
    redoBtn.className = "ur-btn sm"; redoBtn.textContent = "↷ Redo";
    const closeBtn = document.createElement("button");
    closeBtn.className = "ur-btn primary"; closeBtn.textContent = "Apply & Close";
    topbar.append(tagsMgrBtn, undoBtn, redoBtn, closeBtn);

    // ---- Main 3-Column Body ----
    const body = document.createElement("div");
    body.className = "ur-modal-body";
    modal.appendChild(body);

    // Left Column: Regions Layer Stack
    const colLeft = document.createElement("div");
    colLeft.className = "ur-col-left";
    const leftHdr = document.createElement("div");
    leftHdr.className = "ur-col-header";
    leftHdr.innerHTML = `<span>Regions (Top → Bottom)</span>`;
    const addRegBtn = document.createElement("button");
    addRegBtn.className = "ur-btn sm primary";
    addRegBtn.textContent = "+ Add";
    leftHdr.appendChild(addRegBtn);
    const layerList = document.createElement("div");
    layerList.className = "ur-layer-list";
    colLeft.append(leftHdr, layerList);

    // Center Column: Stage
    const colCenter = document.createElement("div");
    colCenter.className = "ur-col-center";

    const stageSubbar = document.createElement("div");
    stageSubbar.className = "ur-stage-subbar";

    const leftSubControls = document.createElement("div");
    leftSubControls.style.cssText = "display:flex;align-items:center;gap:10px;flex-wrap:wrap;";

    // Feather preview toggle
    const featherChkLabel = document.createElement("label");
    featherChkLabel.style.cssText = "display:flex;align-items:center;gap:4px;cursor:pointer;";
    const featherChk = document.createElement("input");
    featherChk.type = "checkbox"; featherChk.checked = showFeather;
    featherChk.onchange = () => { showFeather = featherChk.checked; redrawStage(); };
    featherChkLabel.append(featherChk, document.createTextNode("Feather Preview"));

    // Brush size slider
    const brushSizeWrap = document.createElement("label");
    brushSizeWrap.style.cssText = "display:flex;align-items:center;gap:5px;";
    const brushSlider = document.createElement("input");
    brushSlider.type = "range"; brushSlider.min = "0.015"; brushSlider.max = "0.22"; brushSlider.step = "0.005";
    brushSlider.value = String(brushSizeNorm); brushSlider.style.width = "76px";
    brushSlider.oninput = () => { brushSizeNorm = +brushSlider.value; };
    brushSizeWrap.append(document.createTextNode("Brush:"), brushSlider);
    leftSubControls.append(featherChkLabel, brushSizeWrap);

    // Reference image controls
    const rightSubControls = document.createElement("div");
    rightSubControls.style.cssText = "display:flex;align-items:center;gap:6px;";
    const refFileInput = document.createElement("input");
    refFileInput.type = "file"; refFileInput.accept = "image/*"; refFileInput.style.display = "none";
    const refUploadBtn = document.createElement("button");
    refUploadBtn.className = "ur-btn sm"; refUploadBtn.textContent = "Load Ref Image";
    refUploadBtn.onclick = () => refFileInput.click();
    refFileInput.onchange = (e) => {
        const f = e.target.files?.[0];
        if (!f) return;
        const reader = new FileReader();
        reader.onload = () => loadRefFromUrl(reader.result);
        reader.readAsDataURL(f);
    };
    const refOpSlider = document.createElement("input");
    refOpSlider.type = "range"; refOpSlider.min = "0"; refOpSlider.max = "1"; refOpSlider.step = "0.05";
    refOpSlider.value = String(refOpacity); refOpSlider.style.width = "64px";
    refOpSlider.title = "Reference image opacity";
    refOpSlider.oninput = () => { refOpacity = +refOpSlider.value; redrawStage(); };
    const refClearBtn = document.createElement("button");
    refClearBtn.className = "ur-btn sm"; refClearBtn.textContent = "✕";
    refClearBtn.title = "Clear reference image";
    refClearBtn.onclick = () => loadRefFromUrl("");
    rightSubControls.append(refFileInput, refUploadBtn, refOpSlider, refClearBtn);

    stageSubbar.append(leftSubControls, rightSubControls);

    const stageViewport = document.createElement("div");
    stageViewport.className = "ur-stage-viewport";
    const stageCanvas = document.createElement("canvas");
    stageCanvas.className = "ur-stage-canvas";
    stageViewport.appendChild(stageCanvas);

    const stageFooter = document.createElement("div");
    stageFooter.className = "ur-stage-footer";
    const hintText = document.createElement("span");
    const coordText = document.createElement("span");
    coordText.textContent = "0.00, 0.00";
    stageFooter.append(hintText, coordText);

    colCenter.append(stageSubbar, stageViewport, stageFooter);

    // Right Column: Tabbed Inspector
    const colRight = document.createElement("div");
    colRight.className = "ur-col-right";
    const tabsBar = document.createElement("div");
    tabsBar.className = "ur-tabs";
    const tabDefs = [
        ["region", "Prompt"],
        ["loras", "LoRAs"],
        ["global", "Settings"],
        ["syntax", "Syntax"],
    ];
    const tabBtns = {};
    function setActiveTab(id) {
        activeTab = id;
        Object.entries(tabBtns).forEach(([k, el]) => el.classList.toggle("active", k === id));
        renderInspector();
    }
    tabDefs.forEach(([id, label]) => {
        const t = document.createElement("div");
        t.className = `ur-tab ${id === activeTab ? "active" : ""}`;
        t.textContent = label;
        t.onclick = () => setActiveTab(id);
        tabBtns[id] = t;
        tabsBar.appendChild(t);
    });
    const inspectorScroll = document.createElement("div");
    inspectorScroll.className = "ur-inspector-scroll";
    colRight.append(tabsBar, inspectorScroll);

    body.append(colLeft, colCenter, colRight);
    document.body.appendChild(backdrop);
    backdrop.focus();

    // ---- Stage Sizing & Drawing ----
    let inProgressPoly = null;
    let brushCursor = null;

    function getSelectedRegion() {
        return state.regions.find((r) => r.id === selectedId) || null;
    }

    function sizeStageCanvas() {
        const rect = stageViewport.getBoundingClientRect();
        const maxW = Math.max(240, rect.width - 28);
        const maxH = Math.max(240, rect.height - 28);
        const ratio = state.width / Math.max(1, state.height);
        let cw = maxW;
        let ch = cw / ratio;
        if (ch > maxH) {
            ch = maxH;
            cw = ch * ratio;
        }
        stageCanvas.width = Math.max(120, Math.round(cw));
        stageCanvas.height = Math.max(120, Math.round(ch));
    }

    let stageRaf = 0;

    function redrawStageNow() {
        if (!stageCanvas || stageCanvas.width === 0) return;
        const curSel = getSelectedRegion();
        const useLiveBrush = Boolean(
            brushBufRegionId
            && curSel
            && curSel.id === brushBufRegionId
            && curSel.shape === "brush"
            && (dragMode === "paint" || activeTool === "brush" || activeTool === "eraser")
        );
        renderRegionalCanvas(stageCanvas, state, {
            selectedId,
            refImage: refImg,
            refOpacity,
            showFeather,
            isDragging: Boolean(dragMode),
            showHandles: activeTool === "select" || activeTool === "rect" || activeTool === "polygon",
            inProgressPoly,
            brushCursor,
            liveBrush: useLiveBrush ? { id: brushBufRegionId, canvas: brushBuf } : null,
            compact: false,
            isDitStudio,
            onRedraw: redrawStage,
        });
    }

    function redrawStage() {
        if (stageRaf) return;
        stageRaf = requestAnimationFrame(() => {
            stageRaf = 0;
            redrawStageNow();
        });
    }

    function updateHint() {
        const hints = {
            select: "Drag region to move • Drag corner handles to resize • Drag polygon vertices • Drop or Paste (Ctrl+V) image for reference",
            rect: "Click & drag on canvas to draw rectangle for selected region",
            polygon: "Click to add polygon vertices • Double-click or click first point to finish • Right-click to cancel",
            brush: "Paint directly onto the selected region mask (auto-switches shape to Brush)",
            eraser: "Erase from the selected region brush mask",
        };
        hintText.textContent = hints[activeTool] || "";
    }

    function setTool(t) {
        activeTool = t;
        inProgressPoly = null;
        brushCursor = null;
        Object.entries(toolButtons).forEach(([k, btn]) => btn.classList.toggle("active", k === t));
        stageCanvas.style.cursor = t === "select" ? "default" : (t === "brush" || t === "eraser") ? "none" : "crosshair";
        updateHint();
        if (t === "brush" || t === "eraser") {
            loadRegionBrushIntoBuf(getSelectedRegion());
        }
        redrawStage();
    }

    // ---- Preset Dropdown Population ----
    function refreshPresetDropdown() {
        presetSelect.innerHTML = "";
        const ph = document.createElement("option");
        ph.value = ""; ph.textContent = "— Apply Split Template —";
        presetSelect.appendChild(ph);

        const g1 = document.createElement("optgroup");
        g1.label = "Built-In Split Templates";
        Object.keys(BUILTIN_TEMPLATES).forEach((name) => {
            const opt = document.createElement("option");
            opt.value = `builtin:${name}`;
            opt.textContent = name;
            g1.appendChild(opt);
        });
        presetSelect.appendChild(g1);

        const customNames = Object.keys(customPresets || {});
        if (customNames.length > 0) {
            const g2 = document.createElement("optgroup");
            g2.label = "Custom Saved Presets";
            customNames.forEach((name) => {
                const opt = document.createElement("option");
                opt.value = `custom:${name}`;
                opt.textContent = `★ ${name}`;
                g2.appendChild(opt);
            });
            presetSelect.appendChild(g2);
        }
    }

    presetSelect.onchange = () => {
        const val = presetSelect.value;
        delPresetBtn.style.display = val.startsWith("custom:") ? "inline-block" : "none";
        if (!val) return;
        let tpl = null;
        if (val.startsWith("builtin:")) tpl = BUILTIN_TEMPLATES[val.slice(8)];
        else if (val.startsWith("custom:")) tpl = customPresets[val.slice(7)];
        if (!tpl) return;
        pushUndo();
        // Preserve existing positive/negative prompts by slot index where available
        const oldRegions = state.regions;
        state.regions = tpl.map((item, i) => makeRegion(i, {
            ...item,
            positive: oldRegions[i]?.positive || item.positive || "",
            negative: oldRegions[i]?.negative || item.negative || "",
        }));
        selectedId = state.regions[0]?.id || null;
        renderLayers();
        renderInspector();
        redrawStage();
    };

    savePresetBtn.onclick = async () => {
        const name = window.prompt("Save current region layout as custom preset:", `Layout ${Object.keys(customPresets).length + 1}`);
        if (!name || !name.trim()) return;
        customPresets = await saveCustomPreset(name.trim(), state.regions);
        refreshPresetDropdown();
        presetSelect.value = `custom:${name.trim()}`;
        delPresetBtn.style.display = "inline-block";
    };

    delPresetBtn.onclick = async () => {
        const val = presetSelect.value;
        if (!val.startsWith("custom:")) return;
        const name = val.slice(7);
        customPresets = await deleteCustomPreset(name);
        refreshPresetDropdown();
        delPresetBtn.style.display = "none";
    };

    // ---- Aspect Ratio & Resolution handlers ----
    aspectSelect.onchange = () => {
        const k = aspectSelect.value;
        state.aspect_ratio = k;
        if (k === "Match Reference" && refImg && refImg.naturalWidth > 0) {
            const ratio = refImg.naturalWidth / Math.max(1, refImg.naturalHeight);
            state.width = clamp(Math.round(Math.sqrt(1024 * 1024 * ratio) / 64) * 64, 512, 2048);
            state.height = clamp(Math.round(Math.sqrt((1024 * 1024) / ratio) / 64) * 64, 512, 2048);
        } else if (ASPECT_RATIO_PRESETS[k] && k !== "Custom") {
            state.width = ASPECT_RATIO_PRESETS[k][0];
            state.height = ASPECT_RATIO_PRESETS[k][1];
        }
        wInput.value = state.width;
        hInput.value = state.height;
        sizeStageCanvas();
        redrawStage();
    };
    const onDimChange = () => {
        state.width = clamp(Math.round((+wInput.value || 1024) / 8) * 8, 64, 4096);
        state.height = clamp(Math.round((+hInput.value || 1024) / 8) * 8, 64, 4096);
        state.aspect_ratio = "Custom";
        aspectSelect.value = "Custom";
        sizeStageCanvas();
        redrawStage();
    };
    wInput.onchange = onDimChange;
    hInput.onchange = onDimChange;

    // ---- Undo / Redo ----
    function doUndo() {
        if (!undoStack.length) return;
        redoStack.push(deepClone(state));
        state = undoStack.pop();
        brushBufRegionId = null;
        if (selectedId !== GLOBAL_LAYER_ID && !state.regions.some((r) => r.id === selectedId)) {
            selectedId = state.regions[0]?.id || GLOBAL_LAYER_ID;
        }
        if (activeTool === "brush" || activeTool === "eraser") loadRegionBrushIntoBuf(getSelectedRegion());
        syncAllUI();
    }
    function doRedo() {
        if (!redoStack.length) return;
        undoStack.push(deepClone(state));
        state = redoStack.pop();
        brushBufRegionId = null;
        if (selectedId !== GLOBAL_LAYER_ID && !state.regions.some((r) => r.id === selectedId)) {
            selectedId = state.regions[0]?.id || GLOBAL_LAYER_ID;
        }
        if (activeTool === "brush" || activeTool === "eraser") loadRegionBrushIntoBuf(getSelectedRegion());
        syncAllUI();
    }
    undoBtn.onclick = doUndo;
    redoBtn.onclick = doRedo;

    // ---- Layer Stack Rendering ----
    addRegBtn.onclick = () => {
        pushUndo();
        const idx = state.regions.length;
        const offset = (idx % 4) * 0.08;
        const r = makeRegion(idx, {
            rect: { x: clamp(0.15 + offset, 0, 0.55), y: clamp(0.12 + offset, 0, 0.55), w: 0.42, h: 0.72 },
        });
        state.regions.push(r);
        selectedId = r.id;
        renderLayers();
        renderInspector();
        redrawStage();
    };

    const layerRowRefs = new Map();
    let globalPreviewEl = null;

    function updateGlobalLayerPreviewInPlace() {
        if (globalPreviewEl) {
            globalPreviewEl.textContent = (state.global_positive || "").trim() || "Click to edit global positive & negative prompt...";
        }
    }

    function updateLayerRowInPlace(reg) {
        const refs = reg && layerRowRefs.get(reg.id);
        if (!refs) return false;
        if (refs.nameEl) refs.nameEl.textContent = reg.name;
        if (refs.shapeEl) refs.shapeEl.textContent = `${reg.shape.toUpperCase()} · w:${reg.weight.toFixed(1)}`;
        return true;
    }

    function renderLayers() {
        layerList.innerHTML = "";
        layerRowRefs.clear();

        // Pinned GLOBAL Scene / Style card at top for 1-click prompt access
        const globalCard = document.createElement("div");
        globalCard.className = `ur-layer-card ${selectedId === GLOBAL_LAYER_ID ? "selected" : ""}`;
        globalCard.style.borderColor = selectedId === GLOBAL_LAYER_ID ? "#818cf8" : "#334155";
        globalCard.style.background = selectedId === GLOBAL_LAYER_ID ? "#242b47" : "#161d2e";
        globalCard.onclick = () => {
            selectedId = GLOBAL_LAYER_ID;
            renderLayers();
            setActiveTab("region");
            redrawStage();
        };
        const gRow1 = document.createElement("div");
        gRow1.className = "ur-layer-row";
        const gPill = document.createElement("span");
        gPill.className = "ur-pill";
        gPill.style.cssText = "background:#312e81;color:#c7d2fe;";
        gPill.textContent = "GLOBAL";
        const gName = document.createElement("span");
        gName.className = "ur-layer-name";
        gName.textContent = "Scene & Style";
        gRow1.append(gPill, gName);
        const activeGlobalLoras = (state.global_loras || []).filter((l) => l && l.enabled !== false && l.name).length;
        if (activeGlobalLoras > 0) {
            const gLoraBadge = document.createElement("span");
            gLoraBadge.className = "ur-pill lora";
            gLoraBadge.textContent = `LoRA×${activeGlobalLoras}`;
            gRow1.appendChild(gLoraBadge);
        }
        const gRow2 = document.createElement("div");
        gRow2.className = "ur-sublabel";
        gRow2.style.cssText = "overflow:hidden;text-overflow:ellipsis;white-space:nowrap;";
        gRow2.textContent = (state.global_positive || "").trim() || "Click to edit global positive & negative prompt...";
        globalPreviewEl = gRow2;
        globalCard.append(gRow1, gRow2);
        layerList.appendChild(globalCard);

        const sep = document.createElement("div");
        sep.className = "ur-divider";
        layerList.appendChild(sep);

        // Show top layer first (reverse array order = Photoshop/Krita top-to-bottom stack)
        for (let idx = state.regions.length - 1; idx >= 0; idx--) {
            const reg = state.regions[idx];
            const card = document.createElement("div");
            card.className = `ur-layer-card ${reg.id === selectedId ? "selected" : ""} ${reg.enabled === false ? "muted" : ""}`;
            card.onclick = () => {
                selectedId = reg.id;
                if (activeTool === "brush" || activeTool === "eraser") loadRegionBrushIntoBuf(reg);
                renderLayers();
                setActiveTab("region");
                redrawStage();
            };

            const row1 = document.createElement("div");
            row1.className = "ur-layer-row";

            const colorPick = document.createElement("input");
            colorPick.type = "color"; colorPick.value = reg.color; colorPick.className = "ur-color-dot";
            colorPick.onclick = (e) => e.stopPropagation();
            colorPick.oninput = (e) => { reg.color = e.target.value; redrawStage(); };

            const idxTag = document.createElement("span");
            idxTag.className = "ur-pill"; idxTag.textContent = `R${idx + 1}`;

            const nameSpan = document.createElement("span");
            nameSpan.className = "ur-layer-name"; nameSpan.textContent = reg.name;

            row1.append(colorPick, idxTag, nameSpan);
            const activeRegionLoras = (reg.loras || []).filter((l) => l && l.enabled !== false && l.name).length;
            if (activeRegionLoras > 0) {
                const loraBadge = document.createElement("span");
                loraBadge.className = "ur-pill lora"; loraBadge.textContent = `LoRA×${activeRegionLoras}`;
                row1.appendChild(loraBadge);
            }
            if (reg.cutout) {
                const cutBadge = document.createElement("span");
                cutBadge.className = "ur-pill cutout"; cutBadge.textContent = "Cut";
                row1.appendChild(cutBadge);
            }

            const row2 = document.createElement("div");
            row2.className = "ur-layer-row";
            row2.style.justifyContent = "space-between";

            const shapeLbl = document.createElement("span");
            shapeLbl.className = "ur-sublabel";
            shapeLbl.textContent = `${reg.shape.toUpperCase()} · w:${reg.weight.toFixed(1)}`;

            const actions = document.createElement("div");
            actions.style.cssText = "display:flex;gap:3px;";

            // Mute
            const muteBtn = document.createElement("button");
            muteBtn.className = `ur-btn sm ${reg.enabled === false ? "danger" : ""}`;
            muteBtn.textContent = "M"; muteBtn.title = "Mute / Disable region";
            muteBtn.onclick = (e) => {
                e.stopPropagation(); pushUndo();
                reg.enabled = !reg.enabled;
                renderLayers(); redrawStage();
            };
            // Solo
            const soloBtn = document.createElement("button");
            soloBtn.className = `ur-btn sm ${reg.solo ? "active" : ""}`;
            soloBtn.textContent = "S"; soloBtn.title = "Solo this region";
            soloBtn.onclick = (e) => {
                e.stopPropagation(); pushUndo();
                reg.solo = !reg.solo;
                renderLayers(); redrawStage();
            };
            // Move Up (higher Z-order = later in array)
            const upBtn = document.createElement("button");
            upBtn.className = "ur-btn sm"; upBtn.textContent = "↑"; upBtn.title = "Move layer up";
            upBtn.disabled = idx === state.regions.length - 1;
            upBtn.onclick = (e) => {
                e.stopPropagation();
                if (idx < state.regions.length - 1) {
                    pushUndo();
                    const tmp = state.regions[idx + 1];
                    state.regions[idx + 1] = state.regions[idx];
                    state.regions[idx] = tmp;
                    renderLayers(); redrawStage();
                }
            };
            // Move Down (lower Z-order)
            const dnBtn = document.createElement("button");
            dnBtn.className = "ur-btn sm"; dnBtn.textContent = "↓"; dnBtn.title = "Move layer down";
            dnBtn.disabled = idx === 0;
            dnBtn.onclick = (e) => {
                e.stopPropagation();
                if (idx > 0) {
                    pushUndo();
                    const tmp = state.regions[idx - 1];
                    state.regions[idx - 1] = state.regions[idx];
                    state.regions[idx] = tmp;
                    renderLayers(); redrawStage();
                }
            };
            // Delete
            const delBtn = document.createElement("button");
            delBtn.className = "ur-btn sm danger"; delBtn.textContent = "✕"; delBtn.title = "Delete region";
            delBtn.onclick = (e) => {
                e.stopPropagation();
                pushUndo();
                state.regions.splice(idx, 1);
                if (selectedId === reg.id) selectedId = state.regions[0]?.id || null;
                renderLayers(); renderInspector(); redrawStage();
            };

            actions.append(muteBtn, soloBtn, upBtn, dnBtn, delBtn);
            row2.append(shapeLbl, actions);
            card.append(row1, row2);
            layerRowRefs.set(reg.id, { nameEl: nameSpan, shapeEl: shapeLbl });
            layerList.appendChild(card);
        }
    }

    // ---- Right Column Inspector ----
    function makeSliderField(label, val, min, max, step, onChange, fmt = (v) => v.toFixed(2)) {
        const wrap = document.createElement("div");
        wrap.className = "ur-field";
        const hdr = document.createElement("div");
        hdr.className = "ur-field-row";
        const lbl = document.createElement("span"); lbl.className = "ur-label"; lbl.textContent = label;
        const valSpan = document.createElement("span"); valSpan.className = "ur-sublabel"; valSpan.textContent = fmt(val);
        hdr.append(lbl, valSpan);
        const sl = document.createElement("input");
        sl.type = "range"; sl.min = String(min); sl.max = String(max); sl.step = String(step); sl.value = String(val);
        sl.oninput = () => {
            const v = +sl.value;
            valSpan.textContent = fmt(v);
            onChange(v);
        };
        wrap.append(hdr, sl);
        return wrap;
    }

    function buildLoraStackerUI(title, subtitle, loraList, onMutate) {
        const box = document.createElement("div");
        box.className = "ur-lora-stack";

        const hdr = document.createElement("div");
        hdr.className = "ur-field-row";
        const titleWrap = document.createElement("div");
        const titleEl = document.createElement("div");
        titleEl.className = "ur-label";
        titleEl.textContent = title;
        const subEl = document.createElement("div");
        subEl.className = "ur-sublabel";
        subEl.textContent = subtitle;
        titleWrap.append(titleEl, subEl);
        const btnWrap = document.createElement("div");
        btnWrap.style.cssText = "display:flex;gap:4px;";
        const refreshBtn = document.createElement("button");
        refreshBtn.className = "ur-btn sm"; refreshBtn.textContent = "↻"; refreshBtn.title = "Refresh LoRA list from disk";
        refreshBtn.onclick = async () => {
            availableLoras = await fetchAvailableLoras(true);
            renderInspector();
        };
        const addBtn = document.createElement("button");
        addBtn.className = "ur-btn sm primary"; addBtn.textContent = "+ Add LoRA";
        btnWrap.append(refreshBtn, addBtn);
        hdr.append(titleWrap, btnWrap);
        box.appendChild(hdr);

        // Autocomplete LoRA Search + Tick Insert bar
        const acWrap = document.createElement("div");
        acWrap.className = "ur-lora-ac-wrap";

        const searchIn = document.createElement("input");
        searchIn.className = "ur-input";
        searchIn.placeholder = `Search ${availableLoras.length} installed LoRAs (type & click ✓)...`;
        searchIn.style.cssText = "flex:1;font-size:11.5px;";

        const insertTickBtn = document.createElement("button");
        insertTickBtn.className = "ur-btn sm";
        insertTickBtn.style.cssText = "background:#14532d;border-color:#22c55e;color:#86efac;padding:4px 8px;font-weight:700;";
        insertTickBtn.textContent = "✓";
        insertTickBtn.title = "Insert highlighted LoRA into stack";

        const dropdown = document.createElement("div");
        dropdown.className = "ur-lora-ac-dropdown";

        acWrap.append(searchIn, insertTickBtn, dropdown);
        box.appendChild(acWrap);

        let curMatches = [];
        let selIdx = 0;

        function rankLoraMatches(query) {
            const q = (query || "").trim().toLowerCase();
            if (!q) return availableLoras.slice(0, 30);
            const terms = q.split(/\s+/).filter(Boolean);
            const scored = [];
            for (const name of availableLoras) {
                const lower = name.toLowerCase();
                const base = lower.split(/[\\/]/).pop() || lower;
                if (!terms.every((t) => lower.includes(t))) continue;
                let score = 0;
                if (base.startsWith(q)) score += 100;
                else if (lower.includes(q)) score += 50;
                if (base.includes(terms[0])) score += 20;
                scored.push([score, name]);
            }
            scored.sort((a, b) => (b[0] - a[0]) || a[1].localeCompare(b[1]));
            return scored.slice(0, 30).map((s) => s[1]);
        }

        function escapeHtml(s) {
            return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
        }

        function highlightName(name, query) {
            const q = (query || "").trim();
            if (!q) return escapeHtml(name);
            const terms = q.split(/\s+/).filter(Boolean).map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
            if (!terms.length) return escapeHtml(name);
            const re = new RegExp(`(${terms.join("|")})`, "gi");
            return escapeHtml(name).replace(re, `<span class="ur-lora-ac-hl">$1</span>`);
        }

        function insertLoraByName(loraName) {
            if (!loraName) return;
            pushUndo();
            loraList.push({ name: loraName, strength_model: 0.8, strength_clip: 0.8, enabled: true });
            searchIn.value = "";
            closeDropdown();
            onMutate();
        }

        function closeDropdown() {
            dropdown.classList.remove("open");
            dropdown.innerHTML = "";
        }

        function renderDropdown() {
            const q = searchIn.value;
            curMatches = rankLoraMatches(q);
            selIdx = clamp(selIdx, 0, Math.max(0, curMatches.length - 1));
            dropdown.innerHTML = "";
            if (!curMatches.length) {
                const empty = document.createElement("div");
                empty.className = "ur-sublabel";
                empty.style.padding = "7px 9px";
                empty.textContent = availableLoras.length
                    ? `No installed LoRAs match "${q.trim()}"`
                    : "No LoRAs found — click ↻ to refresh";
                dropdown.appendChild(empty);
                dropdown.classList.add("open");
                return;
            }
            const existingSet = new Set(loraList.map((e) => e.name));
            curMatches.forEach((lname, idx) => {
                const item = document.createElement("div");
                item.className = `ur-lora-ac-item ${idx === selIdx ? "selected" : ""}`;
                item.onmouseenter = () => {
                    selIdx = idx;
                    dropdown.querySelectorAll(".ur-lora-ac-item").forEach((el, i) => {
                        el.classList.toggle("selected", i === selIdx);
                    });
                };

                const nameEl = document.createElement("span");
                nameEl.className = "ur-lora-ac-name";
                nameEl.title = lname;
                nameEl.innerHTML = highlightName(lname, q);

                item.appendChild(nameEl);
                if (existingSet.has(lname)) {
                    const addedPill = document.createElement("span");
                    addedPill.className = "ur-pill";
                    addedPill.textContent = "Added";
                    item.appendChild(addedPill);
                }

                const tick = document.createElement("button");
                tick.type = "button";
                tick.className = "ur-lora-ac-tick";
                tick.textContent = "✓";
                tick.title = `Insert ${lname}`;
                tick.onmousedown = (e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    insertLoraByName(lname);
                };
                item.appendChild(tick);

                item.onmousedown = (e) => {
                    e.preventDefault();
                    insertLoraByName(lname);
                };
                dropdown.appendChild(item);
            });
            dropdown.classList.add("open");
        }

        addBtn.onclick = () => {
            searchIn.focus();
            selIdx = 0;
            renderDropdown();
        };

        insertTickBtn.onmousedown = (e) => {
            e.preventDefault();
            if (!curMatches.length) curMatches = rankLoraMatches(searchIn.value);
            const target = curMatches[selIdx] || curMatches[0];
            if (target) insertLoraByName(target);
        };

        searchIn.addEventListener("focus", () => {
            selIdx = 0;
            renderDropdown();
        });
        searchIn.addEventListener("input", () => {
            selIdx = 0;
            renderDropdown();
        });
        searchIn.addEventListener("blur", () => {
            setTimeout(() => closeDropdown(), 160);
        });
        searchIn.addEventListener("keydown", (e) => {
            if (!dropdown.classList.contains("open")) {
                if (e.key === "ArrowDown") { renderDropdown(); e.preventDefault(); }
                return;
            }
            if (e.key === "ArrowDown") {
                e.preventDefault();
                if (curMatches.length) {
                    selIdx = (selIdx + 1) % curMatches.length;
                    renderDropdown();
                    dropdown.children[selIdx]?.scrollIntoView({ block: "nearest" });
                }
            } else if (e.key === "ArrowUp") {
                e.preventDefault();
                if (curMatches.length) {
                    selIdx = (selIdx - 1 + curMatches.length) % curMatches.length;
                    renderDropdown();
                    dropdown.children[selIdx]?.scrollIntoView({ block: "nearest" });
                }
            } else if (e.key === "Enter" || e.key === "Tab") {
                if (curMatches.length) {
                    e.preventDefault();
                    insertLoraByName(curMatches[selIdx] || curMatches[0]);
                }
            } else if (e.key === "Escape") {
                e.preventDefault();
                e.stopPropagation();
                closeDropdown();
            }
        });

        const listWrap = document.createElement("div");
        listWrap.style.cssText = "display:flex;flex-direction:column;gap:5px;";

        function renderRows() {
            listWrap.innerHTML = "";
            if (!loraList.length) {
                const empty = document.createElement("div");
                empty.className = "ur-sublabel";
                empty.style.padding = "4px 2px";
                empty.textContent = "No LoRAs stacked yet. Type a name above & click ✓ (or press Enter) to add.";
                listWrap.appendChild(empty);
                return;
            }

            loraList.forEach((entry, idx) => {
                const card = document.createElement("div");
                card.className = `ur-lora-card ${entry.enabled === false ? "disabled" : ""}`;

                const row1 = document.createElement("div");
                row1.className = "ur-lora-row";

                const chk = document.createElement("input");
                chk.type = "checkbox"; chk.checked = entry.enabled !== false;
                chk.title = "Enable / Disable this LoRA";
                chk.onchange = () => { pushUndo(); entry.enabled = chk.checked; onMutate(); };

                const sel = document.createElement("select");
                sel.className = "ur-select";
                sel.style.cssText = "flex:1;min-width:0;font-size:11px;";
                const opts = availableLoras.slice();
                if (entry.name && !opts.includes(entry.name)) opts.unshift(entry.name);
                if (!opts.length) {
                    const o = document.createElement("option");
                    o.value = ""; o.textContent = "(No LoRAs found)";
                    sel.appendChild(o);
                } else {
                    opts.forEach((lname) => {
                        const o = document.createElement("option");
                        o.value = lname; o.textContent = lname;
                        sel.appendChild(o);
                    });
                }
                sel.value = entry.name || "";
                sel.onchange = () => { pushUndo(); entry.name = sel.value; onMutate(); };

                const del = document.createElement("button");
                del.className = "ur-btn sm danger"; del.textContent = "✕"; del.title = "Remove LoRA";
                del.onclick = () => { pushUndo(); loraList.splice(idx, 1); onMutate(); };

                row1.append(chk, sel, del);

                const row2 = document.createElement("div");
                row2.className = "ur-lora-row";
                row2.style.justifyContent = "space-between";

                const mLbl = document.createElement("span"); mLbl.className = "ur-sublabel"; mLbl.textContent = "Model:";
                const mIn = document.createElement("input");
                mIn.type = "number"; mIn.step = "0.05"; mIn.min = "-5"; mIn.max = "5";
                mIn.className = "ur-input ur-lora-num"; mIn.value = Number(entry.strength_model ?? 0.8).toFixed(2);
                mIn.onchange = () => { entry.strength_model = clamp(+mIn.value || 0, -5, 5); };

                const cLbl = document.createElement("span"); cLbl.className = "ur-sublabel"; cLbl.textContent = "CLIP:";
                const cIn = document.createElement("input");
                cIn.type = "number"; cIn.step = "0.05"; cIn.min = "-5"; cIn.max = "5";
                cIn.className = "ur-input ur-lora-num"; cIn.value = Number(entry.strength_clip ?? 0.8).toFixed(2);
                cIn.onchange = () => { entry.strength_clip = clamp(+cIn.value || 0, -5, 5); };

                row2.append(mLbl, mIn, cLbl, cIn);
                card.append(row1, row2);
                listWrap.appendChild(card);
            });
        }

        box.appendChild(listWrap);
        renderRows();
        return box;
    }

    function renderInspector() {
        inspectorScroll.innerHTML = "";

        if (activeTab === "region") {
            if (selectedId === GLOBAL_LAYER_ID) {
                const gHdr = document.createElement("div");
                gHdr.innerHTML = `<div class="ur-label" style="font-size:13px;color:#c7d2fe;">GLOBAL — Scene, Quality & Shared Style</div><div class="ur-sublabel">Applies globally and feeds Double Highres Fix · tune engine knobs in the Settings tab</div>`;
                inspectorScroll.appendChild(gHdr);

                // Global Positive
                const gpWrap = document.createElement("div"); gpWrap.className = "ur-field";
                gpWrap.innerHTML = `<span class="ur-label">Global Positive Prompt (Style / Quality / Scene)</span>`;
                const gpTa = document.createElement("textarea"); gpTa.className = "ur-textarea"; gpTa.style.minHeight = "116px";
                gpTa.placeholder = isDitStudio
                    ? "Warm painterly illustration of a cozy sunlit bakery and workshop at golden dusk..."
                    : "masterpiece, best quality, 2girls, anime style, golden hour lighting...";
                gpTa.value = state.global_positive || "";
                gpWrap.appendChild(gpTa);
                inspectorScroll.appendChild(gpWrap);
                attachPromptAutocomplete(gpTa, (v) => { state.global_positive = v; updateGlobalLayerPreviewInPlace(); });

                // Optional Base/BG prompt (when using Separate Base/BG inheritance mode)
                if (state.inheritance_mode === "Global Prefix + Separate Base/BG") {
                    const bgWrap = document.createElement("div"); bgWrap.className = "ur-field";
                    bgWrap.innerHTML = `<span class="ur-label">Base / Background Scene Prompt</span>`;
                    const bgTa = document.createElement("textarea"); bgTa.className = "ur-textarea"; bgTa.style.minHeight = "72px";
                    bgTa.placeholder = "sunset beach, ocean waves, dramatic clouds...";
                    bgTa.value = state.base_background_prompt || "";
                    bgWrap.appendChild(bgTa);
                    inspectorScroll.appendChild(bgWrap);
                    attachPromptAutocomplete(bgTa, (v) => { state.base_background_prompt = v; });
                }

                if (isDitStudio) {
                    const mossBox = document.createElement("div");
                    mossBox.style.cssText = "background:#141b2c;padding:9px 10px;border-radius:7px;border:1px solid #2b3855;display:flex;flex-direction:column;gap:8px;min-width:0;";
                    mossBox.innerHTML = `<div class="ur-label" style="color:#7dd3fc;">MOSS-Image / Kromoss Native BBox</div><div class="ur-sublabel">Auto-compiles Studio regions into single-pass abs_centralized/yxyx JSON when a MOSS/Kromoss model is loaded.</div>`;
                    const mGrid = document.createElement("div"); mGrid.className = "ur-grid2";
                    mGrid.style.gridTemplateColumns = "minmax(0, 1.45fr) minmax(0, 1fr)";
                    const modeWrap = document.createElement("div"); modeWrap.className = "ur-field";
                    modeWrap.innerHTML = `<span class="ur-sublabel">Routing Mode</span>`;
                    const modeSel = document.createElement("select"); modeSel.className = "ur-select";
                    [["auto", "Auto (MOSS Native BBox)"], ["native_bbox", "Force Native BBox JSON"], ["single_prompt", "Single Prompt (No Split / Caption Only)"], ["attention_masks", "Force Attention Masks"]].forEach(([v, l]) => {
                        const o = document.createElement("option"); o.value = v; o.textContent = l; modeSel.appendChild(o);
                    });
                    modeSel.value = state.moss_mode || "auto";
                    modeSel.onchange = () => { state.moss_mode = modeSel.value; };
                    modeWrap.appendChild(modeSel);

                    const canWrap = document.createElement("div"); canWrap.className = "ur-field";
                    canWrap.innerHTML = `<span class="ur-sublabel">Canvas Type</span>`;
                    const canSel = document.createElement("select"); canSel.className = "ur-select";
                    [["single", "single"], ["multi_panel", "multi_panel"], ["collage", "collage"]].forEach(([v, l]) => {
                        const o = document.createElement("option"); o.value = v; o.textContent = l; canSel.appendChild(o);
                    });
                    canSel.value = state.moss_canvas || "single";
                    canSel.onchange = () => { state.moss_canvas = canSel.value; };
                    canWrap.appendChild(canSel);
                    mGrid.append(modeWrap, canWrap);

                    const metaWrap = document.createElement("div"); metaWrap.className = "ur-field";
                    metaWrap.innerHTML = `<span class="ur-sublabel">Summary Meta Tags (optional, comma-separated)</span>`;
                    const metaIn = document.createElement("input"); metaIn.className = "ur-input";
                    metaIn.placeholder = "editorial poster, studio photography, fantasy illustration";
                    metaIn.value = (state.moss_meta || []).join(", ");
                    metaIn.oninput = () => { state.moss_meta = metaIn.value.split(",").map((s) => s.trim()).filter(Boolean); };
                    metaWrap.appendChild(metaIn);

                    mossBox.append(mGrid, metaWrap);
                    inspectorScroll.appendChild(mossBox);
                }

                // Global Negative (collapsible optional drawer on DiT/Kromoss since CFG 1.0 Turbo ignores negative)
                const gnTa = document.createElement("textarea"); gnTa.className = "ur-textarea"; gnTa.style.minHeight = "72px";
                gnTa.placeholder = isDitStudio
                    ? "Optional (leave empty for 8-step Turbo @ CFG 1.0; use at CFG >= 2.0)..."
                    : "worst quality, lowres, bad anatomy, watermark...";
                gnTa.value = state.global_negative || "";
                if (isDitStudio) {
                    const gnDet = document.createElement("details");
                    gnDet.style.cssText = "background:#111827;border:1px solid #263147;border-radius:7px;padding:8px 10px;";
                    gnDet.open = Boolean((state.global_negative || "").trim());
                    const gnSum = document.createElement("summary");
                    gnSum.className = "ur-sublabel";
                    gnSum.style.cssText = "cursor:pointer;font-weight:600;color:#94a3b8;user-select:none;";
                    gnSum.textContent = "Global Negative Prompt (Optional — ignored at CFG 1.0 Turbo)";
                    gnTa.style.marginTop = "7px";
                    gnDet.append(gnSum, gnTa);
                    inspectorScroll.appendChild(gnDet);
                } else {
                    const gnWrap = document.createElement("div"); gnWrap.className = "ur-field";
                    gnWrap.innerHTML = `<span class="ur-label">Global Negative Prompt</span>`;
                    gnWrap.appendChild(gnTa);
                    inspectorScroll.appendChild(gnWrap);
                }
                attachPromptAutocomplete(gnTa, (v) => { state.global_negative = v; });

                const divG = document.createElement("div"); divG.className = "ur-divider";
                inspectorScroll.appendChild(divG);

                if (!Array.isArray(state.global_loras)) state.global_loras = [];
                inspectorScroll.appendChild(
                    buildLoraStackerUI(
                        "Global LoRA Stack",
                        "Applied to the full image & clean_model (Double Highres Fix)",
                        state.global_loras,
                        () => { renderLayers(); renderInspector(); }
                    )
                );
                return;
            }

            const reg = getSelectedRegion();
            if (!reg) {
                inspectorScroll.innerHTML = `<div class="ur-sublabel">Select GLOBAL or a region on the left, or click "+ Add" to create a region.</div>`;
                return;
            }
            const rIdx = state.regions.indexOf(reg);

            // Name & Shape Row
            const topGrid = document.createElement("div");
            topGrid.className = "ur-grid2";
            const nameWrap = document.createElement("div");
            nameWrap.className = "ur-field";
            nameWrap.innerHTML = `<span class="ur-label">Region R${rIdx + 1} Name</span>`;
            const nameIn = document.createElement("input");
            nameIn.className = "ur-input"; nameIn.value = reg.name;
            nameIn.oninput = () => { reg.name = nameIn.value; if (!updateLayerRowInPlace(reg)) renderLayers(); redrawStage(); };
            nameWrap.appendChild(nameIn);

            const shapeWrap = document.createElement("div");
            shapeWrap.className = "ur-field";
            shapeWrap.innerHTML = `<span class="ur-label">Mask Shape</span>`;
            const shapeSel = document.createElement("select");
            shapeSel.className = "ur-select";
            [["rect", "Rectangle"], ["polygon", "Polygon / Lasso"], ["brush", "Brush Mask"]].forEach(([v, l]) => {
                const o = document.createElement("option"); o.value = v; o.textContent = l; shapeSel.appendChild(o);
            });
            shapeSel.value = reg.shape;
            shapeSel.onchange = () => {
                pushUndo();
                reg.shape = shapeSel.value;
                if (reg.shape === "polygon" && (!reg.polygon || reg.polygon.length < 3)) {
                    const rc = reg.rect || { x: 0.2, y: 0.2, w: 0.5, h: 0.6 };
                    reg.polygon = [
                        [rc.x, rc.y], [rc.x + rc.w, rc.y],
                        [rc.x + rc.w, rc.y + rc.h], [rc.x, rc.y + rc.h],
                    ];
                }
                if (reg.shape === "brush") setTool("brush");
                renderLayers(); renderInspector(); redrawStage();
            };
            shapeWrap.appendChild(shapeSel);
            topGrid.append(nameWrap, shapeWrap);
            inspectorScroll.appendChild(topGrid);

            // Positive Prompt
            const posWrap = document.createElement("div");
            posWrap.className = "ur-field";
            posWrap.innerHTML = `<span class="ur-label">Region Positive Prompt</span>`;
            const posTa = document.createElement("textarea");
            posTa.className = "ur-textarea"; posTa.style.minHeight = "96px";
            posTa.placeholder = isDitStudio
                ? "Clothed anthropomorphic red fox baker holding a warm braided brioche loaf..."
                : "1girl, red hair, wizard hat, glowing staff, smiling...";
            posTa.value = reg.positive || "";
            posWrap.appendChild(posTa);
            inspectorScroll.appendChild(posWrap);
            attachPromptAutocomplete(posTa, (v) => { reg.positive = v; });

            if (isDitStudio) {
                const mossRegBox = document.createElement("div");
                mossRegBox.style.cssText = "background:#141b2c;padding:10px 12px;border-radius:7px;border:1px solid #2b3855;display:flex;flex-direction:column;gap:8px;min-width:0;";
                const mTop = document.createElement("div"); mTop.className = "ur-grid2";
                mTop.style.gridTemplateColumns = "minmax(0, 1.15fr) minmax(0, 1fr)";
                const lblWrap = document.createElement("div"); lblWrap.className = "ur-field";
                lblWrap.innerHTML = `<span class="ur-sublabel">MOSS / Kromoss Item Label</span>`;
                const lblSel = document.createElement("select"); lblSel.className = "ur-select";
                [["object", "object (Default)"], ["character", "character (Subject)"], ["text", "text (Exact Copy)"]].forEach(([v, l]) => {
                    const o = document.createElement("option"); o.value = v; o.textContent = l; lblSel.appendChild(o);
                });
                lblSel.value = reg.moss_label || "object";
                lblSel.onchange = () => {
                    pushUndo();
                    reg.moss_label = lblSel.value;
                    renderLayers();
                    renderInspector();
                    redrawStage();
                };
                lblWrap.appendChild(lblSel);

                const tagsWrap = document.createElement("div"); tagsWrap.className = "ur-field";
                tagsWrap.innerHTML = `<span class="ur-sublabel">Item Tags (optional, CSV)</span>`;
                const tagsIn = document.createElement("input"); tagsIn.className = "ur-input";
                tagsIn.placeholder = "headline, brass, serif";
                tagsIn.value = (reg.moss_tags || []).join(", ");
                tagsIn.oninput = () => { reg.moss_tags = tagsIn.value.split(",").map((s) => s.trim()).filter(Boolean); };
                tagsWrap.appendChild(tagsIn);
                mTop.append(lblWrap, tagsWrap);
                mossRegBox.appendChild(mTop);

                if (reg.moss_label === "text") {
                    const txtWrap = document.createElement("div"); txtWrap.className = "ur-field";
                    txtWrap.innerHTML = `<span class="ur-label" style="color:#fde047;">Exact Rendered Text (Literal Typography)</span>`;
                    const txtTa = document.createElement("textarea"); txtTa.className = "ur-textarea"; txtTa.style.minHeight = "52px";
                    txtTa.placeholder = "Exact wording to render inside this box (use Enter for line breaks)...";
                    txtTa.value = reg.moss_text || "";
                    txtTa.oninput = () => { reg.moss_text = txtTa.value; redrawStage(); };
                    txtWrap.appendChild(txtTa);
                    mossRegBox.appendChild(txtWrap);
                }
                inspectorScroll.appendChild(mossRegBox);
            }

            // Negative Prompt (collapsible optional drawer on DiT/Kromoss since CFG 1.0 Turbo ignores negative)
            const negTa = document.createElement("textarea");
            negTa.className = "ur-textarea"; negTa.style.minHeight = "54px";
            negTa.placeholder = isDitStudio
                ? "Optional (leave empty for 8-step Turbo @ CFG 1.0)..."
                : "Optional exclusions for this region only (e.g. blue hair, armor)...";
            negTa.value = reg.negative || "";
            if (isDitStudio) {
                const negDet = document.createElement("details");
                negDet.style.cssText = "background:#111827;border:1px solid #263147;border-radius:7px;padding:8px 10px;";
                negDet.open = Boolean((reg.negative || "").trim());
                const negSum = document.createElement("summary");
                negSum.className = "ur-sublabel";
                negSum.style.cssText = "cursor:pointer;font-weight:600;color:#94a3b8;user-select:none;";
                negSum.textContent = "Region Negative Prompt (Optional — ignored at CFG 1.0 Turbo)";
                negTa.style.marginTop = "7px";
                negDet.append(negSum, negTa);
                inspectorScroll.appendChild(negDet);
            } else {
                const negWrap = document.createElement("div");
                negWrap.className = "ur-field";
                negWrap.innerHTML = `<div class="ur-field-row"><span class="ur-label">Region Negative Prompt</span><span class="ur-sublabel">Optional · merged w/ global</span></div>`;
                negWrap.appendChild(negTa);
                inspectorScroll.appendChild(negWrap);
            }
            attachPromptAutocomplete(negTa, (v) => { reg.negative = v; });

            // Weight & Feather
            inspectorScroll.appendChild(makeSliderField("Attention Weight", reg.weight, 0, 3.0, 0.05, (v) => {
                reg.weight = v; if (!updateLayerRowInPlace(reg)) renderLayers();
            }));
            inspectorScroll.appendChild(makeSliderField("Feather Blur", reg.feather, 0, 0.35, 0.01, (v) => {
                reg.feather = v; redrawStage();
            }));

            // Step Window + Visual Bar
            const stepBox = document.createElement("div");
            stepBox.className = "ur-field";
            const stepGrid = document.createElement("div");
            stepGrid.className = "ur-grid2";
            const bar = document.createElement("div");
            bar.className = "ur-step-bar";
            const fill = document.createElement("div");
            fill.className = "ur-step-fill";
            bar.appendChild(fill);
            const updateBar = () => {
                fill.style.left = `${(reg.start_step * 100).toFixed(1)}%`;
                fill.style.width = `${(Math.max(0.01, reg.end_step - reg.start_step) * 100).toFixed(1)}%`;
                fill.style.background = reg.color;
            };
            updateBar();
            stepGrid.appendChild(makeSliderField("Start Step", reg.start_step, 0, 1, 0.05, (v) => {
                reg.start_step = Math.min(v, reg.end_step); updateBar();
            }, (v) => `${Math.round(v * 100)}%`));
            stepGrid.appendChild(makeSliderField("End Step", reg.end_step, 0, 1, 0.05, (v) => {
                reg.end_step = Math.max(v, reg.start_step); updateBar();
            }, (v) => `${Math.round(v * 100)}%`));
            stepBox.append(stepGrid, bar);
            inspectorScroll.appendChild(stepBox);

            // Cutout Toggle + LoRA Strength
            const cutRow = document.createElement("label");
            cutRow.className = "ur-field-row";
            cutRow.style.cssText = "background:#1b2030;padding:8px 10px;border-radius:6px;border:1px solid #2b3348;cursor:pointer;";
            const cutInfo = document.createElement("div");
            cutInfo.innerHTML = `<div class="ur-label">Cutout (Occlude Layers Below)</div><div class="ur-sublabel">Punches this subject out of background regions beneath it</div>`;
            const cutChk = document.createElement("input");
            cutChk.type = "checkbox"; cutChk.checked = !!reg.cutout;
            cutChk.onchange = () => { pushUndo(); reg.cutout = cutChk.checked; renderLayers(); redrawStage(); };
            cutRow.append(cutInfo, cutChk);
            inspectorScroll.appendChild(cutRow);

            inspectorScroll.appendChild(makeSliderField("LoRA Mask Strength", reg.lora_strength ?? 1.0, 0, 3.0, 0.05, (v) => {
                reg.lora_strength = v;
            }));

            // Built-in Per-Region LoRA Stacker (auto-isolated via Hook-LoRA + private CLIP!)
            if (!Array.isArray(reg.loras)) reg.loras = [];
            inspectorScroll.appendChild(
                buildLoraStackerUI(
                    `Region R${rIdx + 1} LoRAs (Isolated)`,
                    "Character/outfit LoRAs isolated strictly to this region's mask & CLIP encoding",
                    reg.loras,
                    () => { renderLayers(); renderInspector(); }
                )
            );

            // Shape-specific helpers
            const div = document.createElement("div"); div.className = "ur-divider";
            inspectorScroll.appendChild(div);
            if (reg.shape === "rect") {
                const coords = document.createElement("div");
                coords.className = "ur-grid4";
                [["X", "x"], ["Y", "y"], ["W", "w"], ["H", "h"]].forEach(([lbl, k]) => {
                    const f = document.createElement("div"); f.className = "ur-field";
                    f.innerHTML = `<span class="ur-sublabel">${lbl}</span>`;
                    const inp = document.createElement("input");
                    inp.type = "number"; inp.step = "0.02"; inp.min = "0"; inp.max = "1";
                    inp.className = "ur-input"; inp.value = (reg.rect[k] ?? 0).toFixed(2);
                    inp.onchange = () => {
                        pushUndo();
                        reg.rect[k] = clamp(+inp.value || 0, 0, 1);
                        if (reg.rect.x + reg.rect.w > 1) reg.rect.w = Math.max(0.02, 1 - reg.rect.x);
                        if (reg.rect.y + reg.rect.h > 1) reg.rect.h = Math.max(0.02, 1 - reg.rect.y);
                        redrawStage();
                    };
                    f.appendChild(inp); coords.appendChild(f);
                });
                inspectorScroll.appendChild(coords);
            } else if (reg.shape === "brush") {
                const brow = document.createElement("div");
                brow.style.cssText = "display:flex;gap:6px;";
                const fillB = document.createElement("button"); fillB.className = "ur-btn sm"; fillB.textContent = "Fill All";
                fillB.onclick = () => {
                    pushUndo();
                    brushCtx.fillStyle = "#ffffff"; brushCtx.fillRect(0, 0, BRUSH_RES, BRUSH_RES);
                    flushBrushBufToRegion(reg); redrawStage();
                };
                const clrB = document.createElement("button"); clrB.className = "ur-btn sm danger"; clrB.textContent = "Clear Mask";
                clrB.onclick = () => {
                    pushUndo();
                    brushCtx.clearRect(0, 0, BRUSH_RES, BRUSH_RES);
                    flushBrushBufToRegion(reg); redrawStage();
                };
                const convB = document.createElement("button"); convB.className = "ur-btn sm"; convB.textContent = "Paint Now";
                convB.onclick = () => setTool("brush");
                brow.append(convB, fillB, clrB);
                inspectorScroll.appendChild(brow);
            } else if (reg.shape === "polygon") {
                const prow = document.createElement("div");
                prow.style.cssText = "display:flex;gap:6px;";
                const drawP = document.createElement("button"); drawP.className = "ur-btn sm primary"; drawP.textContent = "Redraw Polygon (P)";
                drawP.onclick = () => setTool("polygon");
                prow.appendChild(drawP);
                inspectorScroll.appendChild(prow);
            }
        } else if (activeTab === "loras") {
            if (!Array.isArray(state.global_loras)) state.global_loras = [];
            inspectorScroll.appendChild(
                buildLoraStackerUI(
                    "Global LoRA Stack",
                    "Applied to the full image (style, detail, lighting LoRAs — replaces external LoRA Stacker)",
                    state.global_loras,
                    () => { renderInspector(); }
                )
            );

            const divL = document.createElement("div"); divL.className = "ur-divider";
            inspectorScroll.appendChild(divL);

            const sumHdr = document.createElement("div");
            sumHdr.innerHTML = `<div class="ur-label">Per-Region LoRAs Overview</div><div class="ur-sublabel">Each region's isolated Character/Subject LoRAs</div>`;
            inspectorScroll.appendChild(sumHdr);

            state.regions.forEach((reg, idx) => {
                if (!Array.isArray(reg.loras)) reg.loras = [];
                inspectorScroll.appendChild(
                    buildLoraStackerUI(
                        `R${idx + 1}: ${reg.name}`,
                        `Mask strength: ${(reg.lora_strength ?? 1.0).toFixed(2)} · Steps ${Math.round((reg.start_step ?? 0) * 100)}%–${Math.round((reg.end_step ?? 0.8) * 100)}%`,
                        reg.loras,
                        () => { renderLayers(); renderInspector(); }
                    )
                );
            });
        } else if (activeTab === "global") {
            const setHdr = document.createElement("div");
            setHdr.innerHTML = `<div class="ur-label" style="font-size:13px;color:#e2e8f0;">Regional Attention Engine Settings</div><div class="ur-sublabel">Edit Global prompts directly via the pinned GLOBAL card at the top of the left stack</div>`;
            inspectorScroll.appendChild(setHdr);

            // Inheritance Mode
            const inhWrap = document.createElement("div");
            inhWrap.className = "ur-field";
            inhWrap.innerHTML = `<span class="ur-label">CLIP Global Prompt Inheritance</span>`;
            const inhSel = document.createElement("select");
            inhSel.className = "ur-select";
            INHERITANCE_MODES.forEach((m) => {
                const o = document.createElement("option"); o.value = m; o.textContent = m; inhSel.appendChild(o);
            });
            inhSel.value = state.inheritance_mode;
            const inhHelp = document.createElement("span");
            inhHelp.className = "ur-sublabel";
            const modeDescs = {
                "Inherit Global Prefix": "Prepends Global Positive into every region's CLIP encoding so Illustrious/NoobAI art style stays cohesive.",
                "Pure Separate (Classic)": "Encodes each region strictly on its own; relies on Base Weight to mix in Global.",
                "Global Prefix + Separate Base/BG": "Prepends Global Positive to all regions, while Base/BG prompt fills uncovered background areas.",
            };
            inhHelp.textContent = modeDescs[state.inheritance_mode] || "";
            inhSel.onchange = () => {
                state.inheritance_mode = inhSel.value;
                inhHelp.textContent = modeDescs[state.inheritance_mode] || "";
                renderInspector();
            };
            inhWrap.append(inhSel, inhHelp);
            inspectorScroll.appendChild(inhWrap);

            const div = document.createElement("div"); div.className = "ur-divider";
            inspectorScroll.appendChild(div);

            inspectorScroll.appendChild(makeSliderField("Base / Global Fill Weight", state.base_weight, 0, 1.5, 0.05, (v) => {
                state.base_weight = v;
            }));
            inspectorScroll.appendChild(makeSliderField("Smooth Release Fade Width", state.smooth_release_width, 0, 0.40, 0.02, (v) => {
                state.smooth_release_width = v;
            }, (v) => `${Math.round(v * 100)}%`));
            inspectorScroll.appendChild(makeSliderField("Anti-Bleed (attn1) Strength", state.anti_bleed_strength, 0, 1.0, 0.05, (v) => {
                state.anti_bleed_strength = v;
            }));
            inspectorScroll.appendChild(makeSliderField("Anti-Bleed End Step", state.anti_bleed_end, 0, 1.0, 0.05, (v) => {
                state.anti_bleed_end = v;
            }, (v) => `${Math.round(v * 100)}%`));
        } else if (activeTab === "syntax") {
            const synWrap = document.createElement("div");
            synWrap.className = "ur-field";
            synWrap.innerHTML = `<span class="ur-label">Split-Prompting Quick Syntax Editor</span>`;
            const synTa = document.createElement("textarea");
            synTa.className = "ur-textarea"; synTa.style.minHeight = "220px";
            synTa.value = exportStateToSplitSyntax(state);
            synWrap.appendChild(synTa);

            const btnRow = document.createElement("div");
            btnRow.style.cssText = "display:flex;gap:6px;";
            const applyBtn = document.createElement("button");
            applyBtn.className = "ur-btn primary"; applyBtn.style.flex = "1";
            applyBtn.textContent = "Parse & Sync to Canvas";
            applyBtn.onclick = () => {
                const parsed = parseSplitSyntaxJS(synTa.value);
                if (!parsed.regions.length) return;
                pushUndo();
                if (parsed.global_positive) state.global_positive = parsed.global_positive;
                state.regions = parsed.regions;
                selectedId = state.regions[0]?.id || null;
                renderLayers(); redrawStage();
            };
            const exportBtn = document.createElement("button");
            exportBtn.className = "ur-btn"; exportBtn.textContent = "Pull from Canvas";
            exportBtn.onclick = () => { synTa.value = exportStateToSplitSyntax(state); };
            btnRow.append(applyBtn, exportBtn);

            const cheat = document.createElement("div");
            cheat.className = "ur-sublabel";
            cheat.style.cssText = "background:#101420;padding:8px;border-radius:6px;border:1px solid #242c3e;line-height:1.5;";
            cheat.innerHTML = `
                <b>Syntax Reference:</b><br/>
                • <code>ADDBASE</code> — separates Global prompt from regions<br/>
                • <code>ADDCOL</code> / <code>COUPLE</code> / <code>BREAK</code> — split into columns<br/>
                • <code>ADDROW</code> — start a new horizontal row (2D grid)<br/>
                • <code>MASK(x1,y1,x2,y2)</code> — explicit box coords (0..1)<br/>
                • <code>STEP(0.0,0.8)</code> · <code>FEATHER(0.06)</code> · <code>WEIGHT(1.2)</code> · <code>CUTOUT</code><br/>
                • <code>NEG: blue hair, glasses</code> — per-region negative prompt
            `;
            inspectorScroll.append(synWrap, btnRow, cheat);
            attachPromptAutocomplete(synTa, null);

            if (isDitStudio) {
                const mDiv = document.createElement("div"); mDiv.className = "ur-divider";
                const mWrap = document.createElement("div"); mWrap.className = "ur-field";
                mWrap.innerHTML = `<span class="ur-label" style="color:#7dd3fc;">MOSS / Kromoss Layout JSON (Import / Export)</span><span class="ur-sublabel">Accepts either abs/xyxy draft JSON or compiled abs_centralized/yxyx JSON</span>`;
                const mTa = document.createElement("textarea");
                mTa.className = "ur-textarea"; mTa.style.minHeight = "160px"; mTa.style.fontFamily = "monospace"; mTa.style.fontSize = "11px";
                mTa.value = JSON.stringify(exportStateToMossDraftJS(state), null, 2);
                mWrap.appendChild(mTa);

                const mBtns = document.createElement("div"); mBtns.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;";
                const mImpBtn = document.createElement("button"); mImpBtn.className = "ur-btn primary"; mImpBtn.style.flex = "1";
                mImpBtn.textContent = "Import MOSS JSON → Canvas";
                const mStatus = document.createElement("span"); mStatus.className = "ur-sublabel";
                mImpBtn.onclick = () => {
                    try {
                        const imp = importMossJsonToStateJS(mTa.value, state);
                        pushUndo();
                        if (imp.width) state.width = imp.width;
                        if (imp.height) state.height = imp.height;
                        if (imp.global_positive) state.global_positive = imp.global_positive;
                        if (imp.moss_canvas) state.moss_canvas = imp.moss_canvas;
                        if (imp.moss_meta) state.moss_meta = imp.moss_meta;
                        if (imp.moss_palette) state.moss_palette = imp.moss_palette;
                        if (Array.isArray(imp.regions) && imp.regions.length) {
                            state.regions = imp.regions;
                            selectedId = state.regions[0].id;
                        }
                        syncAllUI();
                        mStatus.textContent = "Imported onto Studio canvas.";
                    } catch (err) {
                        mStatus.textContent = `Import error: ${err?.message || err}`;
                    }
                };
                const mPullBtn = document.createElement("button"); mPullBtn.className = "ur-btn";
                mPullBtn.textContent = "Pull Draft (xyxy)";
                mPullBtn.onclick = () => { mTa.value = JSON.stringify(exportStateToMossDraftJS(state), null, 2); mStatus.textContent = ""; };
                const mCompBtn = document.createElement("button"); mCompBtn.className = "ur-btn";
                mCompBtn.textContent = "Copy Compiled (yxyx)";
                mCompBtn.onclick = async () => {
                    const compiled = compileMossDraftJS(exportStateToMossDraftJS(state));
                    mTa.value = compiled;
                    try { await navigator.clipboard.writeText(compiled); mStatus.textContent = "Copied compiled MOSS prompt to clipboard."; }
                    catch { mStatus.textContent = "Generated compiled MOSS prompt above."; }
                };
                mBtns.append(mImpBtn, mPullBtn, mCompBtn);
                inspectorScroll.append(mDiv, mWrap, mBtns, mStatus);
            }
        }
    }

    function syncAllUI() {
        wInput.value = state.width;
        hInput.value = state.height;
        aspectSelect.value = ASPECT_RATIO_PRESETS[state.aspect_ratio] ? state.aspect_ratio : "Custom";
        renderLayers();
        renderInspector();
        sizeStageCanvas();
        redrawStage();
    }

    // ---- Canvas Pointer Interactions (Select/Move/Resize/Draw Rect/Poly/Brush) ----
    let dragMode = null; // "move" | "resize" | "draw_rect" | "drag_vertex" | "paint"
    let dragHandle = null;
    let dragVertexIdx = -1;
    let dragStart = null;
    let dragOrigRect = null;
    let lastBrushPt = null;

    function getNormPos(e) {
        const r = stageCanvas.getBoundingClientRect();
        return [
            clamp((e.clientX - r.left) / Math.max(1, r.width), 0, 1),
            clamp((e.clientY - r.top) / Math.max(1, r.height), 0, 1),
        ];
    }

    function hitTestRectHandle(reg, nx, ny) {
        if (!reg || reg.shape !== "rect") return null;
        const rc = reg.rect;
        const tol = 10 / Math.max(1, Math.min(stageCanvas.width, stageCanvas.height));
        const handles = [
            ["nw", rc.x, rc.y], ["ne", rc.x + rc.w, rc.y],
            ["sw", rc.x, rc.y + rc.h], ["se", rc.x + rc.w, rc.y + rc.h],
            ["n", rc.x + rc.w * 0.5, rc.y], ["s", rc.x + rc.w * 0.5, rc.y + rc.h],
            ["w", rc.x, rc.y + rc.h * 0.5], ["e", rc.x + rc.w, rc.y + rc.h * 0.5],
        ];
        for (const [id, hx, hy] of handles) {
            if (Math.hypot(nx - hx, ny - hy) <= tol) return id;
        }
        return null;
    }

    function hitTestPolygonVertex(reg, nx, ny) {
        if (!reg || reg.shape !== "polygon" || !reg.polygon) return -1;
        const tol = 11 / Math.max(1, Math.min(stageCanvas.width, stageCanvas.height));
        for (let i = 0; i < reg.polygon.length; i++) {
            if (Math.hypot(nx - reg.polygon[i][0], ny - reg.polygon[i][1]) <= tol) return i;
        }
        return -1;
    }

    function pointInPoly(poly, x, y) {
        let inside = false;
        for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
            const xi = poly[i][0], yi = poly[i][1];
            const xj = poly[j][0], yj = poly[j][1];
            const intersect = ((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-9) + xi);
            if (intersect) inside = !inside;
        }
        return inside;
    }

    function hitTestRegionTopDown(nx, ny) {
        for (let i = state.regions.length - 1; i >= 0; i--) {
            const reg = state.regions[i];
            if (reg.enabled === false) continue;
            if (reg.shape === "rect") {
                const rc = reg.rect;
                if (nx >= rc.x && nx <= rc.x + rc.w && ny >= rc.y && ny <= rc.y + rc.h) return reg;
            } else if (reg.shape === "polygon" && reg.polygon?.length >= 3) {
                if (pointInPoly(reg.polygon, nx, ny)) return reg;
            }
        }
        return null;
    }

    function paintBrushStroke(x0, y0, x1, y1, erase) {
        const rPx = Math.max(2, brushSizeNorm * BRUSH_RES * 0.5);
        brushCtx.save();
        brushCtx.globalCompositeOperation = erase ? "destination-out" : "source-over";
        brushCtx.strokeStyle = "#ffffff";
        brushCtx.fillStyle = "#ffffff";
        brushCtx.lineWidth = rPx * 2;
        brushCtx.lineCap = "round";
        brushCtx.lineJoin = "round";
        brushCtx.beginPath();
        brushCtx.moveTo(x0 * BRUSH_RES, y0 * BRUSH_RES);
        brushCtx.lineTo(x1 * BRUSH_RES, y1 * BRUSH_RES);
        brushCtx.stroke();
        brushCtx.beginPath();
        brushCtx.arc(x1 * BRUSH_RES, y1 * BRUSH_RES, rPx, 0, Math.PI * 2);
        brushCtx.fill();
        brushCtx.restore();
    }

    stageCanvas.addEventListener("dragstart", (e) => e.preventDefault());
    stageCanvas.addEventListener("pointerdown", (e) => {
        if (e.button === 2) {
            if (inProgressPoly) { inProgressPoly = null; redrawStage(); }
            return;
        }
        e.preventDefault();
        const [nx, ny] = getNormPos(e);
        const sel = getSelectedRegion();

        if (activeTool === "brush" || activeTool === "eraser") {
            if (!sel) return;
            pushUndo();
            if (sel.shape !== "brush") {
                brushCtx.clearRect(0, 0, BRUSH_RES, BRUSH_RES);
                sel.shape = "brush";
                brushBufRegionId = sel.id;
            } else if (brushBufRegionId !== sel.id) {
                loadRegionBrushIntoBuf(sel);
            }
            dragMode = "paint";
            lastBrushPt = [nx, ny];
            paintBrushStroke(nx, ny, nx, ny, activeTool === "eraser");
            stageCanvas.setPointerCapture(e.pointerId);
            redrawStage();
            return;
        }

        if (activeTool === "polygon") {
            if (!sel) return;
            if (!inProgressPoly) {
                inProgressPoly = [[nx, ny]];
            } else {
                // Close polygon if clicking near first point
                const [fx, fy] = inProgressPoly[0];
                const tol = 14 / Math.max(1, Math.min(stageCanvas.width, stageCanvas.height));
                if (inProgressPoly.length >= 3 && Math.hypot(nx - fx, ny - fy) <= tol) {
                    pushUndo();
                    sel.shape = "polygon";
                    sel.polygon = deepClone(inProgressPoly);
                    inProgressPoly = null;
                    setTool("select");
                    renderLayers(); renderInspector(); redrawStage();
                    return;
                }
                inProgressPoly.push([nx, ny]);
            }
            redrawStage();
            return;
        }

        if (activeTool === "rect") {
            if (!sel) return;
            pushUndo();
            sel.shape = "rect";
            dragMode = "draw_rect";
            dragStart = [nx, ny];
            sel.rect = { x: nx, y: ny, w: 0.01, h: 0.01 };
            stageCanvas.setPointerCapture(e.pointerId);
            renderLayers(); redrawStage();
            return;
        }

        // Select / Move / Resize
        if (sel) {
            const hId = hitTestRectHandle(sel, nx, ny);
            if (hId) {
                pushUndo();
                dragMode = "resize";
                dragHandle = hId;
                dragStart = [nx, ny];
                dragOrigRect = { ...sel.rect };
                stageCanvas.setPointerCapture(e.pointerId);
                return;
            }
            const vIdx = hitTestPolygonVertex(sel, nx, ny);
            if (vIdx >= 0) {
                pushUndo();
                dragMode = "drag_vertex";
                dragVertexIdx = vIdx;
                stageCanvas.setPointerCapture(e.pointerId);
                return;
            }
        }

        const hit = hitTestRegionTopDown(nx, ny);
        if (hit) {
            selectedId = hit.id;
            renderLayers(); renderInspector();
            if (hit.shape === "rect") {
                pushUndo();
                dragMode = "move";
                dragStart = [nx, ny];
                dragOrigRect = { ...hit.rect };
                stageCanvas.setPointerCapture(e.pointerId);
            } else if (hit.shape === "polygon") {
                pushUndo();
                dragMode = "move_poly";
                dragStart = [nx, ny];
                dragOrigRect = deepClone(hit.polygon);
                stageCanvas.setPointerCapture(e.pointerId);
            }
            redrawStage();
        }
    });

    stageCanvas.addEventListener("dblclick", () => {
        const sel = getSelectedRegion();
        if (activeTool === "polygon" && sel && inProgressPoly && inProgressPoly.length >= 3) {
            pushUndo();
            sel.shape = "polygon";
            sel.polygon = deepClone(inProgressPoly);
            inProgressPoly = null;
            setTool("select");
            renderLayers(); renderInspector(); redrawStage();
        }
    });

    stageCanvas.addEventListener("contextmenu", (e) => e.preventDefault());

    stageCanvas.addEventListener("pointermove", (e) => {
        const [nx, ny] = getNormPos(e);
        coordText.textContent = `${nx.toFixed(2)}, ${ny.toFixed(2)}`;

        if (activeTool === "brush" || activeTool === "eraser") {
            brushCursor = {
                x: nx,
                y: ny,
                radiusPx: Math.max(3, brushSizeNorm * Math.min(stageCanvas.width, stageCanvas.height) * 0.5),
                erase: activeTool === "eraser",
            };
        } else {
            brushCursor = null;
        }

        const sel = getSelectedRegion();
        if (!dragMode || !sel) {
            if (brushCursor) redrawStage();
            return;
        }

        if (dragMode === "paint") {
            paintBrushStroke(lastBrushPt[0], lastBrushPt[1], nx, ny, activeTool === "eraser");
            lastBrushPt = [nx, ny];
            redrawStage();
            return;
        }
        if (dragMode === "draw_rect") {
            const x0 = Math.min(dragStart[0], nx);
            const y0 = Math.min(dragStart[1], ny);
            sel.rect = { x: x0, y: y0, w: Math.max(0.02, Math.abs(nx - dragStart[0])), h: Math.max(0.02, Math.abs(ny - dragStart[1])) };
            redrawStage();
            return;
        }
        if (dragMode === "move") {
            const dx = nx - dragStart[0];
            const dy = ny - dragStart[1];
            sel.rect.x = clamp(dragOrigRect.x + dx, 0, 1 - dragOrigRect.w);
            sel.rect.y = clamp(dragOrigRect.y + dy, 0, 1 - dragOrigRect.h);
            redrawStage();
            return;
        }
        if (dragMode === "move_poly") {
            const dx = nx - dragStart[0];
            const dy = ny - dragStart[1];
            sel.polygon = dragOrigRect.map(([px, py]) => [clamp(px + dx, 0, 1), clamp(py + dy, 0, 1)]);
            redrawStage();
            return;
        }
        if (dragMode === "drag_vertex" && sel.polygon && dragVertexIdx >= 0) {
            sel.polygon[dragVertexIdx] = [nx, ny];
            redrawStage();
            return;
        }
        if (dragMode === "resize") {
            let x1 = dragOrigRect.x;
            let y1 = dragOrigRect.y;
            let x2 = dragOrigRect.x + dragOrigRect.w;
            let y2 = dragOrigRect.y + dragOrigRect.h;
            if (dragHandle.includes("w")) x1 = clamp(nx, 0, x2 - 0.03);
            if (dragHandle.includes("e")) x2 = clamp(nx, x1 + 0.03, 1);
            if (dragHandle.includes("n")) y1 = clamp(ny, 0, y2 - 0.03);
            if (dragHandle.includes("s")) y2 = clamp(ny, y1 + 0.03, 1);
            sel.rect = { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
            redrawStage();
        }
    });

    const finishDrag = () => {
        if (dragMode) {
            if (dragMode === "paint") {
                flushBrushBufToRegion(getSelectedRegion());
            }
            dragMode = null;
            renderInspector();
            redrawStage();
        }
    };
    stageCanvas.addEventListener("pointerup", finishDrag);
    stageCanvas.addEventListener("pointercancel", finishDrag);
    stageCanvas.addEventListener("pointerleave", () => {
        if (brushCursor) { brushCursor = null; redrawStage(); }
    });

    // Drag-and-drop & Paste reference image support
    stageViewport.addEventListener("dragover", (e) => { e.preventDefault(); });
    stageViewport.addEventListener("drop", (e) => {
        e.preventDefault();
        const f = e.dataTransfer?.files?.[0];
        if (f && f.type.startsWith("image/")) {
            const reader = new FileReader();
            reader.onload = () => loadRefFromUrl(reader.result);
            reader.readAsDataURL(f);
        }
    });

    function onPaste(e) {
        const items = e.clipboardData?.items || [];
        for (const item of items) {
            if (item.type.startsWith("image/")) {
                const blob = item.getAsFile();
                if (blob) {
                    const reader = new FileReader();
                    reader.onload = () => loadRefFromUrl(reader.result);
                    reader.readAsDataURL(blob);
                    e.preventDefault();
                    break;
                }
            }
        }
    }

    function onKeyDown(e) {
        const tag = (e.target?.tagName || "").toLowerCase();
        const isTyping = tag === "input" || tag === "textarea" || tag === "select" || Boolean(e.target?.isContentEditable);
        const consume = () => {
            e.preventDefault();
            e.stopPropagation();
            if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
        };
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
            if (!isTyping) {
                consume();
                if (e.shiftKey) doRedo(); else doUndo();
            }
            return;
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
            if (!isTyping) { consume(); doRedo(); }
            return;
        }
        if (e.key === "Escape") {
            if (
                document.querySelector(".ur-ac-mgr-backdrop") ||
                document.querySelector(".ur-ac-dropdown") ||
                document.querySelector(".pysssss-autocomplete") ||
                document.querySelector(".ur-lora-ac-dropdown.open")
            ) return;
            consume();
            if (inProgressPoly) { inProgressPoly = null; redrawStage(); return; }
            cleanupAndClose(true);
            return;
        }
        if (isTyping) return;
        if (e.key === "Backspace" || e.key === "Delete") {
            consume();
            return;
        }
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        const k = e.key.toLowerCase();
        if (k === "v") { consume(); setTool("select"); }
        else if (k === "r") { consume(); setTool("rect"); }
        else if (k === "p") { consume(); setTool("polygon"); }
        else if (k === "b") { consume(); setTool("brush"); }
        else if (k === "e") { consume(); setTool("eraser"); }
    }

    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("paste", onPaste);
    const onResize = () => { sizeStageCanvas(); redrawStage(); };
    window.addEventListener("resize", onResize);

    function cleanupAndClose(save) {
        if (stageRaf) {
            cancelAnimationFrame(stageRaf);
            stageRaf = 0;
        }
        window.removeEventListener("keydown", onKeyDown, true);
        window.removeEventListener("paste", onPaste);
        window.removeEventListener("resize", onResize);
        document.querySelectorAll(".pysssss-autocomplete, .ur-ac-dropdown").forEach((el) => el.remove());
        // Zero offscreen & stage canvas backing stores on close
        if (brushBuf) { brushBuf.width = 0; brushBuf.height = 0; }
        if (stageCanvas?._urLayerCanvas) {
            stageCanvas._urLayerCanvas.width = 0;
            stageCanvas._urLayerCanvas.height = 0;
            stageCanvas._urLayerCanvas = null;
        }
        if (stageCanvas) { stageCanvas.width = 0; stageCanvas.height = 0; }
        undoStack.length = 0;
        redoStack.length = 0;
        backdrop.remove();
        if (save && onCommit) onCommit(state, refUrl);
    }

    closeBtn.onclick = () => cleanupAndClose(true);
    backdrop.addEventListener("mousedown", (e) => {
        if (e.target === backdrop) cleanupAndClose(true);
    });

    // Init
    updateHint();
    renderLayers();
    renderInspector();
    refreshPresetDropdown();
    fetchCustomPresets().then((cp) => { customPresets = cp || {}; refreshPresetDropdown(); });
    fetchAvailableLoras().then((loras) => {
        availableLoras = loras || [];
        // Never wipe & recreate prompt textareas while the user is actively typing/autocompleting!
        const activeInInspector = document.activeElement && inspectorScroll.contains(document.activeElement);
        if (!activeInInspector) {
            renderInspector();
        }
    });
    requestAnimationFrame(() => {
        sizeStageCanvas();
        if (refUrl) loadRefFromUrl(refUrl);
        else redrawStage();
    });
}

// ---------------------------------------------------------------------------
// Inline ComfyUI Node Widget Attachment
// ---------------------------------------------------------------------------

function findUpstreamLoadImageUrl(node) {
    try {
        const inp = node.inputs?.find((i) => i.name === "reference_image");
        if (!inp || inp.link == null) return "";
        const link = app.graph?.links?.[inp.link];
        if (!link) return "";
        const srcNode = app.graph.getNodeById(link.origin_id);
        if (!srcNode) return "";
        // If upstream is LoadImage, read its filename widget immediately!
        const imgWidget = srcNode.widgets?.find((w) => w.name === "image" && typeof w.value === "string");
        if (imgWidget && imgWidget.value) {
            return api.apiURL(`/view?filename=${encodeURIComponent(imgWidget.value)}&type=input`);
        }
        if (srcNode.imgs && srcNode.imgs[0]?.src) {
            return srcNode.imgs[0].src;
        }
    } catch {}
    return "";
}

function hideWidgetCleanly(widget) {
    if (!widget) return;
    widget.type = "hidden";
    widget.hidden = true;
    widget.computeSize = () => [0, -4];
    widget.draw = () => {};
    widget.serialize = true;
    if (widget.inputEl) {
        widget.inputEl.style.display = "none";
        widget.inputEl.hidden = true;
    }
    if (widget.element) {
        widget.element.style.display = "none";
        widget.element.hidden = true;
    }
}

export function attachInlineStudioWidget(node) {
    if (node._urRegionalAttached || node._urRemoved) return;
    node._urRegionalAttached = true;
    injectStudioStyles();

    const jsonWidget = node.widgets?.find((w) => w.name === "studio_json");
    const splitWidget = node.widgets?.find((w) => w.name === "split_prompt");
    if (!jsonWidget) return;
    hideWidgetCleanly(jsonWidget);
    hideWidgetCleanly(splitWidget);

    let state = parseState(jsonWidget.value);
    let selectedId = state.regions[0]?.id || null;
    let refUrl = "";
    let refImg = null;

    function persistState(newState) {
        state = newState;
        jsonWidget.value = JSON.stringify(state);
        if (jsonWidget.callback) jsonWidget.callback(jsonWidget.value);
        // Keep hidden split_prompt clear when editing via Studio so stale text never overrides Studio
        if (splitWidget && splitWidget.value) {
            splitWidget.value = "";
            if (splitWidget.callback) splitWidget.callback("");
        }
        app.graph?.setDirtyCanvas(true, true);
        refreshInlineUI();
    }

    function setInlineRefUrl(url) {
        if (!url || url === refUrl) return;
        refUrl = url;
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => { refImg = img; redrawMini(); };
        img.src = refUrl;
    }

    // Build inline DOM container
    const root = document.createElement("div");
    root.className = "ur-node-widget";

    const hdr = document.createElement("div");
    hdr.className = "ur-node-hdr";
    const metaSpan = document.createElement("span");
    metaSpan.className = "ur-node-meta";
    const openBtn = document.createElement("button");
    openBtn.className = "ur-btn primary";
    openBtn.textContent = "◆ Open Regional Studio";
    hdr.append(metaSpan, openBtn);

    const canvasWrap = document.createElement("div");
    canvasWrap.className = "ur-node-canvas-wrap";
    const miniCanvas = document.createElement("canvas");
    miniCanvas.width = 240;
    miniCanvas.height = 240;
    canvasWrap.appendChild(miniCanvas);

    const isDitStudioNode = node?.comfyClass === NODE_TYPE_DIT_STUDIO || node?.type === NODE_TYPE_DIT_STUDIO;

    const quickBar = document.createElement("div");
    quickBar.className = "ur-node-quickbar";
    const quickSplits = [
        ["Single", "1 Full Canvas (Single Prompt / No Split)"],
        ["2-Col", "2 Columns (Left / Right)"],
        ["3-Col", "3 Columns (Left / Center / Right)"],
        ["2×2", "2x2 Grid (4 Quadrants)"],
        ["Center+BG", "Center Subject + Background (Cutout)"],
    ];
    quickSplits.forEach(([label, tplName]) => {
        const b = document.createElement("button");
        b.className = "ur-btn sm";
        b.textContent = label;
        b.onclick = (e) => {
            e.stopPropagation();
            const tpl = BUILTIN_TEMPLATES[tplName];
            if (!tpl) return;
            const next = deepClone(state);
            const old = next.regions;
            next.regions = tpl.map((item, i) => makeRegion(i, {
                ...item,
                positive: old[i]?.positive || "",
                negative: old[i]?.negative || "",
                moss_label: old[i]?.moss_label || item.moss_label || "object",
                moss_text: old[i]?.moss_text || "",
            }));
            if (isDitStudioNode) {
                if (tplName.startsWith("1 Full Canvas")) {
                    next.moss_mode = "single_prompt";
                } else if (next.moss_mode === "single_prompt") {
                    next.moss_mode = "auto";
                }
            }
            selectedId = next.regions[0]?.id || null;
            persistState(next);
        };
        quickBar.appendChild(b);
    });

    const promptReadout = document.createElement("div");
    promptReadout.className = "ur-node-prompts";
    promptReadout.title = "Live prompt readout from Regional Studio (click to edit in Studio)";
    promptReadout.onclick = (e) => { e.stopPropagation(); openStudio(); };

    root.append(hdr, canvasWrap, quickBar, promptReadout);

    function openStudio() {
        const detected = refUrl || findUpstreamLoadImageUrl(node);
        openRegionalStudioModal(state, detected, (updatedState, updatedRefUrl) => {
            if (updatedRefUrl) setInlineRefUrl(updatedRefUrl);
            if (!updatedState.regions.some((r) => r.id === selectedId)) {
                selectedId = updatedState.regions[0]?.id || null;
            }
            persistState(updatedState);
        }, isDitStudioNode);
    }
    openBtn.onclick = (e) => { e.stopPropagation(); openStudio(); };
    miniCanvas.ondblclick = (e) => { e.stopPropagation(); openStudio(); };

    function redrawMini() {
        const ratio = state.width / Math.max(1, state.height);
        const maxW = 248;
        const maxH = 210;
        let cw = maxW;
        let ch = cw / ratio;
        if (ch > maxH) { ch = maxH; cw = ch * ratio; }
        miniCanvas.width = Math.max(80, Math.round(cw));
        miniCanvas.height = Math.max(80, Math.round(ch));

        renderRegionalCanvas(miniCanvas, state, {
            selectedId,
            refImage: refImg,
            refOpacity: 0.5,
            showFeather: false,
            showHandles: true,
            compact: true,
            isDitStudio: isDitStudioNode,
            onRedraw: redrawMini,
        });
    }

    function refreshInlineUI() {
        const activeCount = getActiveRegions(state.regions).length;
        const loraCount = countEnabledLoras(state);
        const loraSuffix = loraCount > 0 ? ` · ${loraCount} LoRA${loraCount > 1 ? "s" : ""}` : "";
        metaSpan.textContent = `${activeCount}/${state.regions.length} Regions · ${state.width}×${state.height}${loraSuffix}`;

        // Render live compact prompt readout synced from GUI
        promptReadout.innerHTML = "";
        const gTxt = (state.global_positive || "").trim();
        const addLine = (tag, color, txt) => {
            const row = document.createElement("div");
            row.className = "ur-node-prompt-line";
            const badge = document.createElement("span");
            badge.className = "ur-node-prompt-tag";
            badge.textContent = tag;
            if (color) {
                badge.style.background = hexToRgba(color, 0.22);
                badge.style.color = color;
                badge.style.border = `1px solid ${hexToRgba(color, 0.55)}`;
            }
            const span = document.createElement("span");
            span.className = "ur-node-prompt-txt";
            span.textContent = txt || "(empty)";
            if (!txt) span.style.color = "#475569";
            row.append(badge, span);
            promptReadout.appendChild(row);
        };
        addLine("GLOBAL", null, gTxt);
        state.regions.forEach((reg, idx) => {
            if (reg.enabled === false) return;
            const txtPreview = (isDitStudioNode && reg.moss_label === "text" && reg.moss_text)
                ? `"${reg.moss_text}" — ${(reg.positive || "").trim()}`
                : (reg.positive || "").trim();
            addLine(`R${idx + 1}`, reg.color, txtPreview);
        });

        redrawMini();
    }

    // Inline Drag-Move for Rectangle regions right on the ComfyUI node
    let inlineDrag = null;
    miniCanvas.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        const r = miniCanvas.getBoundingClientRect();
        const nx = clamp((e.clientX - r.left) / Math.max(1, r.width), 0, 1);
        const ny = clamp((e.clientY - r.top) / Math.max(1, r.height), 0, 1);
        for (let i = state.regions.length - 1; i >= 0; i--) {
            const reg = state.regions[i];
            if (reg.enabled === false || reg.shape !== "rect") continue;
            const rc = reg.rect;
            if (nx >= rc.x && nx <= rc.x + rc.w && ny >= rc.y && ny <= rc.y + rc.h) {
                selectedId = reg.id;
                inlineDrag = { reg, startX: nx, startY: ny, origX: rc.x, origY: rc.y };
                miniCanvas.setPointerCapture(e.pointerId);
                redrawMini();
                break;
            }
        }
    });
    miniCanvas.addEventListener("pointermove", (e) => {
        if (!inlineDrag) return;
        e.stopPropagation();
        const r = miniCanvas.getBoundingClientRect();
        const nx = clamp((e.clientX - r.left) / Math.max(1, r.width), 0, 1);
        const ny = clamp((e.clientY - r.top) / Math.max(1, r.height), 0, 1);
        inlineDrag.reg.rect.x = clamp(inlineDrag.origX + (nx - inlineDrag.startX), 0, 1 - inlineDrag.reg.rect.w);
        inlineDrag.reg.rect.y = clamp(inlineDrag.origY + (ny - inlineDrag.startY), 0, 1 - inlineDrag.reg.rect.h);
        redrawMini();
    });
    miniCanvas.addEventListener("pointerup", (e) => {
        if (!inlineDrag) return;
        e.stopPropagation();
        inlineDrag = null;
        persistState(state);
    });

    // Register DOM widget on ComfyUI node (single clean container: header button + canvas + quick splits + live prompt readout)
    const domWidget = node.addDOMWidget("ur_regional_studio_ui", "div", root, {
        serialize: false,
        hideOnZoom: false,
    });
    domWidget.computeSize = (width) => [Math.max(300, width || 330), 372];

    // Also expose "Open Regional Studio" in right-click context menu
    const origGetExtraMenuOptions = node.getExtraMenuOptions;
    node.getExtraMenuOptions = function (_, options) {
        if (origGetExtraMenuOptions) origGetExtraMenuOptions.apply(this, arguments);
        options.unshift({
            content: "◆ Open Regional Studio",
            callback: () => openStudio(),
        });
    };

    // Refresh from workflow JSON load (`onConfigure`)
    const origOnConfigure = node.onConfigure;
    node.onConfigure = function (info) {
        if (origOnConfigure) origOnConfigure.apply(this, arguments);
        hideWidgetCleanly(jsonWidget);
        hideWidgetCleanly(splitWidget);
        state = parseState(jsonWidget.value);
        selectedId = state.regions[0]?.id || null;
        const upUrl = findUpstreamLoadImageUrl(node);
        if (upUrl) setInlineRefUrl(upUrl);
        refreshInlineUI();
    };

    // Receive live reference image preview pushed from Python on execution
    const origOnExecuted = node.onExecuted;
    node.onExecuted = function (message) {
        if (origOnExecuted) origOnExecuted.apply(this, arguments);
        const refInfo = message?.reference_preview?.[0];
        if (refInfo && refInfo.filename) {
            const url = api.apiURL(
                `/view?filename=${encodeURIComponent(refInfo.filename)}&subfolder=${encodeURIComponent(refInfo.subfolder || "")}&type=${encodeURIComponent(refInfo.type || "temp")}`
            );
            setInlineRefUrl(url);
        }
    };

    // Detect newly connected reference_image node
    const origOnConnectionsChange = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        if (origOnConnectionsChange) origOnConnectionsChange.apply(this, arguments);
        const upUrl = findUpstreamLoadImageUrl(node);
        if (upUrl) setInlineRefUrl(upUrl);
    };

    const origOnRemoved = node.onRemoved;
    node.onRemoved = function () {
        node._urRemoved = true;
        if (miniCanvas._urLayerCanvas) {
            miniCanvas._urLayerCanvas.width = 0;
            miniCanvas._urLayerCanvas.height = 0;
            miniCanvas._urLayerCanvas = null;
        }
        miniCanvas.width = 0;
        miniCanvas.height = 0;
        if (origOnRemoved) return origOnRemoved.apply(this, arguments);
    };

    // Hydrate any reference preview or upstream connection that arrived before lazy import resolved
    if (node._urPendingRefPreview) {
        const refInfo = node._urPendingRefPreview;
        node._urPendingRefPreview = null;
        if (refInfo.filename) {
            setInlineRefUrl(api.apiURL(
                `/view?filename=${encodeURIComponent(refInfo.filename)}&subfolder=${encodeURIComponent(refInfo.subfolder || "")}&type=${encodeURIComponent(refInfo.type || "temp")}`
            ));
        }
    } else {
        const upUrl = findUpstreamLoadImageUrl(node);
        if (upUrl) setInlineRefUrl(upUrl);
    }

    refreshInlineUI();
    if (node.size) {
        const isDitStudio = node?.comfyClass === NODE_TYPE_DIT_STUDIO || node?.type === NODE_TYPE_DIT_STUDIO;
        const minH = isDitStudio ? 720 : 610;
        node.setSize([Math.max(360, node.size[0] || 360), Math.max(minH, node.size[1] || minH)]);
    }
    app.graph?.setDirtyCanvas(true, true);
}
