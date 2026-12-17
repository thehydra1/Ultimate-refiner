import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

/**
 * Ultimate Refiner — Lightweight Krita-Style Inpaint & Touch-Up Studio (`web/js/inpaint_studio_ui.js`)
 *
 * Zero-node-clutter, zero-folder-bloat interactive inpainting & touch-up overlay:
 * - Right-click ANY image node in ComfyUI -> "Open in Inpaint Studio (Ultimate Refiner)"
 * - Auto-harvests clean base checkpoint, V-Pred/EPS mode, Clip Skip, VAE, sampler, and optional
 *   prompts from Smart Loader / graph — intentionally NEVER inheriting upstream concept LoRAs.
 * - Independent Studio LoRA Stack (with 1-click safetensors trigger-word extraction).
 * - Fast Krita-inspired tools: Mask Brush/Eraser, Freehand/Polygonal Lasso, Magic Wand, Paint Brush,
 *   Paint Eraser, Eyedropper, Clone Stamp, Instant Zero-VRAM OpenCV Spot Healing, Smudge/Blend,
 *   Crop & Stitch Box, Before/After Split Compare, and Dirty-Rect Undo/Redo.
 * - All trial variations stay strictly in memory until you click "Save to Output" or "Download PNG".
 */

const LS_STUDIO_SETTINGS_KEY = "UltimateRefiner.InpaintStudio.Prefs.v1";

const TOOLS = [
    { id: "mask_brush", label: "Mask Brush", key: "M", icon: "🖌", group: "mask", tip: "Mask Brush (M) — Paint AI inpaint mask. Hold Shift or Right-Click to erase." },
    { id: "mask_eraser", label: "Mask Eraser", key: "E", icon: "⌫", group: "mask", tip: "Mask Eraser (E) — Erase from AI inpaint mask." },
    { id: "lasso", label: "Lasso Mask", key: "L", icon: "〰", group: "mask", tip: "Lasso Mask (L) — Drag freehand or click polygon points (Double-click/Enter to fill, Alt to subtract)." },
    { id: "wand", label: "Magic Wand", key: "W", icon: "🪄", group: "mask", tip: "Magic Wand (W) — Click to select similar color region into mask (Alt to subtract)." },
    { id: "paint_brush", label: "Paint Brush", key: "B", icon: "✏", group: "paint", tip: "Paint Brush (B) — Overpaint color/shape hints on Touch-Up Layer. Hold Alt to pick color." },
    { id: "paint_eraser", label: "Touch-Up Eraser", key: "R", icon: "🩹", group: "paint", tip: "Eraser (R) — Erase from Touch-Up Layer (or Candidate Layer when Soft-Erase Candidate is on)." },
    { id: "eyedropper", label: "Eyedropper", key: "I", icon: "💧", group: "paint", tip: "Eyedropper (I) — Pick color from image (also Alt-click while painting)." },
    { id: "clone", label: "Clone Stamp", key: "S", icon: "⧉", group: "retouch", tip: "Clone Stamp (S) — Alt-click to set source anchor, then paint cloned pixels onto Touch-Up Layer." },
    { id: "spot_heal", label: "Spot Heal", key: "J", icon: "✦", group: "retouch", tip: "Spot Healing Brush (J) — Instant <25ms zero-VRAM OpenCV blemish & artifact removal." },
    { id: "smudge", label: "Smudge / Blend", key: "U", icon: "💨", group: "retouch", tip: "Smudge / Blend (U) — Smoothly smear & blend transitions on Touch-Up Layer." },
    { id: "crop_box", label: "Crop & Stitch Box", key: "C", icon: "⬚", group: "view", tip: "Crop & Stitch Box (C) — Drag or resize the AI generation region manually." },
    { id: "pan", label: "Pan / Hand", key: "H", icon: "✋", group: "view", tip: "Pan Canvas (H) — Drag to pan (or hold Space with any tool; wheel to zoom)." },
];

const QUICK_SWATCHES = [
    "#ffffff", "#000000", "#f4d0b5", "#d9a07c", "#8c583a", "#3d271c",
    "#e63946", "#f4a261", "#e9c46a", "#2a9d8f", "#3a86ff", "#8338ec",
];

function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
}

function loadSavedPrefs() {
    try {
        const raw = localStorage.getItem(LS_STUDIO_SETTINGS_KEY);
        if (raw) return JSON.parse(raw);
    } catch {}
    return {};
}

function savePrefs(partial) {
    try {
        const cur = loadSavedPrefs();
        localStorage.setItem(LS_STUDIO_SETTINGS_KEY, JSON.stringify({ ...cur, ...partial }));
    } catch {}
}

function hexToRgb(hex) {
    const clean = String(hex || "#ffffff").replace("#", "");
    const num = parseInt(clean.length === 3 ? clean.split("").map((c) => c + c).join("") : clean, 16);
    return {
        r: (num >> 16) & 255,
        g: (num >> 8) & 255,
        b: num & 255,
    };
}

function rgbToHex(r, g, b) {
    const h = (n) => clamp(Math.round(n), 0, 255).toString(16).padStart(2, "0");
    return `#${h(r)}${h(g)}${h(b)}`;
}

// ---------------------------------------------------------------------------
// Graph Auto-Harvester (Reads Smart Loader / Graph WITHOUT Copying Concept LoRAs)
// ---------------------------------------------------------------------------

function getNodeWidgetVal(node, name) {
    if (!node?.widgets) return undefined;
    const w = node.widgets.find((x) => x && x.name === name);
    return w ? w.value : undefined;
}

function harvestGraphSettings() {
    const out = {
        ckpt_name: "",
        sampling_type: "",
        clip_skip: "",
        vae_name: "",
        positive: "",
        negative: "",
        sampler_name: "",
        scheduler: "",
        cfg: null,
        steps: null,
    };

    const nodes = app?.graph?._nodes || [];
    if (!nodes.length) return out;

    // 1. Prefer Ultimate Refiner - Smart Loader (cleanest single source of truth!)
    const smartLoader = nodes.find((n) => (n.comfyClass || n.type) === "UltimateRefinerSmartLoader" && n.mode !== 2 && n.mode !== 4);
    if (smartLoader) {
        const mode = String(getNodeWidgetVal(smartLoader, "model_mode") || "");
        if (!mode.startsWith("DiT")) {
            const ckpt = String(getNodeWidgetVal(smartLoader, "ckpt_name") || "");
            if (ckpt && ckpt !== "None") out.ckpt_name = ckpt;
            const st = String(getNodeWidgetVal(smartLoader, "sampling_type") || "");
            if (st) out.sampling_type = st;
            const cs = String(getNodeWidgetVal(smartLoader, "clip_skip") || "");
            if (cs) out.clip_skip = cs;
            const vae = String(getNodeWidgetVal(smartLoader, "vae_name") || "");
            if (vae) out.vae_name = vae;
        }
        const pos = String(getNodeWidgetVal(smartLoader, "positive") || "").trim();
        const neg = String(getNodeWidgetVal(smartLoader, "negative") || "").trim();
        if (pos) out.positive = pos;
        if (neg) out.negative = neg;
    }

    // 2. Fallback: CheckpointLoaderSimple / ModelSamplingDiscrete / CLIPSetLastLayer / VAELoader
    if (!out.ckpt_name) {
        const ckptNode = nodes.find((n) => {
            const c = n.comfyClass || n.type || "";
            return (c === "CheckpointLoaderSimple" || c === "CheckpointLoader") && n.mode !== 2 && n.mode !== 4;
        });
        if (ckptNode) {
            const ck = String(getNodeWidgetVal(ckptNode, "ckpt_name") || "");
            if (ck && ck !== "None") out.ckpt_name = ck;
        }
    }

    if (!out.sampling_type) {
        const msd = nodes.find((n) => (n.comfyClass || n.type) === "ModelSamplingDiscrete" && n.mode !== 2 && n.mode !== 4);
        if (msd) {
            const samp = String(getNodeWidgetVal(msd, "sampling") || "").toLowerCase();
            if (samp === "v_prediction") out.sampling_type = "V-Prediction + ZSNR";
            else if (samp === "eps") out.sampling_type = "EPS (Standard SDXL)";
        }
    }

    if (!out.clip_skip) {
        const csNode = nodes.find((n) => (n.comfyClass || n.type) === "CLIPSetLastLayer" && n.mode !== 2 && n.mode !== 4);
        if (csNode) {
            const layer = Number(getNodeWidgetVal(csNode, "stop_at_clip_layer"));
            if (layer === -2) out.clip_skip = "-2 (SDXL / Pony / NoobAI / Illustrious)";
            else if (layer === -1) out.clip_skip = "-1 (None / Last Layer)";
            else if (layer === -3) out.clip_skip = "-3";
            else if (layer === -4) out.clip_skip = "-4";
        }
    }

    if (!out.vae_name) {
        const vaeNode = nodes.find((n) => (n.comfyClass || n.type) === "VAELoader" && n.mode !== 2 && n.mode !== 4);
        if (vaeNode) {
            const vn = String(getNodeWidgetVal(vaeNode, "vae_name") || "");
            if (vn && vn !== "None") out.vae_name = vn;
        }
    }

    // 3. Sampler defaults from active KSampler
    const samplerNode = nodes.find((n) => {
        const c = n.comfyClass || n.type || "";
        return (c === "KSampler" || c === "KSamplerAdvanced") && n.mode !== 2 && n.mode !== 4;
    });
    if (samplerNode) {
        const sn = getNodeWidgetVal(samplerNode, "sampler_name");
        const sc = getNodeWidgetVal(samplerNode, "scheduler");
        const cfg = Number(getNodeWidgetVal(samplerNode, "cfg"));
        const steps = Number(getNodeWidgetVal(samplerNode, "steps"));
        if (sn) out.sampler_name = String(sn);
        if (sc) out.scheduler = String(sc);
        if (Number.isFinite(cfg) && cfg >= 1 && cfg <= 20) out.cfg = cfg;
        if (Number.isFinite(steps) && steps >= 6 && steps <= 80) out.steps = Math.min(36, Math.max(12, Math.round(steps)));
    }

    // 4. Fallback prompt text from CLIPTextEncode if Smart Loader didn't supply them
    if (!out.positive || !out.negative) {
        const textNodes = nodes.filter((n) => (n.comfyClass || n.type) === "CLIPTextEncode" && n.mode !== 2 && n.mode !== 4);
        for (const tn of textNodes) {
            const txt = String(getNodeWidgetVal(tn, "text") || "").trim();
            if (!txt) continue;
            const title = String(tn.title || "").toLowerCase();
            if (title.includes("neg") || txt.toLowerCase().startsWith("worst quality")) {
                if (!out.negative) out.negative = txt;
            } else {
                if (!out.positive) out.positive = txt;
            }
        }
    }

    return out;
}

// ---------------------------------------------------------------------------
// Image Extraction Helper from Any ComfyUI Node
// ---------------------------------------------------------------------------

function getNodeActiveImageElement(node) {
    if (!node) return null;
    if (Array.isArray(node.imgs) && node.imgs.length > 0) {
        const idx = typeof node.imageIndex === "number" && node.imgs[node.imageIndex] ? node.imageIndex : 0;
        const img = node.imgs[idx];
        if (img && img.naturalWidth > 0 && img.naturalHeight > 0) return img;
        for (const candidate of node.imgs) {
            if (candidate && candidate.naturalWidth > 0 && candidate.naturalHeight > 0) return candidate;
        }
    }
    return null;
}

function getNodeImageUrl(node) {
    const imgEl = getNodeActiveImageElement(node);
    if (imgEl && imgEl.src) return imgEl.src;
    const imgW = node?.widgets?.find((w) => w && w.name === "image" && typeof w.value === "string" && w.value.trim());
    if (imgW) {
        const val = imgW.value.trim();
        const slashIdx = val.lastIndexOf("/");
        const subfolder = slashIdx >= 0 ? val.slice(0, slashIdx) : "";
        const filename = slashIdx >= 0 ? val.slice(slashIdx + 1) : val;
        const params = new URLSearchParams({ filename, type: "input" });
        if (subfolder) params.set("subfolder", subfolder);
        return api.apiURL(`/view?${params.toString()}`);
    }
    return null;
}

function loadImageFromUrl(url) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.onload = () => resolve(img);
        img.onerror = (err) => reject(new Error(`Failed to load image: ${err?.message || url}`));
        img.src = url;
    });
}

// ---------------------------------------------------------------------------
// Stylesheet Injection (Single Idempotent Style Tag)
// ---------------------------------------------------------------------------

function injectStudioStyles() {
    if (document.getElementById("ur-inpaint-studio-styles")) return;
    const style = document.createElement("style");
    style.id = "ur-inpaint-studio-styles";
    style.textContent = `
.ur-is-backdrop {
    position: fixed; inset: 0; z-index: 10050;
    background: #0b0f19; color: #e2e8f0;
    font-family: Inter, system-ui, -apple-system, Segoe UI, sans-serif;
    display: flex; flex-direction: column; overflow: hidden;
    user-select: none; -webkit-user-select: none;
}
.ur-is-backdrop * { box-sizing: border-box; }
.ur-is-topbar {
    height: 46px; min-height: 46px;
    background: #111827; border-bottom: 1px solid #1f2937;
    display: flex; align-items: center; gap: 8px; padding: 0 12px;
    font-size: 12px; overflow-x: auto;
}
.ur-is-brand {
    font-weight: 700; font-size: 13px; color: #c7d2fe;
    display: flex; align-items: center; gap: 6px; white-space: nowrap;
    padding-right: 10px; border-right: 1px solid #1f2937;
}
.ur-is-badge {
    font-size: 10px; font-weight: 600; padding: 2px 6px; border-radius: 999px;
    background: #312e81; color: #a5b4fc;
}
.ur-is-sep { width: 1px; height: 22px; background: #1f2937; flex-shrink: 0; }
.ur-is-spacer { flex: 1; min-width: 8px; }
.ur-is-btn {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; padding: 5px 10px; font-size: 12px; font-weight: 600;
    cursor: pointer; display: inline-flex; align-items: center; gap: 5px;
    white-space: nowrap; transition: background 0.12s, border-color 0.12s;
}
.ur-is-btn:hover { background: #283548; border-color: #475569; }
.ur-is-btn:disabled { opacity: 0.45; cursor: not-allowed; }
.ur-is-btn.active { background: #3730a3; border-color: #6366f1; color: #ffffff; }
.ur-is-btn.primary { background: #4f46e5; border-color: #6366f1; color: #ffffff; }
.ur-is-btn.primary:hover { background: #4338ca; }
.ur-is-btn.success { background: #059669; border-color: #10b981; color: #ffffff; }
.ur-is-btn.success:hover { background: #047857; }
.ur-is-btn.danger { background: #991b1b; border-color: #dc2626; color: #ffffff; }
.ur-is-btn.danger:hover { background: #7f1d1d; }
.ur-is-btn.sm { padding: 3px 7px; font-size: 11px; }

.ur-is-main {
    flex: 1; min-height: 0; display: flex; overflow: hidden; position: relative;
}
.ur-is-tooldock {
    width: 52px; min-width: 52px; background: #111827;
    border-right: 1px solid #1f2937;
    display: flex; flex-direction: column; align-items: center;
    padding: 8px 4px; gap: 4px; overflow-y: auto;
}
.ur-is-toolbtn {
    width: 38px; height: 36px; border-radius: 7px;
    background: transparent; border: 1px solid transparent;
    color: #cbd5e1; cursor: pointer; position: relative;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; transition: all 0.12s;
}
.ur-is-toolbtn:hover { background: #1f2937; color: #fff; }
.ur-is-toolbtn.active { background: #3730a3; border-color: #818cf8; color: #fff; }
.ur-is-toolbtn .ur-key {
    position: absolute; right: 2px; bottom: 1px;
    font-size: 8.5px; font-weight: 700; color: #94a3b8;
}
.ur-is-toolbtn.active .ur-key { color: #e0e7ff; }
.ur-is-toolsep { width: 28px; height: 1px; background: #1f2937; margin: 3px 0; }

.ur-is-center {
    flex: 1; min-width: 0; display: flex; flex-direction: column;
    position: relative; background: #090d16; overflow: hidden;
}
.ur-is-optbar {
    min-height: 40px; background: #0f172a; border-bottom: 1px solid #1e293b;
    display: flex; align-items: center; flex-wrap: wrap; gap: 10px;
    padding: 5px 12px; font-size: 11.5px; color: #cbd5e1;
}
.ur-is-optgrp { display: inline-flex; align-items: center; gap: 6px; }
.ur-is-optbar input[type="range"] { width: 82px; accent-color: #6366f1; }
.ur-is-swatch {
    width: 16px; height: 16px; border-radius: 3px; cursor: pointer;
    border: 1px solid rgba(255,255,255,0.25); flex-shrink: 0;
}
.ur-is-viewport-wrap {
    flex: 1; min-height: 0; position: relative; overflow: hidden;
    touch-action: none;
}
.ur-is-viewport-wrap canvas {
    display: block; width: 100%; height: 100%;
}

.ur-is-candbar {
    position: absolute; bottom: 14px; left: 50%; transform: translateX(-50%);
    background: rgba(15, 23, 42, 0.95); border: 1px solid #4f46e5;
    border-radius: 10px; padding: 8px 12px;
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    box-shadow: 0 10px 30px rgba(0,0,0,0.55); z-index: 20;
    backdrop-filter: blur(8px); font-size: 12px;
}
.ur-is-progress-pill {
    position: absolute; top: 12px; left: 50%; transform: translateX(-50%);
    background: rgba(15, 23, 42, 0.94); border: 1px solid #6366f1;
    border-radius: 8px; padding: 7px 14px; z-index: 25;
    display: flex; align-items: center; gap: 10px; font-size: 12px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.5);
}
.ur-is-toast {
    position: absolute; bottom: 14px; right: 14px;
    background: rgba(16, 185, 129, 0.95); color: #052e16;
    font-weight: 700; font-size: 12px; padding: 8px 14px;
    border-radius: 8px; z-index: 30; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    transition: opacity 0.25s;
}
.ur-is-toast.error { background: rgba(220, 38, 38, 0.95); color: #fff; }

.ur-is-right {
    width: 348px; min-width: 320px; max-width: 390px;
    background: #111827; border-left: 1px solid #1f2937;
    display: flex; flex-direction: column; overflow: hidden;
}
.ur-is-right-scroll {
    flex: 1; min-height: 0; overflow-y: auto; padding: 10px;
    display: flex; flex-direction: column; gap: 10px;
}
.ur-is-card {
    background: #0f172a; border: 1px solid #1e293b; border-radius: 8px;
    padding: 9px 10px; display: flex; flex-direction: column; gap: 7px;
}
.ur-is-card-title {
    font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.06em; color: #94a3b8;
    display: flex; align-items: center; justify-content: space-between;
}
.ur-is-field { display: flex; flex-direction: column; gap: 3px; font-size: 11.5px; }
.ur-is-field label { color: #94a3b8; display: flex; justify-content: space-between; }
.ur-is-row { display: flex; gap: 6px; align-items: center; }
.ur-is-row > * { flex: 1; min-width: 0; }
.ur-is-input, .ur-is-select, .ur-is-textarea {
    width: 100%; background: #1e293b; color: #f1f5f9;
    border: 1px solid #334155; border-radius: 5px;
    padding: 5px 7px; font-size: 12px; font-family: inherit;
    user-select: text; -webkit-user-select: text;
}
.ur-is-textarea { min-height: 62px; resize: vertical; line-height: 1.35; }
.ur-is-input:focus, .ur-is-select:focus, .ur-is-textarea:focus {
    outline: none; border-color: #6366f1;
}
.ur-is-layer-row {
    display: flex; align-items: center; gap: 6px; padding: 5px 7px;
    border-radius: 6px; background: #162033; border: 1px solid #1e293b;
    font-size: 11.5px;
}
.ur-is-lora-row {
    background: #162033; border: 1px solid #1e293b; border-radius: 6px;
    padding: 6px; display: flex; flex-direction: column; gap: 5px;
}
.ur-is-gen-footer {
    padding: 10px; border-top: 1px solid #1f2937; background: #0f172a;
    display: flex; flex-direction: column; gap: 6px;
}
.ur-is-gen-btn {
    width: 100%; padding: 10px 14px; font-size: 13px; font-weight: 700;
    border-radius: 8px; border: 1px solid #818cf8;
    background: linear-gradient(135deg, #4f46e5, #6366f1);
    color: #fff; cursor: pointer; display: flex; align-items: center; justify-content: center; gap: 8px;
}
.ur-is-gen-btn:hover { background: linear-gradient(135deg, #4338ca, #4f46e5); }
.ur-is-gen-btn:disabled { opacity: 0.55; cursor: not-allowed; }
.ur-is-statusbar {
    height: 24px; min-height: 24px; background: #0b1120;
    border-top: 1px solid #1e293b; padding: 0 12px;
    display: flex; align-items: center; gap: 14px;
    font-size: 11px; color: #94a3b8;
}
`;
    document.head.appendChild(style);
}

// ---------------------------------------------------------------------------
// Soft Brush Stamp Cache (Fast Smooth 120fps Strokes)
// ---------------------------------------------------------------------------

let _cachedBrushKey = "";
let _cachedBrushCanvas = null;

function makeRadialBrushStamp(diameter, hardness, r, g, b, alpha) {
    const size = Math.max(2, Math.ceil(diameter));
    const hKey = Math.round(clamp(hardness, 0, 0.99) * 100);
    const aKey = Math.round(clamp(alpha, 0, 1) * 1000);
    const key = `${size}|${hKey}|${r}|${g}|${b}|${aKey}`;
    if (key === _cachedBrushKey && _cachedBrushCanvas) {
        return _cachedBrushCanvas;
    }
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const ctx = c.getContext("2d");
    const rad = size * 0.5;
    const inner = clamp(hardness, 0, 0.99) * rad;
    const grad = ctx.createRadialGradient(rad, rad, inner, rad, rad, rad);
    grad.addColorStop(0, `rgba(${r},${g},${b},${alpha})`);
    grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
    _cachedBrushKey = key;
    _cachedBrushCanvas = c;
    return c;
}

// ---------------------------------------------------------------------------
// Contiguous Magic Wand Flood Fill (Scanline Stack)
// ---------------------------------------------------------------------------

function floodFillMask(imgData, maskCtx, startX, startY, tolerance, subtract = false) {
    const W = imgData.width;
    const H = imgData.height;
    const sx = Math.floor(startX);
    const sy = Math.floor(startY);
    if (sx < 0 || sy < 0 || sx >= W || sy >= H) return null;

    const data = imgData.data;
    const baseIdx = (sy * W + sx) * 4;
    const sr = data[baseIdx];
    const sg = data[baseIdx + 1];
    const sb = data[baseIdx + 2];
    const tolSq = Math.pow(Math.max(1, tolerance) * 2.55, 2) * 3;

    const visited = new Uint8Array(W * H);
    const maskImg = maskCtx.getImageData(0, 0, W, H);
    const mData = maskImg.data;

    const stack = [sx, sy];
    let minX = sx, maxX = sx, minY = sy, maxY = sy;

    const matches = (x, y) => {
        const p = y * W + x;
        if (visited[p]) return false;
        const i = p * 4;
        const dr = data[i] - sr;
        const dg = data[i + 1] - sg;
        const db = data[i + 2] - sb;
        return dr * dr + dg * dg + db * db <= tolSq;
    };

    while (stack.length > 0) {
        const y = stack.pop();
        let x = stack.pop();
        while (x >= 0 && matches(x, y)) x--;
        x++;
        let spanUp = false;
        let spanDown = false;
        while (x < W && matches(x, y)) {
            const p = y * W + x;
            visited[p] = 1;
            const i = p * 4;
            if (subtract) {
                mData[i] = 0; mData[i + 1] = 0; mData[i + 2] = 0; mData[i + 3] = 0;
            } else {
                mData[i] = 255; mData[i + 1] = 255; mData[i + 2] = 255; mData[i + 3] = 255;
            }
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;

            if (!spanUp && y > 0 && matches(x, y - 1)) {
                stack.push(x, y - 1);
                spanUp = true;
            } else if (spanUp && y > 0 && !matches(x, y - 1)) {
                spanUp = false;
            }
            if (!spanDown && y < H - 1 && matches(x, y + 1)) {
                stack.push(x, y + 1);
                spanDown = true;
            } else if (spanDown && y < H - 1 && !matches(x, y + 1)) {
                spanDown = false;
            }
            x++;
        }
    }

    maskCtx.putImageData(maskImg, 0, 0);
    return { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 };
}

// ---------------------------------------------------------------------------
// Main Fullscreen Inpaint Studio Class
// ---------------------------------------------------------------------------

class UltimateRefinerInpaintStudioModal {
    constructor(initialImage, sourceMeta = {}) {
        injectStudioStyles();
        this.sourceMeta = sourceMeta;
        this.prefs = loadSavedPrefs();
        this.graphHints = harvestGraphSettings();
        this.catalog = null;

        this.imgW = initialImage.naturalWidth || initialImage.width || 1024;
        this.imgH = initialImage.naturalHeight || initialImage.height || 1024;

        // Offscreen full-resolution layer canvases
        this.origCanvas = this._makeLayerCanvas();
        this.baseCanvas = this._makeLayerCanvas();
        this.paintCanvas = this._makeLayerCanvas();
        this.maskCanvas = this._makeLayerCanvas();
        this.candCanvas = this._makeLayerCanvas();
        this.healStrokeCanvas = this._makeLayerCanvas();

        this.origCtx = this.origCanvas.getContext("2d", { willReadFrequently: true });
        this.baseCtx = this.baseCanvas.getContext("2d", { willReadFrequently: true });
        this.paintCtx = this.paintCanvas.getContext("2d", { willReadFrequently: true });
        this.maskCtx = this.maskCanvas.getContext("2d", { willReadFrequently: true });
        this.candCtx = this.candCanvas.getContext("2d", { willReadFrequently: true });
        this.healCtx = this.healStrokeCanvas.getContext("2d", { willReadFrequently: true });

        this.origCtx.drawImage(initialImage, 0, 0, this.imgW, this.imgH);
        this.baseCtx.drawImage(initialImage, 0, 0, this.imgW, this.imgH);

        // Layer visibility / opacity
        this.layers = {
            paintVisible: true,
            paintOpacity: 1.0,
            maskVisible: true,
            maskOpacity: 0.48,
            candVisible: true,
            candOpacity: 1.0,
            candSoftErase: false,
        };

        // Tool state
        this.activeTool = "mask_brush";
        this.brushSize = Number(this.prefs.brushSize) || 44;
        this.brushHardness = this.prefs.brushHardness !== undefined ? Number(this.prefs.brushHardness) : 0.65;
        this.brushOpacity = this.prefs.brushOpacity !== undefined ? Number(this.prefs.brushOpacity) : 1.0;
        this.paintColor = this.prefs.paintColor || "#f4d0b5";
        this.wandTolerance = 26;
        this.healRadius = 8;
        this.healMethod = "telea";
        this.smudgeStrength = 0.65;

        // Clone stamp state
        this.cloneSource = null; // { x, y }
        this.cloneOffset = null; // { dx, dy }
        this.cloneSnapshot = null;

        // Lasso state
        this.lassoPoints = [];
        this.lassoDragging = false;
        this.lassoSubtract = false;

        // Crop & Stitch box state
        this.autoFitCrop = true;
        this.cropBox = null; // [x1, y1, x2, y2] in image pixels
        this.cropDragMode = null; // 'move' | 'nw' | 'ne' | 'sw' | 'se' | 'new'
        this.cropDragStart = null;

        // View transform
        this.zoom = 1.0;
        this.panX = 0;
        this.panY = 0;
        this.spaceHeld = false;
        this.compareSplit = false;
        this.compareX = 0.5; // normalized [0, 1] across viewport
        this.draggingCompare = false;
        this.cursorImgPos = null;

        // Dirty-rect undo/redo stack
        this.undoStack = [];
        this.redoStack = [];
        this.maxUndo = 35;
        this.activeStroke = null;
        this.smudgeStamp = null;

        // AI Generation & Candidate state
        this.generating = false;
        this.currentJobId = "";
        this.livePreviewImg = null;
        this.livePreviewBox = null;
        this.candidates = []; // [{ index, seed, crop_box, img, elapsed_s }]
        this.activeCandIdx = -1;
        this.autoClearMaskOnAccept = true;

        // Studio independent LoRA stack (persisted in localStorage, NEVER inherited from graph)
        this.studioLoras = Array.isArray(this.prefs.studioLoras) ? JSON.parse(JSON.stringify(this.prefs.studioLoras)) : [];

        // Bound listeners for clean teardown
        this._onKeyDown = this._handleKeyDown.bind(this);
        this._onKeyUp = this._handleKeyUp.bind(this);
        this._onWsProgress = this._handleWsProgress.bind(this);
        this._onResize = () => { this._resizeViewport(); this.render(); };
        this._onPaste = this._handlePaste.bind(this);

        this._buildDOM();
        this._attachEvents();
        this._loadCatalog();
        requestAnimationFrame(() => {
            this._resizeViewport();
            this._fitToViewport();
            this.render();
        });
    }

    _makeLayerCanvas() {
        const c = document.createElement("canvas");
        c.width = this.imgW;
        c.height = this.imgH;
        return c;
    }

    // -----------------------------------------------------------------------
    // DOM Construction
    // -----------------------------------------------------------------------

    _buildDOM() {
        this.root = document.createElement("div");
        this.root.className = "ur-is-backdrop";
        this.root.tabIndex = -1;

        // --- TOP HEADER BAR ---
        const topbar = document.createElement("div");
        topbar.className = "ur-is-topbar";

        const brand = document.createElement("div");
        brand.className = "ur-is-brand";
        brand.innerHTML = `🎨 Inpaint Studio <span class="ur-is-badge">Ultimate Refiner</span>`;
        topbar.appendChild(brand);

        const mkBtn = (text, cls, title, onClick) => {
            const b = document.createElement("button");
            b.className = `ur-is-btn ${cls || ""}`.trim();
            b.textContent = text;
            if (title) b.title = title;
            b.onclick = onClick;
            return b;
        };

        this.btnUndo = mkBtn("↶ Undo", "sm", "Undo (Ctrl+Z)", () => this.undo());
        this.btnRedo = mkBtn("↷ Redo", "sm", "Redo (Ctrl+Y / Ctrl+Shift+Z)", () => this.redo());
        this.btnFit = mkBtn("Fit", "sm", "Fit image to viewport (0)", () => { this._fitToViewport(); this.render(); });
        this.btnZoom100 = mkBtn("100%", "sm", "1:1 Pixel Zoom (Ctrl+0)", () => { this._setZoom(1.0); });
        this.btnCompare = mkBtn("◫ Compare (\\)", "sm", "Before / After Split Compare (\\)", () => {
            this.compareSplit = !this.compareSplit;
            this.btnCompare.classList.toggle("active", this.compareSplit);
            this.render();
        });
        this.btnMaskVis = mkBtn("Mask Overlay", "sm active", "Toggle mask tint overlay (Tab)", () => {
            this.layers.maskVisible = !this.layers.maskVisible;
            this.btnMaskVis.classList.toggle("active", this.layers.maskVisible);
            if (this.chkMaskVis) this.chkMaskVis.checked = this.layers.maskVisible;
            this.render();
        });

        const sep1 = document.createElement("div"); sep1.className = "ur-is-sep";
        const spacer = document.createElement("div"); spacer.className = "ur-is-spacer";

        this.prefixInput = document.createElement("input");
        this.prefixInput.className = "ur-is-input";
        this.prefixInput.style.cssText = "width:125px;padding:4px 6px;font-size:11.5px;";
        this.prefixInput.value = this.prefs.savePrefix || "InpaintStudio";
        this.prefixInput.title = "Output filename prefix (only written when you click Save to Output)";
        this.prefixInput.onchange = () => savePrefs({ savePrefix: this.prefixInput.value });

        this.btnSaveOutput = mkBtn("💾 Save to Output", "success", "Save ONE clean PNG to ComfyUI output/ folder (zero intermediate bloat)", () => this.saveToComfyOutput());
        this.btnDownload = mkBtn("⬇ Download PNG", "", "Download full-res PNG via browser", () => this.downloadPng());
        this.btnCopyClip = mkBtn("📋 Copy", "", "Copy composited image to clipboard", () => this.copyToClipboard());
        this.btnLoadFile = mkBtn("📂 Load", "", "Load a local image (or press Ctrl+V to paste)", () => this._pickLocalImage());
        this.btnClose = mkBtn("✕ Close", "danger", "Close Inpaint Studio", () => this.close());

        topbar.append(
            this.btnUndo, this.btnRedo, sep1,
            this.btnFit, this.btnZoom100, this.btnCompare, this.btnMaskVis,
            spacer,
            this.prefixInput, this.btnSaveOutput, this.btnDownload, this.btnCopyClip, this.btnLoadFile, this.btnClose
        );
        this.root.appendChild(topbar);

        // --- MAIN 3-COLUMN WORKSPACE ---
        const main = document.createElement("div");
        main.className = "ur-is-main";

        // 1. Left Krita-style Tool Dock
        const dock = document.createElement("div");
        dock.className = "ur-is-tooldock";
        this.toolButtons = {};
        let lastGroup = "";
        for (const t of TOOLS) {
            if (lastGroup && lastGroup !== t.group) {
                const s = document.createElement("div");
                s.className = "ur-is-toolsep";
                dock.appendChild(s);
            }
            lastGroup = t.group;
            const b = document.createElement("button");
            b.className = "ur-is-toolbtn" + (t.id === this.activeTool ? " active" : "");
            b.title = t.tip;
            b.innerHTML = `${t.icon}<span class="ur-key">${t.key}</span>`;
            b.onclick = () => this.setTool(t.id);
            dock.appendChild(b);
            this.toolButtons[t.id] = b;
        }
        main.appendChild(dock);

        // 2. Center Options Bar + Viewport Canvas
        const center = document.createElement("div");
        center.className = "ur-is-center";

        this.optBar = document.createElement("div");
        this.optBar.className = "ur-is-optbar";
        center.appendChild(this.optBar);

        this.viewportWrap = document.createElement("div");
        this.viewportWrap.className = "ur-is-viewport-wrap";
        this.viewCanvas = document.createElement("canvas");
        this.viewCtx = this.viewCanvas.getContext("2d");
        this.viewportWrap.appendChild(this.viewCanvas);

        // Progress overlay pill (hidden until generating)
        this.progressPill = document.createElement("div");
        this.progressPill.className = "ur-is-progress-pill";
        this.progressPill.style.display = "none";
        this.progressText = document.createElement("span");
        this.btnCancelGen = mkBtn("Stop", "danger sm", "Interrupt generation", () => this.interruptGeneration());
        this.progressPill.append(this.progressText, this.btnCancelGen);
        this.viewportWrap.appendChild(this.progressPill);

        // Floating Candidate Variation Dock (hidden until results arrive)
        this.candBar = document.createElement("div");
        this.candBar.className = "ur-is-candbar";
        this.candBar.style.display = "none";
        this.viewportWrap.appendChild(this.candBar);

        center.appendChild(this.viewportWrap);
        main.appendChild(center);

        // 3. Right Dockable AI Inpaint + Layers + Clean LoRA Stack Panel
        const right = document.createElement("div");
        right.className = "ur-is-right";
        const scroll = document.createElement("div");
        scroll.className = "ur-is-right-scroll";

        scroll.appendChild(this._buildLayersCard());
        scroll.appendChild(this._buildModelLoraCard());
        scroll.appendChild(this._buildPromptCard());
        scroll.appendChild(this._buildInpaintSettingsCard());
        right.appendChild(scroll);

        // Primary Generate Footer
        const footer = document.createElement("div");
        footer.className = "ur-is-gen-footer";
        this.btnGenerate = document.createElement("button");
        this.btnGenerate.className = "ur-is-gen-btn";
        this.btnGenerate.innerHTML = `⚡ Inpaint Region <span style="opacity:0.8;font-weight:500;font-size:11px;">(Ctrl+Enter)</span>`;
        this.btnGenerate.onclick = () => this.runInpaint();
        footer.appendChild(this.btnGenerate);
        right.appendChild(footer);

        main.appendChild(right);
        this.root.appendChild(main);

        // --- BOTTOM STATUS BAR ---
        this.statusBar = document.createElement("div");
        this.statusBar.className = "ur-is-statusbar";
        this.root.appendChild(this.statusBar);

        this._rebuildToolOptionsBar();
        this._updateStatusBar();
        document.body.appendChild(this.root);
        this.root.focus();
    }

    _buildLayersCard() {
        const card = document.createElement("div");
        card.className = "ur-is-card";
        card.innerHTML = `<div class="ur-is-card-title"><span>Layers</span><span style="font-weight:500;color:#64748b;">${this.imgW}×${this.imgH}</span></div>`;

        // Mask layer row
        const maskRow = document.createElement("div");
        maskRow.className = "ur-is-layer-row";
        this.chkMaskVis = document.createElement("input");
        this.chkMaskVis.type = "checkbox";
        this.chkMaskVis.checked = true;
        this.chkMaskVis.onchange = () => {
            this.layers.maskVisible = this.chkMaskVis.checked;
            this.btnMaskVis.classList.toggle("active", this.layers.maskVisible);
            this.render();
        };
        const maskLbl = document.createElement("span");
        maskLbl.style.flex = "1";
        maskLbl.textContent = "Inpaint Mask";
        const btnClearMask = document.createElement("button");
        btnClearMask.className = "ur-is-btn sm";
        btnClearMask.textContent = "Clear";
        btnClearMask.onclick = () => this.clearMask();
        maskRow.append(this.chkMaskVis, maskLbl, btnClearMask);

        // Touch-Up / Paint-Over layer row
        const paintRow = document.createElement("div");
        paintRow.className = "ur-is-layer-row";
        this.chkPaintVis = document.createElement("input");
        this.chkPaintVis.type = "checkbox";
        this.chkPaintVis.checked = true;
        this.chkPaintVis.onchange = () => {
            this.layers.paintVisible = this.chkPaintVis.checked;
            this.render();
        };
        const paintLbl = document.createElement("span");
        paintLbl.style.flex = "1";
        paintLbl.textContent = "Touch-Up / Paint";
        const btnFlattenPaint = document.createElement("button");
        btnFlattenPaint.className = "ur-is-btn sm";
        btnFlattenPaint.textContent = "Flatten";
        btnFlattenPaint.title = "Merge Touch-Up strokes permanently into Base Image";
        btnFlattenPaint.onclick = () => this.flattenTouchUpToBase();
        const btnClearPaint = document.createElement("button");
        btnClearPaint.className = "ur-is-btn sm";
        btnClearPaint.textContent = "Clear";
        btnClearPaint.onclick = () => this.clearPaintLayer();
        paintRow.append(this.chkPaintVis, paintLbl, btnFlattenPaint, btnClearPaint);

        // Base layer row
        const baseRow = document.createElement("div");
        baseRow.className = "ur-is-layer-row";
        baseRow.style.opacity = "0.85";
        baseRow.innerHTML = `<span style="width:14px;text-align:center;">🖼</span><span style="flex:1;">Base Image</span>`;
        const btnResetBase = document.createElement("button");
        btnResetBase.className = "ur-is-btn sm";
        btnResetBase.textContent = "Reset Orig";
        btnResetBase.title = "Restore Base Image to original opened image";
        btnResetBase.onclick = () => this.resetToOriginal();
        baseRow.appendChild(btnResetBase);

        card.append(maskRow, paintRow, baseRow);
        return card;
    }

    _buildModelLoraCard() {
        const card = document.createElement("div");
        card.className = "ur-is-card";

        const title = document.createElement("div");
        title.className = "ur-is-card-title";
        title.innerHTML = `<span>Base Model & Clean LoRAs</span><span style="color:#4ade80;font-size:10px;">No Concept LoRA Bleed</span>`;
        card.appendChild(title);

        // Checkpoint selector
        const ckField = document.createElement("div");
        ckField.className = "ur-is-field";
        ckField.innerHTML = `<label><span>Base Checkpoint (Pre-LoRA Cache)</span></label>`;
        this.selCkpt = document.createElement("select");
        this.selCkpt.className = "ur-is-select";
        this.selCkpt.onchange = () => savePrefs({ ckpt_name: this.selCkpt.value });
        ckField.appendChild(this.selCkpt);
        card.appendChild(ckField);

        // Sampling Type + Clip Skip
        const row1 = document.createElement("div");
        row1.className = "ur-is-row";

        const stField = document.createElement("div");
        stField.className = "ur-is-field";
        stField.innerHTML = `<label><span>Sampling Mode</span></label>`;
        this.selSamplingType = document.createElement("select");
        this.selSamplingType.className = "ur-is-select";
        this.selSamplingType.onchange = () => savePrefs({ sampling_type: this.selSamplingType.value });
        stField.appendChild(this.selSamplingType);

        const csField = document.createElement("div");
        csField.className = "ur-is-field";
        csField.innerHTML = `<label><span>Clip Skip</span></label>`;
        this.selClipSkip = document.createElement("select");
        this.selClipSkip.className = "ur-is-select";
        this.selClipSkip.onchange = () => savePrefs({ clip_skip: this.selClipSkip.value });
        csField.appendChild(this.selClipSkip);

        row1.append(stField, csField);
        card.appendChild(row1);

        // VAE selector
        const vaeField = document.createElement("div");
        vaeField.className = "ur-is-field";
        vaeField.innerHTML = `<label><span>VAE</span></label>`;
        this.selVae = document.createElement("select");
        this.selVae.className = "ur-is-select";
        this.selVae.onchange = () => savePrefs({ vae_name: this.selVae.value });
        vaeField.appendChild(this.selVae);
        card.appendChild(vaeField);

        // Independent Studio LoRA Stack
        const loraHdr = document.createElement("div");
        loraHdr.className = "ur-is-row";
        loraHdr.style.marginTop = "2px";
        const loraLbl = document.createElement("span");
        loraLbl.style.cssText = "font-size:11px;font-weight:700;color:#c7d2fe;";
        loraLbl.textContent = "Studio LoRAs (Independent)";
        const btnAddLora = document.createElement("button");
        btnAddLora.className = "ur-is-btn sm primary";
        btnAddLora.style.flex = "0 0 auto";
        btnAddLora.textContent = "+ Add LoRA";
        btnAddLora.onclick = () => {
            const firstLora = (this.catalog?.loras || [])[0] || "";
            this.studioLoras.push({ name: firstLora, strength_model: 0.85, strength_clip: 0.85, enabled: true });
            savePrefs({ studioLoras: this.studioLoras });
            this._renderStudioLoras();
        };
        loraHdr.append(loraLbl, btnAddLora);
        card.appendChild(loraHdr);

        this.loraListEl = document.createElement("div");
        this.loraListEl.style.cssText = "display:flex;flex-direction:column;gap:5px;";
        card.appendChild(this.loraListEl);

        return card;
    }

    _buildPromptCard() {
        const card = document.createElement("div");
        card.className = "ur-is-card";

        const title = document.createElement("div");
        title.className = "ur-is-card-title";
        const span = document.createElement("span");
        span.textContent = "Inpaint Prompt";
        const btnPull = document.createElement("button");
        btnPull.className = "ur-is-btn sm";
        btnPull.textContent = "Pull Graph Prompt";
        btnPull.title = "Copy Positive & Negative prompts from your active Smart Loader / CLIPTextEncode";
        btnPull.onclick = () => {
            const h = harvestGraphSettings();
            if (h.positive) this.txtPos.value = h.positive;
            if (h.negative) this.txtNeg.value = h.negative;
            this._toast("Pulled prompts from active workflow");
        };
        title.append(span, btnPull);
        card.appendChild(title);

        const posField = document.createElement("div");
        posField.className = "ur-is-field";
        posField.innerHTML = `<label><span>Positive (describe the masked region + style)</span></label>`;
        this.txtPos = document.createElement("textarea");
        this.txtPos.className = "ur-is-textarea";
        this.txtPos.placeholder = "masterpiece, best quality, newest, safe, ...";
        this.txtPos.value = this.graphHints.positive || this.prefs.positive || "masterpiece, best quality, newest, safe";
        this.txtPos.dataset.urOwnNode = "1";
        this.txtPos.onchange = () => savePrefs({ positive: this.txtPos.value });
        posField.appendChild(this.txtPos);

        const negField = document.createElement("div");
        negField.className = "ur-is-field";
        negField.innerHTML = `<label><span>Negative</span></label>`;
        this.txtNeg = document.createElement("textarea");
        this.txtNeg.className = "ur-is-textarea";
        this.txtNeg.style.minHeight = "48px";
        this.txtNeg.placeholder = "worst quality, bad quality, blurry, watermark...";
        this.txtNeg.value = this.graphHints.negative || this.prefs.negative || "worst quality, bad quality, blurry, watermark, text, extra fingers, bad anatomy";
        this.txtNeg.dataset.urOwnNode = "1";
        this.txtNeg.onchange = () => savePrefs({ negative: this.txtNeg.value });
        negField.appendChild(this.txtNeg);

        // Hook Ultimate Refiner's built-in Danbooru/e621 Tag Autocomplete if loaded!
        try {
            if (window.__urTagAutocomplete?.attach) {
                window.__urTagAutocomplete.attach(this.txtPos, null, true);
                window.__urTagAutocomplete.attach(this.txtNeg, null, true);
            }
        } catch {}

        card.append(posField, negField);
        return card;
    }

    _buildInpaintSettingsCard() {
        const card = document.createElement("div");
        card.className = "ur-is-card";
        card.innerHTML = `<div class="ur-is-card-title"><span>Crop & Stitch + Differential Diffusion</span></div>`;

        // Inpaint Method
        const modeField = document.createElement("div");
        modeField.className = "ur-is-field";
        modeField.innerHTML = `<label><span>Inpaint Engine</span></label>`;
        this.selInpaintMode = document.createElement("select");
        this.selInpaintMode.className = "ur-is-select";
        modeField.appendChild(this.selInpaintMode);
        card.appendChild(modeField);

        // Denoise slider + quick buttons
        const denField = document.createElement("div");
        denField.className = "ur-is-field";
        const denLbl = document.createElement("label");
        this.denValEl = document.createElement("strong");
        this.denValEl.textContent = "0.65";
        denLbl.innerHTML = `<span>Denoise Strength</span>`;
        denLbl.appendChild(this.denValEl);
        this.rngDenoise = document.createElement("input");
        this.rngDenoise.type = "range"; this.rngDenoise.min = "0.10"; this.rngDenoise.max = "1.00"; this.rngDenoise.step = "0.02";
        this.rngDenoise.value = String(this.prefs.denoise ?? 0.65);
        this.denValEl.textContent = Number(this.rngDenoise.value).toFixed(2);
        this.rngDenoise.oninput = () => {
            this.denValEl.textContent = Number(this.rngDenoise.value).toFixed(2);
            savePrefs({ denoise: Number(this.rngDenoise.value) });
        };
        const denPresets = document.createElement("div");
        denPresets.className = "ur-is-row";
        for (const [lbl, val] of [["Polish 0.35", 0.35], ["Fix 0.60", 0.60], ["Redraw 0.85", 0.85], ["Full 1.0", 1.0]]) {
            const b = document.createElement("button");
            b.className = "ur-is-btn sm";
            b.style.justifyContent = "center";
            b.textContent = lbl;
            b.onclick = () => {
                this.rngDenoise.value = String(val);
                this.denValEl.textContent = val.toFixed(2);
                savePrefs({ denoise: val });
            };
            denPresets.appendChild(b);
        }
        denField.append(denLbl, this.rngDenoise, denPresets);
        card.appendChild(denField);

        // Auto-Fit Crop Box + Context Padding + Target Res
        const cropRow = document.createElement("div");
        cropRow.className = "ur-is-row";
        const autoLbl = document.createElement("label");
        autoLbl.style.cssText = "display:flex;align-items:center;gap:5px;font-size:11.5px;cursor:pointer;";
        this.chkAutoCrop = document.createElement("input");
        this.chkAutoCrop.type = "checkbox";
        this.chkAutoCrop.checked = true;
        this.chkAutoCrop.onchange = () => {
            this.autoFitCrop = this.chkAutoCrop.checked;
            if (this.autoFitCrop) this._recomputeAutoCropBox();
            this.render();
        };
        autoLbl.append(this.chkAutoCrop, document.createTextNode("Auto-Fit Crop Box"));

        this.selTargetRes = document.createElement("select");
        this.selTargetRes.className = "ur-is-select";
        for (const sz of [768, 896, 1024, 1152, 1280]) {
            const opt = document.createElement("option");
            opt.value = String(sz);
            opt.textContent = `Work ${sz}px`;
            if (sz === (Number(this.prefs.target_size) || 1024)) opt.selected = true;
            this.selTargetRes.appendChild(opt);
        }
        this.selTargetRes.onchange = () => savePrefs({ target_size: Number(this.selTargetRes.value) });
        cropRow.append(autoLbl, this.selTargetRes);
        card.appendChild(cropRow);

        // Context Padding + Mask Grow + Mask Feather + Color Lock
        const mkSlider = (label, min, max, step, defVal, suffix, onChange) => {
            const f = document.createElement("div");
            f.className = "ur-is-field";
            const l = document.createElement("label");
            const v = document.createElement("span");
            v.textContent = `${defVal}${suffix}`;
            l.innerHTML = `<span>${label}</span>`;
            l.appendChild(v);
            const inp = document.createElement("input");
            inp.type = "range"; inp.min = String(min); inp.max = String(max); inp.step = String(step); inp.value = String(defVal);
            inp.oninput = () => {
                v.textContent = `${inp.value}${suffix}`;
                if (onChange) onChange(Number(inp.value));
            };
            f.append(l, inp);
            return { el: f, inp };
        };

        const rowPad = document.createElement("div");
        rowPad.className = "ur-is-row";
        this.sPad = mkSlider("Context Pad", 1.15, 2.8, 0.05, this.prefs.context_padding ?? 1.65, "×", (val) => {
            savePrefs({ context_padding: val });
            if (this.autoFitCrop) { this._recomputeAutoCropBox(); this.render(); }
        });
        this.sColor = mkSlider("Color Lock", 0.0, 1.0, 0.05, this.prefs.color_match_strength ?? 0.30, "", (val) => {
            savePrefs({ color_match_strength: val });
        });
        rowPad.append(this.sPad.el, this.sColor.el);
        card.appendChild(rowPad);

        const rowMask = document.createElement("div");
        rowMask.className = "ur-is-row";
        this.sGrow = mkSlider("Mask Grow", -16, 32, 1, this.prefs.mask_grow_px ?? 4, "px", (val) => savePrefs({ mask_grow_px: val }));
        this.sFeather = mkSlider("Mask Feather", 0, 48, 1, this.prefs.mask_feather_px ?? 14, "px", (val) => savePrefs({ mask_feather_px: val }));
        rowMask.append(this.sGrow.el, this.sFeather.el);
        card.appendChild(rowMask);

        // Sampler + Scheduler
        const rowSamp = document.createElement("div");
        rowSamp.className = "ur-is-row";
        const fS = document.createElement("div"); fS.className = "ur-is-field"; fS.innerHTML = `<label><span>Sampler</span></label>`;
        this.selSampler = document.createElement("select"); this.selSampler.className = "ur-is-select";
        fS.appendChild(this.selSampler);
        const fSc = document.createElement("div"); fSc.className = "ur-is-field"; fSc.innerHTML = `<label><span>Scheduler</span></label>`;
        this.selScheduler = document.createElement("select"); this.selScheduler.className = "ur-is-select";
        fSc.appendChild(this.selScheduler);
        rowSamp.append(fS, fSc);
        card.appendChild(rowSamp);

        // Steps, CFG, Variations, Seed
        const rowNum = document.createElement("div");
        rowNum.className = "ur-is-row";
        const mkNum = (lbl, val, min, max, step) => {
            const f = document.createElement("div"); f.className = "ur-is-field";
            f.innerHTML = `<label><span>${lbl}</span></label>`;
            const inp = document.createElement("input");
            inp.type = "number"; inp.className = "ur-is-input";
            inp.value = String(val); inp.min = String(min); inp.max = String(max); inp.step = String(step);
            f.appendChild(inp);
            return { el: f, inp };
        };
        this.nSteps = mkNum("Steps", this.graphHints.steps || this.prefs.steps || 24, 4, 80, 1);
        this.nCfg = mkNum("CFG", this.graphHints.cfg || this.prefs.cfg || 5.5, 1, 20, 0.5);
        this.nBatch = mkNum("Vars", this.prefs.batch_count || 2, 1, 4, 1);
        this.nSeed = mkNum("Seed (-1)", -1, -1, 2147483647, 1);
        rowNum.append(this.nSteps.el, this.nCfg.el, this.nBatch.el, this.nSeed.el);
        card.appendChild(rowNum);

        return card;
    }

    _rebuildToolOptionsBar() {
        const bar = this.optBar;
        bar.innerHTML = "";
        const t = TOOLS.find((x) => x.id === this.activeTool) || TOOLS[0];

        const lbl = document.createElement("strong");
        lbl.style.color = "#c7d2fe";
        lbl.textContent = `${t.icon} ${t.label}`;
        bar.appendChild(lbl);

        const mkRange = (name, min, max, step, val, unit, onInput) => {
            const g = document.createElement("div");
            g.className = "ur-is-optgrp";
            const s = document.createElement("span"); s.textContent = name;
            const r = document.createElement("input");
            r.type = "range"; r.min = min; r.max = max; r.step = step; r.value = val;
            const out = document.createElement("span");
            out.style.minWidth = "34px";
            out.textContent = `${val}${unit}`;
            r.oninput = () => {
                out.textContent = `${r.value}${unit}`;
                onInput(Number(r.value));
            };
            g.append(s, r, out);
            return g;
        };

        if (["mask_brush", "mask_eraser", "paint_brush", "paint_eraser", "clone", "spot_heal", "smudge"].includes(this.activeTool)) {
            bar.appendChild(mkRange("Size [ ]", 2, 300, 1, this.brushSize, "px", (v) => {
                this.brushSize = v;
                savePrefs({ brushSize: v });
                this.render();
            }));
        }

        if (["mask_brush", "mask_eraser", "paint_brush", "paint_eraser", "clone"].includes(this.activeTool)) {
            bar.appendChild(mkRange("Hardness", 0, 100, 5, Math.round(this.brushHardness * 100), "%", (v) => {
                this.brushHardness = v / 100;
                savePrefs({ brushHardness: this.brushHardness });
            }));
            bar.appendChild(mkRange("Opacity", 5, 100, 5, Math.round(this.brushOpacity * 100), "%", (v) => {
                this.brushOpacity = v / 100;
                savePrefs({ brushOpacity: this.brushOpacity });
            }));
        }

        if (this.activeTool === "paint_brush" || this.activeTool === "eyedropper") {
            const cg = document.createElement("div");
            cg.className = "ur-is-optgrp";
            const picker = document.createElement("input");
            picker.type = "color";
            picker.value = this.paintColor;
            picker.style.cssText = "width:26px;height:22px;border:none;background:none;cursor:pointer;padding:0;";
            picker.oninput = () => {
                this.paintColor = picker.value;
                savePrefs({ paintColor: this.paintColor });
            };
            cg.appendChild(picker);
            for (const hex of QUICK_SWATCHES) {
                const sw = document.createElement("div");
                sw.className = "ur-is-swatch";
                sw.style.background = hex;
                sw.onclick = () => {
                    this.paintColor = hex;
                    picker.value = hex;
                    savePrefs({ paintColor: hex });
                };
                cg.appendChild(sw);
            }
            bar.appendChild(cg);
        }

        if (this.activeTool === "wand") {
            bar.appendChild(mkRange("Tolerance", 2, 95, 1, this.wandTolerance, "", (v) => {
                this.wandTolerance = v;
            }));
            const hint = document.createElement("span");
            hint.style.color = "#94a3b8";
            hint.textContent = "Click to add to mask · Alt-click to subtract";
            bar.appendChild(hint);
        }

        if (this.activeTool === "spot_heal") {
            bar.appendChild(mkRange("Heal Radius", 2, 24, 1, this.healRadius, "px", (v) => { this.healRadius = v; }));
            const sel = document.createElement("select");
            sel.className = "ur-is-select";
            sel.style.width = "110px";
            for (const [val, txt] of [["telea", "Telea (Fast)"], ["ns", "Navier-Stokes"], ["harmonic", "Harmonic Soft"]]) {
                const o = document.createElement("option");
                o.value = val; o.textContent = txt;
                if (val === this.healMethod) o.selected = true;
                sel.appendChild(o);
            }
            sel.onchange = () => { this.healMethod = sel.value; };
            bar.appendChild(sel);
        }

        if (this.activeTool === "smudge") {
            bar.appendChild(mkRange("Strength", 15, 95, 5, Math.round(this.smudgeStrength * 100), "%", (v) => {
                this.smudgeStrength = v / 100;
            }));
        }

        if (this.activeTool === "clone") {
            const hint = document.createElement("span");
            hint.style.color = "#38bdf8";
            hint.textContent = this.cloneSource
                ? `Source locked (${Math.round(this.cloneSource.x)}, ${Math.round(this.cloneSource.y)}) · Alt-click to reset`
                : "Alt-click anywhere on the image to set Clone source anchor";
            bar.appendChild(hint);
        }

        if (this.activeTool === "lasso") {
            const hint = document.createElement("span");
            hint.style.color = "#94a3b8";
            hint.textContent = "Drag freehand or click polygon vertices · Double-click / Enter to fill · Alt to subtract";
            bar.appendChild(hint);
        }

        if (this.activeTool === "crop_box") {
            const hint = document.createElement("span");
            hint.style.color = "#fbbf24";
            hint.textContent = "Drag inside box to move, drag corners to resize, or drag empty area to draw a new crop region";
            bar.appendChild(hint);
        }

        // Mask Quick Actions always reachable on the right side of the bar
        const sp = document.createElement("div"); sp.style.flex = "1";
        bar.appendChild(sp);

        if (["mask_brush", "mask_eraser", "lasso", "wand"].includes(this.activeTool)) {
            const mkQ = (txt, fn) => {
                const b = document.createElement("button");
                b.className = "ur-is-btn sm";
                b.textContent = txt;
                b.onclick = fn;
                return b;
            };
            bar.append(
                mkQ("Grow", () => this.morphMask(6)),
                mkQ("Shrink", () => this.morphMask(-6)),
                mkQ("Invert", () => this.invertMask()),
                mkQ("Clear Mask", () => this.clearMask())
            );
        }
    }

    async _loadCatalog() {
        try {
            const res = await api.fetchApi("/ultimate_refiner/inpaint_studio/catalog");
            this.catalog = await res.json();
        } catch (err) {
            this.catalog = {
                checkpoints: [], loras: [], vaes: ["Baked VAE"],
                samplers: ["euler_ancestral", "euler", "dpmpp_2m", "dpmpp_2m_sde"],
                schedulers: ["normal", "karras", "exponential", "sgm_uniform"],
                sampling_types: ["Auto (Checkpoint Default)", "V-Prediction + ZSNR", "EPS (Standard SDXL)"],
                clip_skip_modes: ["Auto (-2 SDXL / -1 Other)", "-2 (SDXL / Pony / NoobAI / Illustrious)", "-1 (None / Last Layer)", "-3", "-4"],
                inpaint_modes: ["Differential Diffusion (Recommended)", "Standard Latent Mask", "Inpaint Model Conditioning"],
                cached_checkpoint: "",
            };
        }

        const fillSelect = (sel, items, preferred) => {
            sel.innerHTML = "";
            for (const item of items) {
                const o = document.createElement("option");
                o.value = item; o.textContent = item;
                if (item === preferred) o.selected = true;
                sel.appendChild(o);
            }
        };

        const prefCkpt = this.graphHints.ckpt_name || this.catalog.cached_checkpoint || this.prefs.ckpt_name || (this.catalog.checkpoints[0] || "");
        fillSelect(this.selCkpt, this.catalog.checkpoints.length ? this.catalog.checkpoints : ["None"], prefCkpt);
        fillSelect(this.selSamplingType, this.catalog.sampling_types, this.graphHints.sampling_type || this.prefs.sampling_type || this.catalog.sampling_types[0]);
        fillSelect(this.selClipSkip, this.catalog.clip_skip_modes, this.graphHints.clip_skip || this.prefs.clip_skip || this.catalog.clip_skip_modes[0]);
        fillSelect(this.selVae, this.catalog.vaes, this.graphHints.vae_name || this.prefs.vae_name || "Baked VAE");
        fillSelect(this.selInpaintMode, this.catalog.inpaint_modes, this.prefs.inpaint_mode || this.catalog.inpaint_modes[0]);
        fillSelect(this.selSampler, this.catalog.samplers, this.graphHints.sampler_name || this.prefs.sampler_name || "euler_ancestral");
        fillSelect(this.selScheduler, this.catalog.schedulers, this.graphHints.scheduler || this.prefs.scheduler || "normal");

        this.selInpaintMode.onchange = () => savePrefs({ inpaint_mode: this.selInpaintMode.value });
        this.selSampler.onchange = () => savePrefs({ sampler_name: this.selSampler.value });
        this.selScheduler.onchange = () => savePrefs({ scheduler: this.selScheduler.value });

        this._renderStudioLoras();
    }

    _renderStudioLoras() {
        const list = this.loraListEl;
        list.innerHTML = "";
        const available = this.catalog?.loras || [];

        if (!this.studioLoras.length) {
            const empty = document.createElement("div");
            empty.style.cssText = "font-size:11px;color:#64748b;padding:2px 0;";
            empty.textContent = "Clean base checkpoint (0 LoRAs). Click '+ Add LoRA' to load style/detail LoRAs only for inpainting.";
            list.appendChild(empty);
            return;
        }

        this.studioLoras.forEach((entry, idx) => {
            const row = document.createElement("div");
            row.className = "ur-is-lora-row";

            const top = document.createElement("div");
            top.className = "ur-is-row";

            const chk = document.createElement("input");
            chk.type = "checkbox";
            chk.style.flex = "0 0 auto";
            chk.checked = entry.enabled !== false;
            chk.onchange = () => { entry.enabled = chk.checked; savePrefs({ studioLoras: this.studioLoras }); };

            const sel = document.createElement("select");
            sel.className = "ur-is-select";
            sel.style.fontSize = "11px";
            for (const name of available) {
                const o = document.createElement("option");
                o.value = name; o.textContent = name;
                if (name === entry.name) o.selected = true;
                sel.appendChild(o);
            }
            if (entry.name && !available.includes(entry.name)) {
                const o = document.createElement("option");
                o.value = entry.name; o.textContent = entry.name; o.selected = true;
                sel.prepend(o);
            }
            sel.onchange = () => { entry.name = sel.value; savePrefs({ studioLoras: this.studioLoras }); };

            const btnTrig = document.createElement("button");
            btnTrig.className = "ur-is-btn sm";
            btnTrig.style.flex = "0 0 auto";
            btnTrig.textContent = "+Trig";
            btnTrig.title = "Extract trigger words from this LoRA header and add to Positive prompt";
            btnTrig.onclick = async () => {
                if (!entry.name) return;
                try {
                    const r = await api.fetchApi("/ultimate_refiner/inpaint_studio/lora_triggers", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ name: entry.name }),
                    });
                    const d = await r.json();
                    if (d.triggers && d.triggers.length) {
                        const cur = this.txtPos.value.trim();
                        const add = d.triggers.join(", ");
                        this.txtPos.value = cur ? `${cur}, ${add}` : add;
                        this._toast(`Added triggers: ${add}`);
                    } else {
                        this._toast("No trigger words found in LoRA metadata");
                    }
                } catch {}
            };

            const btnDel = document.createElement("button");
            btnDel.className = "ur-is-btn sm danger";
            btnDel.style.flex = "0 0 auto";
            btnDel.textContent = "×";
            btnDel.onclick = () => {
                this.studioLoras.splice(idx, 1);
                savePrefs({ studioLoras: this.studioLoras });
                this._renderStudioLoras();
            };

            top.append(chk, sel, btnTrig, btnDel);

            const bot = document.createElement("div");
            bot.className = "ur-is-row";
            bot.style.fontSize = "11px";
            const lblM = document.createElement("span");
            lblM.style.flex = "0 0 auto";
            lblM.textContent = `Str ${Number(entry.strength_model).toFixed(2)}`;
            const rng = document.createElement("input");
            rng.type = "range"; rng.min = "-1.0"; rng.max = "2.0"; rng.step = "0.05";
            rng.value = String(entry.strength_model ?? 0.85);
            rng.oninput = () => {
                const v = Number(rng.value);
                entry.strength_model = v;
                entry.strength_clip = v;
                lblM.textContent = `Str ${v.toFixed(2)}`;
                savePrefs({ studioLoras: this.studioLoras });
            };
            bot.append(lblM, rng);

            row.append(top, bot);
            list.appendChild(row);
        });
    }

    // -----------------------------------------------------------------------
    // Viewport Coordinate & Transform Math
    // -----------------------------------------------------------------------

    _resizeViewport() {
        const rect = this.viewportWrap.getBoundingClientRect();
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        this.viewDpr = dpr;
        this.viewW = Math.max(100, Math.floor(rect.width));
        this.viewH = Math.max(100, Math.floor(rect.height));
        this.viewCanvas.width = Math.floor(this.viewW * dpr);
        this.viewCanvas.height = Math.floor(this.viewH * dpr);
    }

    _fitToViewport() {
        const pad = 44;
        const zx = (this.viewW - pad) / this.imgW;
        const zy = (this.viewH - pad) / this.imgH;
        this.zoom = clamp(Math.min(zx, zy), 0.08, 4.0);
        this.panX = (this.viewW - this.imgW * this.zoom) * 0.5;
        this.panY = (this.viewH - this.imgH * this.zoom) * 0.5;
        this._updateStatusBar();
    }

    _setZoom(newZoom, anchorScreenX = this.viewW * 0.5, anchorScreenY = this.viewH * 0.5) {
        const oldZoom = this.zoom;
        const clamped = clamp(newZoom, 0.08, 12.0);
        const ix = (anchorScreenX - this.panX) / oldZoom;
        const iy = (anchorScreenY - this.panY) / oldZoom;
        this.zoom = clamped;
        this.panX = anchorScreenX - ix * clamped;
        this.panY = anchorScreenY - iy * clamped;
        this._updateStatusBar();
        this.render();
    }

    _screenToImg(sx, sy) {
        return {
            x: (sx - this.panX) / this.zoom,
            y: (sy - this.panY) / this.zoom,
        };
    }

    _imgToScreen(ix, iy) {
        return {
            x: ix * this.zoom + this.panX,
            y: iy * this.zoom + this.panY,
        };
    }

    // -----------------------------------------------------------------------
    // Dirty-Rect Undo / Redo Engine (Memory Safe at 4K+)
    // -----------------------------------------------------------------------

    _getLayerCtx(layerName) {
        if (layerName === "base") return this.baseCtx;
        if (layerName === "paint") return this.paintCtx;
        if (layerName === "mask") return this.maskCtx;
        if (layerName === "cand") return this.candCtx;
        return null;
    }

    _beginUndoRect(layerName) {
        const ctx = this._getLayerCtx(layerName);
        if (!ctx) return null;
        return {
            layer: layerName,
            snapshotBefore: ctx.getImageData(0, 0, this.imgW, this.imgH),
            minX: this.imgW, minY: this.imgH, maxX: 0, maxY: 0,
            touched: false,
        };
    }

    _expandUndoRect(rec, x, y, rad) {
        if (!rec) return;
        const pad = Math.ceil(rad) + 4;
        rec.minX = Math.max(0, Math.min(rec.minX, Math.floor(x - pad)));
        rec.minY = Math.max(0, Math.min(rec.minY, Math.floor(y - pad)));
        rec.maxX = Math.min(this.imgW, Math.max(rec.maxX, Math.ceil(x + pad)));
        rec.maxY = Math.min(this.imgH, Math.max(rec.maxY, Math.ceil(y + pad)));
        rec.touched = true;
    }

    _commitUndoRect(rec) {
        if (!rec || !rec.touched) return;
        const w = rec.maxX - rec.minX;
        const h = rec.maxY - rec.minY;
        if (w <= 0 || h <= 0) return;

        const ctx = this._getLayerCtx(rec.layer);
        // Slice ONLY the touched dirty rectangle from snapshotBefore so undo memory stays tiny!
        const beforePatch = new ImageData(w, h);
        const src = rec.snapshotBefore.data;
        const dst = beforePatch.data;
        const fullW = this.imgW;
        for (let row = 0; row < h; row++) {
            const sOff = ((rec.minY + row) * fullW + rec.minX) * 4;
            dst.set(src.subarray(sOff, sOff + w * 4), row * w * 4);
        }
        const afterPatch = ctx.getImageData(rec.minX, rec.minY, w, h);
        this._pushUndoEntry({
            type: "rect",
            layer: rec.layer,
            x: rec.minX, y: rec.minY, w, h,
            before: beforePatch,
            after: afterPatch,
        });
    }

    _pushFullUndo(layersList, actionFn) {
        const before = {};
        for (const ln of layersList) {
            before[ln] = this._getLayerCtx(ln).getImageData(0, 0, this.imgW, this.imgH);
        }
        actionFn();
        const after = {};
        for (const ln of layersList) {
            after[ln] = this._getLayerCtx(ln).getImageData(0, 0, this.imgW, this.imgH);
        }
        this._pushUndoEntry({ type: "multi", layers: layersList, before, after });
    }

    _pushUndoEntry(entry) {
        this.undoStack.push(entry);
        if (this.undoStack.length > this.maxUndo) this.undoStack.shift();
        this.redoStack.length = 0;
        this._updateStatusBar();
    }

    undo() {
        const e = this.undoStack.pop();
        if (!e) return;
        if (e.type === "rect") {
            this._getLayerCtx(e.layer).putImageData(e.before, e.x, e.y);
        } else if (e.type === "multi") {
            for (const ln of e.layers) this._getLayerCtx(ln).putImageData(e.before[ln], 0, 0);
        }
        this.redoStack.push(e);
        if (this.autoFitCrop) this._recomputeAutoCropBox();
        this._updateStatusBar();
        this.render();
    }

    redo() {
        const e = this.redoStack.pop();
        if (!e) return;
        if (e.type === "rect") {
            this._getLayerCtx(e.layer).putImageData(e.after, e.x, e.y);
        } else if (e.type === "multi") {
            for (const ln of e.layers) this._getLayerCtx(ln).putImageData(e.after[ln], 0, 0);
        }
        this.undoStack.push(e);
        if (this.autoFitCrop) this._recomputeAutoCropBox();
        this._updateStatusBar();
        this.render();
    }

    // -----------------------------------------------------------------------
    // Layer & Mask Quick Operations
    // -----------------------------------------------------------------------

    setTool(toolId) {
        this.activeTool = toolId;
        this.lassoPoints = [];
        this.lassoDragging = false;
        for (const [id, btn] of Object.entries(this.toolButtons)) {
            btn.classList.toggle("active", id === toolId);
        }
        this._rebuildToolOptionsBar();
        this.render();
    }

    clearMask() {
        this._pushFullUndo(["mask"], () => {
            this.maskCtx.clearRect(0, 0, this.imgW, this.imgH);
        });
        if (this.autoFitCrop) this.cropBox = null;
        this.render();
    }

    invertMask() {
        this._pushFullUndo(["mask"], () => {
            const img = this.maskCtx.getImageData(0, 0, this.imgW, this.imgH);
            const d = img.data;
            for (let i = 0; i < d.length; i += 4) {
                const inv = 255 - d[i + 3];
                d[i] = 255; d[i + 1] = 255; d[i + 2] = 255; d[i + 3] = inv;
            }
            this.maskCtx.putImageData(img, 0, 0);
        });
        if (this.autoFitCrop) this._recomputeAutoCropBox();
        this.render();
    }

    morphMask(deltaPx) {
        const rad = Math.abs(Math.round(deltaPx));
        if (rad < 1) return;
        this._pushFullUndo(["mask"], () => {
            // Fast 2D canvas separable blur + threshold morph
            const tmp = this._makeLayerCanvas();
            const tctx = tmp.getContext("2d");
            tctx.filter = `blur(${Math.max(1, rad * 0.7)}px)`;
            tctx.drawImage(this.maskCanvas, 0, 0);
            const img = tctx.getImageData(0, 0, this.imgW, this.imgH);
            const d = img.data;
            const thr = deltaPx > 0 ? 28 : 225;
            for (let i = 0; i < d.length; i += 4) {
                const a = d[i + 3] >= thr ? 255 : 0;
                d[i] = 255; d[i + 1] = 255; d[i + 2] = 255; d[i + 3] = a;
            }
            this.maskCtx.putImageData(img, 0, 0);
        });
        if (this.autoFitCrop) this._recomputeAutoCropBox();
        this.render();
    }

    clearPaintLayer() {
        this._pushFullUndo(["paint"], () => {
            this.paintCtx.clearRect(0, 0, this.imgW, this.imgH);
        });
        this.render();
    }

    flattenTouchUpToBase() {
        this._pushFullUndo(["base", "paint"], () => {
            this.baseCtx.save();
            this.baseCtx.globalAlpha = this.layers.paintOpacity;
            this.baseCtx.drawImage(this.paintCanvas, 0, 0);
            this.baseCtx.restore();
            this.paintCtx.clearRect(0, 0, this.imgW, this.imgH);
        });
        this._toast("Merged Touch-Up Layer into Base Image");
        this.render();
    }

    resetToOriginal() {
        this._pushFullUndo(["base", "paint", "cand"], () => {
            this.baseCtx.clearRect(0, 0, this.imgW, this.imgH);
            this.baseCtx.drawImage(this.origCanvas, 0, 0);
            this.paintCtx.clearRect(0, 0, this.imgW, this.imgH);
            this.candCtx.clearRect(0, 0, this.imgW, this.imgH);
        });
        this.candidates = [];
        this.activeCandIdx = -1;
        this.candBar.style.display = "none";
        this._toast("Restored original image");
        this.render();
    }

    _recomputeAutoCropBox() {
        const d = this.maskCtx.getImageData(0, 0, this.imgW, this.imgH).data;
        let minX = this.imgW, minY = this.imgH, maxX = -1, maxY = -1;
        // Stride by 2px for ultra-fast bounding box scan
        for (let y = 0; y < this.imgH; y += 2) {
            const rowOff = y * this.imgW * 4;
            for (let x = 0; x < this.imgW; x += 2) {
                if (d[rowOff + x * 4 + 3] > 10) {
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                }
            }
        }
        if (maxX < minX || maxY < minY) {
            this.cropBox = null;
            return;
        }
        const mw = Math.max(16, maxX - minX + 2);
        const mh = Math.max(16, maxY - minY + 2);
        const cx = (minX + maxX) * 0.5;
        const cy = (minY + maxY) * 0.5;
        const pad = Number(this.sPad?.inp?.value || 1.65);
        let rw = Math.max(128, mw * pad);
        let rh = Math.max(128, mh * pad);
        if (Math.max(rw, rh) / Math.max(1, Math.min(rw, rh)) <= 1.65) {
            const sq = Math.max(rw, rh);
            rw = Math.min(this.imgW, sq);
            rh = Math.min(this.imgH, sq);
        } else {
            rw = Math.min(this.imgW, rw);
            rh = Math.min(this.imgH, rh);
        }
        let x1 = cx - rw * 0.5, y1 = cy - rh * 0.5;
        let x2 = x1 + rw, y2 = y1 + rh;
        if (x1 < 0) { x2 = Math.min(this.imgW, x2 - x1); x1 = 0; }
        if (y1 < 0) { y2 = Math.min(this.imgH, y2 - y1); y1 = 0; }
        if (x2 > this.imgW) { x1 = Math.max(0, x1 - (x2 - this.imgW)); x2 = this.imgW; }
        if (y2 > this.imgH) { y1 = Math.max(0, y1 - (y2 - this.imgH)); y2 = this.imgH; }
        this.cropBox = [Math.floor(x1), Math.floor(y1), Math.ceil(x2), Math.ceil(y2)];
    }

    // -----------------------------------------------------------------------
    // Composited Image Builder (Base + Touch-Up [+ Candidate])
    // -----------------------------------------------------------------------

    _buildCompositedCanvas(includeCandidate = true) {
        const c = this._makeLayerCanvas();
        const ctx = c.getContext("2d");
        ctx.drawImage(this.baseCanvas, 0, 0);
        if (this.layers.paintVisible) {
            ctx.save();
            ctx.globalAlpha = this.layers.paintOpacity;
            ctx.drawImage(this.paintCanvas, 0, 0);
            ctx.restore();
        }
        if (includeCandidate && this.activeCandIdx >= 0 && this.layers.candVisible) {
            ctx.save();
            ctx.globalAlpha = this.layers.candOpacity;
            ctx.drawImage(this.candCanvas, 0, 0);
            ctx.restore();
        }
        return c;
    }

    // -----------------------------------------------------------------------
    // Brush, Clone, Smudge & Instant Spot-Heal Strokes
    // -----------------------------------------------------------------------

    _dabBrush(ctx, x, y, diameter, hardness, r, g, b, opacity, erase = false) {
        const stamp = makeRadialBrushStamp(diameter, hardness, r, g, b, opacity);
        ctx.save();
        if (erase) ctx.globalCompositeOperation = "destination-out";
        ctx.drawImage(stamp, x - stamp.width * 0.5, y - stamp.height * 0.5);
        ctx.restore();
    }

    _dabClone(x, y, diameter, hardness, opacity) {
        if (!this.cloneOffset || !this.cloneSnapshot) return;
        const sx = x + this.cloneOffset.dx;
        const sy = y + this.cloneOffset.dy;
        const size = Math.max(2, Math.ceil(diameter));
        const half = size * 0.5;
        const tmp = document.createElement("canvas");
        tmp.width = size; tmp.height = size;
        const tctx = tmp.getContext("2d");
        tctx.drawImage(this.cloneSnapshot, sx - half, sy - half, size, size, 0, 0, size, size);
        // Apply soft radial alpha mask
        tctx.globalCompositeOperation = "destination-in";
        const mask = makeRadialBrushStamp(size, hardness, 255, 255, 255, opacity);
        tctx.drawImage(mask, 0, 0);
        this.paintCtx.drawImage(tmp, x - half, y - half);
    }

    _dabSmudge(x, y, diameter, strength) {
        const size = Math.max(4, Math.ceil(diameter));
        const half = size * 0.5;
        if (!this.smudgeStamp) {
            const comp = this._buildCompositedCanvas(false);
            this.smudgeStamp = document.createElement("canvas");
            this.smudgeStamp.width = size; this.smudgeStamp.height = size;
            this.smudgeStamp.getContext("2d").drawImage(comp, x - half, y - half, size, size, 0, 0, size, size);
            return;
        }
        // Deposit carried pigment softly
        const tmp = document.createElement("canvas");
        tmp.width = size; tmp.height = size;
        const tctx = tmp.getContext("2d");
        tctx.drawImage(this.smudgeStamp, 0, 0);
        tctx.globalCompositeOperation = "destination-in";
        const soft = makeRadialBrushStamp(size, 0.25, 255, 255, 255, strength);
        tctx.drawImage(soft, 0, 0);
        this.paintCtx.drawImage(tmp, x - half, y - half);

        // Refresh carried sample from blended result
        const cur = document.createElement("canvas");
        cur.width = size; cur.height = size;
        const cctx = cur.getContext("2d");
        cctx.drawImage(this.baseCanvas, x - half, y - half, size, size, 0, 0, size, size);
        cctx.drawImage(this.paintCanvas, x - half, y - half, size, size, 0, 0, size, size);
        const sctx = this.smudgeStamp.getContext("2d");
        sctx.globalAlpha = 1.0 - strength * 0.72;
        sctx.drawImage(cur, 0, 0);
        sctx.globalAlpha = 1.0;
    }

    async _finishSpotHeal(bounds) {
        const pad = Math.max(24, Math.ceil(this.healRadius * 3));
        const x1 = Math.max(0, Math.floor(bounds.minX - pad));
        const y1 = Math.max(0, Math.floor(bounds.minY - pad));
        const x2 = Math.min(this.imgW, Math.ceil(bounds.maxX + pad));
        const y2 = Math.min(this.imgH, Math.ceil(bounds.maxY + pad));
        const cw = x2 - x1;
        const ch = y2 - y1;
        if (cw < 4 || ch < 4) {
            this.healCtx.clearRect(0, 0, this.imgW, this.imgH);
            this.render();
            return;
        }

        const comp = this._buildCompositedCanvas(false);
        const patchC = document.createElement("canvas");
        patchC.width = cw; patchC.height = ch;
        patchC.getContext("2d").drawImage(comp, x1, y1, cw, ch, 0, 0, cw, ch);

        const maskC = document.createElement("canvas");
        maskC.width = cw; maskC.height = ch;
        maskC.getContext("2d").drawImage(this.healStrokeCanvas, x1, y1, cw, ch, 0, 0, cw, ch);

        this.healCtx.clearRect(0, 0, this.imgW, this.imgH);

        try {
            const res = await api.fetchApi("/ultimate_refiner/inpaint_studio/spot_heal", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    patch_b64: patchC.toDataURL("image/png"),
                    mask_b64: maskC.toDataURL("image/png"),
                    method: this.healMethod,
                    radius: this.healRadius,
                    feather_px: 3.0,
                }),
            });
            const data = await res.json();
            if (!data.ok || !data.healed_rgba_b64) {
                throw new Error(data.error || "Spot heal failed");
            }
            const healedImg = await loadImageFromUrl(data.healed_rgba_b64);
            const rec = this._beginUndoRect("paint");
            this.paintCtx.drawImage(healedImg, x1, y1, cw, ch);
            this._expandUndoRect(rec, (x1 + x2) * 0.5, (y1 + y2) * 0.5, Math.max(cw, ch) * 0.55);
            this._commitUndoRect(rec);
            this.render();
        } catch (err) {
            this._toast(`Spot Heal error: ${err.message}`, true);
            this.render();
        }
    }

    // -----------------------------------------------------------------------
    // Pointer, Keyboard & Wheel Events
    // -----------------------------------------------------------------------

    _attachEvents() {
        window.addEventListener("keydown", this._onKeyDown, true);
        window.addEventListener("keyup", this._onKeyUp, true);
        window.addEventListener("resize", this._onResize);
        window.addEventListener("paste", this._onPaste);
        api.addEventListener("ur_inpaint_progress", this._onWsProgress);

        const vc = this.viewCanvas;
        vc.addEventListener("contextmenu", (e) => e.preventDefault());
        vc.addEventListener("wheel", (e) => {
            e.preventDefault();
            const rect = vc.getBoundingClientRect();
            const sx = e.clientX - rect.left;
            const sy = e.clientY - rect.top;
            const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
            this._setZoom(this.zoom * factor, sx, sy);
        }, { passive: false });

        vc.addEventListener("pointerdown", (e) => this._onPointerDown(e));
        vc.addEventListener("pointermove", (e) => this._onPointerMove(e));
        vc.addEventListener("pointerup", (e) => this._onPointerUp(e));
        vc.addEventListener("pointercancel", (e) => this._onPointerUp(e));
        vc.addEventListener("dblclick", () => {
            if (this.activeTool === "lasso" && this.lassoPoints.length >= 3) {
                this._closeLassoPolygon();
            }
        });
    }

    _onPointerDown(e) {
        const rect = this.viewCanvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        const pt = this._screenToImg(sx, sy);
        this.cursorImgPos = pt;

        // Before/After split divider grab
        if (this.compareSplit && Math.abs(sx - this.compareX * this.viewW) < 12) {
            this.draggingCompare = true;
            this.viewCanvas.setPointerCapture(e.pointerId);
            return;
        }

        // Middle mouse, Space+Drag, or Pan tool
        if (e.button === 1 || this.spaceHeld || this.activeTool === "pan") {
            this.panDrag = { sx, sy, panX: this.panX, panY: this.panY };
            this.viewCanvas.setPointerCapture(e.pointerId);
            return;
        }

        // Alt-click shortcuts: Eyedropper on Paint Brush, Set Source on Clone Stamp
        if (e.altKey && (this.activeTool === "paint_brush" || this.activeTool === "eyedropper")) {
            this._pickColorAt(pt.x, pt.y);
            return;
        }
        if (this.activeTool === "eyedropper") {
            this._pickColorAt(pt.x, pt.y);
            return;
        }
        if (e.altKey && this.activeTool === "clone") {
            this.cloneSource = { x: clamp(pt.x, 0, this.imgW - 1), y: clamp(pt.y, 0, this.imgH - 1) };
            this._rebuildToolOptionsBar();
            this._toast(`Clone source set (${Math.round(this.cloneSource.x)}, ${Math.round(this.cloneSource.y)})`);
            this.render();
            return;
        }

        // Magic Wand
        if (this.activeTool === "wand") {
            const comp = this._buildCompositedCanvas(false);
            const imgData = comp.getContext("2d").getImageData(0, 0, this.imgW, this.imgH);
            const rec = this._beginUndoRect("mask");
            const bbox = floodFillMask(imgData, this.maskCtx, pt.x, pt.y, this.wandTolerance, e.altKey);
            if (bbox) {
                this._expandUndoRect(rec, bbox.x + bbox.w * 0.5, bbox.y + bbox.h * 0.5, Math.max(bbox.w, bbox.h) * 0.5 + 2);
                this._commitUndoRect(rec);
                if (this.autoFitCrop) this._recomputeAutoCropBox();
            }
            this.render();
            return;
        }

        // Lasso Mask (freehand drag OR polygonal click-click)
        if (this.activeTool === "lasso") {
            this.lassoSubtract = e.altKey || e.button === 2;
            if (this.lassoPoints.length === 0) {
                this.lassoPoints = [pt];
            } else {
                this.lassoPoints.push(pt);
            }
            this.lassoDragging = true;
            this.lassoMovedDist = 0;
            this.viewCanvas.setPointerCapture(e.pointerId);
            this.render();
            return;
        }

        // Crop & Stitch Box Tool
        if (this.activeTool === "crop_box") {
            this.autoFitCrop = false;
            this.chkAutoCrop.checked = false;
            const handle = this._hitTestCropBox(sx, sy);
            this.cropDragMode = handle || "new";
            this.cropDragStart = { pt, origBox: this.cropBox ? [...this.cropBox] : null };
            if (this.cropDragMode === "new") {
                const cx = clamp(pt.x, 0, this.imgW);
                const cy = clamp(pt.y, 0, this.imgH);
                this.cropBox = [cx, cy, cx + 1, cy + 1];
            }
            this.viewCanvas.setPointerCapture(e.pointerId);
            this.render();
            return;
        }

        // Brush-based tools (Mask, Paint, Eraser, Clone, Spot Heal, Smudge)
        const eraseMod = e.button === 2 || e.shiftKey;
        const pressure = e.pointerType === "pen" && e.pressure > 0 ? clamp(e.pressure, 0.15, 1.0) : 1.0;

        let targetLayer = "mask";
        if (this.activeTool === "paint_brush" || this.activeTool === "clone" || this.activeTool === "smudge") {
            targetLayer = "paint";
        } else if (this.activeTool === "paint_eraser") {
            targetLayer = (this.layers.candSoftErase && this.activeCandIdx >= 0) ? "cand" : "paint";
        } else if (this.activeTool === "spot_heal") {
            targetLayer = "heal_temp";
        }

        if (this.activeTool === "clone") {
            if (!this.cloneSource) {
                this._toast("Alt-click on the image first to set a Clone source point!", true);
                return;
            }
            this.cloneOffset = { dx: this.cloneSource.x - pt.x, dy: this.cloneSource.y - pt.y };
            this.cloneSnapshot = this._buildCompositedCanvas(false);
        }
        if (this.activeTool === "smudge") {
            this.smudgeStamp = null;
        }

        this.activeStroke = {
            tool: this.activeTool,
            targetLayer,
            erase: eraseMod || this.activeTool === "mask_eraser" || this.activeTool === "paint_eraser",
            lastX: pt.x,
            lastY: pt.y,
            undoRec: targetLayer !== "heal_temp" ? this._beginUndoRect(targetLayer) : null,
            bounds: { minX: pt.x, minY: pt.y, maxX: pt.x, maxY: pt.y },
        };

        this._applyStrokePoint(pt.x, pt.y, pressure);
        this.viewCanvas.setPointerCapture(e.pointerId);
        this.render();
    }

    _onPointerMove(e) {
        const rect = this.viewCanvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        const pt = this._screenToImg(sx, sy);
        this.cursorImgPos = pt;

        if (this.draggingCompare) {
            this.compareX = clamp(sx / Math.max(1, this.viewW), 0.02, 0.98);
            this.render();
            return;
        }
        if (this.panDrag) {
            this.panX = this.panDrag.panX + (sx - this.panDrag.sx);
            this.panY = this.panDrag.panY + (sy - this.panDrag.sy);
            this.render();
            return;
        }
        if (this.lassoDragging && this.activeTool === "lasso") {
            const last = this.lassoPoints[this.lassoPoints.length - 1];
            const dist = Math.hypot(pt.x - last.x, pt.y - last.y);
            if (dist >= 4 / Math.max(0.25, this.zoom)) {
                this.lassoPoints.push(pt);
                this.lassoMovedDist += dist;
                this.render();
            }
            return;
        }
        if (this.cropDragMode && this.cropBox) {
            this._updateCropBoxDrag(pt);
            this.render();
            return;
        }
        if (this.activeStroke) {
            const events = typeof e.getCoalescedEvents === "function" ? e.getCoalescedEvents() : [e];
            for (const ev of events) {
                const ex = ev.clientX - rect.left;
                const ey = ev.clientY - rect.top;
                const ept = this._screenToImg(ex, ey);
                const pressure = ev.pointerType === "pen" && ev.pressure > 0 ? clamp(ev.pressure, 0.15, 1.0) : 1.0;
                this._interpolateStrokeTo(ept.x, ept.y, pressure);
            }
            this.render();
            return;
        }

        this._updateStatusBar();
        this.render();
    }

    _onPointerUp(e) {
        if (this.draggingCompare) {
            this.draggingCompare = false;
            return;
        }
        if (this.panDrag) {
            this.panDrag = null;
            return;
        }
        if (this.lassoDragging) {
            this.lassoDragging = false;
            // If user dragged freehand > 20px, auto-close lasso on mouse-up like Krita!
            if (this.lassoMovedDist > 20 && this.lassoPoints.length >= 3) {
                this._closeLassoPolygon();
            }
            return;
        }
        if (this.cropDragMode) {
            this.cropDragMode = null;
            if (this.cropBox) {
                let [x1, y1, x2, y2] = this.cropBox;
                if (x2 < x1) [x1, x2] = [x2, x1];
                if (y2 < y1) [y1, y2] = [y2, y1];
                x1 = clamp(Math.floor(x1), 0, this.imgW - 32);
                y1 = clamp(Math.floor(y1), 0, this.imgH - 32);
                x2 = clamp(Math.ceil(x2), x1 + 32, this.imgW);
                y2 = clamp(Math.ceil(y2), y1 + 32, this.imgH);
                this.cropBox = [x1, y1, x2, y2];
            }
            this.render();
            return;
        }
        if (this.activeStroke) {
            const st = this.activeStroke;
            this.activeStroke = null;
            this.smudgeStamp = null;
            this.cloneSnapshot = null;

            if (st.tool === "spot_heal") {
                const rad = this.brushSize * 0.5;
                this._finishSpotHeal({
                    minX: st.bounds.minX - rad,
                    minY: st.bounds.minY - rad,
                    maxX: st.bounds.maxX + rad,
                    maxY: st.bounds.maxY + rad,
                });
            } else {
                this._commitUndoRect(st.undoRec);
                if (st.targetLayer === "mask" && this.autoFitCrop) {
                    this._recomputeAutoCropBox();
                }
            }
            this.render();
        }
    }

    _interpolateStrokeTo(tx, ty, pressure) {
        const st = this.activeStroke;
        if (!st) return;
        const dx = tx - st.lastX;
        const dy = ty - st.lastY;
        const dist = Math.hypot(dx, dy);
        const step = Math.max(1.5, this.brushSize * 0.16);
        if (dist < step) return;
        const steps = Math.ceil(dist / step);
        for (let i = 1; i <= steps; i++) {
            const f = i / steps;
            this._applyStrokePoint(st.lastX + dx * f, st.lastY + dy * f, pressure);
        }
        st.lastX = tx;
        st.lastY = ty;
    }

    _applyStrokePoint(x, y, pressure = 1.0) {
        const st = this.activeStroke;
        if (!st) return;
        const diam = Math.max(2, this.brushSize * (0.45 + 0.55 * pressure));
        const rad = diam * 0.5;
        st.bounds.minX = Math.min(st.bounds.minX, x);
        st.bounds.minY = Math.min(st.bounds.minY, y);
        st.bounds.maxX = Math.max(st.bounds.maxX, x);
        st.bounds.maxY = Math.max(st.bounds.maxY, y);
        this._expandUndoRect(st.undoRec, x, y, rad);

        if (st.tool === "mask_brush" || st.tool === "mask_eraser") {
            this._dabBrush(this.maskCtx, x, y, diam, this.brushHardness, 255, 255, 255, this.brushOpacity, st.erase);
        } else if (st.tool === "paint_brush") {
            const { r, g, b } = hexToRgb(this.paintColor);
            const dabAlpha = clamp(this.brushOpacity * 0.45, 0.04, 1.0);
            this._dabBrush(this.paintCtx, x, y, diam, this.brushHardness, r, g, b, dabAlpha, false);
        } else if (st.tool === "paint_eraser") {
            const ctx = this._getLayerCtx(st.targetLayer);
            this._dabBrush(ctx, x, y, diam, this.brushHardness, 255, 255, 255, this.brushOpacity, true);
        } else if (st.tool === "clone") {
            this._dabClone(x, y, diam, this.brushHardness, clamp(this.brushOpacity * 0.75, 0.08, 1.0));
        } else if (st.tool === "spot_heal") {
            this._dabBrush(this.healCtx, x, y, diam, 0.85, 192, 132, 252, 1.0, false);
        } else if (st.tool === "smudge") {
            this._dabSmudge(x, y, diam, this.smudgeStrength);
        }
    }

    _closeLassoPolygon() {
        const pts = this.lassoPoints;
        this.lassoPoints = [];
        if (pts.length < 3) return;
        const rec = this._beginUndoRect("mask");
        let minX = this.imgW, minY = this.imgH, maxX = 0, maxY = 0;
        this.maskCtx.save();
        this.maskCtx.beginPath();
        pts.forEach((p, idx) => {
            if (idx === 0) this.maskCtx.moveTo(p.x, p.y);
            else this.maskCtx.lineTo(p.x, p.y);
            if (p.x < minX) minX = p.x;
            if (p.x > maxX) maxX = p.x;
            if (p.y < minY) minY = p.y;
            if (p.y > maxY) maxY = p.y;
        });
        this.maskCtx.closePath();
        if (this.lassoSubtract) {
            this.maskCtx.globalCompositeOperation = "destination-out";
        }
        this.maskCtx.fillStyle = "rgba(255,255,255,1)";
        this.maskCtx.fill();
        this.maskCtx.restore();

        this._expandUndoRect(rec, (minX + maxX) * 0.5, (minY + maxY) * 0.5, Math.max(maxX - minX, maxY - minY) * 0.5 + 4);
        this._commitUndoRect(rec);
        if (this.autoFitCrop) this._recomputeAutoCropBox();
        this.render();
    }

    _pickColorAt(ix, iy) {
        const px = clamp(Math.floor(ix), 0, this.imgW - 1);
        const py = clamp(Math.floor(iy), 0, this.imgH - 1);
        const comp = this._buildCompositedCanvas(true);
        const d = comp.getContext("2d").getImageData(px, py, 1, 1).data;
        this.paintColor = rgbToHex(d[0], d[1], d[2]);
        savePrefs({ paintColor: this.paintColor });
        this._rebuildToolOptionsBar();
        this._toast(`Picked ${this.paintColor}`);
    }

    _hitTestCropBox(sx, sy) {
        if (!this.cropBox) return null;
        const [x1, y1, x2, y2] = this.cropBox;
        const tl = this._imgToScreen(x1, y1);
        const br = this._imgToScreen(x2, y2);
        const hit = 12;
        if (Math.hypot(sx - tl.x, sy - tl.y) <= hit) return "nw";
        if (Math.hypot(sx - br.x, sy - tl.y) <= hit) return "ne";
        if (Math.hypot(sx - tl.x, sy - br.y) <= hit) return "sw";
        if (Math.hypot(sx - br.x, sy - br.y) <= hit) return "se";
        if (sx >= tl.x && sx <= br.x && sy >= tl.y && sy <= br.y) return "move";
        return null;
    }

    _updateCropBoxDrag(pt) {
        const mode = this.cropDragMode;
        const st = this.cropDragStart;
        if (!mode || !st) return;
        const cx = clamp(pt.x, 0, this.imgW);
        const cy = clamp(pt.y, 0, this.imgH);
        if (mode === "new") {
            this.cropBox[2] = cx;
            this.cropBox[3] = cy;
        } else if (mode === "move" && st.origBox) {
            const dx = pt.x - st.pt.x;
            const dy = pt.y - st.pt.y;
            const bw = st.origBox[2] - st.origBox[0];
            const bh = st.origBox[3] - st.origBox[1];
            const nx1 = clamp(st.origBox[0] + dx, 0, this.imgW - bw);
            const ny1 = clamp(st.origBox[1] + dy, 0, this.imgH - bh);
            this.cropBox = [nx1, ny1, nx1 + bw, ny1 + bh];
        } else if (st.origBox) {
            const b = [...this.cropBox];
            if (mode.includes("w")) b[0] = cx;
            if (mode.includes("e")) b[2] = cx;
            if (mode.includes("n")) b[1] = cy;
            if (mode.includes("s")) b[3] = cy;
            this.cropBox = b;
        }
    }

    _handleKeyDown(e) {
        const tag = (e.target?.tagName || "").toUpperCase();
        const inInput = tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT";

        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
            e.preventDefault();
            e.stopPropagation();
            this.runInpaint();
            return;
        }
        if (inInput) return;

        if (e.code === "Space") {
            e.preventDefault();
            this.spaceHeld = true;
            this.viewCanvas.style.cursor = "grab";
            return;
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
            e.preventDefault();
            if (e.shiftKey) this.redo();
            else this.undo();
            return;
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
            e.preventDefault();
            this.redo();
            return;
        }
        if (e.key === "[") {
            e.preventDefault();
            this.brushSize = clamp(Math.round(this.brushSize * 0.85) - 1, 2, 300);
            this._rebuildToolOptionsBar();
            this.render();
            return;
        }
        if (e.key === "]") {
            e.preventDefault();
            this.brushSize = clamp(Math.round(this.brushSize * 1.15) + 1, 2, 300);
            this._rebuildToolOptionsBar();
            this.render();
            return;
        }
        if (e.key === "\\") {
            e.preventDefault();
            this.compareSplit = !this.compareSplit;
            this.btnCompare.classList.toggle("active", this.compareSplit);
            this.render();
            return;
        }
        if (e.key === "Tab") {
            e.preventDefault();
            this.layers.maskVisible = !this.layers.maskVisible;
            this.btnMaskVis.classList.toggle("active", this.layers.maskVisible);
            if (this.chkMaskVis) this.chkMaskVis.checked = this.layers.maskVisible;
            this.render();
            return;
        }
        if (e.key === "0") {
            e.preventDefault();
            if (e.ctrlKey || e.metaKey) this._setZoom(1.0);
            else { this._fitToViewport(); this.render(); }
            return;
        }
        if (e.key === "Enter") {
            if (this.activeTool === "lasso" && this.lassoPoints.length >= 3) {
                e.preventDefault();
                this._closeLassoPolygon();
            } else if (this.activeCandIdx >= 0) {
                e.preventDefault();
                this.acceptCandidate();
            }
            return;
        }
        if (e.key === "Escape") {
            e.preventDefault();
            if (this.lassoPoints.length > 0) {
                this.lassoPoints = [];
                this.render();
            } else if (this.activeCandIdx >= 0) {
                this.discardCandidates();
            }
            return;
        }
        if (this.candidates.length > 0 && ["1", "2", "3", "4"].includes(e.key)) {
            const idx = Number(e.key) - 1;
            if (idx < this.candidates.length) {
                e.preventDefault();
                this.selectCandidate(idx);
            }
            return;
        }

        const keyUpper = e.key.toUpperCase();
        const found = TOOLS.find((t) => t.key === keyUpper);
        if (found) {
            e.preventDefault();
            this.setTool(found.id);
        }
    }

    _handleKeyUp(e) {
        if (e.code === "Space") {
            this.spaceHeld = false;
            this.viewCanvas.style.cursor = "crosshair";
        }
    }

    async _handlePaste(e) {
        const items = e.clipboardData?.items;
        if (!items) return;
        for (const item of items) {
            if (item.type.startsWith("image/")) {
                const file = item.getAsFile();
                if (file) {
                    const url = URL.createObjectURL(file);
                    try {
                        const img = await loadImageFromUrl(url);
                        this._replaceLoadedImage(img);
                        this._toast("Loaded image from clipboard");
                    } finally {
                        URL.revokeObjectURL(url);
                    }
                }
                break;
            }
        }
    }

    _pickLocalImage() {
        const inp = document.createElement("input");
        inp.type = "file";
        inp.accept = "image/*";
        inp.onchange = async () => {
            const file = inp.files?.[0];
            if (!file) return;
            const url = URL.createObjectURL(file);
            try {
                const img = await loadImageFromUrl(url);
                this._replaceLoadedImage(img);
                this._toast(`Loaded ${file.name}`);
            } finally {
                URL.revokeObjectURL(url);
            }
        };
        inp.click();
    }

    _replaceLoadedImage(img) {
        this.imgW = img.naturalWidth || img.width;
        this.imgH = img.naturalHeight || img.height;
        for (const c of [this.origCanvas, this.baseCanvas, this.paintCanvas, this.maskCanvas, this.candCanvas, this.healStrokeCanvas]) {
            c.width = this.imgW;
            c.height = this.imgH;
        }
        this.origCtx.drawImage(img, 0, 0, this.imgW, this.imgH);
        this.baseCtx.drawImage(img, 0, 0, this.imgW, this.imgH);
        this.undoStack.length = 0;
        this.redoStack.length = 0;
        this.candidates = [];
        this.activeCandIdx = -1;
        this.cropBox = null;
        this.candBar.style.display = "none";
        this._fitToViewport();
        this.render();
    }

    // -----------------------------------------------------------------------
    // AI Inpaint Execution + Live WebSocket Progress + Candidate Picker
    // -----------------------------------------------------------------------

    async runInpaint() {
        if (this.generating) return;
        const ckpt = this.selCkpt.value;
        if (!ckpt || ckpt === "None") {
            this._toast("Select a Base Checkpoint first!", true);
            return;
        }

        // Auto-compute crop box if Auto-Fit is enabled
        if (this.autoFitCrop) this._recomputeAutoCropBox();

        // Prepare composited image (Base + Touch-Up Paint-Over!) + Mask PNG
        const compCanvas = this._buildCompositedCanvas(false);
        const imageB64 = compCanvas.toDataURL("image/png");
        const maskB64 = this.maskCanvas.toDataURL("image/png");

        this.generating = true;
        this.currentJobId = `uris_${Date.now().toString(36)}`;
        this.livePreviewImg = null;
        this.livePreviewBox = null;
        this.btnGenerate.disabled = true;
        this.progressPill.style.display = "flex";
        this.progressText.textContent = "Preparing crop & loading clean base model...";

        const payload = {
            job_id: this.currentJobId,
            image_b64: imageB64,
            mask_b64: maskB64,
            ckpt_name: ckpt,
            sampling_type: this.selSamplingType.value,
            clip_skip: this.selClipSkip.value,
            vae_name: this.selVae.value,
            loras: this.studioLoras.filter((l) => l.enabled !== false && l.name),
            positive_prompt: this.txtPos.value,
            negative_prompt: this.txtNeg.value,
            inpaint_mode: this.selInpaintMode.value,
            crop_box: (!this.autoFitCrop && this.cropBox) ? this.cropBox : null,
            context_padding: Number(this.sPad.inp.value),
            target_size: Number(this.selTargetRes.value),
            mask_grow_px: Number(this.sGrow.inp.value),
            mask_feather_px: Number(this.sFeather.inp.value),
            denoise: Number(this.rngDenoise.value),
            steps: Number(this.nSteps.inp.value),
            cfg: Number(this.nCfg.inp.value),
            sampler_name: this.selSampler.value,
            scheduler: this.selScheduler.value,
            seed: Number(this.nSeed.inp.value),
            batch_count: clamp(Number(this.nBatch.inp.value) || 1, 1, 4),
            color_match_strength: Number(this.sColor.inp.value),
        };

        try {
            const res = await api.fetchApi("/ultimate_refiner/inpaint_studio/generate", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await res.json();
            if (data.interrupted) {
                this._toast("Generation cancelled");
            } else if (!data.ok) {
                throw new Error(data.error || "Inpaint generation failed");
            } else {
                const loadedCands = [];
                for (const c of data.candidates || []) {
                    const img = await loadImageFromUrl(c.patch_rgba_b64);
                    loadedCands.push({
                        index: c.index,
                        seed: c.seed,
                        crop_box: c.crop_box,
                        work_size: c.work_size,
                        elapsed_s: c.elapsed_s,
                        img,
                    });
                }
                if (loadedCands.length > 0) {
                    this.candidates = loadedCands;
                    this.cropBox = data.crop_box || this.cropBox;
                    this.layers.candVisible = true;
                    this.layers.candOpacity = 1.0;
                    this.layers.candSoftErase = false;
                    this.selectCandidate(0);
                    this._toast(`Generated ${loadedCands.length} variation(s) in ${data.total_elapsed_s}s`);
                }
            }
        } catch (err) {
            this._toast(err.message || "Inpaint failed", true);
        } finally {
            this.generating = false;
            this.livePreviewImg = null;
            this.btnGenerate.disabled = false;
            this.progressPill.style.display = "none";
            this.render();
        }
    }

    async interruptGeneration() {
        try {
            await api.fetchApi("/ultimate_refiner/inpaint_studio/interrupt", { method: "POST" });
        } catch {}
    }

    _handleWsProgress(ev) {
        const d = ev?.detail;
        if (!d || (this.currentJobId && d.job_id && d.job_id !== this.currentJobId)) return;
        if (d.stage === "loading") {
            this.progressText.textContent = "Loading clean base model & Studio LoRAs...";
        } else if (d.stage === "sampling") {
            this.progressText.textContent = `Var ${d.variation}/${d.total_variations} · Step ${d.step}/${d.total_steps}`;
            if (d.preview_b64 && d.crop_box) {
                this.livePreviewBox = d.crop_box;
                loadImageFromUrl(d.preview_b64).then((img) => {
                    if (this.generating) {
                        this.livePreviewImg = img;
                        this.render();
                    }
                }).catch(() => {});
            }
        }
    }

    selectCandidate(idx) {
        if (idx < 0 || idx >= this.candidates.length) return;
        this.activeCandIdx = idx;
        const c = this.candidates[idx];
        const [x1, y1, x2, y2] = c.crop_box;
        this.candCtx.clearRect(0, 0, this.imgW, this.imgH);
        this.candCtx.drawImage(c.img, x1, y1, x2 - x1, y2 - y1);
        this._rebuildCandidateBar();
        this.render();
    }

    _rebuildCandidateBar() {
        const bar = this.candBar;
        bar.innerHTML = "";
        if (!this.candidates.length || this.activeCandIdx < 0) {
            bar.style.display = "none";
            return;
        }
        bar.style.display = "flex";

        const lbl = document.createElement("strong");
        lbl.style.color = "#c7d2fe";
        lbl.textContent = "Variations:";
        bar.appendChild(lbl);

        this.candidates.forEach((c, idx) => {
            const b = document.createElement("button");
            b.className = "ur-is-btn sm" + (idx === this.activeCandIdx ? " active" : "");
            b.textContent = `#${idx + 1}`;
            b.title = `Seed ${c.seed} (${c.elapsed_s}s) — Press ${idx + 1}`;
            b.onclick = () => this.selectCandidate(idx);
            bar.appendChild(b);
        });

        const cur = this.candidates[this.activeCandIdx];
        const seedSpan = document.createElement("span");
        seedSpan.style.cssText = "font-size:11px;color:#94a3b8;";
        seedSpan.textContent = `seed ${cur.seed}`;
        bar.appendChild(seedSpan);

        // Opacity slider
        const opRng = document.createElement("input");
        opRng.type = "range"; opRng.min = "0.1"; opRng.max = "1.0"; opRng.step = "0.05";
        opRng.style.width = "64px";
        opRng.title = "Candidate blend opacity";
        opRng.value = String(this.layers.candOpacity);
        opRng.oninput = () => {
            this.layers.candOpacity = Number(opRng.value);
            this.render();
        };
        bar.appendChild(opRng);

        // Soft-erase parts of candidate
        const btnErasePart = document.createElement("button");
        btnErasePart.className = "ur-is-btn sm" + (this.layers.candSoftErase ? " active" : "");
        btnErasePart.textContent = "🩹 Erase Parts";
        btnErasePart.title = "Soft-erase unwanted areas of the generated patch before accepting";
        btnErasePart.onclick = () => {
            this.layers.candSoftErase = !this.layers.candSoftErase;
            if (this.layers.candSoftErase) this.setTool("paint_eraser");
            this._rebuildCandidateBar();
        };
        bar.appendChild(btnErasePart);

        const btnAccept = document.createElement("button");
        btnAccept.className = "ur-is-btn sm success";
        btnAccept.textContent = "✓ Accept (Enter)";
        btnAccept.onclick = () => this.acceptCandidate();

        const btnDiscard = document.createElement("button");
        btnDiscard.className = "ur-is-btn sm danger";
        btnDiscard.textContent = "✕ Discard (Esc)";
        btnDiscard.onclick = () => this.discardCandidates();

        bar.append(btnAccept, btnDiscard);
    }

    acceptCandidate() {
        if (this.activeCandIdx < 0) return;
        this._pushFullUndo(["base", "paint", "mask", "cand"], () => {
            // Merge Touch-Up Layer first (since AI generated on top of it), then Candidate Layer
            if (this.layers.paintVisible) {
                this.baseCtx.save();
                this.baseCtx.globalAlpha = this.layers.paintOpacity;
                this.baseCtx.drawImage(this.paintCanvas, 0, 0);
                this.baseCtx.restore();
                this.paintCtx.clearRect(0, 0, this.imgW, this.imgH);
            }
            this.baseCtx.save();
            this.baseCtx.globalAlpha = this.layers.candOpacity;
            this.baseCtx.drawImage(this.candCanvas, 0, 0);
            this.baseCtx.restore();
            this.candCtx.clearRect(0, 0, this.imgW, this.imgH);
            if (this.autoClearMaskOnAccept) {
                this.maskCtx.clearRect(0, 0, this.imgW, this.imgH);
            }
        });
        this.candidates = [];
        this.activeCandIdx = -1;
        this.layers.candSoftErase = false;
        this.cropBox = null;
        this.candBar.style.display = "none";
        if (this.activeTool === "paint_eraser") this.setTool("mask_brush");
        this._toast("Accepted variation into Base Image — ready for next touch-up!");
        this.render();
    }

    discardCandidates() {
        this.candidates = [];
        this.activeCandIdx = -1;
        this.layers.candSoftErase = false;
        this.candCtx.clearRect(0, 0, this.imgW, this.imgH);
        this.candBar.style.display = "none";
        this.render();
    }

    // -----------------------------------------------------------------------
    // Explicit Zero-Bloat Save Actions
    // -----------------------------------------------------------------------

    async saveToComfyOutput() {
        const comp = this._buildCompositedCanvas(true);
        try {
            this.btnSaveOutput.disabled = true;
            const res = await api.fetchApi("/ultimate_refiner/inpaint_studio/save_output", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    image_b64: comp.toDataURL("image/png"),
                    filename_prefix: this.prefixInput.value || "InpaintStudio",
                    subfolder: "",
                }),
            });
            const data = await res.json();
            if (!data.ok) throw new Error(data.error || "Save failed");
            this._toast(`Saved cleanly to output/${data.filename}`);
        } catch (err) {
            this._toast(`Save error: ${err.message}`, true);
        } finally {
            this.btnSaveOutput.disabled = false;
        }
    }

    downloadPng() {
        const comp = this._buildCompositedCanvas(true);
        const a = document.createElement("a");
        const prefix = (this.prefixInput.value || "InpaintStudio").replace(/[^a-zA-Z0-9._-]+/g, "_");
        a.download = `${prefix}_${Date.now()}.png`;
        a.href = comp.toDataURL("image/png");
        a.click();
        this._toast("Downloaded full-res PNG");
    }

    async copyToClipboard() {
        try {
            const comp = this._buildCompositedCanvas(true);
            const blob = await new Promise((res) => comp.toBlob(res, "image/png"));
            await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
            this._toast("Copied composited image to clipboard");
        } catch (err) {
            this._toast("Clipboard copy blocked by browser — use Download PNG", true);
        }
    }

    // -----------------------------------------------------------------------
    // Viewport Compositing Renderer
    // -----------------------------------------------------------------------

    render() {
        const ctx = this.viewCtx;
        if (!ctx) return;
        const dpr = this.viewDpr || 1;
        ctx.save();
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        // Dark workspace background
        ctx.fillStyle = "#090d16";
        ctx.fillRect(0, 0, this.viewW, this.viewH);

        // Subtle checkerboard behind image
        const ix = this.panX;
        const iy = this.panY;
        const iw = this.imgW * this.zoom;
        const ih = this.imgH * this.zoom;

        ctx.fillStyle = "#161e2e";
        ctx.fillRect(ix, iy, iw, ih);

        ctx.imageSmoothingEnabled = this.zoom < 2.5;

        // 1. Draw current composite (Base + Touch-Up + Candidate)
        ctx.drawImage(this.baseCanvas, ix, iy, iw, ih);
        if (this.layers.paintVisible) {
            ctx.save();
            ctx.globalAlpha = this.layers.paintOpacity;
            ctx.drawImage(this.paintCanvas, ix, iy, iw, ih);
            ctx.restore();
        }
        if (this.activeCandIdx >= 0 && this.layers.candVisible) {
            ctx.save();
            ctx.globalAlpha = this.layers.candOpacity;
            ctx.drawImage(this.candCanvas, ix, iy, iw, ih);
            ctx.restore();
        }

        // Live streaming latent preview inside crop box during generation
        if (this.generating && this.livePreviewImg && this.livePreviewBox) {
            const [bx1, by1, bx2, by2] = this.livePreviewBox;
            const tl = this._imgToScreen(bx1, by1);
            ctx.save();
            ctx.globalAlpha = 0.85;
            ctx.drawImage(this.livePreviewImg, tl.x, tl.y, (bx2 - bx1) * this.zoom, (by2 - by1) * this.zoom);
            ctx.restore();
        }

        // Before / After split wipe (shows original image on the left of compareX)
        if (this.compareSplit) {
            const splitPx = this.compareX * this.viewW;
            ctx.save();
            ctx.beginPath();
            ctx.rect(0, 0, splitPx, this.viewH);
            ctx.clip();
            ctx.drawImage(this.origCanvas, ix, iy, iw, ih);
            ctx.restore();

            ctx.strokeStyle = "#facc15";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(splitPx, 0);
            ctx.lineTo(splitPx, this.viewH);
            ctx.stroke();

            ctx.fillStyle = "rgba(15,23,42,0.85)";
            ctx.fillRect(splitPx - 68, 10, 60, 20);
            ctx.fillRect(splitPx + 8, 10, 56, 20);
            ctx.fillStyle = "#facc15";
            ctx.font = "bold 11px Inter, sans-serif";
            ctx.fillText("BEFORE", splitPx - 60, 24);
            ctx.fillStyle = "#4ade80";
            ctx.fillText("AFTER", splitPx + 17, 24);
        }

        // 2. Mask Overlay Tint (crisp translucent crimson-amber)
        if (this.layers.maskVisible && !this.compareSplit) {
            if (!this._tintedMaskC || this._tintedMaskC.width !== this.imgW || this._tintedMaskC.height !== this.imgH) {
                this._tintedMaskC = this._makeLayerCanvas();
                this._tintedMaskCtx = this._tintedMaskC.getContext("2d");
            }
            const tctx = this._tintedMaskCtx;
            tctx.clearRect(0, 0, this.imgW, this.imgH);
            tctx.globalCompositeOperation = "source-over";
            tctx.drawImage(this.maskCanvas, 0, 0);
            tctx.globalCompositeOperation = "source-in";
            tctx.fillStyle = "rgba(244, 63, 94, 1.0)";
            tctx.fillRect(0, 0, this.imgW, this.imgH);
            tctx.globalCompositeOperation = "source-over";

            ctx.save();
            ctx.globalAlpha = this.layers.maskOpacity;
            ctx.drawImage(this._tintedMaskC, ix, iy, iw, ih);
            ctx.restore();
        }

        // 3. Temporary Spot-Heal Stroke Highlight
        if (this.activeStroke?.tool === "spot_heal") {
            ctx.save();
            ctx.globalAlpha = 0.55;
            ctx.drawImage(this.healStrokeCanvas, ix, iy, iw, ih);
            ctx.restore();
        }

        // Image border
        ctx.strokeStyle = "#334155";
        ctx.lineWidth = 1;
        ctx.strokeRect(ix - 0.5, iy - 0.5, iw + 1, ih + 1);

        // 4. Crop & Stitch Box Overlay
        if (this.cropBox) {
            let [x1, y1, x2, y2] = this.cropBox;
            if (x2 < x1) [x1, x2] = [x2, x1];
            if (y2 < y1) [y1, y2] = [y2, y1];
            const tl = this._imgToScreen(x1, y1);
            const br = this._imgToScreen(x2, y2);
            ctx.save();
            ctx.strokeStyle = this.autoFitCrop ? "rgba(56, 189, 248, 0.85)" : "#facc15";
            ctx.lineWidth = 1.8;
            ctx.setLineDash([6, 4]);
            ctx.strokeRect(tl.x, tl.y, br.x - tl.x, br.y - tl.y);
            ctx.setLineDash([]);

            // Corner handles when Crop Box tool is active
            if (this.activeTool === "crop_box") {
                ctx.fillStyle = "#facc15";
                for (const [hx, hy] of [[tl.x, tl.y], [br.x, tl.y], [tl.x, br.y], [br.x, br.y]]) {
                    ctx.fillRect(hx - 4, hy - 4, 8, 8);
                }
            }
            const tag = `Crop ${Math.round(x2 - x1)}×${Math.round(y2 - y1)}px${this.autoFitCrop ? " (Auto)" : ""}`;
            ctx.font = "600 11px Inter, sans-serif";
            const tw = ctx.measureText(tag).width + 10;
            ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
            ctx.fillRect(tl.x, Math.max(4, tl.y - 20), tw, 18);
            ctx.fillStyle = this.autoFitCrop ? "#38bdf8" : "#facc15";
            ctx.fillText(tag, tl.x + 5, Math.max(17, tl.y - 7));
            ctx.restore();
        }

        // 5. Active Lasso Path
        if (this.lassoPoints.length > 0) {
            ctx.save();
            ctx.beginPath();
            this.lassoPoints.forEach((p, idx) => {
                const sp = this._imgToScreen(p.x, p.y);
                if (idx === 0) ctx.moveTo(sp.x, sp.y);
                else ctx.lineTo(sp.x, sp.y);
            });
            if (this.cursorImgPos && !this.lassoDragging) {
                const cp = this._imgToScreen(this.cursorImgPos.x, this.cursorImgPos.y);
                ctx.lineTo(cp.x, cp.y);
            }
            ctx.strokeStyle = this.lassoSubtract ? "#38bdf8" : "#f43f5e";
            ctx.lineWidth = 2;
            ctx.setLineDash([5, 4]);
            ctx.stroke();
            ctx.restore();
        }

        // 6. Clone Stamp Source Crosshair
        if (this.activeTool === "clone" && this.cloneSource) {
            let sx = this.cloneSource.x;
            let sy = this.cloneSource.y;
            if (this.activeStroke?.tool === "clone" && this.cloneOffset && this.cursorImgPos) {
                sx = this.cursorImgPos.x + this.cloneOffset.dx;
                sy = this.cursorImgPos.y + this.cloneOffset.dy;
            }
            const sp = this._imgToScreen(sx, sy);
            ctx.save();
            ctx.strokeStyle = "#38bdf8";
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(sp.x - 8, sp.y); ctx.lineTo(sp.x + 8, sp.y);
            ctx.moveTo(sp.x, sp.y - 8); ctx.lineTo(sp.x, sp.y + 8);
            ctx.arc(sp.x, sp.y, 5, 0, Math.PI * 2);
            ctx.stroke();
            ctx.restore();
        }

        // 7. Dynamic Brush Ring Cursor
        if (
            this.cursorImgPos &&
            !this.spaceHeld &&
            ["mask_brush", "mask_eraser", "paint_brush", "paint_eraser", "clone", "spot_heal", "smudge"].includes(this.activeTool)
        ) {
            const cp = this._imgToScreen(this.cursorImgPos.x, this.cursorImgPos.y);
            const r = Math.max(2, this.brushSize * 0.5 * this.zoom);
            ctx.save();
            ctx.beginPath();
            ctx.arc(cp.x, cp.y, r, 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(0, 0, 0, 0.75)";
            ctx.lineWidth = 2.5;
            ctx.stroke();
            ctx.strokeStyle = this.activeTool === "spot_heal" ? "#c084fc" : this.activeTool.startsWith("mask") ? "#fb7185" : "#ffffff";
            ctx.lineWidth = 1.25;
            ctx.stroke();
            ctx.restore();
        }

        ctx.restore();
    }

    _updateStatusBar() {
        const pos = this.cursorImgPos
            ? `XY: ${Math.round(this.cursorImgPos.x)}, ${Math.round(this.cursorImgPos.y)}`
            : "XY: —";
        this.statusBar.innerHTML = `
            <span>Canvas: <strong>${this.imgW}×${this.imgH}</strong></span>
            <span>Zoom: <strong>${Math.round(this.zoom * 100)}%</strong></span>
            <span>${pos}</span>
            <span>Undo: ${this.undoStack.length} / Redo: ${this.redoStack.length}</span>
            <span style="margin-left:auto;color:#64748b;">Space+Drag: Pan · Wheel: Zoom · [ ]: Size · Ctrl+Enter: Inpaint · \\: Compare</span>
        `;
    }

    _toast(msg, isError = false) {
        if (this._toastEl) this._toastEl.remove();
        const el = document.createElement("div");
        el.className = "ur-is-toast" + (isError ? " error" : "");
        el.textContent = msg;
        this.viewportWrap.appendChild(el);
        this._toastEl = el;
        clearTimeout(this._toastTimer);
        this._toastTimer = setTimeout(() => {
            if (el.parentNode) el.style.opacity = "0";
            setTimeout(() => el.remove(), 260);
        }, isError ? 4200 : 2600);
    }

    close() {
        window.removeEventListener("keydown", this._onKeyDown, true);
        window.removeEventListener("keyup", this._onKeyUp, true);
        window.removeEventListener("resize", this._onResize);
        window.removeEventListener("paste", this._onPaste);
        api.removeEventListener("ur_inpaint_progress", this._onWsProgress);
        if (this.root && this.root.parentNode) this.root.remove();
        activeStudioInstance = null;
    }
}

let activeStudioInstance = null;

async function openInpaintStudioFromNode(node) {
    if (activeStudioInstance) {
        activeStudioInstance.close();
    }
    const imgEl = getNodeActiveImageElement(node);
    if (imgEl) {
        activeStudioInstance = new UltimateRefinerInpaintStudioModal(imgEl, { node });
        return;
    }
    const url = getNodeImageUrl(node);
    if (url) {
        try {
            const loaded = await loadImageFromUrl(url);
            activeStudioInstance = new UltimateRefinerInpaintStudioModal(loaded, { node });
            return;
        } catch (err) {
            alert(`Ultimate Refiner Inpaint Studio: Could not load node image (${err.message}).`);
            return;
        }
    }
    alert("Ultimate Refiner Inpaint Studio: Run this node first so it has an image to edit.");
}

window.__urOpenInpaintStudio = openInpaintStudioFromNode;

function injectStudioMenuOption(node, options) {
    try {
        const hasImg = Boolean(getNodeActiveImageElement(node) || getNodeImageUrl(node));
        if (!hasImg || !Array.isArray(options)) return;
        if (options.some((o) => o && typeof o.content === "string" && o.content.includes("Inpaint Studio"))) {
            return;
        }
        const insertIdx = options.findIndex(
            (o) => o && typeof o.content === "string" && o.content.toLowerCase().includes("maskeditor")
        );
        const menuItem = {
            content: "🎨 Open in Inpaint Studio (Ultimate Refiner)",
            callback: () => {
                openInpaintStudioFromNode(node);
            },
        };
        if (insertIdx >= 0) {
            options.splice(insertIdx + 1, 0, menuItem);
        } else {
            options.push(null, menuItem);
        }
    } catch {}
}

// ---------------------------------------------------------------------------
// Register Right-Click Context Menu Extension on ALL ComfyUI Image Nodes
// ---------------------------------------------------------------------------

app.registerExtension({
    name: "UltimateRefiner.InpaintStudio",

    async beforeRegisterNodeDef(nodeType) {
        const origGetExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (_, options) {
            const res = origGetExtraMenuOptions ? origGetExtraMenuOptions.apply(this, arguments) : undefined;
            injectStudioMenuOption(this, options);
            return res;
        };
    },

    nodeCreated(node) {
        if (typeof node.getExtraMenuOptions === "function" && !node._urInpaintMenuPatched) {
            const orig = node.getExtraMenuOptions;
            node.getExtraMenuOptions = function (_, options) {
                const res = orig.apply(this, arguments);
                injectStudioMenuOption(this, options);
                return res;
            };
            node._urInpaintMenuPatched = true;
        }
    },
});
