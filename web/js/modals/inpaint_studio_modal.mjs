import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import {
    attachSam3ConceptAutocomplete,
    fetchSam3LoraTags,
    openSam3ConceptPickerPopover,
    toggleConceptInPrompt,
} from "../smart_detailer_ui.js";

/**
 * Ultimate Refiner — Lightweight Krita-Style Inpaint & Touch-Up Studio (`web/js/inpaint_studio_ui.js`)
 *
 * Zero-node-clutter, zero-folder-bloat interactive inpainting & touch-up overlay:
 * - Right-click ANY image node in ComfyUI -> "Open in Inpaint Studio (Ultimate Refiner)"
 * - Krita AI-style Style Presets (auto-prepends quality/style tags + negative prompt while keeping
 *   your local fix prompt clean instead of copying the whole scene prompt).
 * - Independent searchable LoRA Autocomplete stack (zero upstream concept-LoRA bleed).
 * - True step-based Inpaint Strength (e.g. 35% of 24 steps runs 8 actual steps, not 24!).
 * - Automatic Smart Region Resolution (matches native pixel density instead of blowing up tiny eyes to 1024x1024).
 * - Auto-hides mask overlay during live previews & candidate review so you see results cleanly.
 * - Photopea/Krita-style Right-Click Brush HUD Wheel for instant brush size, hardness, opacity & tool switching.
 * - All trial variations stay strictly in memory until you click "Save to Output" or "Download PNG".
 */

const LS_STUDIO_SETTINGS_KEY = "UltimateRefiner.InpaintStudio.Prefs.v2";

const BUILTIN_STYLES = [
    {
        id: "noobai_e621",
        name: "NoobAI / e621 (Quality + Clean Neg)",
        prefix: "masterpiece, best quality, newest, safe",
        suffix: "",
        negative: "worst quality, bad quality, blurry, watermark, text, extra fingers, bad anatomy",
        builtin: true,
    },
    {
        id: "3wolf_vpred",
        name: "3wolf / Furry V-Pred",
        prefix: "masterpiece, best quality, newest, safe, fluffy, sharp focus",
        suffix: "",
        negative: "worst quality, bad quality, blurry, flat shading, watermark, text, bad anatomy",
        builtin: true,
    },
    {
        id: "illustrious_anime",
        name: "Illustrious / Anime",
        prefix: "masterpiece, best quality, newest, absurdres",
        suffix: "",
        negative: "worst quality, low quality, bad anatomy, bad hands, blurry, watermark",
        builtin: true,
    },
    {
        id: "photoreal",
        name: "Photoreal / Natural",
        prefix: "high resolution, sharp focus, natural lighting, realistic texture",
        suffix: "",
        negative: "blurry, plastic, oversaturated, artifacts, watermark, text",
        builtin: true,
    },
    {
        id: "none",
        name: "None (Raw Prompt Only)",
        prefix: "",
        suffix: "",
        negative: "",
        builtin: true,
    },
];

const TOOLS = [
    { id: "mask_brush", label: "Mask Brush", key: "M", icon: "🖌", group: "mask", tip: "Mask Brush (M) — Paint AI inpaint mask. Hold Shift to erase; Right-Click for Brush Wheel." },
    { id: "mask_eraser", label: "Mask Eraser", key: "E", icon: "⌫", group: "mask", tip: "Mask Eraser (E) — Erase from AI inpaint mask." },
    { id: "marquee", label: "Rect / Ellipse Select", key: "Q", icon: "▭", group: "select", tip: "Marquee Select (Q) — Drag Rectangle or Ellipse selection into mask (Shift = Square/Circle, Alt = Subtract)." },
    { id: "lasso", label: "Freehand Lasso", key: "L", icon: "〰", group: "select", tip: "Freehand Lasso (L) — Click-drag freehand contour selection (Alt = Subtract)." },
    { id: "poly_lasso", label: "Polygonal Select", key: "P", icon: "⬠", group: "select", tip: "Polygonal Lasso (P) — Click straight-line vertices (Backspace = Undo point, Double-click/Enter/Start Pin = Fill, Alt = Subtract)." },
    { id: "magnetic_lasso", label: "Magnetic Select", key: "A", icon: "🧲", group: "select", tip: "Magnetic Lasso (A) — Auto-snaps to object edges as you trace! Click to pin corners, Backspace to undo pin, Double-click/Enter/Start Pin to fill." },
    { id: "wand", label: "Magic Wand", key: "W", icon: "🪄", group: "select", tip: "Magic Wand (W) — Click to select similar color region into mask (Alt = Subtract)." },
    { id: "smart_mask", label: "Smart Mask (SAM 3.1)", key: "G", icon: "✨", group: "select", tip: "AI Smart Mask (G) — Type a concept, click a quick pill, or click/drag-box on canvas for pixel-accurate SAM 3.1 + Furry LoRA masks (Alt = Subtract)." },
    { id: "paint_brush", label: "Paint Brush", key: "B", icon: "✏", group: "paint", tip: "Paint Brush (B) — Overpaint color/shape hints on Touch-Up Layer. Hold Alt to pick color." },
    { id: "paint_eraser", label: "Touch-Up Eraser", key: "R", icon: "🩹", group: "paint", tip: "Eraser (R) — Erase from Touch-Up Layer (or Candidate Layer when Soft-Erase Candidate is on)." },
    { id: "eyedropper", label: "Eyedropper", key: "I", icon: "💧", group: "paint", tip: "Eyedropper (I) — Pick color from image (also Alt-click while painting)." },
    { id: "clone", label: "Clone Stamp", key: "S", icon: "⧉", group: "retouch", tip: "Clone Stamp (S) — Alt-click to set source anchor, then paint cloned pixels onto Touch-Up Layer." },
    { id: "spot_heal", label: "Spot Heal", key: "J", icon: "✦", group: "retouch", tip: "Spot Healing Brush (J) — Instant zero-VRAM OpenCV blemish & artifact removal." },
    { id: "smudge", label: "Smudge / Blend", key: "U", icon: "💨", group: "retouch", tip: "Smudge / Blend (U) — Smoothly smear & blend transitions on Touch-Up Layer." },
    { id: "crop_box", label: "Crop & Stitch Box", key: "C", icon: "⬚", group: "view", tip: "Crop & Stitch Box (C) — Drag or resize the AI generation region manually (use Clear All / Ctrl+D to remove)." },
    { id: "pan", label: "Pan / Hand", key: "H", icon: "✋", group: "view", tip: "Pan Canvas (H) — Drag to pan (or hold Space with any tool; wheel to zoom)." },
];

const HUD_QUICK_TOOLS = ["mask_brush", "mask_eraser", "smart_mask", "lasso", "magnetic_lasso", "paint_brush", "clone", "spot_heal"];
const HUD_QUICK_SIZES = [8, 16, 28, 48, 80, 130, 220];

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
    return { r: (num >> 16) & 255, g: (num >> 8) & 255, b: num & 255 };
}

function rgbToHex(r, g, b) {
    const h = (n) => clamp(Math.round(n), 0, 255).toString(16).padStart(2, "0");
    return `#${h(r)}${h(g)}${h(b)}`;
}

function mergeTagSegments(...segments) {
    const out = [];
    const seen = new Set();
    for (const seg of segments) {
        const raw = String(seg || "").trim();
        if (!raw) continue;
        for (const part of raw.split(",")) {
            const clean = part.trim();
            if (!clean) continue;
            const key = clean.toLowerCase();
            if (!seen.has(key)) {
                seen.add(key);
                out.push(clean);
            }
        }
    }
    return out.join(", ");
}

function computeAutoWorkDims(cw, ch, targetMode) {
    const align = 64;
    const mode = String(targetMode || "auto").toLowerCase();
    const nativeLong = Math.max(cw, ch);
    let targetAligned;
    if (mode === "auto") {
        const desired = clamp(nativeLong * 1.25, 640, 1024);
        targetAligned = clamp(Math.round(desired / align) * align, 640, 1024);
    } else if (mode === "native") {
        const desired = clamp(nativeLong, 256, 1280);
        targetAligned = Math.max(align * 4, Math.round(desired / align) * align);
    } else {
        const fixed = Number(mode) || 1024;
        targetAligned = Math.max(align * 4, Math.round(fixed / align) * align);
    }
    const aspect = Math.max(cw, ch) / Math.max(1, Math.min(cw, ch));
    if (aspect <= 1.08) {
        return [targetAligned, targetAligned];
    }
    const scale = targetAligned / Math.max(cw, ch);
    return [
        Math.max(align * 4, Math.round((cw * scale) / align) * align),
        Math.max(align * 4, Math.round((ch * scale) / align) * align),
    ];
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
        if (Number.isFinite(steps) && steps >= 8 && steps <= 60) out.steps = Math.min(32, Math.max(16, Math.round(steps)));
    }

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
// Searchable Autocomplete LoRA Input Widget (Matching Pack Autocomplete UX)
// ---------------------------------------------------------------------------

function createSearchableLoraInput(availableLoras, initialValue, onSelect) {
    const wrap = document.createElement("div");
    wrap.className = "ur-is-ac-wrap";

    const inp = document.createElement("input");
    inp.type = "text";
    inp.className = "ur-is-input ur-is-ac-input";
    inp.placeholder = "Type to search LoRAs...";
    inp.value = initialValue || "";
    inp.spellcheck = false;
    inp.autocomplete = "off";

    const drop = document.createElement("div");
    drop.className = "ur-is-ac-drop";
    drop.style.display = "none";

    let filtered = [];
    let hiIdx = 0;

    const closeDrop = () => {
        drop.style.display = "none";
        if (drop.parentNode === document.body) {
            drop.remove();
        }
    };

    const pickItem = (name) => {
        inp.value = name;
        closeDrop();
        onSelect(name);
    };

    const positionDrop = () => {
        const rect = inp.getBoundingClientRect();
        const spaceBelow = window.innerHeight - rect.bottom - 10;
        const dropH = Math.min(240, Math.max(90, spaceBelow));
        drop.style.position = "fixed";
        drop.style.left = `${Math.max(8, rect.left)}px`;
        drop.style.width = `${Math.max(220, rect.width)}px`;
        drop.style.maxHeight = `${dropH}px`;
        if (spaceBelow < 120 && rect.top > 160) {
            drop.style.top = "auto";
            drop.style.bottom = `${window.innerHeight - rect.top + 4}px`;
            drop.style.maxHeight = `${Math.min(240, rect.top - 14)}px`;
        } else {
            drop.style.bottom = "auto";
            drop.style.top = `${rect.bottom + 4}px`;
        }
    };

    const renderDrop = () => {
        const q = inp.value.trim().toLowerCase();
        const parts = q ? q.split(/\s+/).filter(Boolean) : [];
        const scored = [];
        for (const item of availableLoras) {
            const low = item.toLowerCase();
            if (parts.length && !parts.every((p) => low.includes(p))) continue;
            const base = low.split(/[\\/]/).pop() || low;
            let score = 0;
            if (!q) score = 0;
            else if (base.startsWith(q)) score = 3;
            else if (base.includes(q)) score = 2;
            else score = 1;
            scored.push({ item, score });
        }
        scored.sort((a, b) => b.score - a.score || a.item.localeCompare(b.item));
        filtered = scored.slice(0, 35).map((s) => s.item);
        hiIdx = clamp(hiIdx, 0, Math.max(0, filtered.length - 1));

        drop.innerHTML = "";
        if (!filtered.length) {
            const empty = document.createElement("div");
            empty.className = "ur-is-ac-empty";
            empty.textContent = "No matching LoRAs";
            drop.appendChild(empty);
        } else {
            filtered.forEach((name, i) => {
                const row = document.createElement("div");
                row.className = "ur-is-ac-item" + (i === hiIdx ? " active" : "");
                const slash = Math.max(name.lastIndexOf("/"), name.lastIndexOf("\\"));
                if (slash >= 0) {
                    const folder = name.slice(0, slash + 1);
                    const file = name.slice(slash + 1);
                    const dirSpan = document.createElement("span");
                    dirSpan.className = "ur-is-ac-dir";
                    dirSpan.textContent = folder;
                    const fileSpan = document.createElement("span");
                    fileSpan.className = "ur-is-ac-file";
                    fileSpan.textContent = file;
                    row.append(dirSpan, fileSpan);
                } else {
                    const fileSpan = document.createElement("span");
                    fileSpan.className = "ur-is-ac-file";
                    fileSpan.textContent = name;
                    row.appendChild(fileSpan);
                }
                row.onmousedown = (e) => {
                    e.preventDefault();
                    pickItem(name);
                };
                row.onmouseenter = () => {
                    hiIdx = i;
                    for (let j = 0; j < drop.children.length; j++) {
                        drop.children[j].classList.toggle("active", j === hiIdx);
                    }
                };
                drop.appendChild(row);
            });
        }
        if (drop.parentNode !== document.body) {
            document.body.appendChild(drop);
        }
        positionDrop();
        drop.style.display = "block";
    };

    inp.addEventListener("focus", () => {
        inp.select();
        hiIdx = 0;
        renderDrop();
    });
    inp.addEventListener("input", () => {
        hiIdx = 0;
        renderDrop();
    });
    inp.addEventListener("blur", () => {
        setTimeout(closeDrop, 150);
    });
    inp.addEventListener("keydown", (e) => {
        if (drop.style.display === "none") return;
        if (e.key === "ArrowDown") {
            e.preventDefault();
            hiIdx = (hiIdx + 1) % Math.max(1, filtered.length);
            renderDrop();
        } else if (e.key === "ArrowUp") {
            e.preventDefault();
            hiIdx = (hiIdx - 1 + Math.max(1, filtered.length)) % Math.max(1, filtered.length);
            renderDrop();
        } else if ((e.key === "Enter" || e.key === "Tab") && filtered.length > 0) {
            e.preventDefault();
            e.stopPropagation();
            pickItem(filtered[hiIdx] || filtered[0]);
        } else if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            closeDrop();
        }
    });

    wrap.append(inp);
    return { wrap, inp, closeDrop };
}

// ---------------------------------------------------------------------------
// Stylesheet Injection (Single Idempotent Style Tag)
// ---------------------------------------------------------------------------

function injectStudioStyles() {
    const existing = document.getElementById("ur-inpaint-studio-styles");
    if (existing) existing.remove();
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
    border-radius: 6px; padding: 6px 12px; font-size: 12px; font-weight: 600;
    cursor: pointer; display: inline-flex; align-items: center; justify-content: center; gap: 5px;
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
.ur-is-btn.sm { padding: 4px 10px; font-size: 11.5px; }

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
    background: rgba(15, 23, 42, 0.96); border: 1px solid #4f46e5;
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

/* Photopea / Krita Style Right-Click Brush Wheel HUD */
.ur-is-brush-hud {
    position: absolute; z-index: 35; width: 268px;
    background: rgba(15, 23, 42, 0.96); border: 1px solid #6366f1;
    border-radius: 12px; padding: 10px 12px;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.68);
    backdrop-filter: blur(10px);
    display: flex; flex-direction: column; gap: 8px; font-size: 11.5px;
}
.ur-is-hud-preview {
    height: 62px; background: #090d16; border: 1px solid #1e293b; border-radius: 8px;
    display: flex; align-items: center; justify-content: center; position: relative;
    overflow: hidden;
}
.ur-is-hud-pills {
    display: flex; flex-wrap: wrap; gap: 4px; justify-content: center;
}
.ur-is-hud-pill {
    padding: 3px 6px; border-radius: 5px; font-size: 10.5px; font-weight: 600;
    background: #1e293b; color: #cbd5e1; border: 1px solid #334155; cursor: pointer;
}
.ur-is-hud-pill:hover { background: #334155; color: #fff; }
.ur-is-hud-pill.active { background: #4f46e5; border-color: #818cf8; color: #fff; }

/* Shortcuts Help Popover & Drag-Drop Overlay */
.ur-is-help-modal {
    position: absolute; top: 54px; right: 16px; z-index: 45; width: 340px;
    max-height: calc(100% - 80px); overflow-y: auto;
    background: rgba(15, 23, 42, 0.98); border: 1px solid #6366f1;
    border-radius: 10px; padding: 14px 16px;
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.72);
    font-size: 12px; color: #e2e8f0;
}
.ur-is-help-modal h4 {
    margin: 0 0 10px 0; font-size: 13px; color: #c7d2fe;
    display: flex; justify-content: space-between; align-items: center;
}
.ur-is-help-grid {
    display: grid; grid-template-columns: auto 1fr; gap: 6px 12px; align-items: center;
}
.ur-is-kbd {
    background: #1e293b; border: 1px solid #475569; border-radius: 4px;
    padding: 2px 6px; font-size: 11px; font-weight: 700; color: #e0e7ff;
    text-align: center; white-space: nowrap;
}
.ur-is-viewport-wrap.drag-over::after {
    content: "Drop image here to open in Inpaint Studio";
    position: absolute; inset: 14px; z-index: 40;
    border: 2.5px dashed #818cf8; border-radius: 12px;
    background: rgba(15, 23, 42, 0.82); color: #e0e7ff;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; font-weight: 700; pointer-events: none;
}

/* Searchable Autocomplete LoRA Dropdown (Fixed Portal so never clipped by scroll!) */
.ur-is-ac-wrap { position: relative; flex: 1; min-width: 0; }
.ur-is-ac-input { font-size: 11.5px !important; padding: 6px 8px !important; }
.ur-is-ac-drop {
    position: fixed; max-height: 240px; overflow-y: auto; z-index: 10200;
    background: #0f172a; border: 1px solid #6366f1; border-radius: 7px;
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.78);
}
.ur-is-ac-item {
    padding: 7px 10px; font-size: 11.5px; cursor: pointer;
    display: flex; flex-wrap: wrap; gap: 3px; border-bottom: 1px solid #1e293b;
    word-break: break-all;
}
.ur-is-ac-item.active, .ur-is-ac-item:hover { background: #312e81; color: #fff; }
.ur-is-ac-dir { color: #94a3b8; font-size: 10.5px; }
.ur-is-ac-file { color: #e2e8f0; font-weight: 600; }
.ur-is-ac-empty { padding: 10px; font-size: 11.5px; color: #64748b; text-align: center; }

.ur-is-right {
    width: 416px; min-width: 376px; max-width: 450px;
    background: #111827; border-left: 1px solid #1f2937;
    display: flex; flex-direction: column; overflow: hidden;
}
.ur-is-right-scroll {
    flex: 1; min-height: 0; overflow-y: auto; padding: 14px;
    display: flex; flex-direction: column; gap: 14px;
}
.ur-is-card {
    background: #0f172a; border: 1px solid #1e293b; border-radius: 10px;
    padding: 13px 14px; display: flex; flex-direction: column; gap: 10px;
}
.ur-is-card-title {
    font-size: 11.5px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.05em; color: #94a3b8;
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
}
.ur-is-field { display: flex; flex-direction: column; gap: 5px; font-size: 12px; }
.ur-is-field label { color: #94a3b8; display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.ur-is-row { display: flex; gap: 8px; align-items: center; }
.ur-is-row > * { flex: 1; min-width: 0; }
.ur-is-input, .ur-is-select, .ur-is-textarea {
    width: 100%; background: #1e293b; color: #f1f5f9;
    border: 1px solid #334155; border-radius: 6px;
    padding: 7px 9px; font-size: 12px; font-family: inherit;
    user-select: text; -webkit-user-select: text;
}
.ur-is-textarea { min-height: 62px; resize: vertical; line-height: 1.4; }
.ur-is-input:focus, .ur-is-select:focus, .ur-is-textarea:focus {
    outline: none; border-color: #6366f1;
}
.ur-is-layer-row {
    display: flex; align-items: center; gap: 8px; padding: 7px 10px;
    border-radius: 7px; background: #162033; border: 1px solid #1e293b;
    font-size: 12px;
}
.ur-is-lora-row {
    background: #162033; border: 1px solid #263449; border-radius: 7px;
    padding: 9px 10px; display: flex; flex-direction: column; gap: 7px;
}
.ur-is-style-editor {
    background: #141e30; border: 1px solid #2a3a54; border-radius: 8px;
    padding: 12px; display: flex; flex-direction: column; gap: 10px;
}
.ur-is-gen-footer {
    padding: 12px 14px; border-top: 1px solid #1f2937; background: #0f172a;
    display: flex; flex-direction: column; gap: 8px;
}
.ur-is-gen-btn {
    width: 100%; padding: 11px 16px; font-size: 13.5px; font-weight: 700;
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
// Fast Sobel Edge-Gradient Map & Magnetic Lasso Contour Snapper
// ---------------------------------------------------------------------------

function buildSobelEdgeMap(imgData) {
    const W = imgData.width;
    const H = imgData.height;
    const d = imgData.data;
    const luma = new Float32Array(W * H);
    for (let i = 0, p = 0; p < W * H; p++, i += 4) {
        luma[p] = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    }
    const edge = new Float32Array(W * H);
    for (let y = 1; y < H - 1; y++) {
        const ym = (y - 1) * W;
        const yc = y * W;
        const yp = (y + 1) * W;
        for (let x = 1; x < W - 1; x++) {
            const gx =
                -luma[ym + x - 1] + luma[ym + x + 1]
                - 2 * luma[yc + x - 1] + 2 * luma[yc + x + 1]
                - luma[yp + x - 1] + luma[yp + x + 1];
            const gy =
                -luma[ym + x - 1] - 2 * luma[ym + x] - luma[ym + x + 1]
                + luma[yp + x - 1] + 2 * luma[yp + x] + luma[yp + x + 1];
            edge[yc + x] = Math.hypot(gx, gy);
        }
    }
    return { width: W, height: H, data: edge };
}

function snapPointToEdge(edgeMap, x, y, radius, minContrast = 28) {
    if (!edgeMap) return { x, y, snapped: false };
    const { width: W, height: H, data } = edgeMap;
    const cx = clamp(Math.round(x), 1, W - 2);
    const cy = clamp(Math.round(y), 1, H - 2);
    const r = Math.max(3, Math.min(36, Math.round(radius)));
    let bestScore = minContrast;
    let bestX = x;
    let bestY = y;
    let snapped = false;

    const y0 = Math.max(1, cy - r);
    const y1 = Math.min(H - 2, cy + r);
    const x0 = Math.max(1, cx - r);
    const x1 = Math.min(W - 2, cx + r);
    const rSq = r * r;

    for (let py = y0; py <= y1; py++) {
        const dy = py - cy;
        const row = py * W;
        for (let px = x0; px <= x1; px++) {
            const dx = px - cx;
            const dSq = dx * dx + dy * dy;
            if (dSq > rSq) continue;
            const mag = data[row + px];
            if (mag < minContrast) continue;
            // Prefer strong edges close to cursor
            const distWeight = 1.0 - 0.55 * (Math.sqrt(dSq) / (r + 0.5));
            const score = mag * distWeight;
            if (score > bestScore) {
                bestScore = score;
                bestX = px;
                bestY = py;
                snapped = true;
            }
        }
    }
    return { x: bestX, y: bestY, snapped };
}

function traceMagneticSegment(edgeMap, p0, p1, radius, minContrast = 24) {
    const dist = Math.hypot(p1.x - p0.x, p1.y - p0.y);
    if (!edgeMap || dist < 6) return [p1];
    const steps = Math.max(2, Math.min(28, Math.ceil(dist / 4)));
    const pts = [];
    const perpX = -(p1.y - p0.y) / dist;
    const perpY = (p1.x - p0.x) / dist;
    const searchR = Math.max(3, Math.min(24, Math.round(radius * 0.75)));
    const { width: W, height: H, data } = edgeMap;

    for (let i = 1; i < steps; i++) {
        const t = i / steps;
        const bx = p0.x + (p1.x - p0.x) * t;
        const by = p0.y + (p1.y - p0.y) * t;
        // Scan perpendicular to segment for strongest local edge ridge
        let bestScore = minContrast;
        let sx = bx;
        let sy = by;
        for (let off = -searchR; off <= searchR; off++) {
            const px = Math.round(bx + perpX * off);
            const py = Math.round(by + perpY * off);
            if (px < 1 || py < 1 || px >= W - 1 || py >= H - 1) continue;
            const mag = data[py * W + px];
            if (mag < minContrast) continue;
            const score = mag * (1.0 - 0.5 * (Math.abs(off) / (searchR + 0.5)));
            if (score > bestScore) {
                bestScore = score;
                sx = px;
                sy = py;
            }
        }
        pts.push({ x: sx, y: sy });
    }
    pts.push(p1);
    return pts;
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
        this._maskVisBeforePreview = null;

        // Krita AI-style Style Presets (built-in + user custom styles)
        this.customStyles = Array.isArray(this.prefs.customStyles) ? JSON.parse(JSON.stringify(this.prefs.customStyles)) : [];
        const defaultStyleId = this.graphHints.sampling_type?.startsWith("V-Pred") ? "3wolf_vpred" : "noobai_e621";
        this.activeStyleId = this.prefs.activeStyleId || defaultStyleId;
        this.styleEditorOpen = false;

        // Tool state
        this.activeTool = "mask_brush";
        this.brushSize = Number(this.prefs.brushSize) || 44;
        this.brushHardness = this.prefs.brushHardness !== undefined ? Number(this.prefs.brushHardness) : 0.70;
        this.brushOpacity = this.prefs.brushOpacity !== undefined ? Number(this.prefs.brushOpacity) : 1.0;
        this.paintColor = this.prefs.paintColor || "#f4d0b5";
        this.wandTolerance = 26;
        this.healRadius = 8;
        this.healMethod = "telea";
        this.smudgeStrength = 0.65;

        // Clone stamp state
        this.cloneSource = null;
        this.cloneOffset = null;
        this.cloneSnapshot = null;

        // Lasso, Polygonal, Magnetic & Marquee selection state
        this.lassoPoints = [];
        this.lassoDragging = false;
        this.lassoSubtract = false;
        this.marqueeShape = "rect"; // "rect" | "ellipse"
        this.marqueeDrag = null; // { x0, y0, x1, y1, subtract, square }
        this.smartMaskPrompt = this.prefs.smartMaskPrompt || "face";
        this.smartMaskOp = this.prefs.smartMaskOp || "add"; // "replace" | "add" | "subtract"
        this.smartMaskConf = this.prefs.smartMaskConf !== undefined ? Number(this.prefs.smartMaskConf) : 0.38;
        this.smartMaskModel = this.prefs.smartMaskModel || "";
        this.smartMaskLora = this.prefs.smartMaskLora || "";
        this.smartMaskLoraStrength = this.prefs.smartMaskLoraStrength !== undefined ? Number(this.prefs.smartMaskLoraStrength) : 0.75;
        this.smartMaskRunning = false;
        this.smartMaskDrag = null; // { x0, y0, x1, y1, subtract }
        this.magneticRadius = 14;
        this.magneticContrast = 28;
        this.magneticEdgeMap = null;
        this.magneticPins = []; // indices into lassoPoints for visual pin markers
        this.magneticLiveSegment = [];

        // Crop & Stitch box state
        this.autoFitCrop = true;
        this.cropBox = null;
        this.cropDragMode = null;
        this.cropDragStart = null;

        // View transform
        this.zoom = 1.0;
        this.panX = 0;
        this.panY = 0;
        this.spaceHeld = false;
        this.compareSplit = false;
        this.compareX = 0.5;
        this.draggingCompare = false;
        this.cursorImgPos = null;
        this.brushHudEl = null;
        this.helpModalEl = null;
        this.hasUnsavedEdits = false;

        // Dirty-rect undo/redo stack (count + byte-budgeted for 4K safety)
        this.undoStack = [];
        this.redoStack = [];
        this.maxUndo = 35;
        this.maxUndoBytes = 160 * 1024 * 1024;
        this._undoBytes = 0;
        this.activeStroke = null;
        this.smudgeStamp = null;

        // Render coalescing, dirty mask tint cache, pooled scratch canvases & WS preview race guard
        this._renderRaf = 0;
        this._maskTintDirty = true;
        this._wsPreviewSeq = 0;
        this._scratchC1 = null;
        this._scratchCtx1 = null;
        this._scratchC2 = null;
        this._scratchCtx2 = null;

        // AI Generation & Candidate state
        this.generating = false;
        this.currentJobId = "";
        this.livePreviewImg = null;
        this.livePreviewBox = null;
        this.candidates = [];
        this.activeCandIdx = -1;
        this.previewingBase = false;
        this.autoClearMaskOnAccept = true;

        // Studio independent LoRA stack (persisted in localStorage, NEVER inherited from graph)
        this.studioLoras = Array.isArray(this.prefs.studioLoras) ? JSON.parse(JSON.stringify(this.prefs.studioLoras)) : [];

        // Bound listeners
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

    _getAllStyles() {
        return [...BUILTIN_STYLES, ...this.customStyles];
    }

    _getActiveStyle() {
        const all = this._getAllStyles();
        return all.find((s) => s.id === this.activeStyleId) || BUILTIN_STYLES[0];
    }

    // -----------------------------------------------------------------------
    // DOM Construction
    // -----------------------------------------------------------------------

    _buildDOM() {
        this.root = document.createElement("div");
        this.root.className = "ur-is-backdrop";
        this.root.setAttribute("role", "dialog");
        this.root.setAttribute("aria-modal", "true");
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
            this._setMaskVisible(!this.layers.maskVisible);
        });
        this.btnClearAll = mkBtn("✕ Clear Mask / Box", "sm", "Clear all masks, active selections, and Crop Box (Ctrl+D)", () => {
            this.clearAllSelectionsAndBox();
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
        this.btnLoadFile = mkBtn("📂 Load", "", "Load a local image (or Drag & Drop / Ctrl+V paste)", () => this._pickLocalImage());
        this.btnHelp = mkBtn("?", "sm", "Keyboard Shortcuts & Quick Tips (?)", () => this._toggleHelpModal());
        this.btnClose = mkBtn("✕ Close", "danger", "Close Inpaint Studio", () => this.requestClose());

        topbar.append(
            this.btnUndo, this.btnRedo, sep1,
            this.btnFit, this.btnZoom100, this.btnCompare, this.btnMaskVis, this.btnClearAll,
            spacer,
            this.prefixInput, this.btnSaveOutput, this.btnDownload, this.btnCopyClip, this.btnLoadFile, this.btnHelp, this.btnClose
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

        this.progressPill = document.createElement("div");
        this.progressPill.className = "ur-is-progress-pill";
        this.progressPill.style.display = "none";
        this.progressText = document.createElement("span");
        this.btnCancelGen = mkBtn("Stop", "danger sm", "Interrupt generation", () => this.interruptGeneration());
        this.progressPill.append(this.progressText, this.btnCancelGen);
        this.viewportWrap.appendChild(this.progressPill);

        this.candBar = document.createElement("div");
        this.candBar.className = "ur-is-candbar";
        this.candBar.style.display = "none";
        this.viewportWrap.appendChild(this.candBar);

        center.appendChild(this.viewportWrap);
        main.appendChild(center);

        // 3. Right Dockable Panel
        const right = document.createElement("div");
        right.className = "ur-is-right";
        const scroll = document.createElement("div");
        scroll.className = "ur-is-right-scroll";

        scroll.appendChild(this._buildLayersCard());
        scroll.appendChild(this._buildModelLoraCard());
        scroll.appendChild(this._buildStyleAndPromptCard());
        scroll.appendChild(this._buildInpaintSettingsCard());
        right.appendChild(scroll);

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

        this.statusBar = document.createElement("div");
        this.statusBar.className = "ur-is-statusbar";
        const mkStat = (prefix) => {
            const sp = document.createElement("span");
            if (prefix) sp.append(document.createTextNode(prefix));
            const st = document.createElement("strong");
            sp.appendChild(st);
            return { sp, st };
        };
        const stCanvas = mkStat("Canvas: ");
        const stZoom = mkStat("Zoom: ");
        const stPos = document.createElement("span");
        const stUndo = document.createElement("span");
        const stHint = document.createElement("span");
        stHint.style.cssText = "margin-left:auto;color:#64748b;";
        stHint.textContent = "Right-Click: Brush Wheel · Ctrl+D: Clear All · Space+Drag: Pan · [ ]: Size · Tab: Mask · Ctrl+Enter: Inpaint";
        this.statusBar.append(stCanvas.sp, stZoom.sp, stPos, stUndo, stHint);
        this._statusRefs = { canvas: stCanvas.st, zoom: stZoom.st, pos: stPos, undo: stUndo };
        this.root.appendChild(this.statusBar);

        this._rebuildToolOptionsBar();
        this._updateStrengthLabel();
        this._updateStatusBar();
        document.body.appendChild(this.root);
        this.root.focus();
    }

    _setMaskVisible(vis) {
        this.layers.maskVisible = !!vis;
        this.btnMaskVis.classList.toggle("active", this.layers.maskVisible);
        if (this.chkMaskVis) this.chkMaskVis.checked = this.layers.maskVisible;
        this.render();
    }

    _buildLayersCard() {
        const card = document.createElement("div");
        card.className = "ur-is-card";
        card.innerHTML = `<div class="ur-is-card-title"><span>Layers</span><span style="font-weight:500;color:#64748b;">${this.imgW}×${this.imgH}</span></div>`;

        const maskRow = document.createElement("div");
        maskRow.className = "ur-is-layer-row";
        this.chkMaskVis = document.createElement("input");
        this.chkMaskVis.type = "checkbox";
        this.chkMaskVis.checked = true;
        this.chkMaskVis.onchange = () => this._setMaskVisible(this.chkMaskVis.checked);
        const maskLbl = document.createElement("span");
        maskLbl.style.flex = "1";
        maskLbl.textContent = "Inpaint Mask";
        const btnClearMask = document.createElement("button");
        btnClearMask.className = "ur-is-btn sm";
        btnClearMask.textContent = "Clear";
        btnClearMask.onclick = () => this.clearMask();
        maskRow.append(this.chkMaskVis, maskLbl, btnClearMask);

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
        title.innerHTML = `<span>Base Model</span><span style="color:#4ade80;font-size:10px;">Clean Pre-LoRA Cache</span>`;
        card.appendChild(title);

        const ckField = document.createElement("div");
        ckField.className = "ur-is-field";
        ckField.innerHTML = `<label><span>Base Checkpoint</span></label>`;
        this.selCkpt = document.createElement("select");
        this.selCkpt.className = "ur-is-select";
        this.selCkpt.onchange = () => savePrefs({ ckpt_name: this.selCkpt.value });
        ckField.appendChild(this.selCkpt);
        card.appendChild(ckField);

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

        const vaeField = document.createElement("div");
        vaeField.className = "ur-is-field";
        vaeField.innerHTML = `<label><span>VAE</span></label>`;
        this.selVae = document.createElement("select");
        this.selVae.className = "ur-is-select";
        this.selVae.onchange = () => savePrefs({ vae_name: this.selVae.value });
        vaeField.appendChild(this.selVae);
        card.appendChild(vaeField);

        // Optional temporary one-off Extra LoRAs (completely separate from saved Style LoRAs!)
        const loraHdr = document.createElement("div");
        loraHdr.className = "ur-is-row";
        loraHdr.style.marginTop = "4px";
        const loraLbl = document.createElement("span");
        loraLbl.style.cssText = "font-size:11.5px;font-weight:700;color:#cbd5e1;";
        loraLbl.textContent = "Extra LoRAs (One-Off)";
        const btnAddLora = document.createElement("button");
        btnAddLora.className = "ur-is-btn sm";
        btnAddLora.style.flex = "0 0 auto";
        btnAddLora.textContent = "+ Add Extra LoRA";
        btnAddLora.title = "Add a temporary LoRA for this session (never overwrites your Style presets)";
        btnAddLora.onclick = () => {
            this.studioLoras.push({ name: "", strength_model: 0.85, strength_clip: 0.85, enabled: true });
            savePrefs({ studioLoras: this.studioLoras });
            this._renderStudioLoras(true);
        };
        loraHdr.append(loraLbl, btnAddLora);
        card.appendChild(loraHdr);

        this.loraListEl = document.createElement("div");
        this.loraListEl.style.cssText = "display:flex;flex-direction:column;gap:8px;";
        card.appendChild(this.loraListEl);

        return card;
    }

    _buildStyleAndPromptCard() {
        const card = document.createElement("div");
        card.className = "ur-is-card";

        const title = document.createElement("div");
        title.className = "ur-is-card-title";
        const span = document.createElement("span");
        span.textContent = "Style & Local Inpaint Prompt";
        const btnEditStyle = document.createElement("button");
        btnEditStyle.className = "ur-is-btn sm";
        btnEditStyle.textContent = "⚙ Edit Style";
        btnEditStyle.onclick = () => {
            this.styleEditorOpen = !this.styleEditorOpen;
            this.styleEditorWrap.style.display = this.styleEditorOpen ? "flex" : "none";
            btnEditStyle.classList.toggle("active", this.styleEditorOpen);
        };
        title.append(span, btnEditStyle);
        card.appendChild(title);

        // Style selector dropdown (Krita AI-style quality/negative + bundled Style LoRAs!)
        const styleField = document.createElement("div");
        styleField.className = "ur-is-field";
        this.selStyle = document.createElement("select");
        this.selStyle.className = "ur-is-select";
        this.selStyle.onchange = () => {
            this.activeStyleId = this.selStyle.value;
            savePrefs({ activeStyleId: this.activeStyleId });
            this._saveStylesToServer();
            this._applySelectedStyle(true);
        };
        styleField.appendChild(this.selStyle);
        card.appendChild(styleField);

        this.styleSummaryEl = document.createElement("div");
        this.styleSummaryEl.style.cssText = "font-size:11px;color:#94a3b8;line-height:1.45;display:flex;flex-direction:column;gap:3px;";
        card.appendChild(this.styleSummaryEl);

        // Collapsible Style Editor (Krita AI-style: Style LoRAs at fixed weights + Prefix/Suffix/Negative)
        this.styleEditorWrap = document.createElement("div");
        this.styleEditorWrap.className = "ur-is-style-editor";
        this.styleEditorWrap.style.display = "none";

        // Dedicated Style LoRAs section directly inside the Style Config!
        const stLoraHdr = document.createElement("div");
        stLoraHdr.className = "ur-is-row";
        const stLoraLbl = document.createElement("span");
        stLoraLbl.style.cssText = "font-size:11.5px;font-weight:700;color:#c7d2fe;";
        stLoraLbl.textContent = "Style LoRAs (Saved with Style)";
        const btnAddStyleLora = document.createElement("button");
        btnAddStyleLora.className = "ur-is-btn sm primary";
        btnAddStyleLora.style.flex = "0 0 auto";
        btnAddStyleLora.textContent = "+ Add Style LoRA";
        btnAddStyleLora.onclick = () => {
            const list = this._getEditableStyleLoras();
            list.push({ name: "", strength_model: 0.85, strength_clip: 0.85, enabled: true });
            this._persistStyleLorasChange();
            this._renderStyleLorasEditor(true);
        };
        stLoraHdr.append(stLoraLbl, btnAddStyleLora);
        this.styleEditorWrap.appendChild(stLoraHdr);

        this.styleLorasListEl = document.createElement("div");
        this.styleLorasListEl.style.cssText = "display:flex;flex-direction:column;gap:8px;";
        this.styleEditorWrap.appendChild(this.styleLorasListEl);

        const mkSField = (lbl, ph) => {
            const f = document.createElement("div"); f.className = "ur-is-field";
            const l = document.createElement("label");
            const s = document.createElement("span"); s.textContent = lbl;
            l.appendChild(s);
            const inp = document.createElement("textarea");
            inp.className = "ur-is-textarea";
            inp.style.minHeight = "48px";
            inp.placeholder = ph;
            inp.dataset.urOwnNode = "1";
            try {
                if (window.__urTagAutocomplete?.attach) {
                    window.__urTagAutocomplete.attach(inp, null, true);
                }
            } catch {}
            f.append(l, inp);
            return { f, inp };
        };

        this.stPref = mkSField("Style Prefix (auto-prepended tags)", "masterpiece, best quality, newest, safe, my_style_tag");
        this.stSuff = mkSField("Style Suffix (auto-appended tags)", "");
        this.stNeg = mkSField("Style Negative (merged automatically)", "worst quality, bad quality, blurry...");

        const onStyleEdit = () => {
            const cur = this._getActiveStyle();
            if (!cur.builtin) {
                cur.prefix = this.stPref.inp.value;
                cur.suffix = this.stSuff.inp.value;
                cur.negative = this.stNeg.inp.value;
                savePrefs({ customStyles: this.customStyles });
                this._saveStylesToServerDebounced();
            } else {
                this._styleOverrides = {
                    prefix: this.stPref.inp.value,
                    suffix: this.stSuff.inp.value,
                    negative: this.stNeg.inp.value,
                    loras: this._styleOverrides?.loras || [],
                };
            }
            this._updateStyleSummary();
        };
        this.stPref.inp.oninput = onStyleEdit;
        this.stSuff.inp.oninput = onStyleEdit;
        this.stNeg.inp.oninput = onStyleEdit;

        const stActRow = document.createElement("div");
        stActRow.className = "ur-is-row";
        stActRow.style.flexWrap = "wrap";
        stActRow.style.paddingTop = "4px";

        const btnSaveStyle = document.createElement("button");
        btnSaveStyle.className = "ur-is-btn sm primary";
        btnSaveStyle.textContent = "+ Save As Custom Style";
        btnSaveStyle.title = "Save these Style LoRAs and tags as a reusable custom Style preset";
        btnSaveStyle.onclick = () => {
            const name = prompt("Name for custom Inpaint Style (e.g. Hydra Style):", "My Style");
            if (!name || !name.trim()) return;
            const id = `custom_${Date.now().toString(36)}`;
            const styleLorasCopy = JSON.parse(
                JSON.stringify(this._getEditableStyleLoras().filter((l) => l.name && l.name.trim()))
            );
            this.customStyles.push({
                id,
                name: name.trim(),
                prefix: this.stPref.inp.value.trim(),
                suffix: this.stSuff.inp.value.trim(),
                negative: this.stNeg.inp.value.trim(),
                loras: styleLorasCopy,
                builtin: false,
            });
            this.activeStyleId = id;
            this._styleOverrides = null;
            savePrefs({ customStyles: this.customStyles, activeStyleId: id });
            this._saveStylesToServer();
            this._populateStyleDropdown();
            this._toast(`Saved style "${name.trim()}" (${styleLorasCopy.length} Style LoRA${styleLorasCopy.length === 1 ? "" : "s"}) to user_data/`);
        };

        this.btnDelStyle = document.createElement("button");
        this.btnDelStyle.className = "ur-is-btn sm danger";
        this.btnDelStyle.style.flex = "0 0 auto";
        this.btnDelStyle.textContent = "Delete Style";
        this.btnDelStyle.onclick = () => {
            const idx = this.customStyles.findIndex((s) => s.id === this.activeStyleId);
            if (idx < 0) return;
            const removed = this.customStyles.splice(idx, 1)[0];
            this.activeStyleId = BUILTIN_STYLES[0].id;
            savePrefs({ customStyles: this.customStyles, activeStyleId: this.activeStyleId });
            this._saveStylesToServer();
            this._populateStyleDropdown();
            this._toast(`Deleted style "${removed.name}"`);
        };
        stActRow.append(btnSaveStyle, this.btnDelStyle);
        this.styleEditorWrap.append(this.stPref.f, this.stSuff.f, this.stNeg.f, stActRow);
        card.appendChild(this.styleEditorWrap);

        // Local Fix Prompt (starts CLEAN — never polluted by full scene prompt unless clicked!)
        const posField = document.createElement("div");
        posField.className = "ur-is-field";
        const posLbl = document.createElement("label");
        posLbl.innerHTML = `<span>What to fix/draw here (Style auto-prepends)</span>`;
        const btnPull = document.createElement("button");
        btnPull.className = "ur-is-btn sm";
        btnPull.style.padding = "1px 6px";
        btnPull.textContent = "Pull Graph";
        btnPull.title = "Optionally copy the main graph prompt";
        btnPull.onclick = () => {
            const h = harvestGraphSettings();
            if (h.positive) this.txtPos.value = h.positive;
            if (h.negative) this.txtNeg.value = h.negative;
            this._toast("Pulled prompts from graph");
        };
        posLbl.appendChild(btnPull);
        this.txtPos = document.createElement("textarea");
        this.txtPos.className = "ur-is-textarea";
        this.txtPos.placeholder = "Describe ONLY the fix (e.g. detailed amber eye, glossy iris, clean fur)... or leave blank to blend paint-over";
        this.txtPos.value = this.prefs.local_positive || "";
        this.txtPos.dataset.urOwnNode = "1";
        this.txtPos.onchange = () => savePrefs({ local_positive: this.txtPos.value });
        posField.append(posLbl, this.txtPos);

        const negField = document.createElement("div");
        negField.className = "ur-is-field";
        negField.innerHTML = `<label><span>Extra Negative (optional — Style negative already included)</span></label>`;
        this.txtNeg = document.createElement("textarea");
        this.txtNeg.className = "ur-is-textarea";
        this.txtNeg.style.minHeight = "38px";
        this.txtNeg.placeholder = "Optional extra negative tags for this fix...";
        this.txtNeg.value = this.prefs.local_negative || "";
        this.txtNeg.dataset.urOwnNode = "1";
        this.txtNeg.onchange = () => savePrefs({ local_negative: this.txtNeg.value });
        negField.appendChild(this.txtNeg);

        try {
            if (window.__urTagAutocomplete?.attach) {
                window.__urTagAutocomplete.attach(this.txtPos, null, true);
                window.__urTagAutocomplete.attach(this.txtNeg, null, true);
            }
        } catch {}

        card.append(posField, negField);
        this._populateStyleDropdown();
        return card;
    }

    _populateStyleDropdown() {
        this.selStyle.innerHTML = "";
        for (const st of this._getAllStyles()) {
            const o = document.createElement("option");
            o.value = st.id;
            o.textContent = st.builtin ? st.name : `★ ${st.name}`;
            if (st.id === this.activeStyleId) o.selected = true;
            this.selStyle.appendChild(o);
        }
        this._syncStyleEditorFields();
    }

    _getEditableStyleLoras() {
        const st = this._getActiveStyle();
        if (!st.builtin) {
            if (!Array.isArray(st.loras)) st.loras = [];
            return st.loras;
        }
        if (!this._styleOverrides) {
            this._styleOverrides = {
                prefix: st.prefix || "",
                suffix: st.suffix || "",
                negative: st.negative || "",
                loras: [],
            };
        }
        if (!Array.isArray(this._styleOverrides.loras)) this._styleOverrides.loras = [];
        return this._styleOverrides.loras;
    }

    _persistStyleLorasChange() {
        const st = this._getActiveStyle();
        if (!st.builtin) {
            savePrefs({ customStyles: this.customStyles });
            this._saveStylesToServerDebounced();
        }
        this._updateStyleSummary();
    }

    _saveStylesToServerDebounced() {
        clearTimeout(this._styleSaveTimer);
        this._styleSaveTimer = setTimeout(() => this._saveStylesToServer(), 350);
    }

    async _saveStylesToServer() {
        try {
            await api.fetchApi("/ultimate_refiner/inpaint_studio/styles", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    styles: this.customStyles,
                    active_style_id: this.activeStyleId,
                }),
            });
        } catch {}
    }

    async _syncStylesFromServer() {
        try {
            const res = await api.fetchApi("/ultimate_refiner/inpaint_studio/styles");
            const data = await res.json();
            const serverStyles = Array.isArray(data?.styles) ? data.styles : [];
            if (serverStyles.length > 0) {
                // Merge server styles (source of truth across privacy browsers) + any local-only styles
                const byId = new Map();
                for (const s of serverStyles) byId.set(s.id, s);
                let migratedLocal = false;
                for (const ls of this.customStyles) {
                    if (ls?.id && !byId.has(ls.id)) {
                        byId.set(ls.id, ls);
                        migratedLocal = true;
                    }
                }
                this.customStyles = Array.from(byId.values());
                if (data.active_style_id && this._getAllStyles().some((s) => s.id === data.active_style_id)) {
                    this.activeStyleId = data.active_style_id;
                }
                savePrefs({ customStyles: this.customStyles, activeStyleId: this.activeStyleId });
                this._populateStyleDropdown();
                if (migratedLocal) this._saveStylesToServer();
            } else if (this.customStyles.length > 0) {
                // First-time migration of existing localStorage custom styles to user_data/
                this._saveStylesToServer();
            }
        } catch {}
    }

    _closeHelpModal() {
        if (this.helpModalEl) {
            this.helpModalEl.remove();
            this.helpModalEl = null;
        }
        if (this.btnHelp) this.btnHelp.classList.remove("active");
    }

    _toggleHelpModal() {
        if (this.helpModalEl) {
            this._closeHelpModal();
            return;
        }
        this._closeBrushHud();
        const modal = document.createElement("div");
        modal.className = "ur-is-help-modal";
        modal.addEventListener("pointerdown", (e) => e.stopPropagation());
        const shortcuts = [
            ["Right-Click", "Photopea Brush Wheel HUD (Size / Hardness / Tools)"],
            ["Ctrl + Enter", "Run AI Inpaint Region"],
            ["1 / 2 / 3 / 4", "Switch between generated variations"],
            ["0 or `", "Compare against Base (hide inpaint) while reviewing"],
            ["Enter / Esc", "Accept variation / Discard or cancel selection"],
            ["Ctrl + D", "Clear all masks, selections & Crop Box"],
            ["Tab", "Toggle Mask tint overlay"],
            ["\\", "Before / After split wipe compare"],
            ["[ / ]", "Decrease / Increase brush size"],
            ["Space + Drag", "Pan canvas (Mouse Wheel to zoom)"],
            ["Ctrl + Z / Y", "Undo / Redo (dirty-rect memory safe)"],
            ["M / E", "Mask Brush / Mask Eraser (Shift = quick erase)"],
            ["Q / L / P / A / W", "Marquee / Freehand / Polygon / Magnetic / Wand"],
            ["B / R / I", "Paint Brush / Eraser / Eyedropper (Alt-click)"],
            ["S / J / U / C", "Clone Stamp / Spot Heal / Smudge / Crop Box"],
        ];
        modal.innerHTML = `
            <h4><span>⌨ Inpaint Studio Shortcuts</span><button class="ur-is-btn sm" id="ur-is-help-close">✕</button></h4>
            <div class="ur-is-help-grid">
                ${shortcuts.map(([k, desc]) => `<span class="ur-is-kbd">${k}</span><span>${desc}</span>`).join("")}
            </div>
        `;
        modal.querySelector("#ur-is-help-close").onclick = () => this._closeHelpModal();
        this.root.appendChild(modal);
        this.helpModalEl = modal;
        if (this.btnHelp) this.btnHelp.classList.add("active");
    }

    _applySelectedStyle(showToast = false) {
        const st = this._getActiveStyle();
        this._syncStyleEditorFields();
        if (showToast) {
            const nLoras = Array.isArray(st.loras) ? st.loras.filter((l) => l.enabled !== false && l.name).length : 0;
            this._toast(`Selected style "${st.name}"${nLoras ? ` (${nLoras} Style LoRA${nLoras === 1 ? "" : "s"})` : ""}`);
        }
    }

    _syncStyleEditorFields() {
        const st = this._getActiveStyle();
        this._styleOverrides = null;
        this.stPref.inp.value = st.prefix || "";
        this.stSuff.inp.value = st.suffix || "";
        this.stNeg.inp.value = st.negative || "";
        this.btnDelStyle.style.display = st.builtin ? "none" : "inline-flex";
        this._renderStyleLorasEditor(false);
        this._updateStyleSummary();
    }

    _getEffectiveStyleStrings() {
        const st = this._getActiveStyle();
        return {
            prefix: this._styleOverrides ? this._styleOverrides.prefix : (st.prefix || ""),
            suffix: this._styleOverrides ? this._styleOverrides.suffix : (st.suffix || ""),
            negative: this._styleOverrides ? this._styleOverrides.negative : (st.negative || ""),
        };
    }

    _getEffectiveStyleLoras() {
        const st = this._getActiveStyle();
        const raw = this._styleOverrides ? (this._styleOverrides.loras || []) : (Array.isArray(st.loras) ? st.loras : []);
        return raw.filter((l) => l.enabled !== false && l.name && l.name.trim());
    }

    _updateStyleSummary() {
        const { prefix, negative } = this._getEffectiveStyleStrings();
        const activeStyleLoras = this._getEffectiveStyleLoras();
        this.styleSummaryEl.textContent = "";
        if (activeStyleLoras.length > 0) {
            const names = activeStyleLoras
                .map((l) => `${String(l.name).split(/[\\/]/).pop()} (${Number(l.strength_model).toFixed(2)})`)
                .join(", ");
            const row = document.createElement("div");
            const lbl = document.createElement("span");
            lbl.style.cssText = "color:#4ade80;font-weight:600;";
            lbl.textContent = "Style LoRAs: ";
            row.append(lbl, document.createTextNode(names));
            this.styleSummaryEl.appendChild(row);
        }
        if (prefix) {
            const pShort = prefix.length > 56 ? prefix.slice(0, 56) + "…" : prefix;
            const row = document.createElement("div");
            const lbl = document.createElement("span");
            lbl.style.cssText = "color:#a5b4fc;font-weight:600;";
            lbl.textContent = "Prepend: ";
            row.append(lbl, document.createTextNode(pShort));
            this.styleSummaryEl.appendChild(row);
        } else if (!negative && !activeStyleLoras.length) {
            const row = document.createElement("div");
            row.textContent = "Raw prompt mode (no auto-prepended tags or Style LoRAs).";
            this.styleSummaryEl.appendChild(row);
        }
    }

    _renderLoraRowList(container, loraArray, emptyText, onMutate, focusLast = false) {
        if (!container) return;
        container.innerHTML = "";
        const available = this.catalog?.loras || [];

        if (!loraArray.length) {
            const empty = document.createElement("div");
            empty.style.cssText = "font-size:11px;color:#64748b;padding:2px 0;line-height:1.35;";
            empty.textContent = emptyText;
            container.appendChild(empty);
            return;
        }

        let lastInput = null;
        loraArray.forEach((entry, idx) => {
            const row = document.createElement("div");
            row.className = "ur-is-lora-row";

            const top = document.createElement("div");
            top.className = "ur-is-row";

            const chk = document.createElement("input");
            chk.type = "checkbox";
            chk.style.flex = "0 0 auto";
            chk.checked = entry.enabled !== false;
            chk.onchange = () => { entry.enabled = chk.checked; onMutate(); };

            const ac = createSearchableLoraInput(available, entry.name, (pickedName) => {
                entry.name = pickedName;
                onMutate();
            });
            lastInput = ac.inp;

            const btnDel = document.createElement("button");
            btnDel.className = "ur-is-btn sm danger";
            btnDel.style.flex = "0 0 auto";
            btnDel.textContent = "×";
            btnDel.title = "Remove LoRA";
            btnDel.onclick = () => {
                loraArray.splice(idx, 1);
                onMutate();
                this._renderLoraRowList(container, loraArray, emptyText, onMutate, false);
            };

            top.append(chk, ac.wrap, btnDel);

            const bot = document.createElement("div");
            bot.className = "ur-is-row";
            bot.style.fontSize = "11.5px";
            const lblM = document.createElement("span");
            lblM.style.cssText = "flex:0 0 auto;color:#94a3b8;";
            lblM.textContent = "Weight";

            const rng = document.createElement("input");
            rng.type = "range"; rng.min = "-1.0"; rng.max = "2.0"; rng.step = "0.05";
            rng.style.accentColor = "#6366f1";
            rng.value = String(entry.strength_model ?? 0.85);

            const num = document.createElement("input");
            num.type = "number"; num.className = "ur-is-input";
            num.style.cssText = "flex:0 0 64px;padding:3px 6px;font-size:11.5px;text-align:right;";
            num.min = "-2.0"; num.max = "2.5"; num.step = "0.05";
            num.value = Number(entry.strength_model ?? 0.85).toFixed(2);

            rng.oninput = () => {
                const v = Number(rng.value);
                entry.strength_model = v;
                entry.strength_clip = v;
                num.value = v.toFixed(2);
                onMutate();
            };
            num.onchange = () => {
                const v = clamp(Number(num.value) || 0, -2.0, 2.5);
                entry.strength_model = v;
                entry.strength_clip = v;
                rng.value = String(clamp(v, -1.0, 2.0));
                num.value = v.toFixed(2);
                onMutate();
            };

            bot.append(lblM, rng, num);
            row.append(top, bot);
            container.appendChild(row);
        });

        if (focusLast && lastInput) {
            requestAnimationFrame(() => lastInput.focus());
        }
    }

    _renderStyleLorasEditor(focusLast = false) {
        const list = this._getEditableStyleLoras();
        const st = this._getActiveStyle();
        const emptyMsg = st.builtin
            ? "No Style LoRAs yet. Click '+ Add Style LoRA' and save as a Custom Style to lock your personal style LoRA & weight."
            : "No Style LoRAs in this style yet. Click '+ Add Style LoRA' to always load your base style LoRA at a set weight.";
        this._renderLoraRowList(
            this.styleLorasListEl,
            list,
            emptyMsg,
            () => this._persistStyleLorasChange(),
            focusLast
        );
    }

    _buildInpaintSettingsCard() {
        const card = document.createElement("div");
        card.className = "ur-is-card";
        card.innerHTML = `<div class="ur-is-card-title"><span>Krita-Style Inpaint Engine</span><span style="color:#38bdf8;font-size:10px;">Step-Based</span></div>`;

        // Step-based Strength slider + live step readout
        const denField = document.createElement("div");
        denField.className = "ur-is-field";
        const denLbl = document.createElement("label");
        this.denValEl = document.createElement("strong");
        this.denValEl.style.color = "#c7d2fe";
        denLbl.innerHTML = `<span>Strength (Step-Based)</span>`;
        denLbl.appendChild(this.denValEl);

        this.rngDenoise = document.createElement("input");
        this.rngDenoise.type = "range"; this.rngDenoise.min = "0.10"; this.rngDenoise.max = "1.00"; this.rngDenoise.step = "0.02";
        this.rngDenoise.value = String(this.prefs.denoise ?? 0.60);
        this.rngDenoise.oninput = () => {
            this._updateStrengthLabel();
            savePrefs({ denoise: Number(this.rngDenoise.value) });
        };

        const denPresets = document.createElement("div");
        denPresets.className = "ur-is-row";
        for (const [lbl, val] of [["Clean 35%", 0.35], ["Paint 60%", 0.60], ["Heavy 80%", 0.80], ["Full 100%", 1.0]]) {
            const b = document.createElement("button");
            b.className = "ur-is-btn sm";
            b.style.justifyContent = "center";
            b.textContent = lbl;
            b.onclick = () => {
                this.rngDenoise.value = String(val);
                this._updateStrengthLabel();
                savePrefs({ denoise: val });
            };
            denPresets.appendChild(b);
        }
        denField.append(denLbl, this.rngDenoise, denPresets);
        card.appendChild(denField);

        // Initial Content Fill Mode + Inpaint Mode
        const modeRow = document.createElement("div");
        modeRow.className = "ur-is-row";

        const fillField = document.createElement("div");
        fillField.className = "ur-is-field";
        fillField.innerHTML = `<label><span>Masked Content</span></label>`;
        this.selFillMode = document.createElement("select");
        this.selFillMode.className = "ur-is-select";
        for (const [val, txt] of [
            ["keep", "Keep Paint-Over (Refine)"],
            ["fill", "Context Fill (Remove/Replace)"],
        ]) {
            const o = document.createElement("option");
            o.value = val; o.textContent = txt;
            if (val === (this.prefs.fill_mode || "keep")) o.selected = true;
            this.selFillMode.appendChild(o);
        }
        this.selFillMode.onchange = () => savePrefs({ fill_mode: this.selFillMode.value });
        fillField.appendChild(this.selFillMode);

        const modeField = document.createElement("div");
        modeField.className = "ur-is-field";
        modeField.innerHTML = `<label><span>Inpaint Blending</span></label>`;
        this.selInpaintMode = document.createElement("select");
        this.selInpaintMode.className = "ur-is-select";
        modeField.appendChild(this.selInpaintMode);

        modeRow.append(fillField, modeField);
        card.appendChild(modeRow);

        // Auto-Fit Crop Box + Smart Region Resolution selector (Default: Auto Smart Match!)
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
        autoLbl.append(this.chkAutoCrop, document.createTextNode("Auto Region Box"));

        this.selTargetRes = document.createElement("select");
        this.selTargetRes.className = "ur-is-select";
        const savedRes = String(this.prefs.target_size || "auto");
        for (const [val, txt] of [
            ["auto", "Res: Auto (Smart Match)"],
            ["native", "Res: Native 1:1"],
            ["512", "Res: Force 512px"],
            ["768", "Res: Force 768px"],
            ["896", "Res: Force 896px"],
            ["1024", "Res: Force 1024px"],
            ["1152", "Res: Force 1152px"],
        ]) {
            const opt = document.createElement("option");
            opt.value = val;
            opt.textContent = txt;
            if (val === savedRes) opt.selected = true;
            this.selTargetRes.appendChild(opt);
        }
        this.selTargetRes.onchange = () => {
            savePrefs({ target_size: this.selTargetRes.value });
            if (this.autoFitCrop) this._recomputeAutoCropBox();
            this.render();
        };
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
        this.sColor = mkSlider("Color Lock", 0.0, 0.8, 0.05, this.prefs.color_match_strength ?? 0.0, "", (val) => {
            savePrefs({ color_match_strength: val });
        });
        rowPad.append(this.sPad.el, this.sColor.el);
        card.appendChild(rowPad);

        const rowMask = document.createElement("div");
        rowMask.className = "ur-is-row";
        this.sGrow = mkSlider("Mask Grow", -16, 32, 1, this.prefs.mask_grow_px ?? 2, "px", (val) => savePrefs({ mask_grow_px: val }));
        this.sFeather = mkSlider("Outward Feather", 0, 48, 1, this.prefs.mask_feather_px ?? 10, "px", (val) => savePrefs({ mask_feather_px: val }));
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

        // Base Steps, CFG, Variations, Seed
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
        this.nSteps = mkNum("Base Steps", this.graphHints.steps || this.prefs.steps || 24, 6, 60, 1);
        this.nSteps.inp.oninput = () => {
            this._updateStrengthLabel();
            savePrefs({ steps: Number(this.nSteps.inp.value) });
        };
        this.nCfg = mkNum("CFG", this.graphHints.cfg || this.prefs.cfg || 5.5, 1, 20, 0.5);
        this.nBatch = mkNum("Vars", this.prefs.batch_count || 2, 1, 4, 1);
        this.nSeed = mkNum("Seed (-1)", -1, -1, 2147483647, 1);
        rowNum.append(this.nSteps.el, this.nCfg.el, this.nBatch.el, this.nSeed.el);
        card.appendChild(rowNum);

        return card;
    }

    _updateStrengthLabel() {
        if (!this.denValEl || !this.rngDenoise || !this.nSteps) return;
        const strength = Number(this.rngDenoise.value);
        const baseSteps = Math.max(1, Number(this.nSteps.inp.value) || 24);
        const actualSteps = strength >= 0.999 ? baseSteps : Math.max(1, Math.round(baseSteps * strength));
        this.denValEl.textContent = `${Math.round(strength * 100)}% (${actualSteps}/${baseSteps} steps)`;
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

        if (this.activeTool === "smart_mask") {
            const tagInfo = this._getActiveSam3TagInfo();
            const inp = document.createElement("input");
            inp.type = "text";
            inp.className = "ur-is-input";
            inp.style.width = "165px";
            inp.style.padding = "3px 7px";
            inp.placeholder = tagInfo?.has_embedded_tags
                ? `Search ${tagInfo.concepts.length} LoRA tags...`
                : "wings, muzzle, paw, horns...";
            inp.value = this.smartMaskPrompt;
            inp.oninput = () => {
                this.smartMaskPrompt = inp.value;
                savePrefs({ smartMaskPrompt: this.smartMaskPrompt });
            };
            inp.onkeydown = (ev) => {
                ev.stopPropagation();
                if (ev.key === "Enter") {
                    ev.preventDefault();
                    this._runSmartMask({ mode: "text", prompt: inp.value });
                }
            };
            attachSam3ConceptAutocomplete(
                inp,
                () => this._getActiveSam3TagInfo(),
                (nextVal) => {
                    this.smartMaskPrompt = nextVal;
                    savePrefs({ smartMaskPrompt: nextVal });
                }
            );
            bar.appendChild(inp);

            const btnRun = document.createElement("button");
            btnRun.className = "ur-is-btn sm primary";
            btnRun.textContent = this.smartMaskRunning ? "⏳ Masking…" : "✨ Mask";
            btnRun.disabled = this.smartMaskRunning;
            btnRun.onclick = () => this._runSmartMask({ mode: "text", prompt: inp.value });
            bar.appendChild(btnRun);

            const DEFAULT_QUICK_PILLS = [
                { label: "Face", prompt: "anthro face, face" },
                { label: "Eyes", prompt: "eye" },
                { label: "Muzzle", prompt: "muzzle, snout, beak" },
                { label: "Paw", prompt: "paw, hand" },
                { label: "Foot", prompt: "foot, hoof" },
                { label: "Wings", prompt: "wings" },
                { label: "Horns", prompt: "horns, antlers" },
                { label: "Tail", prompt: "tail" },
            ];
            const activePills =
                tagInfo?.has_embedded_tags && Array.isArray(tagInfo.quick_pills) && tagInfo.quick_pills.length
                    ? tagInfo.quick_pills.slice(0, 8)
                    : DEFAULT_QUICK_PILLS;

            for (const item of activePills) {
                const label = String(item.label || item.prompt || "").trim();
                const q = String(item.prompt || item.label || "").trim();
                if (!q) continue;
                const pill = document.createElement("button");
                pill.className = "ur-is-btn sm";
                pill.style.padding = "2px 6px";
                pill.style.fontSize = "11px";
                pill.textContent = label;
                pill.title = `Run SAM 3.1 Smart Mask for "${q}" (Shift-click to add/toggle in prompt)`;
                pill.disabled = this.smartMaskRunning;
                pill.onclick = (ev) => {
                    if (ev.shiftKey) {
                        const firstTok = q.split(",")[0].trim();
                        const nextVal = toggleConceptInPrompt(this.smartMaskPrompt, firstTok, false);
                        this.smartMaskPrompt = nextVal;
                        inp.value = nextVal;
                        savePrefs({ smartMaskPrompt: nextVal });
                        return;
                    }
                    this.smartMaskPrompt = q;
                    inp.value = q;
                    savePrefs({ smartMaskPrompt: q });
                    this._runSmartMask({ mode: "text", prompt: q });
                };
                bar.appendChild(pill);
            }

            // Searchable grouped tickbox menu button (scales effortlessly to 80-200+ LoRA concepts)
            const totalTags = Array.isArray(tagInfo?.concepts) ? tagInfo.concepts.length : 0;
            const btnPicker = document.createElement("button");
            btnPicker.className = "ur-is-btn sm" + (tagInfo?.has_embedded_tags ? " active" : "");
            btnPicker.style.padding = "2px 7px";
            btnPicker.style.fontSize = "11px";
            btnPicker.textContent = tagInfo?.has_embedded_tags
                ? `🏷️ Concepts (${totalTags})`
                : `🏷️ Concepts`;
            btnPicker.title = tagInfo?.has_embedded_tags
                ? `Search & tick from all ${totalTags} embedded LoRA concepts or mask an entire category`
                : "Browse & tick SAM 3.1 concepts or mask a category";
            btnPicker.disabled = this.smartMaskRunning;
            btnPicker.onclick = () => {
                openSam3ConceptPickerPopover({
                    anchorEl: btnPicker,
                    tagInfo: this._getActiveSam3TagInfo(),
                    currentPrompt: this.smartMaskPrompt,
                    showRunMaskButton: true,
                    showCustomModeToggle: false,
                    onChange: (nextVal) => {
                        this.smartMaskPrompt = nextVal;
                        inp.value = nextVal;
                        savePrefs({ smartMaskPrompt: nextVal });
                    },
                    onRunMask: (finalPrompt) => {
                        this.smartMaskPrompt = finalPrompt;
                        inp.value = finalPrompt;
                        savePrefs({ smartMaskPrompt: finalPrompt });
                        this._runSmartMask({ mode: "text", prompt: finalPrompt });
                    },
                    onRunGroup: (groupName, memberPrompts) => {
                        const joined = memberPrompts.join(", ");
                        this.smartMaskPrompt = joined;
                        inp.value = joined;
                        savePrefs({ smartMaskPrompt: joined });
                        this._runSmartMask({
                            mode: "text",
                            prompt: joined,
                            prompts: memberPrompts,
                            displayLabel: `${groupName} (${memberPrompts.length})`,
                        });
                    },
                });
            };
            bar.appendChild(btnPicker);

            const opSel = document.createElement("select");
            opSel.className = "ur-is-select";
            opSel.style.width = "82px";
            opSel.title = "How the SAM 3.1 silhouette combines with your current mask";
            for (const [val, txt] of [["replace", "Replace"], ["add", "+ Add"], ["subtract", "− Sub"]]) {
                const o = document.createElement("option");
                o.value = val; o.textContent = txt;
                if (val === this.smartMaskOp) o.selected = true;
                opSel.appendChild(o);
            }
            opSel.onchange = () => {
                this.smartMaskOp = opSel.value;
                savePrefs({ smartMaskOp: this.smartMaskOp });
            };
            bar.appendChild(opSel);

            const samLoras = this.catalog?.sam3_loras || ["None (Base SAM 3.1)"];
            const loraSel = document.createElement("select");
            loraSel.className = "ur-is-select";
            loraSel.style.width = "145px";
            loraSel.title = "Optional SAM 3.1 LoRA from models/sams/loras/";
            for (const ln of samLoras) {
                const o = document.createElement("option");
                o.value = ln;
                o.textContent = ln.replace(/\.safetensors$/i, "");
                if (ln === this.smartMaskLora) o.selected = true;
                loraSel.appendChild(o);
            }
            loraSel.onchange = async () => {
                this.smartMaskLora = loraSel.value;
                savePrefs({ smartMaskLora: this.smartMaskLora });
                const info = await fetchSam3LoraTags(
                    this.smartMaskLora,
                    this.catalog?.sam3_lora_tags || null,
                    false
                );
                if (this.catalog) {
                    this.catalog.sam3_lora_tags = this.catalog.sam3_lora_tags || {};
                    this.catalog.sam3_lora_tags[this.smartMaskLora] = info;
                }
                if (info?.recommended_strength != null) {
                    const rec = Number(info.recommended_strength);
                    if (Number.isFinite(rec) && rec >= 0 && rec <= 1.5) {
                        this.smartMaskLoraStrength = rec;
                        savePrefs({ smartMaskLoraStrength: rec });
                    }
                }
                if (this.activeTool === "smart_mask") this._rebuildToolOptionsBar();
            };
            bar.appendChild(loraSel);

            bar.appendChild(mkRange("LoRA", 0, 150, 5, Math.round(this.smartMaskLoraStrength * 100), "%", (v) => {
                this.smartMaskLoraStrength = v / 100;
                savePrefs({ smartMaskLoraStrength: this.smartMaskLoraStrength });
            }));
            bar.appendChild(mkRange("Conf", 15, 85, 2, Math.round(this.smartMaskConf * 100), "%", (v) => {
                this.smartMaskConf = v / 100;
                savePrefs({ smartMaskConf: this.smartMaskConf });
            }));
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

        if (this.activeTool === "marquee") {
            const bRect = document.createElement("button");
            bRect.className = "ur-is-btn sm" + (this.marqueeShape === "rect" ? " active" : "");
            bRect.textContent = "▭ Rect";
            bRect.onclick = () => { this.marqueeShape = "rect"; this._rebuildToolOptionsBar(); };
            const bEll = document.createElement("button");
            bEll.className = "ur-is-btn sm" + (this.marqueeShape === "ellipse" ? " active" : "");
            bEll.textContent = "◯ Ellipse";
            bEll.onclick = () => { this.marqueeShape = "ellipse"; this._rebuildToolOptionsBar(); };
            const hint = document.createElement("span");
            hint.style.color = "#94a3b8";
            hint.textContent = "Drag to select · Shift = 1:1 · Alt = Subtract";
            bar.append(bRect, bEll, hint);
        }

        if (this.activeTool === "lasso") {
            const hint = document.createElement("span");
            hint.style.color = "#94a3b8";
            hint.textContent = "Click & drag freehand contour · Releases to fill · Alt = Subtract";
            bar.appendChild(hint);
        }

        if (this.activeTool === "poly_lasso") {
            const hint = document.createElement("span");
            hint.style.color = "#94a3b8";
            hint.textContent = "Click vertices · Backspace = Undo point · Click green start pin / Double-click / Enter to fill · Alt = Subtract";
            bar.appendChild(hint);
        }

        if (this.activeTool === "magnetic_lasso") {
            bar.appendChild(mkRange("Snap Radius", 5, 32, 1, this.magneticRadius, "px", (v) => { this.magneticRadius = v; }));
            bar.appendChild(mkRange("Edge Sensitivity", 10, 80, 2, this.magneticContrast, "", (v) => { this.magneticContrast = v; }));
            const hint = document.createElement("span");
            hint.style.color = "#94a3b8";
            hint.textContent = "Click start & glide along edge · Click to pin · Backspace = Undo pin · Double-click/Enter to fill";
            bar.appendChild(hint);
        }

        if (this.activeTool === "crop_box") {
            const btnRemoveBox = document.createElement("button");
            btnRemoveBox.className = "ur-is-btn sm danger";
            btnRemoveBox.textContent = "✕ Remove Box (Reset Auto)";
            btnRemoveBox.onclick = () => this.resetCropBox();
            const hint = document.createElement("span");
            hint.style.color = "#fbbf24";
            hint.textContent = "Drag box to move, drag corners to resize, or click Remove Box";
            bar.append(btnRemoveBox, hint);
        }

        const sp = document.createElement("div"); sp.style.flex = "1";
        bar.appendChild(sp);

        if (["mask_brush", "mask_eraser", "marquee", "lasso", "poly_lasso", "magnetic_lasso", "wand", "smart_mask"].includes(this.activeTool)) {
            const mkQ = (txt, fn, cls = "") => {
                const b = document.createElement("button");
                b.className = `ur-is-btn sm ${cls}`.trim();
                b.textContent = txt;
                b.onclick = fn;
                return b;
            };
            bar.append(
                mkQ("Grow", () => this.morphMask(6)),
                mkQ("Shrink", () => this.morphMask(-6)),
                mkQ("Invert", () => this.invertMask()),
                mkQ("✕ Clear All", () => this.clearAllSelectionsAndBox(), "danger")
            );
        }
    }

    // -----------------------------------------------------------------------
    // Photopea / Krita Style Right-Click Brush Wheel HUD
    // -----------------------------------------------------------------------

    _closeBrushHud() {
        if (this.brushHudEl) {
            this.brushHudEl.remove();
            this.brushHudEl = null;
        }
    }

    _openBrushHud(screenX, screenY) {
        this._closeBrushHud();
        const hud = document.createElement("div");
        hud.className = "ur-is-brush-hud";
        hud.addEventListener("pointerdown", (e) => e.stopPropagation());
        hud.addEventListener("contextmenu", (e) => e.preventDefault());

        // True-scale preview circle
        const prevWrap = document.createElement("div");
        prevWrap.className = "ur-is-hud-preview";
        const prevCircle = document.createElement("div");
        const prevLabel = document.createElement("span");
        prevLabel.style.cssText = "position:absolute;right:7px;bottom:4px;font-size:10px;color:#94a3b8;font-weight:600;";
        prevWrap.append(prevCircle, prevLabel);

        const updatePreview = () => {
            const visDiam = clamp(Math.round(this.brushSize * this.zoom), 4, 54);
            const softPct = Math.round(this.brushHardness * 100);
            prevCircle.style.cssText = `
                width:${visDiam}px; height:${visDiam}px; border-radius:50%;
                border:1px solid rgba(255,255,255,0.85);
                background: radial-gradient(circle, rgba(129,140,248,${this.brushOpacity}) ${softPct}%, rgba(129,140,248,0) 100%);
            `;
            prevLabel.textContent = `${this.brushSize}px · ${softPct}% hard`;
        };

        // Size wheel quick pills
        const sizePills = document.createElement("div");
        sizePills.className = "ur-is-hud-pills";
        const sizePillBtns = [];
        for (const sz of HUD_QUICK_SIZES) {
            const p = document.createElement("button");
            p.className = "ur-is-hud-pill" + (Math.abs(this.brushSize - sz) <= 3 ? " active" : "");
            p.textContent = `${sz}`;
            p.onclick = () => {
                this.brushSize = sz;
                rngSize.value = String(sz);
                valSize.textContent = `${sz}px`;
                savePrefs({ brushSize: sz });
                sizePillBtns.forEach((b, idx) => b.classList.toggle("active", HUD_QUICK_SIZES[idx] === sz));
                updatePreview();
                this._rebuildToolOptionsBar();
                this.render();
            };
            sizePills.appendChild(p);
            sizePillBtns.push(p);
        }

        // Size / Hardness / Opacity sliders
        const mkHudSlider = (lblTxt, min, max, step, cur, unit, onVal) => {
            const wrap = document.createElement("div");
            wrap.className = "ur-is-field";
            const l = document.createElement("label");
            const valEl = document.createElement("strong");
            valEl.textContent = `${cur}${unit}`;
            l.innerHTML = `<span>${lblTxt}</span>`;
            l.appendChild(valEl);
            const rng = document.createElement("input");
            rng.type = "range"; rng.min = String(min); rng.max = String(max); rng.step = String(step); rng.value = String(cur);
            rng.style.accentColor = "#6366f1";
            rng.oninput = () => {
                const n = Number(rng.value);
                valEl.textContent = `${n}${unit}`;
                onVal(n);
                updatePreview();
                this._rebuildToolOptionsBar();
                this.render();
            };
            wrap.append(l, rng);
            return { wrap, rng, valEl };
        };

        const { wrap: wSize, rng: rngSize, valEl: valSize } = mkHudSlider("Size", 2, 300, 1, this.brushSize, "px", (v) => {
            this.brushSize = v;
            savePrefs({ brushSize: v });
        });
        const { wrap: wHard } = mkHudSlider("Hardness", 0, 100, 5, Math.round(this.brushHardness * 100), "%", (v) => {
            this.brushHardness = v / 100;
            savePrefs({ brushHardness: this.brushHardness });
        });
        const { wrap: wOp } = mkHudSlider("Opacity", 5, 100, 5, Math.round(this.brushOpacity * 100), "%", (v) => {
            this.brushOpacity = v / 100;
            savePrefs({ brushOpacity: this.brushOpacity });
        });

        // Quick tool switcher row
        const toolPills = document.createElement("div");
        toolPills.className = "ur-is-hud-pills";
        toolPills.style.borderTop = "1px solid #1e293b";
        toolPills.style.paddingTop = "6px";
        for (const tid of HUD_QUICK_TOOLS) {
            const t = TOOLS.find((x) => x.id === tid);
            if (!t) continue;
            const p = document.createElement("button");
            p.className = "ur-is-hud-pill" + (this.activeTool === tid ? " active" : "");
            p.title = t.tip;
            p.textContent = `${t.icon} ${t.key}`;
            p.onclick = () => {
                this.setTool(tid);
                this._closeBrushHud();
            };
            toolPills.appendChild(p);
        }

        // Scroll wheel on HUD smoothly scales brush size!
        hud.addEventListener("wheel", (e) => {
            e.preventDefault();
            e.stopPropagation();
            const next = clamp(Math.round(this.brushSize * (e.deltaY < 0 ? 1.15 : 0.87)), 2, 300);
            this.brushSize = next;
            rngSize.value = String(next);
            valSize.textContent = `${next}px`;
            savePrefs({ brushSize: next });
            updatePreview();
            this._rebuildToolOptionsBar();
            this.render();
        }, { passive: false });

        hud.append(prevWrap, sizePills, wSize, wHard, wOp, toolPills);
        this.viewportWrap.appendChild(hud);
        this.brushHudEl = hud;
        updatePreview();

        // Clamp HUD nicely inside viewport bounds near cursor
        const hudW = 268;
        const hudH = hud.offsetHeight || 280;
        const left = clamp(screenX - hudW * 0.5, 10, Math.max(10, this.viewW - hudW - 10));
        const top = clamp(screenY - 36, 10, Math.max(10, this.viewH - hudH - 10));
        hud.style.left = `${left}px`;
        hud.style.top = `${top}px`;
    }

    async _loadCatalog() {
        try {
            const res = await api.fetchApi("/ultimate_refiner/inpaint_studio/catalog");
            this.catalog = await res.json();
        } catch {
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

        // Auto-select SAM 3.1 model + Furry LoRA if present in models/sams/loras/
        const samModels = this.catalog.sam3_models || [];
        if (!this.smartMaskModel || !samModels.includes(this.smartMaskModel)) {
            this.smartMaskModel = samModels[0] || "";
        }
        const samLoras = this.catalog.sam3_loras || [];
        if (!this.smartMaskLora || !samLoras.includes(this.smartMaskLora)) {
            const furryPref = samLoras.find((n) => n.toLowerCase().includes("hybrid"))
                || samLoras.find((n) => n.toLowerCase().includes("furry"));
            this.smartMaskLora = furryPref || samLoras[0] || "None (Base SAM 3.1)";
            const autoInfo = this.catalog.sam3_lora_tags?.[this.smartMaskLora];
            if (autoInfo?.recommended_strength != null) {
                const rec = Number(autoInfo.recommended_strength);
                if (Number.isFinite(rec) && rec >= 0 && rec <= 1.5) {
                    this.smartMaskLoraStrength = rec;
                }
            }
        }
        if (this.activeTool === "smart_mask") {
            this._rebuildToolOptionsBar();
        }
        this.selSampler.onchange = () => savePrefs({ sampler_name: this.selSampler.value });
        this.selScheduler.onchange = () => savePrefs({ scheduler: this.selScheduler.value });

        this._renderStudioLoras(false);
        this._renderStyleLorasEditor(false);
        this._syncStylesFromServer();
    }

    _renderStudioLoras(focusLast = false) {
        this._renderLoraRowList(
            this.loraListEl,
            this.studioLoras,
            "No temporary one-off LoRAs. Add permanent base style LoRAs inside Edit Style below.",
            () => savePrefs({ studioLoras: this.studioLoras }),
            focusLast
        );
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
        return { x: (sx - this.panX) / this.zoom, y: (sy - this.panY) / this.zoom };
    }

    _imgToScreen(ix, iy) {
        return { x: ix * this.zoom + this.panX, y: iy * this.zoom + this.panY };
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
        const beforePatch = new ImageData(w, h);
        const src = rec.snapshotBefore.data;
        const dst = beforePatch.data;
        const fullW = this.imgW;
        for (let row = 0; row < h; row++) {
            const sOff = ((rec.minY + row) * fullW + rec.minX) * 4;
            dst.set(src.subarray(sOff, sOff + w * 4), row * w * 4);
        }
        const afterPatch = ctx.getImageData(rec.minX, rec.minY, w, h);
        this._pushUndoEntry({ type: "rect", layer: rec.layer, x: rec.minX, y: rec.minY, w, h, before: beforePatch, after: afterPatch });
    }

    _pushFullUndo(layersList, actionFn) {
        const before = {};
        for (const ln of layersList) before[ln] = this._getLayerCtx(ln).getImageData(0, 0, this.imgW, this.imgH);
        actionFn();
        const after = {};
        for (const ln of layersList) after[ln] = this._getLayerCtx(ln).getImageData(0, 0, this.imgW, this.imgH);
        this._pushUndoEntry({ type: "multi", layers: layersList, before, after });
    }

    _estimateUndoEntryBytes(entry) {
        if (!entry) return 0;
        if (entry.type === "rect") {
            return (entry.before?.data?.byteLength || 0) + (entry.after?.data?.byteLength || 0);
        }
        if (entry.type === "multi") {
            let total = 0;
            for (const ln of entry.layers || []) {
                total += (entry.before?.[ln]?.data?.byteLength || 0) + (entry.after?.[ln]?.data?.byteLength || 0);
            }
            return total;
        }
        return 0;
    }

    _pushUndoEntry(entry) {
        entry._bytes = this._estimateUndoEntryBytes(entry);
        this.undoStack.push(entry);
        this._undoBytes += entry._bytes;
        while (
            this.undoStack.length > 1 &&
            (this.undoStack.length > this.maxUndo || this._undoBytes > this.maxUndoBytes)
        ) {
            const dropped = this.undoStack.shift();
            this._undoBytes = Math.max(0, this._undoBytes - (dropped?._bytes || 0));
        }
        this.redoStack.length = 0;
        this._updateStatusBar();
    }

    undo() {
        const e = this.undoStack.pop();
        if (!e) return;
        this._undoBytes = Math.max(0, this._undoBytes - (e._bytes || 0));
        if (e.type === "rect") {
            this._getLayerCtx(e.layer).putImageData(e.before, e.x, e.y);
            if (e.layer === "mask") this._maskTintDirty = true;
        } else if (e.type === "multi") {
            for (const ln of e.layers) {
                this._getLayerCtx(ln).putImageData(e.before[ln], 0, 0);
                if (ln === "mask") this._maskTintDirty = true;
            }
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
            if (e.layer === "mask") this._maskTintDirty = true;
        } else if (e.type === "multi") {
            for (const ln of e.layers) {
                this._getLayerCtx(ln).putImageData(e.after[ln], 0, 0);
                if (ln === "mask") this._maskTintDirty = true;
            }
        }
        this.undoStack.push(e);
        this._undoBytes += (e._bytes || 0);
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
        this.marqueeDrag = null;
        this.magneticPins = [];
        this.magneticLiveSegment = [];
        for (const [id, btn] of Object.entries(this.toolButtons)) {
            btn.classList.toggle("active", id === toolId);
        }
        this._rebuildToolOptionsBar();
        this.render();
    }

    resetCropBox() {
        this.autoFitCrop = true;
        if (this.chkAutoCrop) this.chkAutoCrop.checked = true;
        this._recomputeAutoCropBox();
        this._toast("Removed manual Crop Box (Auto Region Box restored)");
        this.render();
    }

    clearAllSelectionsAndBox() {
        this.lassoPoints = [];
        this.lassoDragging = false;
        this.marqueeDrag = null;
        this.magneticPins = [];
        this.magneticLiveSegment = [];
        this._pushFullUndo(["mask"], () => this.maskCtx.clearRect(0, 0, this.imgW, this.imgH));
        this._maskTintDirty = true;
        this.cropBox = null;
        this.autoFitCrop = true;
        if (this.chkAutoCrop) this.chkAutoCrop.checked = true;
        this._toast("Cleared all masks, selections & Crop Box");
        this.render();
    }

    clearMask() {
        this.lassoPoints = [];
        this.lassoDragging = false;
        this.marqueeDrag = null;
        this.magneticPins = [];
        this.magneticLiveSegment = [];
        this._pushFullUndo(["mask"], () => this.maskCtx.clearRect(0, 0, this.imgW, this.imgH));
        this._maskTintDirty = true;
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
        this._maskTintDirty = true;
        if (this.autoFitCrop) this._recomputeAutoCropBox();
        this.render();
    }

    morphMask(deltaPx) {
        const rad = Math.abs(Math.round(deltaPx));
        if (rad < 1) return;
        this._pushFullUndo(["mask"], () => {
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
            tmp.width = 0; tmp.height = 0;
        });
        this._maskTintDirty = true;
        if (this.autoFitCrop) this._recomputeAutoCropBox();
        this.render();
    }

    clearPaintLayer() {
        this._pushFullUndo(["paint"], () => this.paintCtx.clearRect(0, 0, this.imgW, this.imgH));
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
        this.magneticEdgeMap = null;
        this.hasUnsavedEdits = true;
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
        this._restoreMaskVisibilityAfterPreview();
        this.magneticEdgeMap = null;
        this.hasUnsavedEdits = false;
        this._toast("Restored original image");
        this.render();
    }

    _recomputeAutoCropBox() {
        const d = this.maskCtx.getImageData(0, 0, this.imgW, this.imgH).data;
        let minX = this.imgW, minY = this.imgH, maxX = -1, maxY = -1;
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
        const isAutoRes = String(this.selTargetRes?.value || "auto") === "auto";
        const minCrop = isAutoRes ? Math.min(448, Math.min(this.imgW, this.imgH)) : 128;

        let rw = Math.max(minCrop, mw * pad);
        let rh = Math.max(minCrop, mh * pad);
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
        if (includeCandidate && !this.previewingBase && this.activeCandIdx >= 0 && this.layers.candVisible) {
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

    _getScratchCanvas(slot, w, h) {
        const cKey = slot === 1 ? "_scratchC1" : "_scratchC2";
        const ctxKey = slot === 1 ? "_scratchCtx1" : "_scratchCtx2";
        let c = this[cKey];
        if (!c) {
            c = document.createElement("canvas");
            this[cKey] = c;
            this[ctxKey] = c.getContext("2d");
        }
        if (c.width !== w || c.height !== h) {
            c.width = w;
            c.height = h;
        } else {
            const ctx = this[ctxKey];
            ctx.globalCompositeOperation = "source-over";
            ctx.globalAlpha = 1.0;
            ctx.clearRect(0, 0, w, h);
        }
        return { canvas: c, ctx: this[ctxKey] };
    }

    _dabClone(x, y, diameter, hardness, opacity) {
        if (!this.cloneOffset || !this.cloneSnapshot) return;
        const sx = x + this.cloneOffset.dx;
        const sy = y + this.cloneOffset.dy;
        const size = Math.max(2, Math.ceil(diameter));
        const half = size * 0.5;
        const { canvas: tmp, ctx: tctx } = this._getScratchCanvas(1, size, size);
        tctx.drawImage(this.cloneSnapshot, sx - half, sy - half, size, size, 0, 0, size, size);
        tctx.globalCompositeOperation = "destination-in";
        const mask = makeRadialBrushStamp(size, hardness, 255, 255, 255, opacity);
        tctx.drawImage(mask, 0, 0);
        tctx.globalCompositeOperation = "source-over";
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
            comp.width = 0; comp.height = 0;
            return;
        }
        const { canvas: tmp, ctx: tctx } = this._getScratchCanvas(1, size, size);
        tctx.drawImage(this.smudgeStamp, 0, 0);
        tctx.globalCompositeOperation = "destination-in";
        const soft = makeRadialBrushStamp(size, 0.25, 255, 255, 255, strength);
        tctx.drawImage(soft, 0, 0);
        tctx.globalCompositeOperation = "source-over";
        this.paintCtx.drawImage(tmp, x - half, y - half);

        const { canvas: cur, ctx: cctx } = this._getScratchCanvas(2, size, size);
        cctx.drawImage(this.baseCanvas, x - half, y - half, size, size, 0, 0, size, size);
        cctx.drawImage(this.paintCanvas, x - half, y - half, size, size, 0, 0, size, size);
        const sctx = this.smudgeStamp.getContext("2d");
        sctx.globalAlpha = 1.0 - strength * 0.72;
        sctx.drawImage(cur, 0, 0);
        sctx.globalAlpha = 1.0;
    }

    _getActiveSam3TagInfo() {
        const key = String(this.smartMaskLora || "").trim() || "None (Base SAM 3.1)";
        const map = this.catalog?.sam3_lora_tags;
        if (map && map[key]) return map[key];
        if (map && map["None (Base SAM 3.1)"]) return map["None (Base SAM 3.1)"];
        return null;
    }

    async _runSmartMask(opts = {}) {
        if (this.smartMaskRunning) return;
        const mode = String(opts.mode || "text");
        const promptsList = Array.isArray(opts.prompts) && opts.prompts.length ? opts.prompts : null;
        const prompt = String(opts.prompt !== undefined ? opts.prompt : this.smartMaskPrompt || "").trim();
        if (mode === "text" && !prompt && !promptsList) {
            this._toast("Type a concept or pick one from Concepts, or click/drag on the image.", true);
            return;
        }
        const op = opts.forceSubtract ? "subtract" : (opts.op || this.smartMaskOp || "add");
        this.smartMaskRunning = true;
        if (this.activeTool === "smart_mask") this._rebuildToolOptionsBar();
        const labelForToast = opts.displayLabel || prompt;
        this._toast(mode === "text" ? `✨ Smart Mask: "${labelForToast}"…` : `✨ Smart Mask (${mode})…`);

        try {
            const comp = this._buildCompositedCanvas(false);
            const payload = {
                image_b64: comp.toDataURL("image/png"),
                mode,
                prompt,
                prompts: promptsList,
                point: opts.point || null,
                box: opts.box || null,
                sam3_model: this.smartMaskModel || "",
                sam3_lora: this.smartMaskLora || "",
                sam3_lora_strength: Number(this.smartMaskLoraStrength ?? 0.75),
                confidence: Number(this.smartMaskConf ?? 0.38),
                refine_masks: true,
                grow_px: 0,
            };
            const res = await api.fetchApi("/ultimate_refiner/inpaint_studio/smart_mask", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await res.json();
            if (!data?.ok) {
                throw new Error(data?.error || "Smart Mask failed.");
            }
            if (!data.mask_rgba_b64 || Number(data.coverage_pct || 0) <= 0.0) {
                this._toast(`No match found for "${prompt || mode}" (try lowering Conf).`, true);
                return;
            }
            const maskImg = await loadImageFromUrl(data.mask_rgba_b64);
            if (!this.layers.maskVisible) this._setMaskVisible(true);

            this._pushFullUndo(["mask"], () => {
                this.maskCtx.save();
                if (op === "replace") {
                    this.maskCtx.clearRect(0, 0, this.imgW, this.imgH);
                    this.maskCtx.globalCompositeOperation = "source-over";
                } else if (op === "subtract") {
                    this.maskCtx.globalCompositeOperation = "destination-out";
                } else {
                    this.maskCtx.globalCompositeOperation = "source-over";
                }
                this.maskCtx.drawImage(maskImg, 0, 0, this.imgW, this.imgH);
                this.maskCtx.restore();
            });
            this._maskTintDirty = true;
            if (this.autoFitCrop) this._recomputeAutoCropBox();
            this.render();
            this._toast(`✨ Smart Mask (${op}): ${data.count} hit(s) · ${data.coverage_pct}% area · ${data.elapsed_ms} ms`);
        } catch (err) {
            console.error("[Ultimate Refiner Inpaint Studio] Smart Mask error:", err);
            this._toast(`Smart Mask error: ${err?.message || err}`, true);
        } finally {
            this.smartMaskRunning = false;
            if (this.activeTool === "smart_mask") this._rebuildToolOptionsBar();
        }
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
            if (!data.ok || !data.healed_rgba_b64) throw new Error(data.error || "Spot heal failed");
            const healedImg = await loadImageFromUrl(data.healed_rgba_b64);
            const rec = this._beginUndoRect("paint");
            this.paintCtx.drawImage(healedImg, x1, y1, cw, ch);
            this._expandUndoRect(rec, (x1 + x2) * 0.5, (y1 + y2) * 0.5, Math.max(cw, ch) * 0.55);
            this._commitUndoRect(rec);
            this.hasUnsavedEdits = true;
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
        vc.addEventListener("contextmenu", (e) => {
            e.preventDefault();
            this._closeHelpModal();
            const rect = vc.getBoundingClientRect();
            this._openBrushHud(e.clientX - rect.left, e.clientY - rect.top);
        });
        vc.addEventListener("wheel", (e) => {
            e.preventDefault();
            this._closeBrushHud();
            const rect = vc.getBoundingClientRect();
            const sx = e.clientX - rect.left;
            const sy = e.clientY - rect.top;
            const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
            this._setZoom(this.zoom * factor, sx, sy);
        }, { passive: false });

        // Drag-and-Drop local image directly onto the Studio viewport
        const vw = this.viewportWrap;
        vw.addEventListener("dragover", (e) => {
            e.preventDefault();
            vw.classList.add("drag-over");
        });
        vw.addEventListener("dragleave", (e) => {
            if (!vw.contains(e.relatedTarget)) vw.classList.remove("drag-over");
        });
        vw.addEventListener("drop", async (e) => {
            e.preventDefault();
            vw.classList.remove("drag-over");
            const file = e.dataTransfer?.files?.[0];
            if (file && file.type.startsWith("image/")) {
                const url = URL.createObjectURL(file);
                try {
                    const img = await loadImageFromUrl(url);
                    this._replaceLoadedImage(img);
                    this._toast(`Loaded ${file.name}`);
                } finally {
                    URL.revokeObjectURL(url);
                }
            }
        });

        vc.addEventListener("dragstart", (e) => e.preventDefault());
        vc.addEventListener("pointerdown", (e) => this._onPointerDown(e));
        vc.addEventListener("pointermove", (e) => this._onPointerMove(e));
        vc.addEventListener("pointerup", (e) => this._onPointerUp(e));
        vc.addEventListener("pointercancel", (e) => this._onPointerUp(e));
        vc.addEventListener("pointerleave", () => {
            if (!this.activeStroke && !this.panDrag && !this.draggingCompare && !this.cropDragMode && !this.marqueeDrag && !this.smartMaskDrag) {
                this.cursorImgPos = null;
                this._updateStatusBar();
                this.render();
            }
        });
        vc.addEventListener("dblclick", () => {
            if ((this.activeTool === "poly_lasso" || this.activeTool === "magnetic_lasso") && this.lassoPoints.length >= 3) {
                this._closeLassoPolygon();
            }
        });
    }

    _onPointerDown(e) {
        if (e.button === 2) {
            // Right-click opens Photopea-style Brush Wheel HUD via contextmenu handler
            return;
        }
        // Failsafe: if the right-click Brush Wheel HUD or Shortcuts popover is open,
        // left-clicking outside strictly dismisses it without painting, masking, or selecting!
        if (this.brushHudEl || this.helpModalEl) {
            this._closeBrushHud();
            this._closeHelpModal();
            e.preventDefault();
            e.stopPropagation();
            return;
        }

        const rect = this.viewCanvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        const pt = this._screenToImg(sx, sy);
        this.cursorImgPos = pt;

        if (this.compareSplit && Math.abs(sx - this.compareX * this.viewW) < 12) {
            this.draggingCompare = true;
            this.viewCanvas.setPointerCapture(e.pointerId);
            return;
        }

        if (e.button === 1 || this.spaceHeld || this.activeTool === "pan") {
            this.panDrag = { sx, sy, panX: this.panX, panY: this.panY };
            this.viewCanvas.setPointerCapture(e.pointerId);
            return;
        }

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

        if (this.activeTool === "wand") {
            const comp = this._buildCompositedCanvas(false);
            const imgData = comp.getContext("2d").getImageData(0, 0, this.imgW, this.imgH);
            const rec = this._beginUndoRect("mask");
            const bbox = floodFillMask(imgData, this.maskCtx, pt.x, pt.y, this.wandTolerance, e.altKey);
            if (bbox) {
                this._maskTintDirty = true;
                this._expandUndoRect(rec, bbox.x + bbox.w * 0.5, bbox.y + bbox.h * 0.5, Math.max(bbox.w, bbox.h) * 0.5 + 2);
                this._commitUndoRect(rec);
                if (this.autoFitCrop) this._recomputeAutoCropBox();
            }
            this.render();
            return;
        }

        if (this.activeTool === "smart_mask") {
            if (!this.layers.maskVisible) this._setMaskVisible(true);
            this.smartMaskDrag = {
                x0: clamp(pt.x, 0, this.imgW),
                y0: clamp(pt.y, 0, this.imgH),
                x1: clamp(pt.x, 0, this.imgW),
                y1: clamp(pt.y, 0, this.imgH),
                subtract: e.altKey,
            };
            this.viewCanvas.setPointerCapture(e.pointerId);
            this.render();
            return;
        }

        if (this.activeTool === "marquee") {
            if (!this.layers.maskVisible) this._setMaskVisible(true);
            this.marqueeDrag = {
                x0: clamp(pt.x, 0, this.imgW),
                y0: clamp(pt.y, 0, this.imgH),
                x1: clamp(pt.x, 0, this.imgW),
                y1: clamp(pt.y, 0, this.imgH),
                subtract: e.altKey,
                square: e.shiftKey,
            };
            this.viewCanvas.setPointerCapture(e.pointerId);
            this.render();
            return;
        }

        if (this.activeTool === "lasso") {
            if (!this.layers.maskVisible) this._setMaskVisible(true);
            this.lassoSubtract = e.altKey;
            this.lassoPoints = [pt];
            this.lassoDragging = true;
            this.lassoMovedDist = 0;
            this.viewCanvas.setPointerCapture(e.pointerId);
            this.render();
            return;
        }

        if (this.activeTool === "poly_lasso") {
            if (!this.layers.maskVisible) this._setMaskVisible(true);
            if (this.lassoPoints.length === 0) {
                this.lassoSubtract = e.altKey;
                this.lassoPoints = [pt];
            } else {
                // Click near starting anchor closes & fills polygon cleanly!
                const p0 = this._imgToScreen(this.lassoPoints[0].x, this.lassoPoints[0].y);
                if (this.lassoPoints.length >= 3 && Math.hypot(sx - p0.x, sy - p0.y) <= 13) {
                    this._closeLassoPolygon();
                    return;
                }
                this.lassoPoints.push(pt);
            }
            this.render();
            return;
        }

        if (this.activeTool === "magnetic_lasso") {
            if (!this.layers.maskVisible) this._setMaskVisible(true);
            if (!this.magneticEdgeMap || this.magneticEdgeMap.width !== this.imgW || this.magneticEdgeMap.height !== this.imgH) {
                const comp = this._buildCompositedCanvas(false);
                this.magneticEdgeMap = buildSobelEdgeMap(comp.getContext("2d").getImageData(0, 0, this.imgW, this.imgH));
            }
            const snapped = snapPointToEdge(this.magneticEdgeMap, pt.x, pt.y, this.magneticRadius, this.magneticContrast);
            if (this.lassoPoints.length === 0) {
                this.lassoSubtract = e.altKey;
                this.lassoPoints = [snapped];
                this.magneticPins = [0];
                this.magneticLiveSegment = [];
            } else {
                const p0 = this._imgToScreen(this.lassoPoints[0].x, this.lassoPoints[0].y);
                if (this.lassoPoints.length >= 3 && Math.hypot(sx - p0.x, sy - p0.y) <= 14) {
                    // Snap closing segment back to start pin before filling
                    const lastPt = this.lassoPoints[this.lassoPoints.length - 1];
                    const closeSeg = traceMagneticSegment(this.magneticEdgeMap, lastPt, this.lassoPoints[0], this.magneticRadius, this.magneticContrast);
                    this.lassoPoints.push(...closeSeg);
                    this._closeLassoPolygon();
                    return;
                }
                const lastPt = this.lassoPoints[this.lassoPoints.length - 1];
                const seg = traceMagneticSegment(this.magneticEdgeMap, lastPt, snapped, this.magneticRadius, this.magneticContrast);
                this.lassoPoints.push(...seg);
                this.magneticPins.push(this.lassoPoints.length - 1);
                this.magneticLiveSegment = [];
            }
            this.render();
            return;
        }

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

        const eraseMod = e.shiftKey;
        const pressure = e.pointerType === "pen" && e.pressure > 0 ? clamp(e.pressure, 0.15, 1.0) : 1.0;

        let targetLayer = "mask";
        if (this.activeTool === "paint_brush" || this.activeTool === "clone" || this.activeTool === "smudge") {
            targetLayer = "paint";
        } else if (this.activeTool === "paint_eraser") {
            targetLayer = (this.layers.candSoftErase && this.activeCandIdx >= 0) ? "cand" : "paint";
        } else if (this.activeTool === "spot_heal") {
            targetLayer = "heal_temp";
        }

        if (targetLayer === "mask" && !this.layers.maskVisible) {
            this._setMaskVisible(true);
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
        if (this.marqueeDrag) {
            this.marqueeDrag.x1 = clamp(pt.x, 0, this.imgW);
            this.marqueeDrag.y1 = clamp(pt.y, 0, this.imgH);
            this.marqueeDrag.square = e.shiftKey;
            this.render();
            return;
        }
        if (this.smartMaskDrag) {
            this.smartMaskDrag.x1 = clamp(pt.x, 0, this.imgW);
            this.smartMaskDrag.y1 = clamp(pt.y, 0, this.imgH);
            this.render();
            return;
        }
        if (this.lassoDragging && this.activeTool === "lasso") {
            const last = this.lassoPoints[this.lassoPoints.length - 1];
            const dist = Math.hypot(pt.x - last.x, pt.y - last.y);
            if (dist >= 3 / Math.max(0.25, this.zoom)) {
                this.lassoPoints.push(pt);
                this.lassoMovedDist += dist;
                this.render();
            }
            return;
        }
        if (this.activeTool === "magnetic_lasso" && this.lassoPoints.length > 0 && this.magneticEdgeMap) {
            const lastPinIdx = this.magneticPins[this.magneticPins.length - 1] ?? (this.lassoPoints.length - 1);
            const lastPt = this.lassoPoints[lastPinIdx] || this.lassoPoints[this.lassoPoints.length - 1];
            const snapped = snapPointToEdge(this.magneticEdgeMap, pt.x, pt.y, this.magneticRadius, this.magneticContrast);
            const seg = traceMagneticSegment(this.magneticEdgeMap, lastPt, snapped, this.magneticRadius, this.magneticContrast);
            this.magneticLiveSegment = seg;
            // Auto-drop magnetic fastening pin every ~26px as user glides along a contour!
            const pinDist = Math.hypot(snapped.x - lastPt.x, snapped.y - lastPt.y);
            if (pinDist >= 26 && snapped.snapped) {
                this.lassoPoints.push(...seg);
                this.magneticPins.push(this.lassoPoints.length - 1);
                this.magneticLiveSegment = [];
            }
            this.render();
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

    _onPointerUp() {
        if (this.draggingCompare) { this.draggingCompare = false; return; }
        if (this.panDrag) { this.panDrag = null; return; }
        if (this.marqueeDrag) {
            const md = this.marqueeDrag;
            this.marqueeDrag = null;
            this._commitMarqueeSelection(md);
            return;
        }
        if (this.smartMaskDrag) {
            const sd = this.smartMaskDrag;
            this.smartMaskDrag = null;
            this.render();
            const dx = Math.abs(sd.x1 - sd.x0);
            const dy = Math.abs(sd.y1 - sd.y0);
            if (dx < 8 && dy < 8) {
                this._runSmartMask({
                    mode: "point",
                    point: [sd.x0, sd.y0],
                    forceSubtract: sd.subtract,
                });
            } else {
                this._runSmartMask({
                    mode: "box",
                    box: [Math.min(sd.x0, sd.x1), Math.min(sd.y0, sd.y1), Math.max(sd.x0, sd.x1), Math.max(sd.y0, sd.y1)],
                    forceSubtract: sd.subtract,
                });
            }
            return;
        }
        if (this.lassoDragging) {
            this.lassoDragging = false;
            if (this.lassoPoints.length >= 3 && this.lassoMovedDist > 8) {
                this._closeLassoPolygon();
            } else {
                this.lassoPoints = [];
                this.render();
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
                if (st.targetLayer === "paint" || st.targetLayer === "base") {
                    this.hasUnsavedEdits = true;
                }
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
            this._maskTintDirty = true;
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

    _commitMarqueeSelection(md) {
        let x0 = md.x0, y0 = md.y0, x1 = md.x1, y1 = md.y1;
        if (md.square) {
            const side = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0));
            x1 = x0 + Math.sign(x1 - x0 || 1) * side;
            y1 = y0 + Math.sign(y1 - y0 || 1) * side;
        }
        const rx1 = clamp(Math.min(x0, x1), 0, this.imgW);
        const ry1 = clamp(Math.min(y0, y1), 0, this.imgH);
        const rx2 = clamp(Math.max(x0, x1), 0, this.imgW);
        const ry2 = clamp(Math.max(y0, y1), 0, this.imgH);
        const rw = rx2 - rx1;
        const rh = ry2 - ry1;
        if (rw < 3 || rh < 3) { this.render(); return; }

        const rec = this._beginUndoRect("mask");
        this.maskCtx.save();
        if (md.subtract) this.maskCtx.globalCompositeOperation = "destination-out";
        this.maskCtx.fillStyle = "rgba(255,255,255,1)";
        this.maskCtx.beginPath();
        if (this.marqueeShape === "ellipse") {
            this.maskCtx.ellipse(rx1 + rw * 0.5, ry1 + rh * 0.5, rw * 0.5, rh * 0.5, 0, 0, Math.PI * 2);
        } else {
            this.maskCtx.rect(rx1, ry1, rw, rh);
        }
        this.maskCtx.fill();
        this.maskCtx.restore();
        this._maskTintDirty = true;

        this._expandUndoRect(rec, rx1 + rw * 0.5, ry1 + rh * 0.5, Math.max(rw, rh) * 0.5 + 4);
        this._commitUndoRect(rec);
        if (this.autoFitCrop) this._recomputeAutoCropBox();
        this.render();
    }

    _closeLassoPolygon() {
        const pts = this.lassoPoints;
        this.lassoPoints = [];
        this.magneticPins = [];
        this.magneticLiveSegment = [];
        if (pts.length < 3) { this.render(); return; }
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
        if (this.lassoSubtract) this.maskCtx.globalCompositeOperation = "destination-out";
        this.maskCtx.fillStyle = "rgba(255,255,255,1)";
        this.maskCtx.fill();
        this.maskCtx.restore();
        this._maskTintDirty = true;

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
        const inInput = tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT" || Boolean(e.target?.isContentEditable);
        const consume = () => {
            e.preventDefault();
            e.stopPropagation();
            if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
        };

        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
            consume();
            this.runInpaint();
            return;
        }
        if (inInput) return;

        if (e.code === "Space") {
            consume();
            this.spaceHeld = true;
            this.viewCanvas.style.cursor = "grab";
            return;
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
            consume();
            if (e.shiftKey) this.redo();
            else this.undo();
            return;
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "d") {
            consume();
            this.clearAllSelectionsAndBox();
            return;
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
            consume();
            this.redo();
            return;
        }
        if (e.key === "Backspace" || e.key === "Delete") {
            consume();
            if (e.key === "Backspace" && this.lassoPoints.length > 0 && (this.activeTool === "poly_lasso" || this.activeTool === "magnetic_lasso")) {
                if (this.activeTool === "magnetic_lasso" && this.magneticPins.length > 1) {
                    this.magneticPins.pop();
                    const prevEnd = this.magneticPins[this.magneticPins.length - 1];
                    this.lassoPoints = this.lassoPoints.slice(0, prevEnd + 1);
                    this.magneticLiveSegment = [];
                } else if (this.activeTool === "magnetic_lasso") {
                    this.lassoPoints = [];
                    this.magneticPins = [];
                    this.magneticLiveSegment = [];
                } else {
                    this.lassoPoints.pop();
                }
                this.render();
            }
            return;
        }
        if (e.key === "[") {
            consume();
            this.brushSize = clamp(Math.round(this.brushSize * 0.85) - 1, 2, 300);
            this._rebuildToolOptionsBar();
            this.render();
            return;
        }
        if (e.key === "]") {
            consume();
            this.brushSize = clamp(Math.round(this.brushSize * 1.15) + 1, 2, 300);
            this._rebuildToolOptionsBar();
            this.render();
            return;
        }
        if (e.key === "\\") {
            consume();
            this.compareSplit = !this.compareSplit;
            this.btnCompare.classList.toggle("active", this.compareSplit);
            this.render();
            return;
        }
        if (e.key === "Tab") {
            consume();
            this._setMaskVisible(!this.layers.maskVisible);
            return;
        }
        if (e.key === "0") {
            consume();
            if (e.ctrlKey || e.metaKey) this._setZoom(1.0);
            else if (this.candidates.length > 0) this.selectBaseComparison();
            else { this._fitToViewport(); this.render(); }
            return;
        }
        if (e.key === "`" && this.candidates.length > 0) {
            consume();
            this.selectBaseComparison();
            return;
        }
        if (e.key === "Enter") {
            if ((this.activeTool === "lasso" || this.activeTool === "poly_lasso" || this.activeTool === "magnetic_lasso") && this.lassoPoints.length >= 3) {
                consume();
                this._closeLassoPolygon();
            } else if (this.activeCandIdx >= 0) {
                consume();
                this.acceptCandidate();
            }
            return;
        }
        if (e.key === "?" || (e.shiftKey && e.key === "/")) {
            consume();
            this._toggleHelpModal();
            return;
        }
        if (e.key === "Escape") {
            consume();
            if (this.brushHudEl || this.helpModalEl) {
                this._closeBrushHud();
                this._closeHelpModal();
            } else if (this.marqueeDrag) {
                this.marqueeDrag = null;
                this.render();
            } else if (this.smartMaskDrag) {
                this.smartMaskDrag = null;
                this.render();
            } else if (this.lassoPoints.length > 0) {
                this.lassoPoints = [];
                this.magneticPins = [];
                this.magneticLiveSegment = [];
                this.render();
            } else if (this.activeCandIdx >= 0) {
                this.discardCandidates();
            }
            return;
        }
        if (this.candidates.length > 0 && ["1", "2", "3", "4"].includes(e.key)) {
            const idx = Number(e.key) - 1;
            if (idx < this.candidates.length) {
                consume();
                this.selectCandidate(idx);
            }
            return;
        }

        if (e.ctrlKey || e.metaKey || e.altKey) return;
        const keyUpper = e.key.toUpperCase();
        const found = TOOLS.find((t) => t.key === keyUpper);
        if (found) {
            consume();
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
        this._undoBytes = 0;
        this._maskTintDirty = true;
        this.candidates = [];
        this.activeCandIdx = -1;
        this.cropBox = null;
        this.magneticEdgeMap = null;
        this.hasUnsavedEdits = false;
        this.candBar.style.display = "none";
        this._restoreMaskVisibilityAfterPreview();
        this._fitToViewport();
        this.render();
    }

    // -----------------------------------------------------------------------
    // Mask Visibility Auto-Hide During Preview / Variation Review
    // -----------------------------------------------------------------------

    _hideMaskForPreview() {
        if (this._maskVisBeforePreview === null) {
            this._maskVisBeforePreview = this.layers.maskVisible;
        }
        this._setMaskVisible(false);
    }

    _restoreMaskVisibilityAfterPreview() {
        if (this._maskVisBeforePreview !== null) {
            const prev = this._maskVisBeforePreview;
            this._maskVisBeforePreview = null;
            this._setMaskVisible(prev);
        }
    }

    // -----------------------------------------------------------------------
    // AI Inpaint Execution + Live WebSocket Progress + Candidate Picker
    // -----------------------------------------------------------------------

    async runInpaint() {
        if (this.generating) return;
        this._closeBrushHud();
        const ckpt = this.selCkpt.value;
        if (!ckpt || ckpt === "None") {
            this._toast("Select a Base Checkpoint first!", true);
            return;
        }

        if (this.autoFitCrop) this._recomputeAutoCropBox();

        const compCanvas = this._buildCompositedCanvas(false);
        const imageB64 = compCanvas.toDataURL("image/png");
        const maskB64 = this.maskCanvas.toDataURL("image/png");

        // Wrap local prompt cleanly with Active Style Preset (prefix + local + suffix, style neg + extra neg)
        const st = this._getEffectiveStyleStrings();
        const finalPos = mergeTagSegments(st.prefix, this.txtPos.value, st.suffix);
        const finalNeg = mergeTagSegments(st.negative, this.txtNeg.value);

        this.generating = true;
        this.currentJobId = `uris_${Date.now().toString(36)}`;
        this._wsPreviewSeq++;
        this.livePreviewImg = null;
        this.livePreviewBox = null;
        this.btnGenerate.disabled = true;
        this.progressPill.style.display = "flex";
        this.progressText.textContent = "Preparing crop & loading clean base model...";

        // Merge Style LoRAs (permanent with Style) + optional Extra One-Off LoRAs (deduplicated by name)
        const mergedLoraMap = new Map();
        for (const l of this._getEffectiveStyleLoras()) {
            mergedLoraMap.set(l.name.trim(), l);
        }
        for (const l of this.studioLoras) {
            if (l.enabled !== false && l.name && l.name.trim()) {
                mergedLoraMap.set(l.name.trim(), l);
            }
        }
        const combinedLoras = Array.from(mergedLoraMap.values());

        const payload = {
            job_id: this.currentJobId,
            image_b64: imageB64,
            mask_b64: maskB64,
            ckpt_name: ckpt,
            sampling_type: this.selSamplingType.value,
            clip_skip: this.selClipSkip.value,
            vae_name: this.selVae.value,
            loras: combinedLoras,
            positive_prompt: finalPos,
            negative_prompt: finalNeg,
            inpaint_mode: this.selInpaintMode.value,
            fill_mode: this.selFillMode.value,
            crop_box: (!this.autoFitCrop && this.cropBox) ? this.cropBox : null,
            context_padding: Number(this.sPad.inp.value),
            target_size: this.selTargetRes.value,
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
            step_based_strength: true,
        };

        try {
            const res = await api.fetchApi("/ultimate_refiner/inpaint_studio/generate", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await res.json();
            if (data.interrupted) {
                this._restoreMaskVisibilityAfterPreview();
                this._toast("Generation cancelled");
            } else if (!data.ok) {
                this._restoreMaskVisibilityAfterPreview();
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
                    // Auto-hide red mask tint so the user sees the clean inpaint preview clearly!
                    this._hideMaskForPreview();
                    this.selectCandidate(0);
                    const ws = data.work_size ? `${data.work_size[0]}×${data.work_size[1]}` : "";
                    const stInfo = data.actual_steps ? `${data.actual_steps} steps` : "";
                    this._toast(`Done in ${data.total_elapsed_s}s (${ws}, ${stInfo}) · Mask auto-hidden for review`);
                }
            }
        } catch (err) {
            this._restoreMaskVisibilityAfterPreview();
            this._toast(err.message || "Inpaint failed", true);
        } finally {
            this.generating = false;
            this._wsPreviewSeq++;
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
                const jobId = this.currentJobId;
                const box = d.crop_box;
                const seq = ++this._wsPreviewSeq;
                loadImageFromUrl(d.preview_b64).then((img) => {
                    if (this.generating && seq === this._wsPreviewSeq && this.currentJobId === jobId) {
                        this.livePreviewBox = box;
                        this.livePreviewImg = img;
                        this._hideMaskForPreview();
                        this.render();
                    }
                }).catch(() => {});
            }
        }
    }

    selectBaseComparison() {
        if (!this.candidates.length) return;
        this.previewingBase = true;
        this.layers.candSoftErase = false;
        this._rebuildCandidateBar();
        this.render();
    }

    selectCandidate(idx) {
        if (idx < 0 || idx >= this.candidates.length) return;
        this.previewingBase = false;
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
            b.className = "ur-is-btn sm" + (!this.previewingBase && idx === this.activeCandIdx ? " active" : "");
            b.textContent = `#${idx + 1}`;
            b.title = `Seed ${c.seed} (${c.elapsed_s}s) — Press ${idx + 1}`;
            b.onclick = () => this.selectCandidate(idx);
            bar.appendChild(b);
        });

        // Final option: Base (no inpaint) for instant zero-lag blink comparison against each variant
        const btnBase = document.createElement("button");
        btnBase.className = "ur-is-btn sm" + (this.previewingBase ? " active" : "");
        btnBase.textContent = "Base (0)";
        btnBase.title = "Hide inpaint to view the original Base image and compare changes (Press 0 or `)";
        btnBase.onclick = () => this.selectBaseComparison();
        bar.appendChild(btnBase);

        const cur = this.candidates[this.activeCandIdx];
        const seedSpan = document.createElement("span");
        seedSpan.style.cssText = "font-size:11px;color:#94a3b8;";
        seedSpan.textContent = this.previewingBase ? "Base (no inpaint)" : `seed ${cur.seed}`;
        bar.appendChild(seedSpan);

        const opRng = document.createElement("input");
        opRng.type = "range"; opRng.min = "0.1"; opRng.max = "1.0"; opRng.step = "0.05";
        opRng.style.width = "64px";
        opRng.title = "Candidate blend opacity";
        opRng.disabled = this.previewingBase;
        opRng.value = String(this.layers.candOpacity);
        opRng.oninput = () => {
            this.layers.candOpacity = Number(opRng.value);
            this.render();
        };
        bar.appendChild(opRng);

        const btnErasePart = document.createElement("button");
        btnErasePart.className = "ur-is-btn sm" + (this.layers.candSoftErase ? " active" : "");
        btnErasePart.textContent = "🩹 Erase Parts";
        btnErasePart.disabled = this.previewingBase;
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
        btnAccept.disabled = this.previewingBase;
        btnAccept.title = this.previewingBase ? "Select a variant (#1–#4) to accept, or click Discard to keep Base" : "Commit active variant into Base Image";
        btnAccept.onclick = () => this.acceptCandidate();

        const btnDiscard = document.createElement("button");
        btnDiscard.className = "ur-is-btn sm danger";
        btnDiscard.textContent = "✕ Discard (Esc)";
        btnDiscard.onclick = () => this.discardCandidates();

        bar.append(btnAccept, btnDiscard);
    }

    acceptCandidate() {
        if (this.activeCandIdx < 0 || this.previewingBase) return;
        this._pushFullUndo(["base", "paint", "mask", "cand"], () => {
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
                this._maskTintDirty = true;
            }
        });
        this.candidates = [];
        this.activeCandIdx = -1;
        this.layers.candSoftErase = false;
        this.cropBox = null;
        this.magneticEdgeMap = null;
        this.hasUnsavedEdits = true;
        this.candBar.style.display = "none";
        this._restoreMaskVisibilityAfterPreview();
        if (this.activeTool === "paint_eraser") this.setTool("mask_brush");
        this._toast("Accepted into Base Image — ready for next touch-up!");
        this.render();
    }

    discardCandidates() {
        this.candidates = [];
        this.activeCandIdx = -1;
        this.previewingBase = false;
        this.layers.candSoftErase = false;
        this.candCtx.clearRect(0, 0, this.imgW, this.imgH);
        this.candBar.style.display = "none";
        this._restoreMaskVisibilityAfterPreview();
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
            this.hasUnsavedEdits = false;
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
        this.hasUnsavedEdits = false;
        this._toast("Downloaded full-res PNG");
    }

    async copyToClipboard() {
        try {
            const comp = this._buildCompositedCanvas(true);
            const blob = await new Promise((res) => comp.toBlob(res, "image/png"));
            await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
            this._toast("Copied composited image to clipboard");
        } catch {
            this._toast("Clipboard copy blocked by browser — use Download PNG", true);
        }
    }

    // -----------------------------------------------------------------------
    // Viewport Compositing Renderer (rAF-coalesced + dirty mask tint cache)
    // -----------------------------------------------------------------------

    render() {
        if (this._renderRaf) return;
        this._renderRaf = requestAnimationFrame(() => {
            this._renderRaf = 0;
            this._renderNow();
        });
    }

    _renderNow() {
        const ctx = this.viewCtx;
        if (!ctx || !this.viewCanvas || this.viewCanvas.width === 0) return;
        const dpr = this.viewDpr || 1;
        ctx.save();
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        ctx.fillStyle = "#090d16";
        ctx.fillRect(0, 0, this.viewW, this.viewH);

        const ix = this.panX;
        const iy = this.panY;
        const iw = this.imgW * this.zoom;
        const ih = this.imgH * this.zoom;

        ctx.fillStyle = "#161e2e";
        ctx.fillRect(ix, iy, iw, ih);

        ctx.imageSmoothingEnabled = this.zoom < 2.5;

        ctx.drawImage(this.baseCanvas, ix, iy, iw, ih);
        if (this.layers.paintVisible) {
            ctx.save();
            ctx.globalAlpha = this.layers.paintOpacity;
            ctx.drawImage(this.paintCanvas, ix, iy, iw, ih);
            ctx.restore();
        }
        if (!this.previewingBase && this.activeCandIdx >= 0 && this.layers.candVisible) {
            ctx.save();
            ctx.globalAlpha = this.layers.candOpacity;
            ctx.drawImage(this.candCanvas, ix, iy, iw, ih);
            ctx.restore();
        }

        if (this.generating && this.livePreviewImg && this.livePreviewBox) {
            const [bx1, by1, bx2, by2] = this.livePreviewBox;
            const tl = this._imgToScreen(bx1, by1);
            ctx.save();
            ctx.globalAlpha = 0.90;
            ctx.drawImage(this.livePreviewImg, tl.x, tl.y, (bx2 - bx1) * this.zoom, (by2 - by1) * this.zoom);
            ctx.restore();
        }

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

        // Mask overlay tint (dirty-flagged cache so pan/zoom/cursor-move avoids full-res re-tinting)
        if (this.layers.maskVisible && !this.compareSplit) {
            if (!this._tintedMaskC || this._tintedMaskC.width !== this.imgW || this._tintedMaskC.height !== this.imgH) {
                this._tintedMaskC = this._makeLayerCanvas();
                this._tintedMaskCtx = this._tintedMaskC.getContext("2d");
                this._maskTintDirty = true;
            }
            if (this._maskTintDirty) {
                const tctx = this._tintedMaskCtx;
                tctx.clearRect(0, 0, this.imgW, this.imgH);
                tctx.globalCompositeOperation = "source-over";
                tctx.drawImage(this.maskCanvas, 0, 0);
                tctx.globalCompositeOperation = "source-in";
                tctx.fillStyle = "rgba(244, 63, 94, 1.0)";
                tctx.fillRect(0, 0, this.imgW, this.imgH);
                tctx.globalCompositeOperation = "source-over";
                this._maskTintDirty = false;
            }

            ctx.save();
            ctx.globalAlpha = this.layers.maskOpacity;
            ctx.drawImage(this._tintedMaskC, ix, iy, iw, ih);
            ctx.restore();
        }

        if (this.activeStroke?.tool === "spot_heal") {
            ctx.save();
            ctx.globalAlpha = 0.55;
            ctx.drawImage(this.healStrokeCanvas, ix, iy, iw, ih);
            ctx.restore();
        }

        ctx.strokeStyle = "#334155";
        ctx.lineWidth = 1;
        ctx.strokeRect(ix - 0.5, iy - 0.5, iw + 1, ih + 1);

        // Crop & Stitch Box Overlay (also hidden cleanly while inspecting candidate unless Crop tool active!)
        if (this.cropBox && (this.activeCandIdx < 0 || this.activeTool === "crop_box")) {
            let [x1, y1, x2, y2] = this.cropBox;
            if (x2 < x1) [x1, x2] = [x2, x1];
            if (y2 < y1) [y1, y2] = [y2, y1];
            const cw = Math.max(16, Math.round(x2 - x1));
            const ch = Math.max(16, Math.round(y2 - y1));
            const [ww, wh] = computeAutoWorkDims(cw, ch, this.selTargetRes?.value || "auto");
            const tl = this._imgToScreen(x1, y1);
            const br = this._imgToScreen(x2, y2);
            ctx.save();
            ctx.strokeStyle = this.autoFitCrop ? "rgba(56, 189, 248, 0.85)" : "#facc15";
            ctx.lineWidth = 1.8;
            ctx.setLineDash([6, 4]);
            ctx.strokeRect(tl.x, tl.y, br.x - tl.x, br.y - tl.y);
            ctx.setLineDash([]);

            if (this.activeTool === "crop_box") {
                ctx.fillStyle = "#facc15";
                for (const [hx, hy] of [[tl.x, tl.y], [br.x, tl.y], [tl.x, br.y], [br.x, br.y]]) {
                    ctx.fillRect(hx - 4, hy - 4, 8, 8);
                }
            }
            const tag = `Crop ${cw}×${ch} → Work ${ww}×${wh}${this.autoFitCrop ? " (Auto)" : ""}`;
            ctx.font = "600 11px Inter, sans-serif";
            const tw = ctx.measureText(tag).width + 10;
            ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
            ctx.fillRect(tl.x, Math.max(4, tl.y - 20), tw, 18);
            ctx.fillStyle = this.autoFitCrop ? "#38bdf8" : "#facc15";
            ctx.fillText(tag, tl.x + 5, Math.max(17, tl.y - 7));
            ctx.restore();
        }

        // Active Marquee Selection Preview (Rect / Ellipse)
        if (this.marqueeDrag) {
            const md = this.marqueeDrag;
            let x0 = md.x0, y0 = md.y0, x1 = md.x1, y1 = md.y1;
            if (md.square) {
                const side = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0));
                x1 = x0 + Math.sign(x1 - x0 || 1) * side;
                y1 = y0 + Math.sign(y1 - y0 || 1) * side;
            }
            const tl = this._imgToScreen(Math.min(x0, x1), Math.min(y0, y1));
            const br = this._imgToScreen(Math.max(x0, x1), Math.max(y0, y1));
            ctx.save();
            ctx.strokeStyle = md.subtract ? "#38bdf8" : "#f43f5e";
            ctx.fillStyle = md.subtract ? "rgba(56,189,248,0.14)" : "rgba(244,63,94,0.16)";
            ctx.lineWidth = 2;
            ctx.setLineDash([5, 4]);
            ctx.beginPath();
            if (this.marqueeShape === "ellipse") {
                ctx.ellipse((tl.x + br.x) * 0.5, (tl.y + br.y) * 0.5, Math.abs(br.x - tl.x) * 0.5, Math.abs(br.y - tl.y) * 0.5, 0, 0, Math.PI * 2);
            } else {
                ctx.rect(tl.x, tl.y, br.x - tl.x, br.y - tl.y);
            }
            ctx.fill();
            ctx.stroke();
            ctx.restore();
        }

        // Active Smart Mask (SAM 3.1) Box-to-Mask Preview
        if (this.smartMaskDrag) {
            const sd = this.smartMaskDrag;
            const tl = this._imgToScreen(Math.min(sd.x0, sd.x1), Math.min(sd.y0, sd.y1));
            const br = this._imgToScreen(Math.max(sd.x0, sd.x1), Math.max(sd.y0, sd.y1));
            ctx.save();
            ctx.strokeStyle = sd.subtract ? "#f97316" : "#22d3ee";
            ctx.fillStyle = sd.subtract ? "rgba(249,115,22,0.14)" : "rgba(34,211,238,0.14)";
            ctx.lineWidth = 2;
            ctx.setLineDash([6, 4]);
            ctx.fillRect(tl.x, tl.y, br.x - tl.x, br.y - tl.y);
            ctx.strokeRect(tl.x, tl.y, br.x - tl.x, br.y - tl.y);
            ctx.restore();
        }

        // Active Freehand / Polygonal / Magnetic Lasso Path + Pin Handles
        if (this.lassoPoints.length > 0) {
            ctx.save();
            ctx.beginPath();
            this.lassoPoints.forEach((p, idx) => {
                const sp = this._imgToScreen(p.x, p.y);
                if (idx === 0) ctx.moveTo(sp.x, sp.y);
                else ctx.lineTo(sp.x, sp.y);
            });
            if (this.activeTool === "magnetic_lasso" && this.magneticLiveSegment.length > 0) {
                for (const p of this.magneticLiveSegment) {
                    const sp = this._imgToScreen(p.x, p.y);
                    ctx.lineTo(sp.x, sp.y);
                }
            } else if (this.cursorImgPos && this.activeTool === "poly_lasso") {
                const cp = this._imgToScreen(this.cursorImgPos.x, this.cursorImgPos.y);
                ctx.lineTo(cp.x, cp.y);
            }
            ctx.strokeStyle = this.lassoSubtract ? "#38bdf8" : (this.activeTool === "magnetic_lasso" ? "#a78bfa" : "#f43f5e");
            ctx.lineWidth = 2;
            ctx.setLineDash([5, 4]);
            ctx.stroke();
            ctx.setLineDash([]);

            // Draw vertex pins (start pin glowing green to show click-to-close target!)
            if (this.activeTool === "poly_lasso" || this.activeTool === "magnetic_lasso") {
                const pinIndices = this.activeTool === "magnetic_lasso"
                    ? this.magneticPins
                    : this.lassoPoints.map((_, idx) => idx);
                pinIndices.forEach((pIdx, k) => {
                    const pt = this.lassoPoints[pIdx];
                    if (!pt) return;
                    const sp = this._imgToScreen(pt.x, pt.y);
                    ctx.beginPath();
                    ctx.arc(sp.x, sp.y, k === 0 ? 5.5 : 3.5, 0, Math.PI * 2);
                    ctx.fillStyle = k === 0 ? "#4ade80" : "#f8fafc";
                    ctx.fill();
                    ctx.strokeStyle = "#0f172a";
                    ctx.lineWidth = 1.4;
                    ctx.stroke();
                });
            }
            ctx.restore();
        }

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

        if (
            this.cursorImgPos &&
            !this.spaceHeld &&
            !this.brushHudEl &&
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
        if (!this._statusRefs) return;
        const pos = this.cursorImgPos
            ? `XY: ${Math.round(this.cursorImgPos.x)}, ${Math.round(this.cursorImgPos.y)}`
            : "XY: —";
        const canvasTxt = `${this.imgW}×${this.imgH}`;
        const zoomTxt = `${Math.round(this.zoom * 100)}%`;
        const undoTxt = `Undo: ${this.undoStack.length} / Redo: ${this.redoStack.length}`;
        if (this._statusRefs.canvas.textContent !== canvasTxt) this._statusRefs.canvas.textContent = canvasTxt;
        if (this._statusRefs.zoom.textContent !== zoomTxt) this._statusRefs.zoom.textContent = zoomTxt;
        if (this._statusRefs.pos.textContent !== pos) this._statusRefs.pos.textContent = pos;
        if (this._statusRefs.undo.textContent !== undoTxt) this._statusRefs.undo.textContent = undoTxt;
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
        }, isError ? 4200 : 2800);
    }

    requestClose() {
        if (this.hasUnsavedEdits || this.activeCandIdx >= 0) {
            const ok = confirm("You have unsaved edits in Inpaint Studio. Close without saving?");
            if (!ok) return;
        }
        this.close();
    }

    close() {
        if (this._renderRaf) {
            cancelAnimationFrame(this._renderRaf);
            this._renderRaf = 0;
        }
        this._wsPreviewSeq++;
        this.generating = false;
        this._closeBrushHud();
        this._closeHelpModal();
        clearTimeout(this._styleSaveTimer);
        clearTimeout(this._toastTimer);
        document.querySelectorAll(".ur-is-ac-drop").forEach((el) => el.remove());
        window.removeEventListener("keydown", this._onKeyDown, true);
        window.removeEventListener("keyup", this._onKeyUp, true);
        window.removeEventListener("resize", this._onResize);
        window.removeEventListener("paste", this._onPaste);
        api.removeEventListener("ur_inpaint_progress", this._onWsProgress);
        // Zero all offscreen & viewport canvas backing stores immediately to release RAM/VRAM
        const canvases = [
            this.origCanvas, this.baseCanvas, this.paintCanvas, this.maskCanvas,
            this.candCanvas, this.healStrokeCanvas, this._tintedMaskC,
            this.viewCanvas, this._scratchC1, this._scratchC2,
            this.smudgeStamp, this.cloneSnapshot,
        ];
        for (const c of canvases) {
            if (c) { c.width = 0; c.height = 0; }
        }
        this.undoStack.length = 0;
        this.redoStack.length = 0;
        this._undoBytes = 0;
        this.candidates.length = 0;
        this.magneticEdgeMap = null;
        this.livePreviewImg = null;
        if (this.root && this.root.parentNode) this.root.remove();
        activeStudioInstance = null;
    }
}

let activeStudioInstance = null;

export async function openInpaintStudioFromNode(node) {
    if (activeStudioInstance) activeStudioInstance.close();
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
