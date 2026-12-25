"""
Synchronizes `SDXL_PRESETS`, `DIT_PRESETS`, `MODEL_CAPABILITIES`, and `COLOR_ENHANCER_PRESETS`
from `core/presets.py` & `core/color_enhancer.py` into `web/js/mega_enhancer_ui.js` so the
ComfyUI frontend widget and Python backend are always 100% in sync (zero redundant data,
Nodes 2.0 DOM drawer parity, and clean `onConfigure` lock restoration).
"""

import json
import os
from .presets import SDXL_PRESETS, DIT_PRESETS, MODEL_CAPABILITIES
from .color_enhancer import COLOR_ENHANCER_PRESETS


JS_TEMPLATE = """import { app } from "/scripts/app.js";

/**
 * ComfyUI Ultimate Refiner Frontend UI Extension
 * Auto-synced with `core/presets.py` & `core/color_enhancer.py`.
 * Supports:
 * - Ultimate Refiner - SDXL (Simple)
 * - Ultimate Refiner - SDXL (Advanced)
 * - Ultimate Refiner - DiT (Simple)
 * - Ultimate Refiner - DiT (Advanced)
 * - Ultimate Refiner - Color & Lighting (Advanced)
 */

const DISABLED_BY_ARCH = __DISABLED_BY_ARCH_JSON__;
const SDXL_PRESET_DATA = __SDXL_PRESET_DATA_JSON__;
const DIT_PRESET_DATA = __DIT_PRESET_DATA_JSON__;
const COLOR_PRESET_DATA = __COLOR_PRESET_DATA_JSON__;

const REFINER_NODES = new Set([
    "SDXLMegaEnhancerSimple",
    "SDXLMegaEnhancerAdvanced",
    "DiTMegaEnhancerSimple",
    "DiTMegaEnhancerAdvanced"
]);

function getPresetCatalogForNode(node) {
    const typeName = node?.comfyClass || node?.type || "";
    if (typeName.startsWith("DiT")) {
        return DIT_PRESET_DATA;
    }
    if (typeName.startsWith("SDXL")) {
        return SDXL_PRESET_DATA;
    }
    const archW = node.widgets?.find((w) => w.name === "target_architecture");
    const archVal = archW ? String(archW.value) : "SDXL";
    if (archVal.includes("Anima") || archVal.includes("Krea") || archVal.includes("Ideogram")) {
        return DIT_PRESET_DATA;
    }
    return SDXL_PRESET_DATA;
}

function lookupPresetEntry(node, presetName) {
    const catalog = getPresetCatalogForNode(node);
    return catalog[presetName] || SDXL_PRESET_DATA[presetName] || DIT_PRESET_DATA[presetName] || null;
}

function applyArchitectureWidgetLocks(node, arch, mutateBooleans = true) {
    if (!node.widgets) return;
    const disabledList = DISABLED_BY_ARCH[arch] || [];
    const disabledSet = new Set(disabledList);

    for (const w of node.widgets) {
        if (!w.name) continue;
        if (w._origLabel === undefined) {
            w._origLabel = w.label || w.name;
        }
        const shouldDisable = disabledSet.has(w.name);
        w.disabled = shouldDisable;
        if (shouldDisable) {
            w.label = "[Locked for " + String(arch || "").split(" ")[0] + "] " + w._origLabel;
            if (mutateBooleans && typeof w.value === "boolean") {
                w.value = false;
            }
        } else {
            w.label = w._origLabel;
        }
    }
}

const GUIDE_LINES = [
    ["ULTIMATE REFINER — PARAMETER & WORKFLOW REFERENCE", "#38bdf8", true],
    ["• Style Tiers (Low / Medium / High / Ultra): Progressively scales Detail Daemon,", "#cbd5e1", false],
    ["  PAG, FreeU V2, and High-Frequency Micro-Noise for Anime, Realism & Hardline.", "#94a3b8", false],
    ["• Highres / BBox Reduction (None / Medium / High / Full Bypass): Controls partial-denoise", "#34d399", false],
    ["  passes (Hires Fix / Detailers) while keeping base passes (denoise = 1.0) identical.", "#94a3b8", false],
    ["• None: Full schedule (recommended for Base Pass generation).", "#cbd5e1", false],
    ["• Medium / High Reduction: Tightens windows (0.28–0.82 / 0.38–0.78) for upscales.", "#fbbf24", false],
    ["• Full Bypass: 100% passthrough — completely bypasses all steering hooks (partial & base).", "#f472b6", false],
    ["• SDXL (EPS & V-Pred): Compatible with Illustrious, NoobAI, Pony & Photoreal.", "#a855f7", false],
    ["• DiT Mode: Supports Anima, Krea 2 RAW/Turbo, Ideogram 4 FP8, Qwen & MOSS-Image.", "#94a3b8", false]
];

function createGuideDrawerElement() {
    const box = document.createElement("div");
    box.style.cssText = [
        "display:none",
        "box-sizing:border-box",
        "width:100%",
        "padding:8px 10px",
        "background:#090c12",
        "border:1px solid #263044",
        "border-radius:6px",
        "font:10.5px/1.48 system-ui,-apple-system,sans-serif",
        "overflow:hidden",
        "user-select:text"
    ].join(";");

    for (const [txt, col, isBold] of GUIDE_LINES) {
        const row = document.createElement("div");
        row.textContent = txt;
        row.style.color = col;
        if (isBold) {
            row.style.fontWeight = "700";
            row.style.marginBottom = "3px";
        }
        box.appendChild(row);
    }
    return box;
}

function fitNodeHeightSafely(node, minW, minH) {
    const computed = typeof node.computeSize === "function" ? node.computeSize() : null;
    const targetW = Math.max(node.size?.[0] || 0, minW, computed?.[0] || 0);
    const targetH = Math.max(minH, computed?.[1] || 0);
    node.setSize([targetW, targetH]);
}

app.registerExtension({
    name: "Comfy.UltimateRefinerUI",
    async beforeRegisterNodeDef(nodeType, nodeData, appInstance) {
        if (nodeData.name === "UltimateRefinerColorAdvanced") {
            const origColorCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = origColorCreated ? origColorCreated.apply(this, arguments) : undefined;
                const node = this;
                node._isApplyingColorPreset = false;
                const presetW = node.widgets?.find((w) => w.name === "preset");
                if (presetW) {
                    const origCb = presetW.callback;
                    presetW.callback = function (value) {
                        if (origCb) origCb.apply(this, arguments);
                        const pObj = COLOR_PRESET_DATA[value];
                        if (pObj && pObj.values && value !== "Neutral / Custom Sliders Only") {
                            node._isApplyingColorPreset = true;
                            for (const [k, v] of Object.entries(pObj.values)) {
                                const tw = node.widgets?.find((w) => w.name === k);
                                if (tw) tw.value = v;
                            }
                            node._isApplyingColorPreset = false;
                            node.setDirtyCanvas(true, true);
                        }
                    };
                }
                return r;
            };
            return;
        }

        if (!REFINER_NODES.has(nodeData.name)) {
            return;
        }

        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
            const node = this;
            node._showGuideDrawer = false;
            node._isApplyingPreset = false;

            const isSimpleNode = nodeData.name.endsWith("Simple");
            const isDiTNode = nodeData.name.startsWith("DiT");

            const archWidget = node.widgets?.find((w) => w.name === "target_architecture");
            const presetWidget = node.widgets?.find((w) => w.name === "preset");

            if (archWidget) {
                const origArchCb = archWidget.callback;
                archWidget.callback = function (value) {
                    if (origArchCb) origArchCb.apply(this, arguments);
                    applyArchitectureWidgetLocks(node, value, true);
                    node.setDirtyCanvas(true, true);
                };
            }

            if (presetWidget) {
                const origCallback = presetWidget.callback;
                presetWidget.callback = function (value) {
                    if (origCallback) origCallback.apply(this, arguments);
                    const presetObj = lookupPresetEntry(node, value);
                    if (!isSimpleNode && presetObj && presetObj.values) {
                        node._isApplyingPreset = true;
                        for (const [k, v] of Object.entries(presetObj.values)) {
                            if (k === "target_architecture" && archWidget && !value.includes("Base Default")) {
                                continue;
                            }
                            const targetW = node.widgets?.find((w) => w.name === k);
                            if (targetW) {
                                targetW.value = v;
                            }
                        }
                        const effectiveArch = archWidget ? archWidget.value : (presetObj.values.target_architecture || "SDXL");
                        applyArchitectureWidgetLocks(node, effectiveArch, true);
                        node._isApplyingPreset = false;
                    }
                    node.setDirtyCanvas(true, true);
                };
            }

            if (node.widgets) {
                for (const w of node.widgets) {
                    if (w.name === "preset" || w.name === "preview_steps" || w.name === "highres_bbox_reduction" || w.name === "target_architecture") {
                        const origMetaCb = w.callback;
                        w.callback = function () {
                            if (origMetaCb) origMetaCb.apply(this, arguments);
                            node.setDirtyCanvas(true, true);
                        };
                        continue;
                    }
                    const origWCallback = w.callback;
                    w.callback = function (val) {
                        if (origWCallback) origWCallback.apply(this, arguments);
                        if (!isSimpleNode && !node._isApplyingPreset && presetWidget && presetWidget.value !== "Custom") {
                            presetWidget.value = "Custom";
                        }
                        node.setDirtyCanvas(true, true);
                    };
                }
            }

            if (!isSimpleNode) {
                applyArchitectureWidgetLocks(node, archWidget ? archWidget.value : (isDiTNode ? "Anima" : "SDXL"), false);
            }

            const GUIDE_DRAWER_H = 196;
            const guideEl = createGuideDrawerElement();
            let guideDomWidget = null;

            const guideBtn = node.addWidget("button", "Reference Guide", null, () => {
                node._showGuideDrawer = !node._showGuideDrawer;
                guideEl.style.display = node._showGuideDrawer ? "block" : "none";
                if (guideDomWidget) {
                    guideDomWidget.hidden = !node._showGuideDrawer;
                }
                const curW = Math.max(node.size?.[0] || 0, isDiTNode ? 500 : 460);
                const curH = node.size?.[1] || (isSimpleNode ? (isDiTNode ? 450 : 415) : 900);
                const computed = typeof node.computeSize === "function" ? node.computeSize() : null;
                const targetH = node._showGuideDrawer
                    ? Math.max(curH + GUIDE_DRAWER_H, computed?.[1] || 0)
                    : Math.max(260, curH - GUIDE_DRAWER_H, computed?.[1] || 0);
                node.setSize([curW, targetH]);
                node.setDirtyCanvas(true, true);
            });
            guideBtn.serialize = false;

            if (typeof node.addDOMWidget === "function") {
                guideDomWidget = node.addDOMWidget("reference_guide_drawer", "ur_guide_drawer", guideEl, {
                    serialize: false,
                    hideOnZoom: false,
                    getMinHeight: () => (node._showGuideDrawer ? GUIDE_DRAWER_H : 0),
                    getMaxHeight: () => (node._showGuideDrawer ? GUIDE_DRAWER_H + 24 : 0),
                });
                guideDomWidget.serialize = false;
                guideDomWidget.hidden = true;
                guideDomWidget.computeSize = (width) => [width, node._showGuideDrawer ? GUIDE_DRAWER_H : 0];
            }

            const initW = isSimpleNode ? (isDiTNode ? 500 : 460) : 480;
            const initH = isSimpleNode ? (isDiTNode ? 450 : 415) : (isDiTNode ? 720 : 920);
            // Fit safely to computeSize() so 51-56 widget Advanced nodes never clip bottom controls!
            fitNodeHeightSafely(node, initW, initH);
            return r;
        };

        // Restore architecture widget locks on workflow load WITHOUT mutating saved boolean values!
        const origOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
            const isSimpleNode = nodeData.name.endsWith("Simple");
            const isDiTNode = nodeData.name.startsWith("DiT");
            if (!isSimpleNode) {
                const archW = this.widgets?.find((w) => w.name === "target_architecture");
                applyArchitectureWidgetLocks(this, archW ? archW.value : (isDiTNode ? "Anima" : "SDXL"), false);
            }
            return r;
        };

        // Clean DOM teardown on node removal
        const origOnRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this.widgets) {
                for (const w of this.widgets) {
                    if (w?.name === "reference_guide_drawer" && w.element?.parentNode) {
                        w.element.parentNode.removeChild(w.element);
                    }
                }
            }
            return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
        };
    }
});
"""


def build_web_ui_js() -> str:
    """Renders the exact synced JS source for `web/js/mega_enhancer_ui.js`."""
    disabled_by_arch = {
        arch: info.get("disabled_widgets", [])
        for arch, info in MODEL_CAPABILITIES.items()
    }

    return (
        JS_TEMPLATE.replace("__DISABLED_BY_ARCH_JSON__", json.dumps(disabled_by_arch, indent=4))
        .replace("__SDXL_PRESET_DATA_JSON__", json.dumps(SDXL_PRESETS, indent=4))
        .replace("__DIT_PRESET_DATA_JSON__", json.dumps(DIT_PRESETS, indent=4))
        .replace("__COLOR_PRESET_DATA_JSON__", json.dumps(COLOR_ENHANCER_PRESETS, indent=4))
    )


def sync_web_ui_js(output_path: str = None) -> str:
    """Generates `web/js/mega_enhancer_ui.js` from `SDXL_PRESETS`, `DIT_PRESETS`, and `MODEL_CAPABILITIES`."""
    if output_path is None:
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        output_path = os.path.join(root_dir, "web", "js", "mega_enhancer_ui.js")

    js_code = build_web_ui_js()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(js_code)
    return output_path
