import { app } from "/scripts/app.js";

/**
 * Dynamic SDXL vs DiT field visibility for Ultimate Refiner - Smart Loader.
 * Compatible with ComfyUI Frontend v1.52+:
 * - In SDXL Checkpoint mode: shows ckpt_name, sampling_type, clip_skip (hides DiT UNET/CLIP fields).
 * - In DiT / Separate Loaders mode: shows unet_name, weight_dtype, clip_name, clip_name_2, clip_type
 *   (hides SDXL checkpoint/sampling/clip_skip fields).
 */
const NODE_TYPE = "UltimateRefinerSmartLoader";

const SDXL_ONLY_WIDGETS = ["ckpt_name", "sampling_type", "clip_skip", "torch_compile"];
const DIT_ONLY_WIDGETS = ["unet_name", "weight_dtype", "clip_name", "clip_name_2", "clip_type"];

const LEGACY_CLIP_SKIP_MAP = {
    "0": "Auto (-2 SDXL / -1 Other)",
    "auto": "Auto (-2 SDXL / -1 Other)",
    "-2": "-2 (SDXL / Pony / NoobAI / Illustrious)",
    "-1": "-1 (None / Last Layer)",
    "-3": "-3",
    "-4": "-4",
};

function migrateLegacyClipSkip(node) {
    if (!node || !node.widgets) return;
    const w = node.widgets.find((item) => item.name === "clip_skip");
    if (!w) return;
    const allowed = Array.isArray(w.options?.values) ? w.options.values : null;
    if (allowed && allowed.includes(w.value)) return;
    const key = String(w.value ?? "").trim().toLowerCase();
    const mapped = LEGACY_CLIP_SKIP_MAP[key];
    if (mapped && (!allowed || allowed.includes(mapped))) {
        w.value = mapped;
    } else if (allowed && allowed.length > 0 && !allowed.includes(w.value)) {
        w.value = allowed[0];
    }
}

function setWidgetVisibility(widget, visible) {
    if (!widget) return;
    if (widget._urOrigType === undefined) {
        widget._urOrigType = widget.type;
        widget._urOrigComputeSize = widget.computeSize;
        widget._urOrigDraw = widget.draw;
    }
    if (visible) {
        widget.type = widget._urOrigType;
        widget.computeSize = widget._urOrigComputeSize;
        widget.draw = widget._urOrigDraw;
        widget.hidden = false;
        widget.serialize = true;
        if (widget.inputEl) {
            widget.inputEl.style.display = "";
            widget.inputEl.hidden = false;
        }
        if (widget.element) {
            widget.element.style.display = "";
            widget.element.hidden = false;
        }
    } else {
        widget.type = "hidden";
        widget.computeSize = () => [0, -4];
        widget.draw = () => {};
        widget.hidden = true;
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
}

function syncSmartLoaderWidgets(node, resizeNode = false) {
    if (!node || !node.widgets) return;
    migrateLegacyClipSkip(node);
    const modeWidget = node.widgets.find((w) => w.name === "model_mode");
    const isDit = String(modeWidget?.value || "").startsWith("DiT");

    for (const name of SDXL_ONLY_WIDGETS) {
        setWidgetVisibility(node.widgets.find((w) => w.name === name), !isDit);
    }
    for (const name of DIT_ONLY_WIDGETS) {
        setWidgetVisibility(node.widgets.find((w) => w.name === name), isDit);
    }

    if (resizeNode) {
        const curW = Math.max(node.size?.[0] || 420, 400);
        const targetH = isDit ? 580 : 540;
        node.setSize([curW, Math.max(targetH, node.size?.[1] || targetH)]);
        node.setDirtyCanvas?.(true, true);
    } else {
        node.setDirtyCanvas?.(true, true);
    }
}

function attachSmartLoaderHooks(node) {
    if (!node || node._urSmartLoaderAttached) return;
    node._urSmartLoaderAttached = true;

    const modeW = node.widgets?.find((w) => w.name === "model_mode");
    if (modeW && !modeW._urSmartWrapped) {
        modeW._urSmartWrapped = true;
        const origCb = modeW.callback;
        modeW.callback = function () {
            const out = origCb ? origCb.apply(this, arguments) : undefined;
            syncSmartLoaderWidgets(node, true);
            return out;
        };
    }

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        syncSmartLoaderWidgets(node, false);
        requestAnimationFrame(() => syncSmartLoaderWidgets(node, false));
        return res;
    };

    syncSmartLoaderWidgets(node, true);
    requestAnimationFrame(() => syncSmartLoaderWidgets(node, false));
}

app.registerExtension({
    name: "UltimateRefiner.SmartLoaderUI",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;
        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
            attachSmartLoaderHooks(this);
            return res;
        };
    },
    nodeCreated(node) {
        if (node?.comfyClass === NODE_TYPE || node?.type === NODE_TYPE) {
            attachSmartLoaderHooks(node);
        }
    },
    loadedGraphNode(node) {
        if (node?.comfyClass === NODE_TYPE || node?.type === NODE_TYPE) {
            attachSmartLoaderHooks(node);
            syncSmartLoaderWidgets(node, false);
            setTimeout(() => syncSmartLoaderWidgets(node, false), 50);
        }
    },
});
