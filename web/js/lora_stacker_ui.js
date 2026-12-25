import { app } from "/scripts/app.js";

/**
 * Dynamic slot visibility & compact layout for Ultimate Refiner - LoRA Stacker.
 * Compatible with ComfyUI Frontend v1.52+ (LiteGraph & Nodes 2.0):
 * - Shows only LoRA slots 1..lora_count (default 3) so the card stays clean & compact.
 * - Hides per-slot clip_strength sliders whenever link_clip_strength is enabled.
 */
const NODE_TYPE = "UltimateRefinerLoraStacker";
const MAX_LORA_SLOTS = 10;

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

function syncLoraStackerWidgets(node, resizeNode = true) {
    if (!node || !node.widgets) return;
    const countWidget = node.widgets.find((w) => w.name === "lora_count");
    const linkWidget = node.widgets.find((w) => w.name === "link_clip_strength");
    const activeCount = Math.max(1, Math.min(MAX_LORA_SLOTS, parseInt(countWidget?.value ?? 3, 10) || 3));
    const linkClip = linkWidget ? Boolean(linkWidget.value) : true;

    for (let i = 1; i <= MAX_LORA_SLOTS; i++) {
        const showSlot = i <= activeCount;
        const wEnabled = node.widgets.find((w) => w.name === `lora_${i}_enabled`);
        const wName = node.widgets.find((w) => w.name === `lora_${i}_name`);
        const wModel = node.widgets.find((w) => w.name === `lora_${i}_model_strength`);
        const wClip = node.widgets.find((w) => w.name === `lora_${i}_clip_strength`);

        setWidgetVisibility(wEnabled, showSlot);
        setWidgetVisibility(wName, showSlot);
        setWidgetVisibility(wModel, showSlot);
        setWidgetVisibility(wClip, showSlot && !linkClip);
    }

    if (resizeNode && typeof node.computeSize === "function") {
        // Compute compact height from visible widgets + output slots
        const visibleCount = node.widgets.filter((w) => !w.hidden && w.type !== "hidden").length;
        const computed = node.computeSize();
        const curW = Math.max(node.size?.[0] || 350, 340);
        // ComfyUI widget row height ~24px + slots/header padding (~80px)
        const tightH = Math.max(140, 82 + visibleCount * 24);
        const targetH = Math.min(computed[1] || tightH, tightH + 24);
        node.setSize([curW, Math.max(tightH, targetH)]);
        node.setDirtyCanvas?.(true, true);
    }
}

function attachLoraStackerHooks(node) {
    if (!node || node._urLoraAttached) return;
    node._urLoraAttached = true;

    const wrapTrigger = (widgetName) => {
        const w = node.widgets?.find((x) => x.name === widgetName);
        if (!w || w._urLoraWrapped) return;
        w._urLoraWrapped = true;
        const origCb = w.callback;
        w.callback = function () {
            const out = origCb ? origCb.apply(this, arguments) : undefined;
            syncLoraStackerWidgets(node, true);
            return out;
        };
    };

    wrapTrigger("lora_count");
    wrapTrigger("link_clip_strength");

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        syncLoraStackerWidgets(node, true);
        node._urLsRaf = requestAnimationFrame(() => {
            if (!node._urRemoved) syncLoraStackerWidgets(node, true);
        });
        return res;
    };

    const origOnRemoved = node.onRemoved;
    node.onRemoved = function () {
        this._urRemoved = true;
        if (this._urLsRaf) cancelAnimationFrame(this._urLsRaf);
        return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
    };

    syncLoraStackerWidgets(node, true);
    node._urLsRaf = requestAnimationFrame(() => {
        if (!node._urRemoved) syncLoraStackerWidgets(node, true);
    });
}

app.registerExtension({
    name: "UltimateRefiner.LoraStackerUI",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;
        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
            attachLoraStackerHooks(this);
            return res;
        };
    },
    nodeCreated(node) {
        if (node?.comfyClass === NODE_TYPE || node?.type === NODE_TYPE) {
            attachLoraStackerHooks(node);
        }
    },
    loadedGraphNode(node) {
        if (node?.comfyClass === NODE_TYPE || node?.type === NODE_TYPE) {
            attachLoraStackerHooks(node);
            syncLoraStackerWidgets(node, true);
            setTimeout(() => syncLoraStackerWidgets(node, true), 50);
        }
    },
});
