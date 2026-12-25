import { app } from "/scripts/app.js";

/**
 * ComfyUI Ultimate Refiner — Regional Prompter Studio Lazy Eager Stub (`web/js/regional_prompter_ui.js`)
 *
 * Keeps ComfyUI startup lightweight (~2.2 KB) by deferring the full Regional Studio
 * inline/modal bundle (`./modals/regional_prompter_modal.mjs`) until a Regional Prompter
 * node is actually added or loaded into a workflow.
 */

const NODE_TYPE_STUDIO = "UltimateRefinerRegionalPrompter";
const NODE_TYPE_DIT_STUDIO = "UltimateRefinerDiTRegionalPrompter";
const STUDIO_NODE_TYPES = new Set([NODE_TYPE_STUDIO, NODE_TYPE_DIT_STUDIO]);

let _regionalModulePromise = null;

function loadRegionalStudioModule() {
    if (!_regionalModulePromise) {
        _regionalModulePromise = import("./modals/regional_prompter_modal.mjs").catch((err) => {
            _regionalModulePromise = null;
            throw err;
        });
    }
    return _regionalModulePromise;
}

function hideRawWidgetsEarly(node) {
    if (!node?.widgets) return;
    for (const name of ["studio_json", "split_prompt"]) {
        const w = node.widgets.find((x) => x && x.name === name);
        if (!w) continue;
        w.type = "hidden";
        w.hidden = true;
        w.computeSize = () => [0, -4];
        w.draw = () => {};
        w.serialize = true;
        if (w.inputEl) {
            w.inputEl.style.display = "none";
            w.inputEl.hidden = true;
        }
        if (w.element) {
            w.element.style.display = "none";
            w.element.hidden = true;
        }
    }
}

function attachLazyRegionalWidget(node) {
    if (!node || node._urRegionalBooting || node._urRegionalAttached || node._urRemoved) return;
    node._urRegionalBooting = true;
    hideRawWidgetsEarly(node);

    const origOnRemoved = node.onRemoved;
    node.onRemoved = function () {
        node._urRemoved = true;
        if (origOnRemoved) return origOnRemoved.apply(this, arguments);
    };

    const origOnExecuted = node.onExecuted;
    node.onExecuted = function (message) {
        if (!node._urRegionalAttached && message?.reference_preview?.[0]) {
            node._urPendingRefPreview = message.reference_preview[0];
        }
        if (origOnExecuted) return origOnExecuted.apply(this, arguments);
    };

    loadRegionalStudioModule()
        .then((mod) => {
            if (!node._urRemoved) {
                mod.attachInlineStudioWidget(node);
            }
        })
        .catch((err) => {
            node._urRegionalBooting = false;
            console.error("[Ultimate Refiner Regional Studio] Failed to load studio module:", err);
        });
}

app.registerExtension({
    name: "UltimateRefiner.RegionalPrompterStudio",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!STUDIO_NODE_TYPES.has(nodeData?.name)) return;
        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
            attachLazyRegionalWidget(this);
            return res;
        };
    },

    nodeCreated(node) {
        if (STUDIO_NODE_TYPES.has(node?.comfyClass) || STUDIO_NODE_TYPES.has(node?.type)) {
            attachLazyRegionalWidget(node);
        }
    },
});
