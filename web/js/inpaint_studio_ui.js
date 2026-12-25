import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

/**
 * Ultimate Refiner — Inpaint Studio Lazy Eager Stub (`web/js/inpaint_studio_ui.js`)
 *
 * Keeps ComfyUI startup lightweight (~2.5 KB) by deferring the full Krita-style
 * modal (`./modals/inpaint_studio_modal.mjs`) until the user actually opens it.
 */

let _modalModulePromise = null;

function loadInpaintStudioModal() {
    if (!_modalModulePromise) {
        _modalModulePromise = import("./modals/inpaint_studio_modal.mjs").catch((err) => {
            _modalModulePromise = null;
            throw err;
        });
    }
    return _modalModulePromise;
}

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

async function openInpaintStudioLazy(node) {
    try {
        const mod = await loadInpaintStudioModal();
        return await mod.openInpaintStudioFromNode(node);
    } catch (err) {
        console.error("[Ultimate Refiner Inpaint Studio] Failed to load modal module:", err);
        alert(`Ultimate Refiner Inpaint Studio failed to load: ${err?.message || err}`);
    }
}

window.__urOpenInpaintStudio = openInpaintStudioLazy;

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
                openInpaintStudioLazy(node);
            },
        };
        if (insertIdx >= 0) {
            options.splice(insertIdx + 1, 0, menuItem);
        } else {
            options.push(null, menuItem);
        }
    } catch {}
}

app.registerExtension({
    name: "UltimateRefiner.InpaintStudio",

    async beforeRegisterNodeDef(nodeType) {
        if (nodeType.prototype._urInpaintProtoPatched) return;
        nodeType.prototype._urInpaintProtoPatched = true;
        const origGetExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (_, options) {
            const res = origGetExtraMenuOptions ? origGetExtraMenuOptions.apply(this, arguments) : undefined;
            injectStudioMenuOption(this, options);
            return res;
        };
    },

    nodeCreated(node) {
        // Only patch nodes that define an own-property override shadowing the prototype hook
        if (
            Object.prototype.hasOwnProperty.call(node, "getExtraMenuOptions") &&
            typeof node.getExtraMenuOptions === "function" &&
            !node._urInpaintMenuPatched
        ) {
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
