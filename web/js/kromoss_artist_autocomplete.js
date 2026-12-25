import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

/**
 * Live `@artist` Autocomplete for `UltimateRefinerKromossArtistEmbeddings`.
 * Queries `/ultimate_refiner/kromoss_artists` (reads safetensors header metadata only,
 * zero tensor weights loaded into RAM) and inserts `@artist_name` cleanly at the caret.
 */

const TARGET_NODE_CLASS = "UltimateRefinerKromossArtistEmbeddings";

let _popupEl = null;
let _popupStyleInjected = false;

function ensurePopupStyles() {
    if (_popupStyleInjected) return;
    _popupStyleInjected = true;
    const style = document.createElement("style");
    style.textContent = `
        .ur-ka-popup {
            position: fixed;
            z-index: 12000;
            min-width: 260px;
            max-width: 380px;
            max-height: 340px;
            overflow-y: auto;
            background: #131722;
            border: 1px solid #38bdf8;
            border-radius: 7px;
            box-shadow: 0 12px 30px rgba(0,0,0,0.65);
            font-family: Inter, system-ui, -apple-system, sans-serif;
            font-size: 12px;
            color: #e2e8f0;
            padding: 4px;
            display: none;
        }
        .ur-ka-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding: 5px 8px;
            border-radius: 4px;
            cursor: pointer;
        }
        .ur-ka-item:hover, .ur-ka-item.active {
            background: #1e293b;
            color: #7dd3fc;
        }
        .ur-ka-name {
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            font-weight: 500;
        }
        .ur-ka-count {
            font-size: 10px;
            color: #94a3b8;
            flex-shrink: 0;
        }
        .ur-ka-hint {
            padding: 6px 8px;
            font-size: 11px;
            color: #94a3b8;
        }
    `;
    document.head.appendChild(style);
}

function getOrCreatePopup() {
    ensurePopupStyles();
    if (!_popupEl) {
        _popupEl = document.createElement("div");
        _popupEl.className = "ur-ka-popup";
        document.body.appendChild(_popupEl);
    }
    return _popupEl;
}

function hidePopup() {
    if (_popupEl) _popupEl.style.display = "none";
}

function extractActiveAtQuery(value, cursorPos) {
    const upToCursor = String(value || "").slice(0, Math.max(0, cursorPos));
    // Find last '@' after start or separator (comma / newline / '(')
    const match = upToCursor.match(/(?:^|[,\n\r(])\s*@([^,\n\r:()]*)$/);
    if (!match) return null;
    const atOffset = upToCursor.lastIndexOf("@");
    if (atOffset < 0) return null;
    return {
        start: atOffset,
        end: cursorPos,
        query: match[1] || "",
    };
}

function resolveWidgetTextarea(w) {
    if (!w) return null;
    if (w.inputEl?.tagName === "TEXTAREA") return w.inputEl;
    if (w.element?.tagName === "TEXTAREA") return w.element;
    return w.element?.querySelector?.("textarea") || null;
}

function attachKromossArtistAutocomplete(node, attempt = 0) {
    if (!node || node._urKromossArtistACAttached || node._urRemoved) return;
    const artistsWidget = node.widgets?.find((w) => w.name === "artists");
    const fileWidget = node.widgets?.find((w) => w.name === "embeddings_file");
    const ta = resolveWidgetTextarea(artistsWidget);
    if (!ta) {
        if (attempt < 10) {
            node._urKaRetryTimer = setTimeout(() => attachKromossArtistAutocomplete(node, attempt + 1), 120);
        }
        return;
    }

    node._urKromossArtistACAttached = true;
    ta.dataset.urSkipTagAc = "1";

    let debounceTimer = null;
    let pollTimer = null;
    let blurTimer = null;
    let currentHits = [];
    let activeIdx = 0;
    let activeSpan = null;
    let fetchSeq = 0;

    function applyChoice(artistName) {
        if (!activeSpan) return;
        const val = ta.value || "";
        const before = val.slice(0, activeSpan.start);
        const after = val.slice(activeSpan.end);
        const inserted = `@${artistName}`;
        ta.value = `${before}${inserted}${after}`;
        const nextPos = before.length + inserted.length;
        ta.setSelectionRange(nextPos, nextPos);
        artistsWidget.value = ta.value;
        if (artistsWidget.callback) artistsWidget.callback(ta.value);
        ta.dispatchEvent(new Event("input", { bubbles: true }));
        hidePopup();
    }

    function renderPopup(hits, message = "") {
        const pop = getOrCreatePopup();
        pop.innerHTML = "";
        currentHits = hits || [];
        activeIdx = 0;

        if (message && !currentHits.length) {
            const msgEl = document.createElement("div");
            msgEl.className = "ur-ka-hint";
            msgEl.textContent = message;
            pop.appendChild(msgEl);
        } else if (!currentHits.length) {
            hidePopup();
            return;
        } else {
            currentHits.forEach((hit, idx) => {
                const row = document.createElement("div");
                row.className = `ur-ka-item${idx === activeIdx ? " active" : ""}`;
                const n = document.createElement("span");
                n.className = "ur-ka-name";
                n.textContent = `@${hit.name}`;
                const c = document.createElement("span");
                c.className = "ur-ka-count";
                c.textContent = hit.count > 0 ? `${hit.count}` : "";
                row.append(n, c);
                row.onmousedown = (e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    applyChoice(hit.name);
                };
                pop.appendChild(row);
            });
        }

        const rect = ta.getBoundingClientRect();
        pop.style.left = `${Math.max(8, Math.min(window.innerWidth - 390, rect.left))}px`;
        pop.style.top = `${Math.min(window.innerHeight - 350, rect.bottom + 4)}px`;
        pop.style.display = "block";
    }

    function updateActiveRow() {
        if (!_popupEl) return;
        const items = _popupEl.querySelectorAll(".ur-ka-item");
        items.forEach((el, i) => {
            el.classList.toggle("active", i === activeIdx);
            if (i === activeIdx) el.scrollIntoView({ block: "nearest" });
        });
    }

    async function triggerSearch() {
        clearTimeout(pollTimer);
        const span = extractActiveAtQuery(ta.value, ta.selectionStart ?? ta.value.length);
        if (!span) {
            activeSpan = null;
            hidePopup();
            return;
        }
        activeSpan = span;
        const seq = ++fetchSeq;
        const embFile = fileWidget?.value || "";
        const autoUpdW = node.widgets?.find((w) => w.name === "auto_update");
        const autoUpdParam = autoUpdW?.value === false ? "0" : "1";
        try {
            const resp = await api.fetchApi(
                `/ultimate_refiner/kromoss_artists?file=${encodeURIComponent(embFile)}&q=${encodeURIComponent(span.query)}&limit=80&auto_update=${autoUpdParam}`
            );
            if (seq !== fetchSeq) return;
            const data = await resp.json();
            if (data?.downloading) {
                renderPopup([], "Downloading artist_embeddings_nolora.safetensors (~16 MB) from Hugging Face...");
                if (document.activeElement === ta && extractActiveAtQuery(ta.value, ta.selectionStart ?? ta.value.length)) {
                    pollTimer = setTimeout(triggerSearch, 800);
                }
                return;
            }
            if (!data?.available) {
                const msg = data?.error
                    ? `Auto-Download failed: ${data.error}`
                    : "Place artist_embeddings_nolora.safetensors in models/embeddings (or select Auto-Download) for @artist autocomplete.";
                renderPopup([], msg);
                return;
            }
            const hits = Array.isArray(data.artists) ? data.artists : [];
            renderPopup(hits, hits.length ? "" : `No artist matches "${span.query}"`);
        } catch {
            if (seq === fetchSeq) hidePopup();
        }
    }

    const onInput = () => {
        clearTimeout(debounceTimer);
        clearTimeout(pollTimer);
        debounceTimer = setTimeout(triggerSearch, 90);
    };
    const onKeyDown = (e) => {
        if (!_popupEl || _popupEl.style.display !== "block" || !currentHits.length) return;
        if (e.key === "ArrowDown") {
            e.preventDefault();
            activeIdx = (activeIdx + 1) % currentHits.length;
            updateActiveRow();
        } else if (e.key === "ArrowUp") {
            e.preventDefault();
            activeIdx = (activeIdx - 1 + currentHits.length) % currentHits.length;
            updateActiveRow();
        } else if (e.key === "Enter" || e.key === "Tab") {
            e.preventDefault();
            e.stopPropagation();
            const chosen = currentHits[activeIdx];
            if (chosen) applyChoice(chosen.name);
        } else if (e.key === "Escape") {
            e.preventDefault();
            hidePopup();
        }
    };
    const onBlur = () => {
        clearTimeout(pollTimer);
        clearTimeout(blurTimer);
        blurTimer = setTimeout(hidePopup, 150);
    };

    ta.addEventListener("input", onInput);
    ta.addEventListener("keydown", onKeyDown);
    ta.addEventListener("blur", onBlur);

    const origOnRemoved = node.onRemoved;
    node.onRemoved = function () {
        this._urRemoved = true;
        clearTimeout(this._urKaRetryTimer);
        clearTimeout(debounceTimer);
        clearTimeout(pollTimer);
        clearTimeout(blurTimer);
        ta.removeEventListener("input", onInput);
        ta.removeEventListener("keydown", onKeyDown);
        ta.removeEventListener("blur", onBlur);
        hidePopup();
        return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
    };
}

app.registerExtension({
    name: "UltimateRefiner.KromossArtistAutocomplete",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== TARGET_NODE_CLASS) return;
        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated ? origCreated.apply(this, arguments) : undefined;
            setTimeout(() => attachKromossArtistAutocomplete(this), 0);
            return r;
        };
        const origGetExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (_, options) {
            if (origGetExtraMenuOptions) origGetExtraMenuOptions.apply(this, arguments);
            const selfNode = this;
            options.unshift({
                content: "↻ Check for Kromoss Artist Embeddings Update (HF)",
                callback: async () => {
                    const fw = selfNode.widgets?.find((w) => w.name === "embeddings_file");
                    try {
                        const res = await api.fetchApi("/ultimate_refiner/kromoss_artists/check_update", {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify({ file: fw?.value || "" }),
                        });
                        const data = await res.json();
                        const cnt = data?.artist_count ? `${Number(data.artist_count).toLocaleString()} artists` : "ready";
                        const msg = data?.error
                            ? `Update check failed (kept local copy): ${data.error}`
                            : data?.updated
                              ? `Updated artist_embeddings_nolora.safetensors from Hugging Face (${cnt})!`
                              : `Kromoss Artist Embeddings is already up to date (${cnt}).`;
                        app.extensionManager?.toast?.add?.({
                            severity: data?.error ? "warn" : "info",
                            summary: "Kromoss Artist Embeddings",
                            detail: msg,
                            life: 4500,
                        });
                    } catch (err) {
                        app.extensionManager?.toast?.add?.({
                            severity: "warn",
                            summary: "Kromoss Artist Embeddings",
                            detail: `Update check error: ${err?.message || err}`,
                            life: 4500,
                        });
                    }
                },
            });
        };
    },
    nodeCreated(node) {
        if (node?.comfyClass === TARGET_NODE_CLASS || node?.type === TARGET_NODE_CLASS) {
            setTimeout(() => attachKromossArtistAutocomplete(node), 0);
        }
    },
    loadedGraphNode(node) {
        if (node?.comfyClass === TARGET_NODE_CLASS || node?.type === TARGET_NODE_CLASS) {
            setTimeout(() => attachKromossArtistAutocomplete(node), 0);
        }
    },
});
