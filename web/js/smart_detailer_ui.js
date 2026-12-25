import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

/**
 * SAM 3.1 LoRA Embedded Concept Tags — Shared Autocomplete, Tickbox Menu & Smart Detailer UI.
 *
 * Automatically reads embedded concept tags from any SAM 3.1 LoRA `.safetensors` header via
 * `/ultimate_refiner/sam3_lora_tags` and provides:
 * 1. Dynamic quick pills (top concepts from the selected LoRA)
 * 2. Live comma-aware autocomplete (searches concepts + aliases, keyboard Up/Down/Enter/Tab)
 * 3. Searchable grouped multi-select tickbox popover (scales effortlessly to 100-500+ concepts)
 *
 * Shared cleanly by both `UltimateRefinerSmartDetailer` and `Inpaint Studio (✨ Smart Mask)`.
 */

const NODE_TYPE = "UltimateRefinerSmartDetailer";
const CUSTOM_HINT_PRESET_PREFIX = "Custom Hint";
const _TAG_INFO_CACHE = new Map();
const _INFLIGHT_TAG_PROBES = new Map();
let _ACTIVE_PICKER_CLOSE = null;

// ---------------------------------------------------------------------------
// Styles (injected once into document.head)
// ---------------------------------------------------------------------------

export function ensureSam3TagPickerStyles() {
    if (document.getElementById("ur-sam3-tag-picker-styles")) return;
    const style = document.createElement("style");
    style.id = "ur-sam3-tag-picker-styles";
    style.textContent = `
        .ur-sam3-ac-popup {
            position: fixed;
            z-index: 100080;
            background: #0f172a;
            border: 1px solid #38bdf8;
            border-radius: 7px;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.55);
            max-height: 230px;
            overflow-y: auto;
            min-width: 210px;
            max-width: 340px;
            padding: 3px;
            font-family: Inter, system-ui, -apple-system, sans-serif;
            font-size: 12px;
            color: #e2e8f0;
        }
        .ur-sam3-ac-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 5px 8px;
            border-radius: 5px;
            cursor: pointer;
            user-select: none;
        }
        .ur-sam3-ac-item:hover,
        .ur-sam3-ac-item.active {
            background: rgba(56, 189, 248, 0.22);
            color: #f8fafc;
        }
        .ur-sam3-ac-name {
            font-weight: 500;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .ur-sam3-ac-meta {
            font-size: 10px;
            color: #94a3b8;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .ur-sam3-picker-popover {
            position: fixed;
            z-index: 100090;
            width: 380px;
            max-width: calc(100vw - 24px);
            max-height: min(490px, calc(100vh - 24px));
            display: flex;
            flex-direction: column;
            background: #0f172a;
            border: 1px solid #334155;
            border-radius: 10px;
            box-shadow: 0 18px 44px rgba(0, 0, 0, 0.68);
            color: #e2e8f0;
            font-family: Inter, system-ui, -apple-system, sans-serif;
            font-size: 12px;
            overflow: hidden;
        }
        .ur-sam3-picker-hdr {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 9px 11px 7px;
            background: #131c31;
            border-bottom: 1px solid #1e293b;
        }
        .ur-sam3-picker-title {
            font-weight: 600;
            font-size: 12.5px;
            color: #f1f5f9;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .ur-sam3-picker-badge {
            font-size: 10px;
            font-weight: 600;
            padding: 1px 6px;
            border-radius: 999px;
            background: rgba(56, 189, 248, 0.18);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.35);
        }
        .ur-sam3-picker-badge.base {
            background: rgba(148, 163, 184, 0.14);
            color: #cbd5e1;
            border-color: rgba(148, 163, 184, 0.25);
        }
        .ur-sam3-picker-close {
            background: transparent;
            border: none;
            color: #94a3b8;
            font-size: 16px;
            line-height: 1;
            cursor: pointer;
            padding: 2px 5px;
            border-radius: 4px;
        }
        .ur-sam3-picker-close:hover {
            background: rgba(255, 255, 255, 0.08);
            color: #f8fafc;
        }
        .ur-sam3-picker-search-wrap {
            padding: 8px 10px 6px;
            border-bottom: 1px solid #1e293b;
            display: flex;
            flex-direction: column;
            gap: 5px;
            background: #0f172a;
        }
        .ur-sam3-picker-search {
            width: 100%;
            box-sizing: border-box;
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 6px;
            color: #f1f5f9;
            padding: 5px 8px;
            font-size: 12px;
            outline: none;
        }
        .ur-sam3-picker-search:focus {
            border-color: #38bdf8;
        }
        .ur-sam3-picker-subbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 10.5px;
            color: #94a3b8;
        }
        .ur-sam3-picker-body {
            flex: 1 1 auto;
            overflow-y: auto;
            padding: 8px 10px;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        .ur-sam3-picker-group-hdr {
            font-size: 10.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #94a3b8;
            margin-bottom: 5px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .ur-sam3-picker-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
        }
        .ur-sam3-chip {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 3px 8px;
            border-radius: 999px;
            border: 1px solid #334155;
            background: #1e293b;
            color: #e2e8f0;
            font-size: 11px;
            cursor: pointer;
            user-select: none;
            transition: background 0.12s, border-color 0.12s;
        }
        .ur-sam3-chip:hover {
            border-color: #64748b;
            background: #263449;
        }
        .ur-sam3-chip.checked {
            border-color: #38bdf8;
            background: rgba(56, 189, 248, 0.2);
            color: #f0f9ff;
        }
        .ur-sam3-chip input[type="checkbox"] {
            margin: 0;
            width: 12px;
            height: 12px;
            accent-color: #38bdf8;
            cursor: pointer;
        }
        .ur-sam3-chip-cnt {
            font-size: 9.5px;
            color: #94a3b8;
        }
        .ur-sam3-chip.checked .ur-sam3-chip-cnt {
            color: #bae6fd;
        }
        .ur-sam3-picker-ftr {
            padding: 8px 10px;
            border-top: 1px solid #1e293b;
            background: #131c31;
            display: flex;
            flex-direction: column;
            gap: 6px;
        }
        .ur-sam3-picker-ftr-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
        }
        .ur-sam3-btn {
            background: #1e293b;
            border: 1px solid #334155;
            color: #e2e8f0;
            border-radius: 6px;
            padding: 4px 9px;
            font-size: 11.5px;
            cursor: pointer;
            font-weight: 500;
        }
        .ur-sam3-btn:hover {
            background: #2b3b52;
            border-color: #475569;
        }
        .ur-sam3-btn.primary {
            background: #0284c7;
            border-color: #38bdf8;
            color: #f8fafc;
        }
        .ur-sam3-btn.primary:hover {
            background: #0369a1;
        }
        .ur-sam3-btn.xs {
            padding: 2px 6px;
            font-size: 10.5px;
            border-radius: 5px;
        }
        .ur-sam3-btn.pill-active {
            background: rgba(56, 189, 248, 0.24);
            border-color: #38bdf8;
            color: #f0f9ff;
        }
        .ur-sam3-node-bar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 4px;
            padding: 4px 6px;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid #334155;
            border-radius: 6px;
            box-sizing: border-box;
            width: 100%;
            font-family: Inter, system-ui, -apple-system, sans-serif;
        }
        .ur-sam3-node-bar.has-lora {
            border-color: rgba(56, 189, 248, 0.55);
        }
    `;
    document.head.appendChild(style);
}

// ---------------------------------------------------------------------------
// Prompt Token Helpers (preserves `:N` max-count suffixes for Smart Detailer)
// ---------------------------------------------------------------------------

export function parseSam3PromptTokens(raw) {
    const out = [];
    const seen = new Set();
    for (const part of String(raw || "").split(",")) {
        const trimmed = part.trim();
        if (!trimmed) continue;
        const m = trimmed.match(/^(.+?)(\s*:\s*[\d.]+)$/);
        const concept = (m ? m[1] : trimmed).trim();
        const suffix = m ? m[2].replace(/\s+/g, "") : "";
        const low = concept.toLowerCase();
        if (concept && !seen.has(low)) {
            seen.add(low);
            out.push({ raw: trimmed, concept, suffix, low });
        }
    }
    return out;
}

export function getSelectedConceptSet(raw) {
    return new Set(parseSam3PromptTokens(raw).map((t) => t.low));
}

export function toggleConceptInPrompt(currentStr, concept, appendOnly = false) {
    const tokens = parseSam3PromptTokens(currentStr);
    const targetLow = String(concept || "").trim().toLowerCase();
    if (!targetLow) return currentStr;
    const idx = tokens.findIndex((t) => t.low === targetLow);
    if (idx >= 0) {
        if (appendOnly) return tokens.map((t) => t.concept + t.suffix).join(", ");
        tokens.splice(idx, 1);
    } else {
        tokens.push({ concept: String(concept).trim(), suffix: "", low: targetLow });
    }
    return tokens.map((t) => t.concept + t.suffix).join(", ");
}

export function applyConceptSelectionToPrompt(currentStr, selectedLowSet, allKnownConcepts) {
    const knownLow = new Set((allKnownConcepts || []).map((c) => String(c).trim().toLowerCase()));
    const existing = parseSam3PromptTokens(currentStr);
    const kept = [];
    const present = new Set();
    for (const tok of existing) {
        if (!knownLow.has(tok.low) || selectedLowSet.has(tok.low)) {
            kept.push(tok.concept + tok.suffix);
            present.add(tok.low);
        }
    }
    for (const c of allKnownConcepts || []) {
        const low = String(c).trim().toLowerCase();
        if (selectedLowSet.has(low) && !present.has(low)) {
            kept.push(String(c).trim());
            present.add(low);
        }
    }
    return kept.join(", ");
}

// ---------------------------------------------------------------------------
// Metadata Fetcher (cached in-memory per LoRA name)
// ---------------------------------------------------------------------------

export async function fetchSam3LoraTags(loraName, catalogMap = null, forceRefresh = false) {
    const key = String(loraName || "").trim() || "None (Base SAM 3.1)";
    if (!forceRefresh && catalogMap && catalogMap[key]) {
        _TAG_INFO_CACHE.set(key, catalogMap[key]);
        return catalogMap[key];
    }
    if (!forceRefresh && _TAG_INFO_CACHE.has(key)) {
        return _TAG_INFO_CACHE.get(key);
    }
    if (!forceRefresh && _INFLIGHT_TAG_PROBES.has(key)) {
        return _INFLIGHT_TAG_PROBES.get(key);
    }
    const probe = (async () => {
        try {
            const url = `/ultimate_refiner/sam3_lora_tags?name=${encodeURIComponent(key)}`;
            const res = await api.fetchApi(url);
            const data = await res.json();
            if (data && data.ok !== false) {
                _TAG_INFO_CACHE.set(key, data);
                return data;
            }
        } catch (err) {
            console.warn("[Ultimate Refiner] Failed to fetch SAM 3.1 LoRA tags:", err);
        }
        return {
            name: key,
            has_embedded_tags: false,
            source: "fallback",
            concepts: ["face", "animal head", "eye", "muzzle", "ears", "paw", "hand", "foot", "hoof", "tail", "wings", "horns"],
            groups: {
                "Common Concepts": ["face", "animal head", "eye", "muzzle", "ears", "paw", "hand", "foot", "hoof", "tail", "wings", "horns"],
            },
            quick_pills: [
                { label: "Face", prompt: "anthro face, face" },
                { label: "Eyes", prompt: "eye" },
                { label: "Muzzle", prompt: "muzzle, snout, beak" },
                { label: "Paw", prompt: "paw, hand" },
                { label: "Foot", prompt: "foot, hoof" },
                { label: "Wings", prompt: "wings" },
                { label: "Horns", prompt: "horns, antlers" },
                { label: "Tail", prompt: "tail" },
            ],
            counts: {},
            aliases: {},
        };
    })();
    _INFLIGHT_TAG_PROBES.set(key, probe);
    try {
        return await probe;
    } finally {
        _INFLIGHT_TAG_PROBES.delete(key);
    }
}

// ---------------------------------------------------------------------------
// Comma-Aware Live Autocomplete (handles 100-500+ concepts + aliases)
// ---------------------------------------------------------------------------

function _getActiveCommaSegment(value, caretPos) {
    const pos = typeof caretPos === "number" ? caretPos : value.length;
    const before = value.slice(0, pos);
    const after = value.slice(pos);
    const lastComma = before.lastIndexOf(",");
    const nextCommaRel = after.indexOf(",");
    const segStart = lastComma >= 0 ? lastComma + 1 : 0;
    const segEnd = nextCommaRel >= 0 ? pos + nextCommaRel : value.length;
    const rawSeg = value.slice(segStart, segEnd);
    const query = rawSeg.replace(/\s*:\s*[\d.]*$/, "").trim().toLowerCase();
    return { segStart, segEnd, query };
}

function _rankConceptMatches(tagInfo, query, existingSet, limit = 25) {
    const concepts = Array.isArray(tagInfo?.concepts) ? tagInfo.concepts : [];
    const aliases = tagInfo?.aliases && typeof tagInfo.aliases === "object" ? tagInfo.aliases : {};
    const counts = tagInfo?.counts && typeof tagInfo.counts === "object" ? tagInfo.counts : {};
    const q = String(query || "").trim().toLowerCase();

    const scored = [];
    for (let i = 0; i < concepts.length; i++) {
        const c = String(concepts[i]);
        const low = c.toLowerCase();
        let rank = 999;
        let matchedAlias = "";

        if (!q) {
            rank = 10;
        } else if (low === q) {
            rank = 0;
        } else if (low.startsWith(q)) {
            rank = 1;
        } else if (low.includes(q)) {
            rank = 2;
        } else {
            const als = Array.isArray(aliases[c]) ? aliases[c] : [];
            for (const a of als) {
                const alow = String(a).toLowerCase();
                if (alow.startsWith(q)) {
                    rank = 3;
                    matchedAlias = String(a);
                    break;
                }
                if (alow.includes(q)) {
                    rank = 4;
                    matchedAlias = String(a);
                }
            }
        }
        if (rank < 999) {
            const alreadyUsed = existingSet.has(low) ? 1 : 0;
            const cnt = Number(counts[c] || 0);
            scored.push({ concept: c, rank, alreadyUsed, cnt, idx: i, matchedAlias });
        }
    }

    scored.sort((a, b) => {
        if (a.rank !== b.rank) return a.rank - b.rank;
        if (a.alreadyUsed !== b.alreadyUsed) return a.alreadyUsed - b.alreadyUsed;
        if (b.cnt !== a.cnt) return b.cnt - a.cnt;
        return a.idx - b.idx;
    });
    return scored.slice(0, limit);
}

export function attachSam3ConceptAutocomplete(inputEl, getTagInfo, onCommit) {
    if (!inputEl || inputEl._urSam3AcAttached) return;
    ensureSam3TagPickerStyles();
    inputEl._urSam3AcAttached = true;

    let popup = null;
    let items = [];
    let activeIdx = 0;

    const closePopup = () => {
        if (popup) {
            popup.remove();
            popup = null;
        }
        items = [];
        activeIdx = 0;
    };

    const commitItem = (concept) => {
        const val = String(inputEl.value || "");
        const caret = inputEl.selectionStart ?? val.length;
        const { segStart, segEnd } = _getActiveCommaSegment(val, caret);
        const prefix = val.slice(0, segStart);
        const suffix = val.slice(segEnd);
        const leadSpace = segStart > 0 ? " " : "";
        const nextVal = `${prefix}${leadSpace}${concept}${suffix}`;
        inputEl.value = nextVal;
        const newCaret = (prefix + leadSpace + concept).length;
        try {
            inputEl.setSelectionRange(newCaret, newCaret);
        } catch (_) {}
        closePopup();
        if (typeof onCommit === "function") onCommit(nextVal, concept);
        inputEl.dispatchEvent(new Event("input", { bubbles: true }));
    };

    const renderPopup = () => {
        const tagInfo = typeof getTagInfo === "function" ? getTagInfo() : null;
        if (!tagInfo || !Array.isArray(tagInfo.concepts) || tagInfo.concepts.length === 0) {
            closePopup();
            return;
        }
        const val = String(inputEl.value || "");
        const caret = inputEl.selectionStart ?? val.length;
        const { query } = _getActiveCommaSegment(val, caret);
        const existingSet = getSelectedConceptSet(val);
        items = _rankConceptMatches(tagInfo, query, existingSet, 25);
        if (!items.length) {
            closePopup();
            return;
        }
        if (activeIdx >= items.length) activeIdx = 0;

        if (!popup) {
            popup = document.createElement("div");
            popup.className = "ur-sam3-ac-popup";
            document.body.appendChild(popup);
        }
        const rect = inputEl.getBoundingClientRect();
        const spaceBelow = window.innerHeight - rect.bottom - 10;
        const popW = Math.max(rect.width, 230);
        popup.style.width = `${Math.min(popW, 340)}px`;
        popup.style.left = `${Math.max(8, Math.min(rect.left, window.innerWidth - Math.min(popW, 340) - 8))}px`;
        if (spaceBelow < 160 && rect.top > 200) {
            popup.style.top = "";
            popup.style.bottom = `${window.innerHeight - rect.top + 4}px`;
        } else {
            popup.style.bottom = "";
            popup.style.top = `${rect.bottom + 4}px`;
        }

        popup.innerHTML = "";
        items.forEach((it, idx) => {
            const row = document.createElement("div");
            row.className = "ur-sam3-ac-item" + (idx === activeIdx ? " active" : "");
            const left = document.createElement("span");
            left.className = "ur-sam3-ac-name";
            left.textContent = it.concept;
            const right = document.createElement("span");
            right.className = "ur-sam3-ac-meta";
            const metaParts = [];
            if (it.matchedAlias) metaParts.push(`≈ ${it.matchedAlias}`);
            if (it.cnt > 0) metaParts.push(`${it.cnt}`);
            if (it.alreadyUsed) metaParts.push("✓");
            right.textContent = metaParts.join(" · ");
            row.append(left, right);
            row.onmousedown = (ev) => {
                ev.preventDefault();
                ev.stopPropagation();
                commitItem(it.concept);
            };
            popup.appendChild(row);
        });
    };

    inputEl.addEventListener("input", () => {
        activeIdx = 0;
        renderPopup();
    });
    inputEl.addEventListener("focus", () => {
        activeIdx = 0;
        renderPopup();
    });
    inputEl.addEventListener("blur", () => {
        setTimeout(closePopup, 140);
    });
    inputEl.addEventListener(
        "keydown",
        (ev) => {
            if (!popup || !items.length) return;
            if (ev.key === "ArrowDown") {
                ev.preventDefault();
                ev.stopPropagation();
                activeIdx = (activeIdx + 1) % items.length;
                renderPopup();
            } else if (ev.key === "ArrowUp") {
                ev.preventDefault();
                ev.stopPropagation();
                activeIdx = (activeIdx - 1 + items.length) % items.length;
                renderPopup();
            } else if (ev.key === "Tab" || (ev.key === "Enter" && items[activeIdx])) {
                // Only hijack Enter if the user is typing a partial query or navigated the menu
                const val = String(inputEl.value || "");
                const { query } = _getActiveCommaSegment(val, inputEl.selectionStart ?? val.length);
                const exactAlready = items[activeIdx] && items[activeIdx].concept.toLowerCase() === query;
                if (ev.key === "Tab" || (query && !exactAlready)) {
                    ev.preventDefault();
                    ev.stopPropagation();
                    ev.stopImmediatePropagation?.();
                    commitItem(items[activeIdx].concept);
                } else {
                    closePopup();
                }
            } else if (ev.key === "Escape") {
                ev.preventDefault();
                ev.stopPropagation();
                closePopup();
            }
        },
        true
    );
}

// ---------------------------------------------------------------------------
// Searchable Grouped Multi-Select Tickbox Popover (Scales to 100-500+ Concepts)
// ---------------------------------------------------------------------------

export function openSam3ConceptPickerPopover({
    anchorEl,
    tagInfo,
    currentPrompt = "",
    showRunMaskButton = false,
    showCustomModeToggle = false,
    defaultSwitchCustomMode = true,
    onChange = null,
    onRunMask = null,
    onRunGroup = null,
}) {
    ensureSam3TagPickerStyles();
    if (typeof _ACTIVE_PICKER_CLOSE === "function") {
        _ACTIVE_PICKER_CLOSE();
    }

    const info = tagInfo || {};
    const allConcepts = Array.isArray(info.concepts) ? info.concepts : [];
    const groupsObj = info.groups && typeof info.groups === "object" && Object.keys(info.groups).length
        ? info.groups
        : { Concepts: allConcepts };
    const counts = info.counts && typeof info.counts === "object" ? info.counts : {};
    const aliases = info.aliases && typeof info.aliases === "object" ? info.aliases : {};

    let workingPrompt = String(currentPrompt || "");
    const selectedLow = getSelectedConceptSet(workingPrompt);
    let switchCustomMode = Boolean(defaultSwitchCustomMode);

    const pop = document.createElement("div");
    pop.className = "ur-sam3-picker-popover";

    // Header
    const hdr = document.createElement("div");
    hdr.className = "ur-sam3-picker-hdr";
    const titleWrap = document.createElement("div");
    titleWrap.className = "ur-sam3-picker-title";
    const titleTxt = document.createElement("span");
    titleTxt.textContent = info.has_embedded_tags ? "🏷️ LoRA Concepts" : "🏷️ SAM 3.1 Concepts";
    const badge = document.createElement("span");
    badge.className = "ur-sam3-picker-badge" + (info.has_embedded_tags ? "" : " base");
    badge.textContent = info.has_embedded_tags
        ? `${allConcepts.length} embedded`
        : `${allConcepts.length} base`;
    titleWrap.append(titleTxt, badge);

    const btnClose = document.createElement("button");
    btnClose.className = "ur-sam3-picker-close";
    btnClose.textContent = "×";
    btnClose.title = "Close (Esc)";
    hdr.append(titleWrap, btnClose);
    pop.appendChild(hdr);

    // Search + subbar
    const searchWrap = document.createElement("div");
    searchWrap.className = "ur-sam3-picker-search-wrap";
    const searchInp = document.createElement("input");
    searchInp.type = "text";
    searchInp.className = "ur-sam3-picker-search";
    searchInp.placeholder = `Search ${allConcepts.length} concepts or aliases...`;

    const subbar = document.createElement("div");
    subbar.className = "ur-sam3-picker-subbar";
    const statusSpan = document.createElement("span");
    const recSpan = document.createElement("span");
    if (info.recommended_strength != null) {
        recSpan.textContent = `Rec. strength: ${Math.round(Number(info.recommended_strength) * 100)}%`;
        recSpan.style.color = "#7dd3fc";
    } else if (info.name && info.has_embedded_tags) {
        recSpan.textContent = String(info.name).replace(/\.safetensors$/i, "");
    }
    subbar.append(statusSpan, recSpan);
    searchWrap.append(searchInp, subbar);
    pop.appendChild(searchWrap);

    // Scrollable body
    const body = document.createElement("div");
    body.className = "ur-sam3-picker-body";
    pop.appendChild(body);

    // Footer
    const ftr = document.createElement("div");
    ftr.className = "ur-sam3-picker-ftr";

    if (showCustomModeToggle) {
        const modeLbl = document.createElement("label");
        modeLbl.style.display = "flex";
        modeLbl.style.alignItems = "center";
        modeLbl.style.gap = "6px";
        modeLbl.style.fontSize = "11px";
        modeLbl.style.color = "#cbd5e1";
        modeLbl.style.cursor = "pointer";
        const modeChk = document.createElement("input");
        modeChk.type = "checkbox";
        modeChk.checked = switchCustomMode;
        modeChk.style.accentColor = "#38bdf8";
        modeChk.onchange = () => {
            switchCustomMode = modeChk.checked;
        };
        const modeTxt = document.createElement("span");
        modeTxt.textContent = "Auto-switch target_area to Custom Hint";
        modeLbl.append(modeChk, modeTxt);
        ftr.appendChild(modeLbl);
    }

    const ftrRow = document.createElement("div");
    ftrRow.className = "ur-sam3-picker-ftr-row";
    const btnClear = document.createElement("button");
    btnClear.className = "ur-sam3-btn";
    btnClear.textContent = "Clear";

    const rightBtns = document.createElement("div");
    rightBtns.style.display = "flex";
    rightBtns.style.gap = "6px";

    const btnDone = document.createElement("button");
    btnDone.className = "ur-sam3-btn" + (showRunMaskButton ? "" : " primary");
    btnDone.textContent = "Done";

    let btnRun = null;
    if (showRunMaskButton) {
        btnRun = document.createElement("button");
        btnRun.className = "ur-sam3-btn primary";
        btnRun.textContent = "✨ Mask Selected";
        rightBtns.append(btnDone, btnRun);
    } else {
        rightBtns.append(btnDone);
    }
    ftrRow.append(btnClear, rightBtns);
    ftr.appendChild(ftrRow);
    pop.appendChild(ftr);

    const syncPromptOut = () => {
        workingPrompt = applyConceptSelectionToPrompt(workingPrompt, selectedLow, allConcepts);
        if (typeof onChange === "function") {
            onChange(workingPrompt, { switchCustomMode, selectedCount: selectedLow.size });
        }
        if (btnRun) {
            btnRun.textContent = selectedLow.size > 0 ? `✨ Mask Selected (${selectedLow.size})` : "✨ Mask";
        }
    };

    const renderGroups = () => {
        const q = searchInp.value.trim().toLowerCase();
        body.innerHTML = "";
        let shownCount = 0;

        for (const [gName, gList] of Object.entries(groupsObj)) {
            if (!Array.isArray(gList) || !gList.length) continue;
            const filtered = gList.filter((c) => {
                if (!q) return true;
                const low = String(c).toLowerCase();
                if (low.includes(q) || gName.toLowerCase().includes(q)) return true;
                const als = Array.isArray(aliases[c]) ? aliases[c] : [];
                return als.some((a) => String(a).toLowerCase().includes(q));
            });
            if (!filtered.length) continue;
            shownCount += filtered.length;

            const sec = document.createElement("div");
            const ghdr = document.createElement("div");
            ghdr.className = "ur-sam3-picker-group-hdr";
            const gLabel = document.createElement("span");
            gLabel.textContent = `${gName} (${filtered.length})`;
            const gActions = document.createElement("span");
            gActions.style.display = "inline-flex";
            gActions.style.alignItems = "center";
            gActions.style.gap = "4px";

            const allGroupChecked = filtered.every((c) => selectedLow.has(String(c).toLowerCase()));
            const btnToggleGrp = document.createElement("button");
            btnToggleGrp.type = "button";
            btnToggleGrp.className = "ur-sam3-btn xs";
            btnToggleGrp.style.textTransform = "none";
            btnToggleGrp.style.letterSpacing = "0";
            btnToggleGrp.textContent = allGroupChecked ? "Uncheck group" : "Check group";
            btnToggleGrp.title = `Select or clear all ${filtered.length} concepts in "${gName}" as separate prompts`;
            btnToggleGrp.onclick = (ev) => {
                ev.preventDefault();
                ev.stopPropagation();
                for (const c of filtered) {
                    const low = String(c).toLowerCase();
                    if (allGroupChecked) selectedLow.delete(low);
                    else selectedLow.add(low);
                }
                syncPromptOut();
                renderGroups();
            };
            gActions.appendChild(btnToggleGrp);

            if (showRunMaskButton && typeof onRunGroup === "function") {
                const btnMaskGrp = document.createElement("button");
                btnMaskGrp.type = "button";
                btnMaskGrp.className = "ur-sam3-btn xs primary";
                btnMaskGrp.style.textTransform = "none";
                btnMaskGrp.style.letterSpacing = "0";
                btnMaskGrp.textContent = "✨ Mask Group";
                btnMaskGrp.title = `Query all ${filtered.length} concepts in "${gName}" as separate SAM prompts and union surviving masks`;
                btnMaskGrp.onclick = (ev) => {
                    ev.preventDefault();
                    ev.stopPropagation();
                    const members = filtered.map((c) => String(c).trim()).filter(Boolean);
                    close();
                    if (members.length) onRunGroup(gName, members);
                };
                gActions.appendChild(btnMaskGrp);
            }

            ghdr.append(gLabel, gActions);
            sec.appendChild(ghdr);

            const chipWrap = document.createElement("div");
            chipWrap.className = "ur-sam3-picker-chips";

            for (const c of filtered) {
                const low = String(c).toLowerCase();
                const isChecked = selectedLow.has(low);
                const chip = document.createElement("label");
                chip.className = "ur-sam3-chip" + (isChecked ? " checked" : "");
                const als = Array.isArray(aliases[c]) && aliases[c].length ? `Aliases: ${aliases[c].join(", ")}` : "";
                chip.title = als || c;

                const cb = document.createElement("input");
                cb.type = "checkbox";
                cb.checked = isChecked;
                cb.onchange = () => {
                    if (cb.checked) {
                        selectedLow.add(low);
                        chip.classList.add("checked");
                    } else {
                        selectedLow.delete(low);
                        chip.classList.remove("checked");
                    }
                    syncPromptOut();
                    updateStatusText(shownCount);
                };

                const txt = document.createElement("span");
                txt.textContent = c;
                chip.append(cb, txt);

                if (counts[c] > 0) {
                    const cntEl = document.createElement("span");
                    cntEl.className = "ur-sam3-chip-cnt";
                    cntEl.textContent = `${counts[c]}`;
                    chip.appendChild(cntEl);
                }
                chipWrap.appendChild(chip);
            }

            sec.appendChild(chipWrap);
            body.appendChild(sec);
        }

        if (shownCount === 0) {
            const empty = document.createElement("div");
            empty.style.color = "#94a3b8";
            empty.style.padding = "18px 8px";
            empty.style.textAlign = "center";
            empty.textContent = `No concepts matching "${searchInp.value.trim()}". You can still type any custom concept directly!`;
            body.appendChild(empty);
        }
        updateStatusText(shownCount);
    };

    const updateStatusText = (shownCount) => {
        statusSpan.textContent = `Showing ${shownCount}/${allConcepts.length} · ${selectedLow.size} ticked`;
    };

    searchInp.oninput = renderGroups;
    searchInp.onkeydown = (ev) => {
        ev.stopPropagation();
        if (ev.key === "Escape") {
            ev.preventDefault();
            close();
        }
    };

    btnClear.onclick = () => {
        selectedLow.clear();
        workingPrompt = "";
        if (typeof onChange === "function") {
            onChange("", { switchCustomMode: false, selectedCount: 0 });
        }
        renderGroups();
        if (btnRun) btnRun.textContent = "✨ Mask";
    };

    let closed = false;
    let attachTimer = null;
    const close = () => {
        if (closed) return;
        closed = true;
        if (attachTimer !== null) {
            clearTimeout(attachTimer);
            attachTimer = null;
        }
        document.removeEventListener("mousedown", onOutsideClick, true);
        document.removeEventListener("keydown", onEscKey, true);
        pop.remove();
        if (_ACTIVE_PICKER_CLOSE === close) _ACTIVE_PICKER_CLOSE = null;
    };
    _ACTIVE_PICKER_CLOSE = close;

    const onOutsideClick = (ev) => {
        if (!pop.contains(ev.target) && (!anchorEl || !anchorEl.contains(ev.target))) {
            close();
        }
    };
    const onEscKey = (ev) => {
        if (ev.key === "Escape") {
            ev.preventDefault();
            close();
        }
    };

    btnClose.onclick = close;
    btnDone.onclick = close;
    if (btnRun) {
        btnRun.onclick = () => {
            syncPromptOut();
            const finalPrompt = workingPrompt;
            close();
            if (typeof onRunMask === "function" && finalPrompt.trim()) {
                onRunMask(finalPrompt);
            }
        };
    }

    document.body.appendChild(pop);
    renderGroups();
    if (btnRun) {
        btnRun.textContent = selectedLow.size > 0 ? `✨ Mask Selected (${selectedLow.size})` : "✨ Mask";
    }

    // Position smartly inside viewport
    const rect = anchorEl?.getBoundingClientRect?.() || { left: 120, bottom: 120, top: 100 };
    const popRect = pop.getBoundingClientRect();
    let left = Math.max(12, Math.min(rect.left, window.innerWidth - popRect.width - 12));
    let top = rect.bottom + 6;
    if (top + popRect.height > window.innerHeight - 12) {
        top = Math.max(12, rect.top - popRect.height - 6);
    }
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;

    attachTimer = setTimeout(() => {
        attachTimer = null;
        if (closed || !pop.isConnected) return;
        document.addEventListener("mousedown", onOutsideClick, true);
        document.addEventListener("keydown", onEscKey, true);
        searchInp.focus();
    }, 10);

    return close;
}

// ---------------------------------------------------------------------------
// ComfyUI Node Extension: `UltimateRefinerSmartDetailer`
// ---------------------------------------------------------------------------

function attachSmartDetailerTagUI(node) {
    if (!node || node._urSmartDetailerTagsAttached) return;
    ensureSam3TagPickerStyles();
    node._urSmartDetailerTagsAttached = true;

    const findW = (name) => node.widgets?.find((w) => w.name === name);
    const loraW = findW("sam3_lora_opt");
    const strengthW = findW("sam3_lora_strength_opt");
    const hintW = findW("custom_hint");
    const targetW = findW("target_area");
    if (!hintW) return;

    node._urSam3TagInfo = null;

    // Attach live autocomplete onto custom_hint's DOM input (Legacy LiteGraph & Nodes 2.0 compatible)
    const hookAutocomplete = () => {
        const direct = hintW.inputEl || hintW.element;
        const el =
            direct && (direct.tagName === "INPUT" || direct.tagName === "TEXTAREA")
                ? direct
                : hintW.element?.querySelector?.("input, textarea") || null;
        if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA")) {
            attachSam3ConceptAutocomplete(
                el,
                () => node._urSam3TagInfo,
                (newVal) => {
                    hintW.value = newVal;
                    renderNodeBar();
                    node.setDirtyCanvas?.(true, true);
                }
            );
        }
    };

    // Compact non-serialized DOM widget at the end of node.widgets (zero workflow serialization impact)
    const barEl = document.createElement("div");
    barEl.className = "ur-sam3-node-bar";

    const setHintValue = (nextVal, switchCustom = false) => {
        hintW.value = nextVal;
        if (hintW.inputEl) hintW.inputEl.value = nextVal;
        if (typeof hintW.callback === "function") {
            try { hintW.callback(nextVal); } catch (_) {}
        }
        if (switchCustom && targetW && Array.isArray(targetW.options?.values)) {
            const customChoice = targetW.options.values.find((v) =>
                String(v).startsWith(CUSTOM_HINT_PRESET_PREFIX)
            );
            if (customChoice && targetW.value !== customChoice) {
                targetW.value = customChoice;
                if (typeof targetW.callback === "function") {
                    try { targetW.callback(customChoice); } catch (_) {}
                }
            }
        }
        renderNodeBar();
        node.setDirtyCanvas?.(true, true);
    };

    const renderNodeBar = () => {
        const info = node._urSam3TagInfo;
        const activeSet = getSelectedConceptSet(hintW.value);
        barEl.innerHTML = "";
        barEl.classList.toggle("has-lora", Boolean(info?.has_embedded_tags));

        const pickerBtn = document.createElement("button");
        pickerBtn.type = "button";
        pickerBtn.className = "ur-sam3-btn xs" + (info?.has_embedded_tags ? " primary" : "");
        const total = Array.isArray(info?.concepts) ? info.concepts.length : 0;
        pickerBtn.textContent = info?.has_embedded_tags
            ? `🏷️ LoRA Tags (${total})`
            : `🏷️ Concepts (${total || "…"})`;
        pickerBtn.title = info?.has_embedded_tags
            ? `Browse & tick all ${total} embedded concepts from ${info.name}`
            : "Browse & tick SAM 3.1 concept tags into custom_hint";
        pickerBtn.onclick = (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            openSam3ConceptPickerPopover({
                anchorEl: pickerBtn,
                tagInfo: node._urSam3TagInfo,
                currentPrompt: String(hintW.value || ""),
                showRunMaskButton: false,
                showCustomModeToggle: true,
                defaultSwitchCustomMode: true,
                onChange: (nextVal, opts) => {
                    setHintValue(nextVal, Boolean(opts?.switchCustomMode && opts?.selectedCount > 0));
                },
            });
        };
        barEl.appendChild(pickerBtn);

        const pills = Array.isArray(info?.quick_pills) ? info.quick_pills.slice(0, 6) : [];
        for (const p of pills) {
            const promptStr = String(p.prompt || "").trim();
            if (!promptStr) continue;
            const pillTokens = parseSam3PromptTokens(promptStr);
            if (!pillTokens.length) continue;
            const isOn = pillTokens.every((t) => activeSet.has(t.low));
            const b = document.createElement("button");
            b.type = "button";
            b.className = "ur-sam3-btn xs" + (isOn ? " pill-active" : "");
            b.textContent = p.label || pillTokens[0].concept;
            b.title = `Toggle "${promptStr}" in custom_hint`;
            b.onclick = (ev) => {
                ev.preventDefault();
                ev.stopPropagation();
                let nextVal = String(hintW.value || "");
                for (const tok of pillTokens) {
                    if (isOn) {
                        nextVal = toggleConceptInPrompt(nextVal, tok.concept, false);
                    } else {
                        nextVal = toggleConceptInPrompt(nextVal, tok.concept, true);
                    }
                }
                setHintValue(nextVal, Boolean(nextVal.trim()));
            };
            barEl.appendChild(b);
        }
    };

    const refreshLoraTags = async (applyRecommendedStrength = false) => {
        const selectedLora = String(loraW?.value || "").trim();
        const info = await fetchSam3LoraTags(selectedLora);
        node._urSam3TagInfo = info;
        if (applyRecommendedStrength && strengthW && info?.recommended_strength != null) {
            const rec = Number(info.recommended_strength);
            if (Number.isFinite(rec) && rec >= 0 && rec <= 1.5) {
                strengthW.value = rec;
                if (typeof strengthW.callback === "function") {
                    try { strengthW.callback(rec); } catch (_) {}
                }
            }
        }
        renderNodeBar();
        hookAutocomplete();
        node.setDirtyCanvas?.(true, true);
    };

    if (typeof node.addDOMWidget === "function") {
        const domW = node.addDOMWidget("sam3_lora_tags_bar", "ur_sam3_tags", barEl, {
            serialize: false,
            hideOnZoom: false,
            getMinHeight: () => 34,
        });
        if (domW) {
            domW.serialize = false;
            domW.computeSize = (width) => [Math.max(260, width || 320), 54];
        }
    }

    if (loraW && !loraW._urSam3TagsWrapped) {
        loraW._urSam3TagsWrapped = true;
        const origCb = loraW.callback;
        loraW.callback = function () {
            const res = origCb ? origCb.apply(this, arguments) : undefined;
            refreshLoraTags(true);
            return res;
        };
    }

    if (!hintW._urSam3TagsWrapped) {
        hintW._urSam3TagsWrapped = true;
        const origHintCb = hintW.callback;
        hintW.callback = function () {
            const res = origHintCb ? origHintCb.apply(this, arguments) : undefined;
            renderNodeBar();
            return res;
        };
    }

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
        refreshLoraTags();
        requestAnimationFrame(() => hookAutocomplete());
        return res;
    };

    const origOnRemoved = node.onRemoved;
    node.onRemoved = function () {
        if (typeof _ACTIVE_PICKER_CLOSE === "function") {
            _ACTIVE_PICKER_CLOSE();
        }
        if (barEl.parentNode) barEl.parentNode.removeChild(barEl);
        return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
    };

    refreshLoraTags();
    requestAnimationFrame(() => hookAutocomplete());
}

app.registerExtension({
    name: "UltimateRefiner.SmartDetailerUI",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;
        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
            attachSmartDetailerTagUI(this);
            return res;
        };
    },
    nodeCreated(node) {
        if (node?.comfyClass === NODE_TYPE || node?.type === NODE_TYPE) {
            attachSmartDetailerTagUI(node);
        }
    },
    loadedGraphNode(node) {
        if (node?.comfyClass === NODE_TYPE || node?.type === NODE_TYPE) {
            attachSmartDetailerTagUI(node);
        }
    },
});
