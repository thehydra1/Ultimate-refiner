import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { ComfyWidgets } from "/scripts/widgets.js";

/**
 * Ultimate Refiner — Built-In Fast Tag Autocomplete (Danbooru / e621 / Custom CSV)
 *
 * Self-contained replacement for abandoned ComfyUI-Custom-Scripts autocomplete:
 * - Zero tag datasets bundled in git; users download Danbooru / e621 master CSVs or upload
 *   their own local CSV/TXT files via Settings -> Ultimate Refiner -> Tag List Manager.
 * - Pre-sorted 2-char prefix index for <1ms search across 100k+ tags + alias matching.
 * - Works on Regional Prompter Studio, Smart Loader, and all ComfyUI multiline prompt widgets.
 * - Auto-yields on standard widgets if ComfyUI-Custom-Scripts is active (configurable in Settings).
 */

const LS_PREFIX = "UltimateRefiner.TagAutocomplete.";

const DEFAULT_SETTINGS = {
    enabled: true,
    source: "All Installed (Merged)",
    replaceUnderscore: true,
    escapeParens: true,
    separator: ", ",
    maxSuggestions: 20,
    insertOnTab: true,
    insertOnEnter: true,
    yieldToCustomScripts: false,
};

const SOURCE_OPTIONS = [
    "All Installed (Merged)",
    "e621 Only",
    "Danbooru Only",
    "Custom Files Only",
];

// Client-side mirror of canonical community CSV links (always visible even before a ComfyUI restart)
const BUILTIN_PRESETS = [
    {
        id: "danbooru",
        label: "Danbooru Master Tags (DominikDoom)",
        filename: "danbooru.csv",
        url: "https://raw.githubusercontent.com/DominikDoom/a1111-sd-webui-tagcomplete/main/tags/danbooru.csv",
        description: "Community-standard Danbooru CSV (Illustrious, Pony, Anime SDXL) with categories, counts & aliases.",
    },
    {
        id: "e621",
        label: "e621 Master Tags (DominikDoom)",
        filename: "e621.csv",
        url: "https://raw.githubusercontent.com/DominikDoom/a1111-sd-webui-tagcomplete/main/tags/e621.csv",
        description: "Community-standard e621 CSV (NoobAI-XL, 3wolf, Illustrious/Furry) with species, categories, counts & aliases.",
    },
];

// Category color accents (Danbooru & e621)
const CATEGORY_META = {
    0: { label: "gen", color: "#60a5fa" },
    1: { label: "art", color: "#f87171" },
    3: { label: "copy", color: "#c084fc" },
    4: { label: "char", color: "#4ade80" },
    5: { label: "spec", color: "#fbbf24" }, // e621 species / danbooru meta
    6: { label: "inv", color: "#94a3b8" },
    7: { label: "meta", color: "#94a3b8" },
    8: { label: "lore", color: "#38bdf8" },
};

// ---------------------------------------------------------------------------
// Settings State (persisted via ComfyUI settings + localStorage fallback)
// ---------------------------------------------------------------------------

function readSetting(key, fallback) {
    try {
        const settingId = LS_PREFIX + key;
        if (app?.ui?.settings?.getSettingValue) {
            const val = app.ui.settings.getSettingValue(settingId);
            if (val !== undefined && val !== null) return val;
        }
    } catch {}
    try {
        const raw = localStorage.getItem(LS_PREFIX + key);
        if (raw !== null) {
            if (typeof fallback === "boolean") return raw === "true";
            if (typeof fallback === "number") {
                const n = Number(raw);
                return Number.isFinite(n) ? n : fallback;
            }
            return raw;
        }
    } catch {}
    return fallback;
}

function writeLocalSetting(key, value) {
    try {
        localStorage.setItem(LS_PREFIX + key, String(value));
    } catch {}
}

function getConfig() {
    return {
        enabled: Boolean(readSetting("Enabled", DEFAULT_SETTINGS.enabled)),
        source: String(readSetting("Source", DEFAULT_SETTINGS.source)),
        replaceUnderscore: Boolean(readSetting("ReplaceUnderscore", DEFAULT_SETTINGS.replaceUnderscore)),
        escapeParens: Boolean(readSetting("EscapeParens", DEFAULT_SETTINGS.escapeParens)),
        separator: String(readSetting("Separator", DEFAULT_SETTINGS.separator)),
        maxSuggestions: Math.max(5, Math.min(50, Number(readSetting("MaxSuggestions", DEFAULT_SETTINGS.maxSuggestions)) || 20)),
        insertOnTab: Boolean(readSetting("InsertOnTab", DEFAULT_SETTINGS.insertOnTab)),
        insertOnEnter: Boolean(readSetting("InsertOnEnter", DEFAULT_SETTINGS.insertOnEnter)),
        yieldToCustomScripts: Boolean(readSetting("YieldToCustomScripts", DEFAULT_SETTINGS.yieldToCustomScripts)),
    };
}

// ---------------------------------------------------------------------------
// Fast Indexed Tag Store (supports 1/2/3/4-column Danbooru & e621 CSVs)
// ---------------------------------------------------------------------------

function _parseCsvLineFast(raw) {
    if (raw.indexOf('"') === -1) {
        return raw.split(",");
    }
    const fields = [];
    let cur = "";
    let inQuote = false;
    for (let c = 0; c < raw.length; c++) {
        const ch = raw[c];
        if (ch === '"') {
            if (inQuote && raw[c + 1] === '"') {
                cur += '"';
                c++;
            } else {
                inQuote = !inQuote;
            }
        } else if (ch === "," && !inQuote) {
            fields.push(cur);
            cur = "";
        } else {
            cur += ch;
        }
    }
    fields.push(cur);
    return fields;
}

const _CSV_WORKER_SRC = `
self.onmessage = function(ev) {
    const texts = ev.data || [];
    const mapByLower = new Map();
    for (let t = 0; t < texts.length; t++) {
        const csvText = texts[t];
        if (!csvText) continue;
        const lines = csvText.split(/\\r?\\n/);
        for (let i = 0; i < lines.length; i++) {
            const raw = lines[i].trim();
            if (!raw) continue;
            let fields;
            if (raw.indexOf('"') === -1) {
                fields = raw.split(",");
            } else {
                fields = [];
                let cur = "";
                let inQuote = false;
                for (let c = 0; c < raw.length; c++) {
                    const ch = raw[c];
                    if (ch === '"') {
                        if (inQuote && raw[c + 1] === '"') { cur += '"'; c++; }
                        else inQuote = !inQuote;
                    } else if (ch === "," && !inQuote) {
                        fields.push(cur); cur = "";
                    } else {
                        cur += ch;
                    }
                }
                fields.push(cur);
            }
            const tag = (fields[0] || "").trim();
            if (!tag) continue;
            const lower = tag.toLowerCase();
            if (lower === "tag" || lower === "name") continue;
            let cat = 0, count = 0, aliasRaw = "";
            if (fields.length >= 4) {
                cat = parseInt(fields[1], 10) || 0;
                count = parseInt(fields[2], 10) || 0;
                aliasRaw = fields[3] || "";
            } else if (fields.length === 3) {
                const f1 = parseInt(fields[1], 10);
                const f2 = parseInt(fields[2], 10);
                if (Number.isFinite(f1) && Number.isFinite(f2)) { cat = f1; count = f2; }
                else if (Number.isFinite(f1)) { count = f1; }
            } else if (fields.length === 2) {
                count = parseInt(fields[1], 10) || 0;
            }
            const aliases = aliasRaw
                ? aliasRaw.split(",").map((a) => a.trim().toLowerCase()).filter(Boolean)
                : [];
            const prev = mapByLower.get(lower);
            if (prev) {
                if (count > prev.count) { prev.count = count; prev.cat = cat; }
                if (aliases.length) {
                    const set = new Set(prev.aliases);
                    for (let a = 0; a < aliases.length; a++) set.add(aliases[a]);
                    prev.aliases = Array.from(set);
                }
            } else {
                mapByLower.set(lower, { tag, lower, cat, count, aliases });
            }
        }
    }
    const arr = Array.from(mapByLower.values());
    arr.sort((a, b) => (b.count - a.count) || (a.tag.length - b.tag.length));
    self.postMessage(arr);
};
`;

function _parseCsvTextsInWorker(texts) {
    return new Promise((resolve, reject) => {
        if (typeof Worker !== "function" || typeof Blob !== "function" || typeof URL?.createObjectURL !== "function") {
            reject(new Error("Web Worker unavailable"));
            return;
        }
        const blob = new Blob([_CSV_WORKER_SRC], { type: "application/javascript" });
        const url = URL.createObjectURL(blob);
        let worker;
        try {
            worker = new Worker(url);
        } catch (err) {
            URL.revokeObjectURL(url);
            reject(err);
            return;
        }
        const cleanup = () => {
            try { worker.terminate(); } catch {}
            URL.revokeObjectURL(url);
        };
        worker.onmessage = (ev) => {
            cleanup();
            resolve(ev.data || []);
        };
        worker.onerror = (err) => {
            cleanup();
            reject(err);
        };
        worker.postMessage(texts);
    });
}

class TagIndexStore {
    constructor() {
        /** @type {Array<{tag: string, lower: string, cat: number, count: number, aliases: string[]}>} */
        this.entries = [];
        /** @type {Map<string, number[]>} 2-char prefix -> entry indices */
        this.prefix2 = new Map();
        /** @type {Map<string, Array<{alias: string, idx: number}>>} 2-char alias prefix -> matches */
        this.aliasPrefix2 = new Map();
        this.status = null;
        this.loadingPromise = null;
        this.loadedSourceKey = "";
    }

    hasWords() {
        return this.entries.length > 0;
    }

    async fetchStatus() {
        let lastStatus = 0;
        const endpoints = [
            () => api.fetchApi("/ultimate_refiner/autocomplete/status", { cache: "no-store" }),
            () => fetch("/ultimate_refiner/autocomplete/status", { cache: "no-store" }),
        ];
        for (const call of endpoints) {
            try {
                const res = await call();
                if (res && res.ok) {
                    const data = await res.json();
                    this.status = {
                        ...data,
                        presets: Array.isArray(data?.presets) && data.presets.length ? data.presets : BUILTIN_PRESETS,
                        files: Array.isArray(data?.files) ? data.files : [],
                        _backendOk: true,
                        _httpStatus: res.status,
                    };
                    return this.status;
                }
                if (res) lastStatus = res.status;
            } catch {}
        }
        return {
            ...(this.status || {}),
            presets: (this.status?.presets?.length ? this.status.presets : BUILTIN_PRESETS),
            files: this.status?.files || [],
            has_pysssss_words: Boolean(this.status?.has_pysssss_words),
            _backendOk: false,
            _httpStatus: lastStatus,
        };
    }

    _selectFilesForSource(files, sourceMode) {
        if (!Array.isArray(files) || files.length === 0) return [];
        const mode = String(sourceMode || "").toLowerCase();
        if (mode.startsWith("e621")) {
            return files.filter((f) => f.name.toLowerCase().includes("e621"));
        }
        if (mode.startsWith("danbooru")) {
            return files.filter((f) => f.name.toLowerCase().includes("danbooru"));
        }
        if (mode.startsWith("custom")) {
            return files.filter((f) => {
                const n = f.name.toLowerCase();
                return n !== "e621.csv" && n !== "danbooru.csv";
            });
        }
        return files;
    }

    async ensureLoaded(force = false) {
        const cfg = getConfig();
        if (!force && this.loadingPromise) return this.loadingPromise;
        if (!force && this.loadedSourceKey === cfg.source && this.entries.length > 0) {
            return this.entries.length;
        }
        this.loadingPromise = (async () => {
            const st = await this.fetchStatus();
            const files = this._selectFilesForSource(st?.files || [], cfg.source);
            if (!files.length) {
                this.entries = [];
                this.prefix2 = new Map();
                this.aliasPrefix2 = new Map();
                this.loadedSourceKey = cfg.source;
                return 0;
            }

            // Fetch all installed tag CSVs in parallel via Promise.all
            const texts = await Promise.all(
                files.map(async (f) => {
                    try {
                        const res = await api.fetchApi(
                            `/ultimate_refiner/autocomplete/file?name=${encodeURIComponent(f.name)}`,
                            { cache: "no-cache" }
                        );
                        return res && res.ok ? await res.text() : "";
                    } catch {
                        return "";
                    }
                })
            );

            let arr = null;
            try {
                arr = await _parseCsvTextsInWorker(texts);
            } catch {
                const mapByLower = new Map();
                for (const text of texts) {
                    if (text) this._parseCsvIntoMap(text, mapByLower);
                }
                arr = Array.from(mapByLower.values());
                arr.sort((a, b) => (b.count - a.count) || (a.tag.length - b.tag.length));
            }

            this.entries = arr;
            this._buildIndexes();
            this.loadedSourceKey = cfg.source;
            return this.entries.length;
        })();
        try {
            return await this.loadingPromise;
        } finally {
            this.loadingPromise = null;
        }
    }

    _parseCsvIntoMap(csvText, mapByLower) {
        if (!csvText) return;
        const lines = csvText.split(/\r?\n/);
        for (let i = 0; i < lines.length; i++) {
            const raw = lines[i].trim();
            if (!raw) continue;

            // Fast non-quoted split(",") path with quoted fallback
            const fields = _parseCsvLineFast(raw);

            const tag = (fields[0] || "").trim();
            if (!tag || tag.toLowerCase() === "tag" || tag.toLowerCase() === "name") continue;

            let cat = 0;
            let count = 0;
            let aliasRaw = "";
            if (fields.length >= 4) {
                cat = parseInt(fields[1], 10) || 0;
                count = parseInt(fields[2], 10) || 0;
                aliasRaw = fields[3] || "";
            } else if (fields.length === 3) {
                const f1 = parseInt(fields[1], 10);
                const f2 = parseInt(fields[2], 10);
                if (Number.isFinite(f1) && Number.isFinite(f2)) {
                    cat = f1;
                    count = f2;
                } else if (Number.isFinite(f1)) {
                    count = f1;
                }
            } else if (fields.length === 2) {
                count = parseInt(fields[1], 10) || 0;
            }

            const lower = tag.toLowerCase();
            const aliases = aliasRaw
                ? aliasRaw.split(",").map((a) => a.trim().toLowerCase()).filter(Boolean)
                : [];

            const prev = mapByLower.get(lower);
            if (prev) {
                if (count > prev.count) {
                    prev.count = count;
                    prev.cat = cat;
                }
                if (aliases.length) {
                    const set = new Set(prev.aliases);
                    for (const a of aliases) set.add(a);
                    prev.aliases = Array.from(set);
                }
            } else {
                mapByLower.set(lower, { tag, lower, cat, count, aliases });
            }
        }
    }

    _buildIndexes() {
        const p2 = new Map();
        const ap2 = new Map();
        const entries = this.entries;
        for (let i = 0; i < entries.length; i++) {
            const e = entries[i];
            if (e.lower.length >= 2) {
                const k = e.lower.slice(0, 2);
                let bucket = p2.get(k);
                if (!bucket) {
                    bucket = [];
                    p2.set(k, bucket);
                }
                bucket.push(i);
            }
            if (e.aliases.length > 0) {
                for (let a = 0; a < e.aliases.length; a++) {
                    const al = e.aliases[a];
                    if (al.length < 2) continue;
                    const ak = al.slice(0, 2);
                    let ab = ap2.get(ak);
                    if (!ab) {
                        ab = [];
                        ap2.set(ak, ab);
                    }
                    ab.push({ alias: al, idx: i });
                }
            }
        }
        this.prefix2 = p2;
        this.aliasPrefix2 = ap2;
    }

    search(rawTerm, limit = 20) {
        if (!this.entries.length) return [];
        const term = String(rawTerm || "").trim().toLowerCase().replace(/\s+/g, "_");
        if (!term) return [];

        const results = [];
        const seen = new Set();

        // 1. Fast prefix matches (already sorted by descending post count!)
        if (term.length >= 2) {
            const bucket = this.prefix2.get(term.slice(0, 2));
            if (bucket) {
                for (let j = 0; j < bucket.length && results.length < limit; j++) {
                    const idx = bucket[j];
                    const e = this.entries[idx];
                    if (e.lower.startsWith(term) && e.lower !== term) {
                        seen.add(idx);
                        results.push({ entry: e, matchPos: 0, matchedAlias: null });
                    }
                }
            }
        } else {
            for (let i = 0; i < this.entries.length && results.length < limit; i++) {
                const e = this.entries[i];
                if (e.lower.startsWith(term) && e.lower !== term) {
                    seen.add(i);
                    results.push({ entry: e, matchPos: 0, matchedAlias: null });
                }
            }
        }

        // 2. Alias prefix matches
        if (results.length < limit && term.length >= 2) {
            const ab = this.aliasPrefix2.get(term.slice(0, 2));
            if (ab) {
                for (let j = 0; j < ab.length && results.length < limit; j++) {
                    const item = ab[j];
                    if (!seen.has(item.idx) && item.alias.startsWith(term)) {
                        seen.add(item.idx);
                        results.push({ entry: this.entries[item.idx], matchPos: -1, matchedAlias: item.alias });
                    }
                }
            }
        }

        // 3. Substring matches (capped scan over top high-frequency entries for <2ms responsiveness)
        if (results.length < limit && term.length >= 2) {
            const scanCap = Math.min(this.entries.length, 45000);
            for (let i = 0; i < scanCap && results.length < limit; i++) {
                if (seen.has(i)) continue;
                const e = this.entries[i];
                const pos = e.lower.indexOf(term);
                if (pos > 0) {
                    seen.add(i);
                    results.push({ entry: e, matchPos: pos, matchedAlias: null });
                }
            }
        }

        return results;
    }
}

const tagStore = window.__urTagAutocomplete?._store || new TagIndexStore();

// ---------------------------------------------------------------------------
// Caret Positioning & Formatting Helpers
// ---------------------------------------------------------------------------

const MIRROR_PROPS = [
    "direction", "boxSizing", "width", "height", "overflowX", "overflowY",
    "borderTopWidth", "borderRightWidth", "borderBottomWidth", "borderLeftWidth", "borderStyle",
    "paddingTop", "paddingRight", "paddingBottom", "paddingLeft",
    "fontStyle", "fontVariant", "fontWeight", "fontStretch", "fontSize", "lineHeight", "fontFamily",
    "textAlign", "textTransform", "textIndent", "letterSpacing", "wordSpacing", "tabSize",
];

let _pooledMirrorDiv = null;
let _pooledMirrorText = null;
let _pooledMirrorSpan = null;
let _lastMirrorEl = null;
let _lastMirrorWidth = -1;

function getTextareaCaretViewportRect(el) {
    const rect = el.getBoundingClientRect();
    const cs = window.getComputedStyle(el);
    if (!_pooledMirrorDiv || !_pooledMirrorDiv.isConnected) {
        _pooledMirrorDiv = document.createElement("div");
        const ms = _pooledMirrorDiv.style;
        ms.position = "fixed";
        ms.visibility = "hidden";
        ms.pointerEvents = "none";
        ms.whiteSpace = "pre-wrap";
        ms.wordWrap = "break-word";
        ms.top = "0px";
        ms.left = "-9999px";
        ms.contain = "layout style";
        _pooledMirrorText = document.createTextNode("");
        _pooledMirrorSpan = document.createElement("span");
        _pooledMirrorDiv.append(_pooledMirrorText, _pooledMirrorSpan);
        document.body.appendChild(_pooledMirrorDiv);
        _lastMirrorEl = null;
    }
    if (_lastMirrorEl !== el || _lastMirrorWidth !== el.offsetWidth) {
        const ms = _pooledMirrorDiv.style;
        for (let i = 0; i < MIRROR_PROPS.length; i++) {
            const prop = MIRROR_PROPS[i];
            ms[prop] = cs[prop];
        }
        _lastMirrorEl = el;
        _lastMirrorWidth = el.offsetWidth;
    }
    const pos = el.selectionEnd ?? el.value.length;
    _pooledMirrorText.nodeValue = el.value.substring(0, pos);
    _pooledMirrorSpan.textContent = el.value.substring(pos, pos + 1) || ".";

    const lineH = parseFloat(cs.lineHeight) || (parseFloat(cs.fontSize) * 1.35) || 18;
    const scaleX = el.offsetWidth > 0 ? (rect.width / el.offsetWidth) : 1;
    const scaleY = el.offsetHeight > 0 ? (rect.height / el.offsetHeight) : 1;
    const caretLeft = rect.left + (_pooledMirrorSpan.offsetLeft - el.scrollLeft) * scaleX;
    const caretTop = rect.top + (_pooledMirrorSpan.offsetTop - el.scrollTop) * scaleY;
    return {
        left: Math.max(8, Math.min(window.innerWidth - 280, caretLeft)),
        top: caretTop,
        bottom: caretTop + lineH * scaleY,
        lineHeight: lineH * scaleY,
    };
}

function formatCount(n) {
    if (!n || n <= 0) return "";
    if (n >= 1000000) return `${(n / 1000000).toFixed(1)}M`;
    if (n >= 1000) return `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k`;
    return String(n);
}

function formatTagForInsertion(tag, cfg) {
    let out = tag;
    if (cfg.replaceUnderscore) {
        out = out.replace(/_/g, " ");
    }
    if (cfg.escapeParens) {
        out = out.replace(/\(/g, "\\(").replace(/\)/g, "\\)");
    }
    return out;
}

function insertTextIntoTextarea(el, replacement, replaceLen) {
    const start = Math.max(0, (el.selectionEnd ?? el.value.length) - replaceLen);
    const end = el.selectionEnd ?? el.value.length;
    el.focus();
    el.setSelectionRange(start, end);
    let ok = false;
    try {
        ok = document.execCommand("insertText", false, replacement);
    } catch {}
    if (!ok) {
        if (typeof el.setRangeText === "function") {
            el.setRangeText(replacement, start, end, "end");
        } else {
            el.value = el.value.slice(0, start) + replacement + el.value.slice(end);
            const nextPos = start + replacement.length;
            el.setSelectionRange(nextPos, nextPos);
        }
        el.dispatchEvent(new Event("input", { bubbles: true }));
    }
}

// ---------------------------------------------------------------------------
// Styles Injection
// ---------------------------------------------------------------------------

let _acStylesInjected = false;

function ensureAutocompleteStyles() {
    if (_acStylesInjected) return;
    _acStylesInjected = true;
    const style = document.createElement("style");
    style.id = "ur-tag-autocomplete-styles";
    style.textContent = `
        .ur-ac-dropdown {
            position: fixed;
            z-index: 2147482500;
            pointer-events: auto !important;
            min-width: 240px;
            max-width: 420px;
            max-height: 280px;
            overflow-y: auto;
            background: #10141f;
            color: #e2e8f0;
            border: 1px solid #334155;
            border-radius: 7px;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.72);
            font-family: Inter, system-ui, -apple-system, sans-serif;
            font-size: 12px;
            padding: 3px 0;
        }
        .ur-ac-item {
            display: flex;
            align-items: center;
            gap: 6px;
            padding: 4px 9px;
            cursor: pointer;
            border-left: 3px solid transparent;
            user-select: none;
        }
        .ur-ac-item:hover, .ur-ac-item.selected {
            background: #1e293b;
            border-left-color: #6366f1;
        }
        .ur-ac-cat {
            font-size: 9px;
            font-weight: 700;
            text-transform: uppercase;
            padding: 1px 4px;
            border-radius: 3px;
            background: rgba(255,255,255,0.06);
            flex-shrink: 0;
        }
        .ur-ac-tag {
            flex: 1;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .ur-ac-hl {
            font-weight: 700;
            color: #fff;
            text-decoration: underline;
            text-decoration-color: #818cf8;
        }
        .ur-ac-alias {
            font-size: 10.5px;
            color: #94a3b8;
            font-style: italic;
        }
        .ur-ac-count {
            font-size: 10px;
            color: #94a3b8;
            background: rgba(148, 163, 184, 0.14);
            padding: 1px 5px;
            border-radius: 4px;
            flex-shrink: 0;
        }
        .ur-ac-mgr-backdrop {
            position: fixed;
            inset: 0;
            width: 100vw;
            height: 100vh;
            max-width: none;
            max-height: none;
            margin: 0;
            padding: 0;
            border: none;
            z-index: 2147483000;
            background: rgba(8, 10, 16, 0.84);
            backdrop-filter: blur(5px);
            display: flex;
            align-items: center;
            justify-content: center;
            font-family: Inter, system-ui, -apple-system, sans-serif;
            color: #e2e8f0;
            pointer-events: auto !important;
        }
        dialog.ur-ac-mgr-backdrop:not([open]) {
            display: none;
        }
        dialog.ur-ac-mgr-backdrop::backdrop {
            background: transparent;
            pointer-events: none;
        }
        .ur-ac-mgr-modal {
            width: min(700px, 94vw);
            max-height: 88vh;
            background: #121622;
            border: 1px solid #334155;
            border-radius: 10px;
            box-shadow: 0 24px 64px rgba(0,0,0,0.8);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            pointer-events: auto !important;
        }
        .ur-ac-mgr-hdr {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 16px;
            background: #171c2b;
            border-bottom: 1px solid #263047;
        }
        .ur-ac-mgr-body {
            padding: 14px 16px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 14px;
        }
        .ur-ac-mgr-card {
            background: #0d111a;
            border: 1px solid #242e42;
            border-radius: 8px;
            padding: 10px 12px;
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        .ur-ac-mgr-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            flex-wrap: wrap;
        }
        .ur-ac-mgr-btn {
            background: #1e293b;
            color: #e2e8f0;
            border: 1px solid #3b4b6b;
            border-radius: 6px;
            padding: 5px 11px;
            font-size: 12px;
            cursor: pointer;
            font-weight: 600;
        }
        .ur-ac-mgr-btn:hover { background: #2c3c57; }
        .ur-ac-mgr-btn.primary { background: #4f46e5; border-color: #6366f1; color: #fff; }
        .ur-ac-mgr-btn.primary:hover { background: #6366f1; }
        .ur-ac-mgr-btn.danger { background: #3f1d24; border-color: #7f1d1d; color: #fca5a5; }
        .ur-ac-mgr-btn.danger:hover { background: #5c222d; }
        .ur-ac-mgr-btn:disabled { opacity: 0.5; cursor: wait; }
        .ur-ac-mgr-input {
            flex: 1;
            min-width: 220px;
            background: #0b0e16;
            color: #e2e8f0;
            border: 1px solid #334155;
            border-radius: 6px;
            padding: 6px 9px;
            font-size: 12px;
            outline: none;
        }
        .ur-ac-mgr-input:focus { border-color: #6366f1; }
        .ur-ac-mgr-url {
            display: inline-block;
            font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
            font-size: 10.5px;
            color: #93c5fd;
            text-decoration: none;
            word-break: break-all;
        }
        .ur-ac-mgr-url:hover { text-decoration: underline; color: #bfdbfe; }
        .ur-ac-mgr-status {
            font-size: 11.5px;
            padding: 6px 10px;
            border-radius: 6px;
            background: #172033;
            color: #93c5fd;
            display: none;
        }
    `;
    document.head.appendChild(style);
}

// ---------------------------------------------------------------------------
// Textarea Autocomplete Controller
// ---------------------------------------------------------------------------

let _pysssssCachedVal = null;
let _pysssssCheckedAt = 0;

function isPysssssActiveInDOM() {
    if (_pysssssCachedVal === true) return true;
    const now = performance.now();
    if (_pysssssCachedVal !== null && now - _pysssssCheckedAt < 15000) {
        return _pysssssCachedVal;
    }
    _pysssssCheckedAt = now;
    try {
        const entries = performance?.getEntriesByType?.("resource") || [];
        _pysssssCachedVal = entries.some((e) => /\/autocompleter\.js(?:[?#].*)?$/i.test(e?.name || ""));
        return _pysssssCachedVal;
    } catch {
        _pysssssCachedVal = false;
        return false;
    }
}

class BuiltInTagAutoComplete {
    constructor(textarea, { onValueSync = null, forceAttach = false } = {}) {
        this.el = textarea;
        this.onValueSync = onValueSync;
        this.forceAttach = forceAttach;
        this.dropdown = document.createElement("div");
        this.dropdown.className = "ur-ac-dropdown";
        this.visible = false;
        this.items = [];
        this.selectedIdx = 0;
        this.activeTerm = "";
        this._debounceTimer = null;

        this._onKeyDown = this._handleKeyDown.bind(this);
        this._onInput = this._scheduleInput.bind(this);
        this._onBlur = () => setTimeout(() => this.hide(), 160);
        this._onClick = () => this.hide();

        this.el.addEventListener("keydown", this._onKeyDown, true);
        this.el.addEventListener("input", this._onInput);
        this.el.addEventListener("blur", this._onBlur);
        this.el.addEventListener("click", this._onClick);
    }

    destroy() {
        this.hide();
        this.el.removeEventListener("keydown", this._onKeyDown, true);
        this.el.removeEventListener("input", this._onInput);
        this.el.removeEventListener("blur", this._onBlur);
        this.el.removeEventListener("click", this._onClick);
        if (this.el._urBuiltInAc === this) delete this.el._urBuiltInAc;
    }

    _shouldRun() {
        if (this.el?.dataset?.urSkipTagAc === "1") return false;
        const cfg = getConfig();
        if (!cfg.enabled) return false;
        if (!this.forceAttach && this.el?.dataset?.urOwnNode !== "1" && cfg.yieldToCustomScripts && isPysssssActiveInDOM()) {
            // Yield on non-UR nodes ONLY if pysssss is enabled AND actually attached/functional
            let pyEnabled = true;
            try {
                const sVal = app?.ui?.settings?.getSettingValue?.("pysssss.AutoCompleter");
                if (sVal !== undefined && sVal !== null) pyEnabled = Boolean(sVal);
                else pyEnabled = localStorage.getItem("pysssss.AutoCompleter") !== "false";
            } catch {}
            const pyAttachedHere = Boolean(
                this.el._pysssss ||
                this.el.dataset?.pysssss ||
                document.querySelector(".pysssss-autocomplete")
            );
            if (pyEnabled && pyAttachedHere) return false;
        }
        return true;
    }

    _extractCurrentToken() {
        if (this.el.selectionStart !== this.el.selectionEnd) return null;
        const pos = this.el.selectionEnd ?? 0;
        const before = this.el.value.substring(0, pos);
        // Capture last tag segment after comma, newline, pipe, parens, brackets, braces, semicolon
        const m = before.match(/([^,\n|{}()[\];]+)$/);
        if (!m) return null;
        const rawSeg = m[1];
        // Ignore weight syntax right after colon (e.g. "fluffy:1.2")
        if (rawSeg.includes(":")) return null;
        const trimmed = rawSeg.replace(/^\s+/, "");
        if (trimmed.length < 1) return null;
        return trimmed;
    }

    _handleKeyDown(e) {
        if (!this.visible) return;
        const cfg = getConfig();
        if (e.key === "ArrowDown") {
            e.preventDefault();
            e.stopPropagation();
            this._select((this.selectedIdx + 1) % this.items.length);
        } else if (e.key === "ArrowUp") {
            e.preventDefault();
            e.stopPropagation();
            this._select((this.selectedIdx - 1 + this.items.length) % this.items.length);
        } else if (e.key === "Tab" && cfg.insertOnTab) {
            e.preventDefault();
            e.stopPropagation();
            this._commitSelected();
        } else if (e.key === "Enter" && !e.ctrlKey && !e.shiftKey && cfg.insertOnEnter) {
            e.preventDefault();
            e.stopPropagation();
            this._commitSelected();
        } else if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            this.hide();
        }
    }

    _scheduleInput() {
        if (this._debounceTimer) {
            clearTimeout(this._debounceTimer);
            this._debounceTimer = null;
        }
        // Debounce search cleanly (prevents frame drops on 500-tag prompt pastes & rapid typing)
        const delayMs = this.el.value.length > 1500 ? 60 : 28;
        this._debounceTimer = setTimeout(() => {
            this._debounceTimer = null;
            this._handleInput();
        }, delayMs);
    }

    async _handleInput() {
        if (!this._shouldRun()) {
            this.hide();
            return;
        }
        if (!tagStore.hasWords()) {
            await tagStore.ensureLoaded(false);
            if (!tagStore.hasWords() || !this.el.isConnected) return;
        }
        const token = this._extractCurrentToken();
        if (!token) {
            this.hide();
            return;
        }
        const cfg = getConfig();
        const matches = tagStore.search(token, cfg.maxSuggestions);
        if (!matches.length) {
            this.hide();
            return;
        }
        this.activeTerm = token;
        this.items = matches;
        this.selectedIdx = 0;
        this._renderDropdown();
    }

    _select(idx) {
        const children = this.dropdown.children;
        const prev = this.selectedIdx;
        if (prev >= 0 && prev < children.length && prev !== idx) {
            children[prev].classList.remove("selected");
        }
        this.selectedIdx = idx;
        if (idx >= 0 && idx < children.length) {
            children[idx].classList.add("selected");
            children[idx].scrollIntoView?.({ block: "nearest" });
        }
    }

    _commitSelected() {
        const chosen = this.items[this.selectedIdx];
        if (!chosen) return;
        const cfg = getConfig();
        const formatted = formatTagForInsertion(chosen.entry.tag, cfg);
        const after = this.el.value.substring(this.el.selectionEnd ?? this.el.value.length);
        const sep = cfg.separator || "";
        const needSep = sep && !after.trimStart().startsWith(sep.trim());
        insertTextIntoTextarea(this.el, formatted + (needSep ? sep : ""), this.activeTerm.length);
        this.hide();
        if (typeof this.onValueSync === "function") {
            this.onValueSync(this.el.value);
        }
    }

    _renderDropdown() {
        ensureAutocompleteStyles();
        const cfg = getConfig();
        this.dropdown.innerHTML = "";
        const normLen = this.activeTerm.length;

        this.items.forEach((item, idx) => {
            const row = document.createElement("div");
            row.className = "ur-ac-item" + (idx === this.selectedIdx ? " selected" : "");

            const catInfo = CATEGORY_META[item.entry.cat] || CATEGORY_META[0];
            const catEl = document.createElement("span");
            catEl.className = "ur-ac-cat";
            catEl.style.color = catInfo.color;
            catEl.textContent = catInfo.label;

            const tagEl = document.createElement("span");
            tagEl.className = "ur-ac-tag";
            const displayTag = cfg.replaceUnderscore ? item.entry.tag.replace(/_/g, " ") : item.entry.tag;
            if (item.matchPos >= 0) {
                const pre = document.createTextNode(displayTag.slice(0, item.matchPos));
                const hl = document.createElement("span");
                hl.className = "ur-ac-hl";
                hl.textContent = displayTag.slice(item.matchPos, item.matchPos + normLen);
                const post = document.createTextNode(displayTag.slice(item.matchPos + normLen));
                tagEl.append(pre, hl, post);
            } else {
                tagEl.textContent = displayTag;
                if (item.matchedAlias) {
                    const al = document.createElement("span");
                    al.className = "ur-ac-alias";
                    al.textContent = ` ← ${item.matchedAlias.replace(/_/g, " ")}`;
                    tagEl.appendChild(al);
                }
            }

            row.append(catEl, tagEl);

            const cnt = formatCount(item.entry.count);
            if (cnt) {
                const cntEl = document.createElement("span");
                cntEl.className = "ur-ac-count";
                cntEl.textContent = cnt;
                row.appendChild(cntEl);
            }

            row.addEventListener("mouseenter", () => this._select(idx));
            row.addEventListener("mousedown", (e) => {
                e.preventDefault(); // Keep textarea focused so insertion works cleanly
                this._select(idx);
                this._commitSelected();
            });
            this.dropdown.appendChild(row);
        });

        if (!this.dropdown.parentElement) {
            document.body.appendChild(this.dropdown);
        }
        this.visible = true;

        // Smart viewport positioning (flips above caret when near bottom of window)
        const caret = getTextareaCaretViewportRect(this.el);
        const spaceBelow = window.innerHeight - caret.bottom - 10;
        const spaceAbove = caret.top - 10;
        this.dropdown.style.left = `${Math.round(caret.left)}px`;
        if (spaceBelow < 160 && spaceAbove > spaceBelow) {
            const maxH = Math.min(280, Math.max(110, spaceAbove));
            this.dropdown.style.maxHeight = `${Math.round(maxH)}px`;
            this.dropdown.style.top = "auto";
            this.dropdown.style.bottom = `${Math.round(window.innerHeight - caret.top + 4)}px`;
        } else {
            const maxH = Math.min(280, Math.max(110, spaceBelow));
            this.dropdown.style.maxHeight = `${Math.round(maxH)}px`;
            this.dropdown.style.bottom = "auto";
            this.dropdown.style.top = `${Math.round(caret.bottom + 2)}px`;
        }
    }

    hide() {
        if (this._debounceTimer) {
            clearTimeout(this._debounceTimer);
            this._debounceTimer = null;
        }
        this.visible = false;
        this.items = [];
        this.dropdown.remove();
    }
}

function attachBuiltInTagAutocomplete(textarea, onValueSync = null, forceAttach = false) {
    if (!textarea || textarea.dataset?.urSkipTagAc === "1") return null;
    if (textarea._urBuiltInAc) return textarea._urBuiltInAc;
    const inst = new BuiltInTagAutoComplete(textarea, { onValueSync, forceAttach });
    textarea._urBuiltInAc = inst;
    return inst;
}

function resolveWidgetTextarea(w) {
    if (!w) return null;
    if (w.inputEl?.tagName === "TEXTAREA") return w.inputEl;
    if (w.element?.tagName === "TEXTAREA") return w.element;
    return w.element?.querySelector?.("textarea") || null;
}

function isUltimateRefinerNode(node) {
    const cls = String(node?.comfyClass || node?.type || "");
    return (
        cls.startsWith("UltimateRefiner") ||
        cls.startsWith("SDXLMegaEnhancer") ||
        cls.startsWith("DiTMegaEnhancer")
    );
}

function attachToNodeTextareas(node, attempt = 0) {
    if (!node || !Array.isArray(node.widgets)) return;
    const cls = String(node?.comfyClass || node?.type || "");
    const isUr = isUltimateRefinerNode(node);
    let missingDom = false;

    for (const w of node.widgets) {
        const ta = resolveWidgetTextarea(w);
        if (cls === "UltimateRefinerKromossArtistEmbeddings" && w.name === "artists") {
            if (ta) ta.dataset.urSkipTagAc = "1";
            continue;
        }
        if (ta) {
            if (isUr) ta.dataset.urOwnNode = "1";
            attachBuiltInTagAutocomplete(ta, null, isUr);
        } else if (w.type === "customtext" || w.options?.multiline) {
            missingDom = true;
        }
    }
    if (missingDom && attempt < 6) {
        setTimeout(() => attachToNodeTextareas(node, attempt + 1), 150);
    }
}

// ---------------------------------------------------------------------------
// Tag List Manager Modal (Direct User-Triggered Downloads & Local CSV Upload)
// ---------------------------------------------------------------------------

async function openTagManagerModal() {
    ensureAutocompleteStyles();
    document.querySelectorAll(".ur-ac-mgr-backdrop").forEach((el) => {
        try {
            if (typeof el.close === "function" && el.open) el.close();
        } catch {}
        el.remove();
    });

    // Use native <dialog> + showModal() + pointer-events: auto !important so this modal
    // renders in the browser Top Layer above ComfyUI Settings (Reka-UI / PrimeVue) even
    // while Reka-UI sets `document.body.style.pointerEvents = "none"` and traps focus.
    const backdrop = document.createElement("dialog");
    backdrop.className = "ur-ac-mgr-backdrop";

    const closeModal = () => {
        try {
            if (typeof backdrop.close === "function" && backdrop.open) backdrop.close();
        } catch {}
        backdrop.remove();
    };

    const modal = document.createElement("div");
    modal.className = "ur-ac-mgr-modal";
    backdrop.appendChild(modal);

    const hdr = document.createElement("div");
    hdr.className = "ur-ac-mgr-hdr";
    hdr.innerHTML = `<div style="font-weight:700;font-size:14px;"><span style="color:#818cf8">◆</span> Ultimate Refiner — Tag Autocomplete Manager</div>`;
    const closeBtn = document.createElement("button");
    closeBtn.className = "ur-ac-mgr-btn";
    closeBtn.textContent = "Close";
    closeBtn.onclick = () => closeModal();
    hdr.appendChild(closeBtn);

    const body = document.createElement("div");
    body.className = "ur-ac-mgr-body";
    modal.append(hdr, body);

    const statusBar = document.createElement("div");
    statusBar.className = "ur-ac-mgr-status";
    body.appendChild(statusBar);

    function setStatus(msg, isErr = false) {
        statusBar.style.display = "block";
        statusBar.style.background = isErr ? "#3f1d24" : "#172033";
        statusBar.style.color = isErr ? "#fca5a5" : "#93c5fd";
        statusBar.textContent = msg;
    }

    const contentWrap = document.createElement("div");
    contentWrap.style.display = "flex";
    contentWrap.style.flexDirection = "column";
    contentWrap.style.gap = "12px";
    body.appendChild(contentWrap);

    async function parseApiJson(res) {
        const text = await res.text();
        try {
            return JSON.parse(text);
        } catch {
            if (res.status === 404) {
                throw new Error("Backend endpoint not registered yet (HTTP 404). Please fully restart ComfyUI and try again.");
            }
            throw new Error(`HTTP ${res.status}: ${text.slice(0, 140) || "Unexpected server response"}`);
        }
    }

    async function render() {
        const st = await tagStore.fetchStatus();
        const installedByName = new Map((st.files || []).map((f) => [f.name, f]));
        const presets = (Array.isArray(st.presets) && st.presets.length) ? st.presets : BUILTIN_PRESETS;
        contentWrap.innerHTML = "";

        if (st._backendOk === false) {
            setStatus(
                `Backend autocomplete routes are not active yet (HTTP ${st._httpStatus || "offline"}). Fully restart ComfyUI (not just browser refresh) to enable 1-click downloads, or click a direct GitHub link below to save the CSV manually.`,
                true
            );
        }

        // 1. Direct Community Master CSV Download Presets
        const presetsCard = document.createElement("div");
        presetsCard.className = "ur-ac-mgr-card";
        presetsCard.innerHTML = `<div style="font-weight:700;font-size:12.5px;color:#c7d2fe;">Direct Community Tag Lists (Downloaded Locally to user_data/autocomplete/)</div>
            <div style="font-size:11px;color:#94a3b8;">No tag CSVs are bundled with this node pack. Click below to download directly from DominikDoom's open-source tagcomplete repository.</div>`;

        for (const p of presets) {
            const existing = installedByName.get(p.filename);
            const row = document.createElement("div");
            row.className = "ur-ac-mgr-row";
            row.style.borderTop = "1px solid #1e2638";
            row.style.paddingTop = "8px";

            const info = document.createElement("div");
            info.style.flex = "1";
            const titleLine = document.createElement("div");
            titleLine.style.cssText = "font-weight:600;font-size:12.5px;";
            titleLine.appendChild(document.createTextNode(`${p.label || ""} `));
            const badge = document.createElement("span");
            badge.style.cssText = existing ? "color:#4ade80;font-size:11px;" : "color:#64748b;font-size:11px;";
            badge.textContent = existing
                ? `● Installed (${Number(existing.tag_count || 0).toLocaleString()} tags)`
                : "○ Not downloaded";
            titleLine.appendChild(badge);
            const descLine = document.createElement("div");
            descLine.style.cssText = "font-size:11px;color:#94a3b8;margin-top:2px;";
            descLine.textContent = String(p.description || "");
            const urlLink = document.createElement("a");
            urlLink.className = "ur-ac-mgr-url";
            urlLink.style.marginTop = "2px";
            urlLink.target = "_blank";
            urlLink.rel = "noopener noreferrer";
            const safeHref = /^https?:\/\//i.test(String(p.url || "")) ? String(p.url) : "#";
            urlLink.href = safeHref;
            urlLink.textContent = String(p.url || "");
            info.append(titleLine, descLine, urlLink);

            const dlBtn = document.createElement("button");
            dlBtn.className = "ur-ac-mgr-btn primary";
            dlBtn.textContent = existing ? "Re-Download" : "Download";
            dlBtn.onclick = async () => {
                dlBtn.disabled = true;
                setStatus(`Downloading ${p.filename} from GitHub...`);
                try {
                    const res = await api.fetchApi("/ultimate_refiner/autocomplete/download", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ preset: p.id }),
                    });
                    const data = await parseApiJson(res);
                    if (!res.ok || !data.ok) throw new Error(data.error || "Download failed");
                    const loaded = await tagStore.ensureLoaded(true);
                    setStatus(`Downloaded ${data.file.name} (${data.file.tag_count.toLocaleString()} lines). Active index: ${loaded.toLocaleString()} tags.`);
                    await render();
                } catch (err) {
                    setStatus(`Download failed: ${err.message}`, true);
                    dlBtn.disabled = false;
                }
            };
            row.append(info, dlBtn);
            presetsCard.appendChild(row);
        }
        contentWrap.appendChild(presetsCard);

        // 2. Custom URL Download & Local File Upload (+ Optional Custom-Scripts Import)
        const customCard = document.createElement("div");
        customCard.className = "ur-ac-mgr-card";
        customCard.innerHTML = `<div style="font-weight:700;font-size:12.5px;color:#c7d2fe;">Custom Tag CSV / TXT (URL or Local File)</div>`;

        const urlRow = document.createElement("div");
        urlRow.className = "ur-ac-mgr-row";
        const urlIn = document.createElement("input");
        urlIn.className = "ur-ac-mgr-input";
        urlIn.placeholder = "Paste direct raw .csv or .txt URL (https://...)";
        const urlBtn = document.createElement("button");
        urlBtn.className = "ur-ac-mgr-btn";
        urlBtn.textContent = "Download URL";
        urlBtn.onclick = async () => {
            const url = urlIn.value.trim();
            if (!url) return;
            urlBtn.disabled = true;
            setStatus(`Downloading custom URL...`);
            try {
                const res = await api.fetchApi("/ultimate_refiner/autocomplete/download", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ url }),
                });
                const data = await parseApiJson(res);
                if (!res.ok || !data.ok) throw new Error(data.error || "Download failed");
                const loaded = await tagStore.ensureLoaded(true);
                setStatus(`Saved ${data.file.name} (${data.file.tag_count.toLocaleString()} lines). Active index: ${loaded.toLocaleString()} tags.`);
                await render();
            } catch (err) {
                setStatus(`Download error: ${err.message}`, true);
                urlBtn.disabled = false;
            }
        };
        urlRow.append(urlIn, urlBtn);
        customCard.appendChild(urlRow);

        const uploadRow = document.createElement("div");
        uploadRow.className = "ur-ac-mgr-row";
        const fileIn = document.createElement("input");
        fileIn.type = "file";
        fileIn.accept = ".csv,.txt";
        fileIn.style.display = "none";
        const uploadBtn = document.createElement("button");
        uploadBtn.className = "ur-ac-mgr-btn";
        uploadBtn.textContent = "Import Local .csv / .txt File";
        uploadBtn.onclick = () => fileIn.click();
        fileIn.onchange = async () => {
            const file = fileIn.files?.[0];
            if (!file) return;
            setStatus(`Uploading ${file.name}...`);
            try {
                const content = await file.text();
                const res = await api.fetchApi("/ultimate_refiner/autocomplete/upload", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ filename: file.name, content }),
                });
                const data = await parseApiJson(res);
                if (!res.ok || !data.ok) throw new Error(data.error || "Upload failed");
                const loaded = await tagStore.ensureLoaded(true);
                setStatus(`Imported ${data.file.name} (${data.file.tag_count.toLocaleString()} lines). Active index: ${loaded.toLocaleString()} tags.`);
                await render();
            } catch (err) {
                setStatus(`Upload error: ${err.message}`, true);
            }
        };
        uploadRow.append(fileIn, uploadBtn);

        if (st.has_pysssss_words) {
            const impBtn = document.createElement("button");
            impBtn.className = "ur-ac-mgr-btn";
            impBtn.textContent = "Import Existing ComfyUI-Custom-Scripts List";
            impBtn.onclick = async () => {
                impBtn.disabled = true;
                setStatus("Importing ComfyUI-Custom-Scripts autocomplete.txt...");
                try {
                    const res = await api.fetchApi("/ultimate_refiner/autocomplete/import_pysssss", { method: "POST" });
                    const data = await parseApiJson(res);
                    if (!res.ok || !data.ok) throw new Error(data.error || "Import failed");
                    const loaded = await tagStore.ensureLoaded(true);
                    setStatus(`Imported ${data.file.name} (${data.file.tag_count.toLocaleString()} lines). Active index: ${loaded.toLocaleString()} tags.`);
                    await render();
                } catch (err) {
                    setStatus(`Import error: ${err.message}`, true);
                    impBtn.disabled = false;
                }
            };
            uploadRow.appendChild(impBtn);
        }
        customCard.appendChild(uploadRow);
        contentWrap.appendChild(customCard);

        // 3. Currently Installed Local Files
        const filesCard = document.createElement("div");
        filesCard.className = "ur-ac-mgr-card";
        filesCard.innerHTML = `<div style="font-weight:700;font-size:12.5px;color:#c7d2fe;">Installed Local Tag Files (${(st.files || []).length})</div>`;
        if (!st.files || st.files.length === 0) {
            const empty = document.createElement("div");
            empty.style.cssText = "font-size:11.5px;color:#94a3b8;";
            empty.textContent = "No tag lists installed yet. Download Danbooru / e621 above or import a local CSV.";
            filesCard.appendChild(empty);
        } else {
            for (const f of st.files) {
                const frow = document.createElement("div");
                frow.className = "ur-ac-mgr-row";
                frow.style.borderTop = "1px solid #1e2638";
                frow.style.paddingTop = "6px";
                const kb = (f.size_bytes / 1024).toFixed(0);
                const label = document.createElement("div");
                label.style.fontSize = "12px";
                const nameStrong = document.createElement("strong");
                nameStrong.textContent = String(f.name || "");
                const metaSpan = document.createElement("span");
                metaSpan.style.color = "#94a3b8";
                metaSpan.textContent = ` · ${Number(f.tag_count || 0).toLocaleString()} lines · ${kb} KB`;
                label.append(nameStrong, metaSpan);
                const delBtn = document.createElement("button");
                delBtn.className = "ur-ac-mgr-btn danger";
                delBtn.textContent = "Delete";
                delBtn.onclick = async () => {
                    await api.fetchApi(`/ultimate_refiner/autocomplete/file?name=${encodeURIComponent(f.name)}`, { method: "DELETE" });
                    const loaded = await tagStore.ensureLoaded(true);
                    setStatus(`Deleted ${f.name}. Active index: ${loaded.toLocaleString()} tags.`);
                    await render();
                };
                frow.append(label, delBtn);
                filesCard.appendChild(frow);
            }
        }
        contentWrap.appendChild(filesCard);
    }

    // Isolate pointer & focus events from ComfyUI Settings' Reka-UI dismissable-layer / focus-scope
    backdrop.addEventListener("pointerdown", (e) => e.stopPropagation());
    backdrop.addEventListener("mousedown", (e) => {
        e.stopPropagation();
        if (e.target === backdrop) closeModal();
    });
    backdrop.addEventListener("click", (e) => e.stopPropagation());
    backdrop.addEventListener("focusin", (e) => e.stopPropagation());
    backdrop.addEventListener("cancel", (e) => {
        e.preventDefault();
        e.stopPropagation();
        closeModal();
    });
    backdrop.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            closeModal();
        }
    });

    document.body.appendChild(backdrop);
    try {
        if (typeof backdrop.showModal === "function") {
            backdrop.showModal();
        }
    } catch {
        backdrop.setAttribute("open", "");
    }
    await render();
}

// ---------------------------------------------------------------------------
// Register Extension & Public Bridge
// ---------------------------------------------------------------------------

if (!window.__urTagAutocomplete) {
    window.__urTagAutocomplete = {
        _store: tagStore,
        attach: attachBuiltInTagAutocomplete,
        openManager: openTagManagerModal,
        reload: () => tagStore.ensureLoaded(true),
        hasWords: () => tagStore.hasWords(),
        ensureLoaded: () => tagStore.ensureLoaded(false),
        getConfig,
    };

    document.addEventListener(
        "focusin",
        (e) => {
            const ta = e?.target;
            if (!ta || ta.tagName !== "TEXTAREA") return;
            if (ta._urBuiltInAc || ta._urAcAttached || ta.dataset?.urSkipTagAc === "1") return;
            if (
                ta.classList.contains("comfy-multiline-input") ||
                ta.closest(".dom-widget, .litegraph, [data-testid='node-widget']")
            ) {
                attachBuiltInTagAutocomplete(ta, null, ta.dataset?.urOwnNode === "1");
            }
        },
        true
    );

    app.registerExtension({
        name: "UltimateRefiner.TagAutocomplete",
        init() {
            // Hook standard ComfyUI multiline STRING widgets (Smart Loader, CLIPTextEncode, etc.)
            const origSTRING = ComfyWidgets.STRING;
            if (typeof origSTRING === "function" && !origSTRING._urAcWrapped) {
                const wrapped = function (node, inputName, inputData) {
                    const r = origSTRING.apply(this, arguments);
                    try {
                        const cls = String(node?.comfyClass || node?.type || "");
                        if (inputData?.[1]?.multiline) {
                            const el = resolveWidgetTextarea(r?.widget);
                            if (el) {
                                if (cls === "UltimateRefinerKromossArtistEmbeddings" && inputName === "artists") {
                                    el.dataset.urSkipTagAc = "1";
                                } else {
                                    const isUr = isUltimateRefinerNode(node);
                                    if (isUr) el.dataset.urOwnNode = "1";
                                    attachBuiltInTagAutocomplete(el, null, isUr);
                                }
                            }
                        }
                    } catch {}
                    return r;
                };
                wrapped._urAcWrapped = true;
                ComfyWidgets.STRING = wrapped;
            }
        },
        nodeCreated(node) {
            attachToNodeTextareas(node, 0);
        },
        loadedGraphNode(node) {
            attachToNodeTextareas(node, 0);
        },
        setup() {
            const settingsApi = app?.ui?.settings;
            if (settingsApi?.addSetting) {
                settingsApi.addSetting({
                    id: LS_PREFIX + "Enabled",
                    name: "Tag Autocomplete: Enabled",
                    category: ["Ultimate Refiner", "Tag Autocomplete", "Enabled"],
                    type: "boolean",
                    defaultValue: DEFAULT_SETTINGS.enabled,
                    tooltip: "Enable Ultimate Refiner's built-in Danbooru/e621 tag autocomplete across Regional Studio, Smart Loader, and multiline prompt boxes.",
                    onChange: (v) => writeLocalSetting("Enabled", v),
                });
                settingsApi.addSetting({
                    id: LS_PREFIX + "Manager",
                    name: "Tag Autocomplete: Download / Manage Tag CSVs",
                    category: ["Ultimate Refiner", "Tag Autocomplete", "Tag Lists"],
                    type: () => {
                        const btn = document.createElement("button");
                        btn.textContent = "Manage / Download Tag Lists (Danbooru / e621 / CSV)";
                        btn.style.cssText = "padding:6px 12px;border-radius:6px;background:#4f46e5;color:#fff;border:1px solid #6366f1;cursor:pointer;font-weight:600;font-size:12px;";
                        btn.onclick = () => openTagManagerModal();
                        return btn;
                    },
                    defaultValue: "",
                });
                let lastSourceVal = readSetting("Source", DEFAULT_SETTINGS.source);
                settingsApi.addSetting({
                    id: LS_PREFIX + "Source",
                    name: "Tag Autocomplete: Active Tag List",
                    category: ["Ultimate Refiner", "Tag Autocomplete", "Active Source"],
                    type: "combo",
                    options: SOURCE_OPTIONS,
                    defaultValue: DEFAULT_SETTINGS.source,
                    tooltip: "Choose which installed local CSV tag lists to search.",
                    onChange: (v) => {
                        const changed = v !== lastSourceVal;
                        lastSourceVal = v;
                        writeLocalSetting("Source", v);
                        // Avoid eager CSV fetch/parse during ComfyUI startup (addSetting invokes onChange on boot);
                        // only reload immediately when the user actively switches sources after load!
                        if (changed && tagStore.hasWords()) {
                            tagStore.ensureLoaded(true);
                        }
                    },
                });
                settingsApi.addSetting({
                    id: LS_PREFIX + "ReplaceUnderscore",
                    name: "Tag Autocomplete: Replace Underscores with Spaces",
                    category: ["Ultimate Refiner", "Tag Autocomplete", "Replace Underscores"],
                    type: "boolean",
                    defaultValue: DEFAULT_SETTINGS.replaceUnderscore,
                    onChange: (v) => writeLocalSetting("ReplaceUnderscore", v),
                });
                settingsApi.addSetting({
                    id: LS_PREFIX + "EscapeParens",
                    name: "Tag Autocomplete: Escape Parentheses ()",
                    category: ["Ultimate Refiner", "Tag Autocomplete", "Escape Parentheses"],
                    type: "boolean",
                    defaultValue: DEFAULT_SETTINGS.escapeParens,
                    onChange: (v) => writeLocalSetting("EscapeParens", v),
                });
                settingsApi.addSetting({
                    id: LS_PREFIX + "Separator",
                    name: "Tag Autocomplete: Tag Separator",
                    category: ["Ultimate Refiner", "Tag Autocomplete", "Separator"],
                    type: "text",
                    defaultValue: DEFAULT_SETTINGS.separator,
                    onChange: (v) => writeLocalSetting("Separator", v),
                });
                settingsApi.addSetting({
                    id: LS_PREFIX + "MaxSuggestions",
                    name: "Tag Autocomplete: Max Suggestions",
                    category: ["Ultimate Refiner", "Tag Autocomplete", "Max Suggestions"],
                    type: "slider",
                    attrs: { min: 5, max: 50, step: 1 },
                    defaultValue: DEFAULT_SETTINGS.maxSuggestions,
                    onChange: (v) => writeLocalSetting("MaxSuggestions", v),
                });
                settingsApi.addSetting({
                    id: LS_PREFIX + "InsertOnTab",
                    name: "Tag Autocomplete: Insert on Tab",
                    category: ["Ultimate Refiner", "Tag Autocomplete", "Insert on Tab"],
                    type: "boolean",
                    defaultValue: DEFAULT_SETTINGS.insertOnTab,
                    onChange: (v) => writeLocalSetting("InsertOnTab", v),
                });
                settingsApi.addSetting({
                    id: LS_PREFIX + "InsertOnEnter",
                    name: "Tag Autocomplete: Insert on Enter",
                    category: ["Ultimate Refiner", "Tag Autocomplete", "Insert on Enter"],
                    type: "boolean",
                    defaultValue: DEFAULT_SETTINGS.insertOnEnter,
                    onChange: (v) => writeLocalSetting("InsertOnEnter", v),
                });
                settingsApi.addSetting({
                    id: LS_PREFIX + "YieldToCustomScripts",
                    name: "Tag Autocomplete: Auto-Yield to ComfyUI-Custom-Scripts",
                    category: ["Ultimate Refiner", "Tag Autocomplete", "Auto-Yield"],
                    type: "boolean",
                    defaultValue: DEFAULT_SETTINGS.yieldToCustomScripts,
                    tooltip: "Off by default so Ultimate Refiner autocomplete works reliably on ComfyUI v0.48+ even if ComfyUI-Custom-Scripts is still installed. Enable only if you prefer ComfyUI-Custom-Scripts on non-Ultimate Refiner nodes.",
                    onChange: (v) => writeLocalSetting("YieldToCustomScripts", v),
                });
            }

            // Lazy-load tag CSVs on first prompt <textarea> focus (zero eager startup main-thread parse!
            // Do NOT use { once: true } because clicking any button/input fires focusin before a textarea!)
            const onFirstTextareaFocus = (e) => {
                if (e?.target?.tagName !== "TEXTAREA") return;
                document.removeEventListener("focusin", onFirstTextareaFocus, true);
                if (getConfig().enabled && !tagStore.hasWords()) {
                    tagStore.ensureLoaded(false);
                }
            };
            document.addEventListener("focusin", onFirstTextareaFocus, true);
        },
    });
}
