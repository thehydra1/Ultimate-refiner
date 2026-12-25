"""
Clean-Room Kromoss / MOSS-Image Pure Artist Prefix Embedding Loader, Parser & Injector.

Compatible with the public `artist_embeddings_nolora.safetensors` format
(`lodestones/kromoss-artist-embeddings`) and ComfyUI's native `MOSSImage` conditioning
contract (`cond_tensor` `[B, L, 4096]`, `attention_mask` `[B, L]`, and
`context_attention_bias` `[B, L]`):
- Reads embedded `vocab_json` directly from safetensors `__metadata__` (without loading
  tensor weights into RAM during `@artist` search/autocomplete), falling back to
  `<stem>.json` or `artists.json` sidecar files.
- Supports `concat` (1 prefix token per artist) and `blend` (norm-preserving weighted
  average token) with `linear` or `log` attention biasing and optional long-prompt
  anti-drowning `length_comp`.
- Supports one-click auto-download from Hugging Face (ungated, ~16 MB) into ComfyUI's
  `models/embeddings/` directory.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import math
import os
import re
import struct
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

log = logging.getLogger("UltimateRefiner.KromossArtists")

AUTO_DOWNLOAD_CHOICE = "Auto-Download: artist_embeddings_nolora.safetensors (HF ~16 MB — No Login)"
NONE_CHOICE = "None (Bypass)"
EXTRA_FOLDER_NAME = "artist_embeddings"

HF_REPO_ID = "lodestones/kromoss-artist-embeddings"
HF_DEFAULT_FILENAME = "artist_embeddings_nolora.safetensors"
HF_DOWNLOAD_URL = (
    "https://huggingface.co/lodestones/kromoss-artist-embeddings/resolve/main/artist_embeddings_nolora.safetensors"
)

_OUTER_WEIGHT_RE = re.compile(r"^\(\s*(.+?)\s*:\s*([0-9]*\.?[0-9]+)\s*\)$")
_TRAILING_WEIGHT_RE = re.compile(r"^(.+?)\s*:\s*([0-9]*\.?[0-9]+)$")


@dataclass(frozen=True)
class ResolvedArtist:
    raw: str
    name: str
    index: int
    weight: float


@dataclass
class ArtistVocab:
    path: str
    artists: List[str]
    counts: Dict[str, int]
    by_lower: Dict[str, int]
    by_norm: Dict[str, int]
    ranked: List[Tuple[str, int]]  # (name, count) sorted by count desc, name asc
    search_entries: List[Tuple[str, int, str, str]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.search_entries is None:
            self.search_entries = [
                (name, count, name.lower(), _normalize_artist_key(name))
                for name, count in self.ranked
            ]


class _ArtistTableCache:
    """Thread-safe mtime/size-validated cache for artist vocabs and embedding tables."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._vocabs: Dict[Tuple[str, int, int], ArtistVocab] = {}
        self._tables: Dict[Tuple[str, int, int], Tuple[torch.Tensor, Dict[str, str]]] = {}

    def get_vocab(self, emb_path: Path) -> ArtistVocab:
        real = os.path.realpath(str(emb_path))
        st = os.stat(real)
        key = (real, int(st.st_mtime_ns), int(st.st_size))
        with self._lock:
            cached = self._vocabs.get(key)
            if cached is not None:
                return cached
        vocab = _build_vocab_from_path(Path(real))
        with self._lock:
            for k in [k for k in self._vocabs if k[0] == real]:
                del self._vocabs[k]
            self._vocabs[key] = vocab
        return vocab

    def get_table(self, emb_path: Path) -> Tuple[torch.Tensor, Dict[str, str]]:
        real = os.path.realpath(str(emb_path))
        st = os.stat(real)
        key = (real, int(st.st_mtime_ns), int(st.st_size))
        with self._lock:
            cached = self._tables.get(key)
            if cached is not None:
                return cached

        from safetensors import safe_open  # type: ignore

        with safe_open(real, framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            tensor = f.get_tensor("weight")
        if tensor.ndim != 2:
            raise ValueError(
                f"Expected 2D [N, D] 'weight' tensor in {real}, got shape {tuple(tensor.shape)}"
            )
        with self._lock:
            for k in [k for k in self._tables if k[0] == real]:
                del self._tables[k]
            self._tables[key] = (tensor, meta)
        return tensor, meta

    def clear(self) -> None:
        with self._lock:
            self._vocabs.clear()
            self._tables.clear()


_CACHE = _ArtistTableCache()


# ---------------------------------------------------------------------------
# Safetensors Metadata & Vocab Discovery
# ---------------------------------------------------------------------------

def read_safetensors_metadata(path: Path) -> Dict[str, str]:
    """
    Reads `__metadata__` directly from the safetensors binary header without
    loading any tensor weights into memory.
    """
    p = Path(path)
    with p.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            return {}
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        if header_len == 0 or header_len > 64 * 1024 * 1024:
            return {}
        header_raw = f.read(header_len)
    if len(header_raw) < header_len:
        return {}
    header_obj = json.loads(header_raw.decode("utf-8"))
    meta = header_obj.get("__metadata__")
    if not isinstance(meta, dict):
        return {}
    return {str(k): str(v) for k, v in meta.items()}


def _normalize_artist_key(name: str) -> str:
    return re.sub(r"\s+", " ", str(name or "").strip().lower().replace("_", " "))


def _parse_vocab_payload(raw: Any, source_path: str) -> ArtistVocab:
    artists: List[str] = []
    counts: Dict[str, int] = {}

    if isinstance(raw, list):
        artists = [str(a) for a in raw]
    elif isinstance(raw, dict) and isinstance(raw.get("artists"), list):
        artists = [str(a) for a in raw["artists"]]
        raw_counts = raw.get("counts")
        if isinstance(raw_counts, dict):
            for k, v in raw_counts.items():
                try:
                    counts[str(k)] = int(v)
                except Exception:
                    pass
        elif isinstance(raw_counts, list) and len(raw_counts) == len(artists):
            for a, c in zip(artists, raw_counts):
                try:
                    counts[a] = int(c)
                except Exception:
                    pass
    else:
        raise ValueError(f"Unrecognized artist vocab schema in {source_path}")

    by_lower: Dict[str, int] = {}
    by_norm: Dict[str, int] = {}
    for idx, name in enumerate(artists):
        low = name.strip().lower()
        norm = _normalize_artist_key(name)
        by_lower.setdefault(low, idx)
        by_norm.setdefault(norm, idx)

    ranked = sorted(
        ((name, int(counts.get(name, 0))) for name in artists),
        key=lambda item: (-item[1], item[0].lower()),
    )
    search_entries = [
        (name, count, name.lower(), _normalize_artist_key(name))
        for name, count in ranked
    ]
    return ArtistVocab(
        path=source_path,
        artists=artists,
        counts=counts,
        by_lower=by_lower,
        by_norm=by_norm,
        ranked=ranked,
        search_entries=search_entries,
    )


def _build_vocab_from_path(emb_path: Path) -> ArtistVocab:
    meta = read_safetensors_metadata(emb_path)
    raw_vocab_json = meta.get("vocab_json", "").strip()
    if raw_vocab_json:
        return _parse_vocab_payload(json.loads(raw_vocab_json), str(emb_path))

    # Fallback to sidecar <stem>.json or artists.json beside the safetensors file
    for sidecar in (emb_path.with_suffix(".json"), emb_path.parent / "artists.json"):
        if sidecar.is_file():
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            return _parse_vocab_payload(data, str(sidecar))

    raise FileNotFoundError(
        f"No embedded 'vocab_json' metadata or sidecar JSON (<stem>.json / artists.json) found for {emb_path.name}"
    )


def load_vocab_index(emb_path: Path) -> ArtistVocab:
    return _CACHE.get_vocab(emb_path)


def load_embedding_table(emb_path: Path) -> Tuple[torch.Tensor, ArtistVocab]:
    vocab = _CACHE.get_vocab(emb_path)
    tensor, _ = _CACHE.get_table(emb_path)
    if int(tensor.shape[0]) != len(vocab.artists):
        raise ValueError(
            f"Vocab length ({len(vocab.artists)}) does not match embedding table rows ({int(tensor.shape[0])}) "
            f"in {emb_path.name}"
        )
    return tensor, vocab


# ---------------------------------------------------------------------------
# ComfyUI Discovery & Auto-Download
# ---------------------------------------------------------------------------

def _register_extra_embeddings_folder() -> None:
    try:
        import folder_paths  # type: ignore

        if EXTRA_FOLDER_NAME not in folder_paths.folder_names_and_paths:
            target = os.path.join(folder_paths.models_dir, EXTRA_FOLDER_NAME)
            folder_paths.folder_names_and_paths[EXTRA_FOLDER_NAME] = ([target], {".safetensors"})
    except Exception:
        pass


_register_extra_embeddings_folder()


def discover_kromoss_embedding_files() -> List[str]:
    """Lists available `.safetensors` embedding tables + auto-download & bypass choices."""
    found: List[str] = []
    seen: set[str] = set()
    try:
        import folder_paths  # type: ignore

        _register_extra_embeddings_folder()
        for folder_key in (EXTRA_FOLDER_NAME, "embeddings"):
            try:
                names = folder_paths.get_filename_list(folder_key)
            except Exception:
                continue
            for name in names:
                if not str(name).lower().endswith(".safetensors"):
                    continue
                tag = f"{folder_key}/{name}" if folder_key == EXTRA_FOLDER_NAME else str(name)
                if tag not in seen:
                    seen.add(tag)
                    found.append(tag)
    except Exception:
        pass

    # Prioritize files named like kromoss / artist_embeddings
    preferred = sorted(
        [f for f in found if any(k in f.lower() for k in ("artist_embeddings", "kromoss"))],
        key=lambda s: (0 if "nolora" in s.lower() else 1, s.lower()),
    )
    others = sorted(f for f in found if f not in set(preferred))
    ordered = preferred + others

    has_default = any(HF_DEFAULT_FILENAME in f.lower() for f in ordered)
    choices: List[str] = list(ordered)
    if not has_default:
        choices.append(AUTO_DOWNLOAD_CHOICE)
    elif AUTO_DOWNLOAD_CHOICE not in choices:
        choices.append(AUTO_DOWNLOAD_CHOICE)
    choices.append(NONE_CHOICE)
    return choices


def _get_embeddings_dir() -> Path:
    try:
        import folder_paths  # type: ignore

        dirs = folder_paths.get_folder_paths("embeddings")
        if dirs:
            p = Path(dirs[0])
            p.mkdir(parents=True, exist_ok=True)
            return p
    except Exception:
        pass
    fallback = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "embeddings")))
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _find_existing_default_embeddings() -> Optional[Path]:
    """Searches configured ComfyUI embedding folders for `artist_embeddings_nolora.safetensors`."""
    candidates: List[Path] = []
    try:
        import folder_paths  # type: ignore

        for key in ("embeddings", EXTRA_FOLDER_NAME):
            try:
                for d in folder_paths.get_folder_paths(key):
                    candidates.append(Path(d) / HF_DEFAULT_FILENAME)
            except Exception:
                pass
    except Exception:
        pass
    candidates.append(_get_embeddings_dir() / HF_DEFAULT_FILENAME)
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 1024:
                return cand
        except OSError:
            pass
    return None


_DOWNLOAD_LOCK = threading.Lock()
_DOWNLOAD_STATE: Dict[str, Any] = {"running": False, "error": ""}
_UPDATE_CHECK_LOCK = threading.Lock()
_UPDATE_CHECK_STATE: Dict[str, Any] = {
    "checked_once": False,
    "last_check": 0.0,
    "last_remote_etag": "",
    "last_remote_size": 0,
    "checking": False,
}
_LOCAL_SHA256_CACHE: Dict[Tuple[str, int, int], str] = {}
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _is_hf_default_selection(selection: str) -> bool:
    sel = str(selection or "").strip()
    if not sel:
        return False
    if sel == AUTO_DOWNLOAD_CHOICE or sel.startswith("Auto-Download:"):
        return True
    return os.path.basename(sel).lower() == HF_DEFAULT_FILENAME


def _fetch_remote_default_meta(timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    """Lightweight HTTP HEAD check against Hugging Face to read ETag/SHA256 and Content-Length."""
    req = urllib.request.Request(
        HF_DOWNLOAD_URL,
        method="HEAD",
        headers={"User-Agent": "UltimateRefiner/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_etag = (
            resp.headers.get("X-Linked-Etag")
            or resp.headers.get("ETag")
            or ""
        ).strip()
        if raw_etag.startswith("W/"):
            raw_etag = raw_etag[2:].strip()
        etag = raw_etag.strip('"').strip()
        raw_len = resp.headers.get("Content-Length")
        try:
            size = int(raw_len) if raw_len is not None else 0
        except (TypeError, ValueError):
            size = 0
        return {"etag": etag, "size": size}


def _compute_file_sha256(path: Path) -> str:
    real = os.path.realpath(str(path))
    st = os.stat(real)
    key = (real, int(st.st_mtime_ns), int(st.st_size))
    cached = _LOCAL_SHA256_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with open(real, "rb") as f:
        while True:
            chunk = f.read(256 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    for k in [k for k in _LOCAL_SHA256_CACHE if k[0] == real]:
        _LOCAL_SHA256_CACHE.pop(k, None)
    _LOCAL_SHA256_CACHE[key] = digest
    return digest


def _is_local_file_outdated(local_path: Path, remote_meta: Dict[str, Any]) -> bool:
    remote_size = int(remote_meta.get("size") or 0)
    remote_etag = str(remote_meta.get("etag") or "").strip()
    local_size = local_path.stat().st_size
    if remote_size > 0 and local_size != remote_size:
        return True
    if _HEX64_RE.match(remote_etag):
        return _compute_file_sha256(local_path).lower() != remote_etag.lower()
    return False


def _download_default_embeddings_to(target: Path) -> Path:
    """Streams `HF_DOWNLOAD_URL` atomically to `<target>.part`, validates safetensors header, and replaces `target`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f"{target.name}.part"
    log.info("Downloading %s from Hugging Face (%s)...", HF_DEFAULT_FILENAME, HF_DOWNLOAD_URL)
    req = urllib.request.Request(HF_DOWNLOAD_URL, headers={"User-Agent": "UltimateRefiner/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out_f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out_f.write(chunk)
        if not tmp_path.is_file() or tmp_path.stat().st_size < 1024:
            raise RuntimeError("Downloaded file is empty or incomplete.")
        # Validate safetensors header before replacing existing file
        read_safetensors_metadata(tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.is_file():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    with _UPDATE_CHECK_LOCK:
        _UPDATE_CHECK_STATE["checked_once"] = True
        _UPDATE_CHECK_STATE["last_check"] = time.monotonic()
    return target


def ensure_downloaded_default_embeddings() -> Path:
    """
    Downloads `artist_embeddings_nolora.safetensors` (~16-28 MB, ungated) from
    `lodestones/kromoss-artist-embeddings` into `models/embeddings/` atomically.
    """
    existing = _find_existing_default_embeddings()
    if existing is not None:
        return existing

    with _DOWNLOAD_LOCK:
        existing = _find_existing_default_embeddings()
        if existing is not None:
            return existing
        return _download_default_embeddings_to(_get_embeddings_dir() / HF_DEFAULT_FILENAME)


def check_and_update_default_embeddings(
    target_path: Optional[Path] = None,
    force: bool = False,
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """
    Checks Hugging Face once per ComfyUI session on first use (unless `force=True`) for a newer
    `artist_embeddings_nolora.safetensors` release via lightweight HTTP HEAD ETag/Content-Length.
    Atomically replaces the local file when outdated. Safe offline: network errors fall back to the
    existing local file without raising.
    """
    resolved_target = target_path if (target_path is not None and target_path.is_file()) else _find_existing_default_embeddings()
    if resolved_target is None or not resolved_target.is_file():
        downloaded = ensure_downloaded_default_embeddings()
        cnt = len(load_vocab_index(downloaded).artists)
        return {"checked": True, "updated": True, "path": str(downloaded), "artist_count": cnt, "error": ""}

    if not force:
        with _UPDATE_CHECK_LOCK:
            if _UPDATE_CHECK_STATE.get("checked_once"):
                return {"checked": False, "updated": False, "path": str(resolved_target), "error": ""}

    try:
        remote_meta = _fetch_remote_default_meta(timeout=timeout)
    except Exception as exc:
        with _UPDATE_CHECK_LOCK:
            _UPDATE_CHECK_STATE["checked_once"] = True
            _UPDATE_CHECK_STATE["last_check"] = time.monotonic()
        log.debug("Kromoss artist embedding update check skipped (offline/error): %s", exc)
        return {"checked": False, "updated": False, "path": str(resolved_target), "error": str(exc)}

    if not remote_meta:
        with _UPDATE_CHECK_LOCK:
            _UPDATE_CHECK_STATE["checked_once"] = True
            _UPDATE_CHECK_STATE["last_check"] = time.monotonic()
        return {"checked": False, "updated": False, "path": str(resolved_target), "error": "Empty response"}

    with _UPDATE_CHECK_LOCK:
        _UPDATE_CHECK_STATE["checked_once"] = True
        _UPDATE_CHECK_STATE["last_check"] = time.monotonic()
        _UPDATE_CHECK_STATE["last_remote_etag"] = str(remote_meta.get("etag") or "")
        _UPDATE_CHECK_STATE["last_remote_size"] = int(remote_meta.get("size") or 0)

    if not _is_local_file_outdated(resolved_target, remote_meta):
        cnt = len(load_vocab_index(resolved_target).artists)
        return {"checked": True, "updated": False, "path": str(resolved_target), "artist_count": cnt, "error": ""}

    old_cnt = 0
    try:
        old_cnt = len(load_vocab_index(resolved_target).artists)
    except Exception:
        pass

    try:
        with _DOWNLOAD_LOCK:
            if not _is_local_file_outdated(resolved_target, remote_meta):
                cnt = len(load_vocab_index(resolved_target).artists)
                return {"checked": True, "updated": False, "path": str(resolved_target), "artist_count": cnt, "error": ""}
            _download_default_embeddings_to(resolved_target)
        new_cnt = len(load_vocab_index(resolved_target).artists)
        log.info(
            "Updated %s from Hugging Face (%d -> %d artists).",
            resolved_target.name,
            old_cnt,
            new_cnt,
        )
        return {"checked": True, "updated": True, "path": str(resolved_target), "artist_count": new_cnt, "error": ""}
    except Exception as exc:
        log.warning("Auto-update of %s failed (keeping local copy): %s", resolved_target.name, exc)
        return {"checked": True, "updated": False, "path": str(resolved_target), "error": str(exc)}


def start_background_update_check(target_path: Path, force: bool = False) -> bool:
    """Spawns a single non-blocking daemon thread once per session to refresh `artist_embeddings_nolora.safetensors` if stale."""
    with _UPDATE_CHECK_LOCK:
        if _UPDATE_CHECK_STATE.get("checking") or _DOWNLOAD_STATE.get("running"):
            return False
        if not force and _UPDATE_CHECK_STATE.get("checked_once"):
            return False
        _UPDATE_CHECK_STATE["checking"] = True

    def _worker() -> None:
        try:
            check_and_update_default_embeddings(target_path=target_path, force=force)
        finally:
            with _UPDATE_CHECK_LOCK:
                _UPDATE_CHECK_STATE["checking"] = False

    t = threading.Thread(target=_worker, name="ur_kromoss_artist_upd", daemon=True)
    t.start()
    return True


def start_background_default_download() -> Dict[str, Any]:
    """Starts a single daemon download thread for the default artist table if missing."""
    if _find_existing_default_embeddings() is not None:
        return {"running": False, "available": True, "error": ""}

    with _DOWNLOAD_LOCK:
        if _find_existing_default_embeddings() is not None:
            return {"running": False, "available": True, "error": ""}
        if not _DOWNLOAD_STATE["running"]:
            _DOWNLOAD_STATE["running"] = True
            _DOWNLOAD_STATE["error"] = ""

            def _worker() -> None:
                try:
                    ensure_downloaded_default_embeddings()
                except Exception as exc:
                    _DOWNLOAD_STATE["error"] = str(exc)
                    log.warning("Auto-download of %s failed: %s", HF_DEFAULT_FILENAME, exc)
                finally:
                    _DOWNLOAD_STATE["running"] = False

            t = threading.Thread(target=_worker, name="ur_kromoss_artist_dl", daemon=True)
            t.start()

        return {
            "running": bool(_DOWNLOAD_STATE["running"]),
            "available": False,
            "error": str(_DOWNLOAD_STATE["error"] or ""),
        }


def resolve_kromoss_embedding_path(
    selection: str,
    allow_download: bool = True,
    auto_update: bool = False,
) -> Optional[Path]:
    """Resolves a dropdown selection or local path into a readable `.safetensors` Path."""
    sel = str(selection or "").strip()
    if not sel or sel == NONE_CHOICE:
        return None

    resolved: Optional[Path] = None
    freshly_downloaded = False
    if sel == AUTO_DOWNLOAD_CHOICE or sel.startswith("Auto-Download:"):
        existing = _find_existing_default_embeddings()
        if existing is not None:
            resolved = existing
        elif allow_download:
            resolved = ensure_downloaded_default_embeddings()
            freshly_downloaded = True
    else:
        try:
            import folder_paths  # type: ignore

            prefix = f"{EXTRA_FOLDER_NAME}/"
            if sel.startswith(prefix):
                p = folder_paths.get_full_path(EXTRA_FOLDER_NAME, sel[len(prefix) :])
                if p and os.path.isfile(p):
                    resolved = Path(p)
            if resolved is None:
                for key in ("embeddings", EXTRA_FOLDER_NAME):
                    p = folder_paths.get_full_path(key, sel)
                    if p and os.path.isfile(p):
                        resolved = Path(p)
                        break
        except Exception:
            pass

        if resolved is None:
            direct = Path(sel)
            if direct.is_file():
                resolved = direct

    if (
        resolved is not None
        and auto_update
        and not freshly_downloaded
        and _is_hf_default_selection(sel)
    ):
        try:
            check_and_update_default_embeddings(target_path=resolved, force=False)
        except Exception as exc:
            log.debug("Kromoss artist auto-update check skipped: %s", exc)

    return resolved


def search_artists(
    emb_selection: str,
    query: str = "",
    limit: int = 80,
    auto_download: bool = False,
    auto_update: bool = False,
) -> Dict[str, Any]:
    """Searches artist names without loading embedding weights into RAM."""
    path = resolve_kromoss_embedding_path(emb_selection, allow_download=False, auto_update=False)
    if path is None:
        if auto_download and str(emb_selection or "").strip().startswith("Auto-Download:"):
            dl = start_background_default_download()
            if dl.get("available"):
                path = resolve_kromoss_embedding_path(emb_selection, allow_download=False, auto_update=False)
            else:
                return {
                    "total": 0,
                    "artists": [],
                    "available": False,
                    "downloading": bool(dl.get("running")),
                    "error": str(dl.get("error") or ""),
                }
        if path is None:
            return {"total": 0, "artists": [], "available": False, "downloading": False}
    elif auto_update and _is_hf_default_selection(emb_selection):
        start_background_update_check(path, force=False)
    vocab = load_vocab_index(path)
    q_raw = str(query or "").strip().lstrip("@").lower()
    q_norm = _normalize_artist_key(q_raw)
    cap = max(1, min(200, int(limit)))

    if not q_raw:
        top = [{"name": n, "count": c} for n, c in vocab.ranked[:cap]]
        return {"total": len(vocab.artists), "artists": top, "available": True}

    prefix_hits: List[Dict[str, Any]] = []
    sub_hits: List[Dict[str, Any]] = []
    for name, count, low, norm in vocab.search_entries:
        if low.startswith(q_raw) or norm.startswith(q_norm):
            prefix_hits.append({"name": name, "count": count})
        elif q_raw in low or q_norm in norm:
            sub_hits.append({"name": name, "count": count})
        if len(prefix_hits) >= cap and len(sub_hits) >= cap:
            break

    combined = (prefix_hits + sub_hits)[:cap]
    return {"total": len(vocab.artists), "artists": combined, "available": True}


# ---------------------------------------------------------------------------
# Artist Token Parser
# ---------------------------------------------------------------------------

def _split_artist_entries(text: str) -> List[str]:
    """Splits comma/newline-separated artist specs while respecting parentheses."""
    entries: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in str(text or ""):
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in (",", "\n", "\r") and depth == 0:
            tok = "".join(buf).strip()
            if tok:
                entries.append(tok)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        entries.append(tail)
    return entries


def parse_artist_spec(
    artists_text: str,
    vocab: ArtistVocab,
    unknown_policy: str = "warn_and_skip",
) -> Tuple[List[ResolvedArtist], List[str]]:
    """
    Parses `@artistA, @artistB:0.8, (@ruu (tksymkw):1.2)` into resolved indices & weights.
    Returns `(resolved_artists, skipped_names)`.
    """
    resolved: List[ResolvedArtist] = []
    skipped: List[str] = []

    for raw_entry in _split_artist_entries(artists_text):
        tok = raw_entry.strip()
        weight = 1.0

        m_outer = _OUTER_WEIGHT_RE.match(tok)
        if m_outer:
            tok = m_outer.group(1).strip()
            weight = float(m_outer.group(2))
        else:
            m_trail = _TRAILING_WEIGHT_RE.match(tok)
            if m_trail:
                tok = m_trail.group(1).strip()
                weight = float(m_trail.group(2))

        clean_name = tok.lstrip("@").strip()
        if not clean_name:
            continue
        weight = max(0.0, min(5.0, float(weight)))

        idx = vocab.by_lower.get(clean_name.lower())
        if idx is None:
            idx = vocab.by_norm.get(_normalize_artist_key(clean_name))

        if idx is None:
            if str(unknown_policy).lower() == "error":
                suggestions = difflib.get_close_matches(clean_name, vocab.artists, n=5, cutoff=0.55)
                hint = f" Did you mean: {', '.join('@' + s for s in suggestions)}?" if suggestions else ""
                raise ValueError(f"Unknown Kromoss artist '{clean_name}' in {Path(vocab.path).name}.{hint}")
            log.warning("Unknown Kromoss artist '%s' skipped.", clean_name)
            skipped.append(clean_name)
            continue

        resolved.append(
            ResolvedArtist(
                raw=raw_entry,
                name=vocab.artists[idx],
                index=idx,
                weight=weight,
            )
        )

    return resolved, skipped


def format_resolved_artists(resolved: List[ResolvedArtist]) -> str:
    parts: List[str] = []
    for r in resolved:
        if abs(r.weight - 1.0) <= 1e-4:
            parts.append(f"@{r.name}")
        else:
            parts.append(f"@{r.name}:{r.weight:.2f}".rstrip("0").rstrip("."))
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Prefix Conditioning Injection (MOSSImage / Qwen3.5-9B Compatible)
# ---------------------------------------------------------------------------

def compute_attention_bias(weight: float, mapping: str = "linear") -> float:
    w = float(weight)
    if str(mapping).lower() == "log":
        return math.log(max(w, 1e-4))
    return 2.0 * (w - 1.0)


def compute_length_comp_bias(
    valid_tokens: int,
    ref_tokens: int = 0,
    length_comp: float = 0.0,
) -> float:
    lc = float(length_comp)
    if lc <= 0.0:
        return 0.0
    ref = int(ref_tokens) if int(ref_tokens) > 0 else 64
    ratio = max(float(max(1, valid_tokens)) / float(max(1, ref)), 1.0)
    return lc * math.log(ratio)


def build_artist_prefix_vectors(
    table: torch.Tensor,
    resolved: List[ResolvedArtist],
    *,
    mode: str = "concat",
    strength: float = 1.0,
    bias_mapping: str = "linear",
    extra_bias: float = 0.0,
) -> Tuple[Optional[torch.Tensor], List[float]]:
    """
    Builds `[K, D]` prefix embeddings on CPU float32 and per-token logit biases.
    - Artists with `:0` weight (`weight <= 1e-6`) are muted cleanly and dropped.
    - `blend` mode uses weighted self-mean `sum(w_i^2) / sum(w_i)` so effective strength is
      100% continuous across 1 -> N artists, equal weights, and `:0` muting!
    """
    if not resolved or float(strength) <= 0.0:
        return None, []

    active = [r for r in resolved if float(r.weight) > 1e-6]
    if not active:
        return None, []

    ids = torch.tensor([r.index for r in active], dtype=torch.long)
    vecs = table.index_select(0, ids).float()  # [M, D]
    weights = [float(r.weight) for r in active]
    s = float(strength)
    m = str(mode or "concat").strip().lower()

    if m == "blend":
        if len(active) == 1:
            bias = [compute_attention_bias(weights[0] * s, bias_mapping) + float(extra_bias)]
            return vecs, bias
        w_t = torch.tensor(weights, dtype=torch.float32).unsqueeze(-1)
        w_sum = w_t.sum().clamp_min(1e-8)
        mixed = (vecs * w_t).sum(dim=0, keepdim=True) / w_sum
        norms = vecs.norm(dim=-1, keepdim=True)
        target_norm = (norms * w_t).sum(dim=0, keepdim=True) / w_sum
        mixed = mixed * (target_norm / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        eff_blend_w = sum(w * w for w in weights) / max(1e-8, sum(weights))
        bias = [compute_attention_bias(eff_blend_w * s, bias_mapping) + float(extra_bias)]
        return mixed, bias

    if m != "concat":
        raise ValueError(f"Unsupported mode {mode!r}; expected 'concat' or 'blend'")

    biases = [compute_attention_bias(w * s, bias_mapping) + float(extra_bias) for w in weights]
    return vecs, biases


def inject_kromoss_artists_into_conditioning(
    conditioning: List[List[Any]],
    table: torch.Tensor,
    resolved: List[ResolvedArtist],
    *,
    mode: str = "concat",
    strength: float = 1.0,
    bias_mapping: str = "linear",
    length_comp: float = 0.0,
    ref_tokens: int = 0,
) -> List[List[Any]]:
    """
    Prepends `[K, D]` artist prefix tokens to every entry in a ComfyUI `CONDITIONING`
    list without mutating the caller's tensors or dictionaries.
    """
    if not resolved or float(strength) <= 0.0 or not conditioning:
        return conditioning

    out: List[List[Any]] = []
    for entry in conditioning:
        if not entry or not isinstance(entry[0], torch.Tensor):
            out.append(entry)
            continue
        cond_tensor = entry[0]
        cond_dict = entry[1].copy() if (len(entry) > 1 and isinstance(entry[1], dict)) else {}

        if cond_tensor.ndim != 3:
            raise ValueError(
                f"Expected 3D conditioning tensor [B, L, D], got shape {tuple(cond_tensor.shape)}"
            )
        batch, seq_len, dim_in = cond_tensor.shape

        mask = cond_dict.get("attention_mask")
        if isinstance(mask, torch.Tensor) and mask.ndim >= 2:
            valid_len = int(mask[0].bool().sum().item())
        else:
            valid_len = int(seq_len)

        len_bias = compute_length_comp_bias(valid_len, ref_tokens=ref_tokens, length_comp=length_comp)
        prefix_cpu, prefix_biases = build_artist_prefix_vectors(
            table,
            resolved,
            mode=mode,
            strength=strength,
            bias_mapping=bias_mapping,
            extra_bias=len_bias,
        )
        if prefix_cpu is None:
            out.append([cond_tensor, cond_dict])
            continue

        k, dim = int(prefix_cpu.shape[0]), int(prefix_cpu.shape[1])
        if dim_in != dim:
            raise ValueError(
                f"Conditioning hidden dim ({dim_in}) != artist embedding dim ({dim}). "
                f"Kromoss Artist Embeddings require MOSS-Image / Qwen3.5-9B conditioning (dim={dim})."
            )

        prefix_dev = prefix_cpu.to(device=cond_tensor.device, dtype=cond_tensor.dtype)
        prefix_exp = prefix_dev.unsqueeze(0).expand(batch, -1, -1)
        new_cond = torch.cat((prefix_exp, cond_tensor), dim=1)

        if isinstance(mask, torch.Tensor):
            ones = torch.ones((mask.shape[0], k), dtype=mask.dtype, device=mask.device)
            cond_dict["attention_mask"] = torch.cat((ones, mask), dim=1)

        has_nonzero_bias = any(abs(b) > 1e-6 for b in prefix_biases)
        existing_bias = cond_dict.get("context_attention_bias")
        if isinstance(existing_bias, torch.Tensor):
            pb = torch.tensor(prefix_biases, dtype=existing_bias.dtype, device=existing_bias.device)
            pb = pb.unsqueeze(0).expand(existing_bias.shape[0], -1)
            cond_dict["context_attention_bias"] = torch.cat((pb, existing_bias), dim=1)
        elif has_nonzero_bias:
            pb = torch.tensor(prefix_biases, dtype=torch.float32, device=cond_tensor.device)
            pb = pb.unsqueeze(0).expand(batch, -1)
            zeros = torch.zeros((batch, seq_len), dtype=torch.float32, device=cond_tensor.device)
            cond_dict["context_attention_bias"] = torch.cat((pb, zeros), dim=1)

        out.append([new_cond, cond_dict])

    return out


try:
    from ..nodes.smart_loader_node import register_unload_cleanup_callback as _register_kromoss_cleanup
except Exception:
    try:
        from nodes.smart_loader_node import register_unload_cleanup_callback as _register_kromoss_cleanup
    except Exception:
        _register_kromoss_cleanup = None

if _register_kromoss_cleanup is not None:
    _register_kromoss_cleanup(_CACHE.clear)
