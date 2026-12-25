"""
Built-In Tag Autocomplete Storage & PromptServer Routes for Hydra's Refiner Nodes (`Ultimate Refiner`).

Stores user-downloaded or user-uploaded Danbooru / e621 / custom CSV tag lists strictly in a
gitignored local directory (`user_data/autocomplete/`) — zero tag datasets are bundled in git,
and downloads are strictly user-triggered from the ComfyUI Settings -> Tag Autocomplete Manager.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import socket
import tempfile
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

_LINE_COUNT_CACHE: Dict[Tuple[str, int, int], int] = {}

MAX_UPLOAD_BYTES = 40 * 1024 * 1024  # 40 MB safety cap

TAG_LIST_PRESETS: Dict[str, Dict[str, str]] = {
    "danbooru": {
        "id": "danbooru",
        "label": "Danbooru Master Tags (DominikDoom)",
        "filename": "danbooru.csv",
        "url": "https://raw.githubusercontent.com/DominikDoom/a1111-sd-webui-tagcomplete/main/tags/danbooru.csv",
        "description": "Community-standard Danbooru CSV (Illustrious, Pony, Anime SDXL) with categories, counts & aliases.",
    },
    "e621": {
        "id": "e621",
        "label": "e621 Master Tags (DominikDoom)",
        "filename": "e621.csv",
        "url": "https://raw.githubusercontent.com/DominikDoom/a1111-sd-webui-tagcomplete/main/tags/e621.csv",
        "description": "Community-standard e621 CSV (NoobAI-XL, 3wolf, Illustrious/Furry) with species, categories, counts & aliases.",
    },
}

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def get_autocomplete_dir(pack_root: str) -> str:
    return os.path.realpath(os.path.join(pack_root, "user_data", "autocomplete"))


def sanitize_tag_filename(raw_name: str, default_name: str = "custom.csv") -> str:
    base = os.path.basename(str(raw_name or "").strip())
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._-")
    if not cleaned:
        cleaned = default_name
    root, ext = os.path.splitext(cleaned)
    root = root.strip("._-") or "custom"
    if ext.lower() not in (".csv", ".txt"):
        cleaned = f"{root}.csv"
    else:
        cleaned = f"{root}{ext.lower()}"
    return cleaned[:96]


def _is_blocked_ip(ip_obj: Any) -> bool:
    mapped = getattr(ip_obj, "ipv4_mapped", None)
    if mapped is not None and _is_blocked_ip(mapped):
        return True
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not getattr(ip_obj, "is_global", True)
    )


def validate_download_url(url: str, require_dns: bool = False) -> str:
    raw = str(url or "").strip()
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in ("https", "http"):
        raise ValueError("Only http:// and https:// URLs are allowed.")
    host = (parsed.hostname or "").strip().rstrip(".").lower()
    if not host or host in ("localhost", "ip6-localhost", "ip6-loopback") or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("Localhost and internal addresses are not permitted.")

    # Check literal IPv4 / IPv6 addresses (including IPv4-mapped IPv6 and integer-encoded IPs)
    try:
        ip_lit = ipaddress.ip_address(host)
        if _is_blocked_ip(ip_lit):
            raise ValueError("Private, loopback, and link-local IP addresses are not permitted.")
        return raw
    except ValueError as exc:
        if "not permitted" in str(exc):
            raise

    # Resolve hostname via DNS and block any private/loopback/link-local/reserved address (SSRF defense)
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme.lower() == "https" else 80), proto=socket.IPPROTO_TCP)
        for info in infos:
            addr_str = info[4][0]
            ip_obj = ipaddress.ip_address(addr_str.split("%", 1)[0])
            if _is_blocked_ip(ip_obj):
                raise ValueError(f"Host '{host}' resolves to a restricted non-public IP address.")
    except socket.gaierror:
        if require_dns:
            raise ValueError(f"Could not resolve host '{host}'.")

    return raw


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validates every HTTP redirect Location target against SSRF rules before following."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved_target = urllib.parse.urljoin(req.full_url, newurl)
        validate_download_url(resolved_target, require_dns=True)
        return super().redirect_request(req, fp, code, msg, headers, resolved_target)


def _count_nonempty_lines(path: str) -> int:
    real = os.path.realpath(path)
    try:
        st = os.stat(real)
        key = (real, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return 0
    cached = _LINE_COUNT_CACHE.get(key)
    if cached is not None:
        return cached
    count = 0
    try:
        with open(real, "rb") as f:
            for line in f:
                if line.strip():
                    count += 1
    except Exception:
        return 0
    for old_k in [k for k in _LINE_COUNT_CACHE if k[0] == real]:
        _LINE_COUNT_CACHE.pop(old_k, None)
    if len(_LINE_COUNT_CACHE) >= 256:
        _LINE_COUNT_CACHE.clear()
    _LINE_COUNT_CACHE[key] = count
    return count


def list_autocomplete_files(ac_dir: str) -> List[Dict[str, Any]]:
    ac_dir = os.path.realpath(ac_dir)
    if not os.path.isdir(ac_dir):
        return []
    out: List[Dict[str, Any]] = []
    for fname in sorted(os.listdir(ac_dir)):
        if not fname.lower().endswith((".csv", ".txt")):
            continue
        full = os.path.realpath(os.path.join(ac_dir, fname))
        if not full.startswith(ac_dir + os.sep) or not os.path.isfile(full):
            continue
        try:
            st = os.stat(full)
            out.append({
                "name": fname,
                "size_bytes": int(st.st_size),
                "tag_count": _count_nonempty_lines(full),
                "mtime": float(st.st_mtime),
            })
        except Exception:
            continue
    return out


def save_autocomplete_file(ac_dir: str, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
    if not raw_bytes or len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Tag file must be between 1 byte and {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    ac_dir = os.path.realpath(ac_dir)
    os.makedirs(ac_dir, exist_ok=True)
    safe_name = sanitize_tag_filename(filename)
    target = os.path.realpath(os.path.join(ac_dir, safe_name))
    if not target.startswith(ac_dir + os.sep):
        raise ValueError("Invalid filename.")
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=ac_dir, prefix=f".{safe_name}.", suffix=".tmp", delete=False
        ) as f:
            tmp_path = f.name
            f.write(raw_bytes)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return {
        "name": safe_name,
        "size_bytes": len(raw_bytes),
        "tag_count": _count_nonempty_lines(target),
    }


def delete_autocomplete_file(ac_dir: str, filename: str) -> bool:
    ac_dir = os.path.realpath(ac_dir)
    safe_name = sanitize_tag_filename(filename)
    target = os.path.realpath(os.path.join(ac_dir, safe_name))
    if not target.startswith(ac_dir + os.sep) or not os.path.isfile(target):
        return False
    os.remove(target)
    return True


def find_pysssss_autocomplete_file(pack_root: str) -> Optional[str]:
    """Detects an existing ComfyUI-Custom-Scripts user/autocomplete.txt for optional 1-click import."""
    custom_nodes_dir = os.path.dirname(os.path.realpath(pack_root))
    if not os.path.isdir(custom_nodes_dir):
        return None
    try:
        for entry in os.listdir(custom_nodes_dir):
            if "custom-script" not in entry.lower():
                continue
            cand = os.path.join(custom_nodes_dir, entry, "user", "autocomplete.txt")
            if os.path.isfile(cand) and os.path.getsize(cand) > 0:
                return cand
    except Exception:
        return None
    return None


def download_tag_url_bytes(url: str, timeout: float = 30.0) -> bytes:
    clean_url = validate_download_url(url, require_dns=True)
    req = urllib.request.Request(
        clean_url,
        headers={"User-Agent": "UltimateRefiner-ComfyUI-Autocomplete/1.0"},
    )
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:
        chunks: List[bytes] = []
        total = 0
        while True:
            buf = resp.read(256 * 1024)
            if not buf:
                break
            total += len(buf)
            if total > MAX_UPLOAD_BYTES:
                raise ValueError(f"Downloaded file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
            chunks.append(buf)
    return b"".join(chunks)


def register_autocomplete_routes(pack_root: str) -> bool:
    """Registers HTTP endpoints on ComfyUI's PromptServer for managing local tag autocomplete CSVs."""
    try:
        from aiohttp import web
        from server import PromptServer

        server_inst = getattr(PromptServer, "instance", None)
        if server_inst is None or getattr(server_inst, "_ur_autocomplete_routes_registered", False):
            return False

        ac_dir = get_autocomplete_dir(pack_root)

        def _build_status() -> Dict[str, Any]:
            pysssss_path = find_pysssss_autocomplete_file(pack_root)
            return {
                "presets": list(TAG_LIST_PRESETS.values()),
                "files": list_autocomplete_files(ac_dir),
                "has_pysssss_words": bool(pysssss_path),
            }

        @server_inst.routes.get("/ultimate_refiner/autocomplete/status")
        async def _ac_status(request):
            return web.json_response(await asyncio.to_thread(_build_status))

        @server_inst.routes.get("/ultimate_refiner/autocomplete/file")
        async def _ac_get_file(request):
            fname = request.query.get("name", "")
            if not fname:
                return web.Response(status=400, text="Missing name parameter")
            safe_name = sanitize_tag_filename(fname)
            target = os.path.realpath(os.path.join(ac_dir, safe_name))
            if not target.startswith(ac_dir + os.sep) or not os.path.isfile(target):
                return web.Response(status=404, text="Tag file not found")
            return web.FileResponse(
                target,
                headers={
                    "Content-Type": "text/plain; charset=utf-8",
                    "Cache-Control": "no-cache",
                },
            )

        @server_inst.routes.post("/ultimate_refiner/autocomplete/download")
        async def _ac_download(request):
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "Invalid JSON body"}, status=400)

            preset_id = str(body.get("preset") or "").strip().lower()
            if preset_id and preset_id in TAG_LIST_PRESETS:
                spec = TAG_LIST_PRESETS[preset_id]
                url = spec["url"]
                filename = spec["filename"]
            else:
                url = str(body.get("url") or "").strip()
                filename = str(body.get("filename") or "").strip()
                if not filename and url:
                    filename = os.path.basename(urllib.parse.urlparse(url).path) or "custom.csv"

            if not url:
                return web.json_response({"error": "No URL or valid preset provided."}, status=400)

            try:
                def _dl_and_save():
                    raw_bytes = download_tag_url_bytes(url)
                    info = save_autocomplete_file(ac_dir, filename, raw_bytes)
                    return info, _build_status()

                info, status = await asyncio.to_thread(_dl_and_save)
                return web.json_response({"ok": True, "file": info, "status": status})
            except Exception as exc:
                logging.warning("[Ultimate Refiner Autocomplete] Download failed for '%s': %s", url, exc)
                return web.json_response({"error": str(exc)}, status=400)

        @server_inst.routes.post("/ultimate_refiner/autocomplete/upload")
        async def _ac_upload(request):
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "Invalid JSON body"}, status=400)

            filename = str(body.get("filename") or "custom.csv")
            content = body.get("content")
            if not isinstance(content, str) or not content.strip():
                return web.json_response({"error": "File content is empty."}, status=400)

            try:
                def _save_upload():
                    info = save_autocomplete_file(ac_dir, filename, content.encode("utf-8"))
                    return info, _build_status()

                info, status = await asyncio.to_thread(_save_upload)
                return web.json_response({"ok": True, "file": info, "status": status})
            except Exception as exc:
                return web.json_response({"error": str(exc)}, status=400)

        @server_inst.routes.post("/ultimate_refiner/autocomplete/import_pysssss")
        async def _ac_import_pysssss(request):
            try:
                def _do_import():
                    src = find_pysssss_autocomplete_file(pack_root)
                    if not src:
                        return None, None
                    with open(src, "rb") as f:
                        raw = f.read(MAX_UPLOAD_BYTES + 1)
                    info = save_autocomplete_file(ac_dir, "custom_scripts_imported.csv", raw)
                    return info, _build_status()

                info, status = await asyncio.to_thread(_do_import)
                if info is None:
                    return web.json_response({"error": "No ComfyUI-Custom-Scripts user/autocomplete.txt found."}, status=404)
                return web.json_response({"ok": True, "file": info, "status": status})
            except Exception as exc:
                return web.json_response({"error": str(exc)}, status=400)

        @server_inst.routes.delete("/ultimate_refiner/autocomplete/file")
        async def _ac_delete_file(request):
            fname = request.query.get("name", "")
            if not fname:
                return web.json_response({"error": "Missing name parameter"}, status=400)

            def _do_del():
                deleted = delete_autocomplete_file(ac_dir, fname)
                return deleted, _build_status()

            deleted, status = await asyncio.to_thread(_do_del)
            return web.json_response({"ok": deleted, "status": status})

        server_inst._ur_autocomplete_routes_registered = True
        return True
    except ImportError:
        return False
    except Exception as exc:
        logging.warning("[Ultimate Refiner Autocomplete] Failed to register PromptServer routes: %s", exc)
        return False
