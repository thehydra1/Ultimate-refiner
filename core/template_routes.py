"""
ComfyUI Workflow Template Route & Natural Ordering Compatibility (`core/template_routes.py`).

Fixes two upstream ComfyUI + `aiohttp >= 3.14` quirks for `example_workflows/`:
1. Folder names containing spaces or apostrophes (e.g. `custom_nodes/Ultimate Refiner` or
   `custom_nodes/Hydra's Refiner Nodes`): `aiohttp.web.static("/api/workflow_templates/" + module_name, ...)`
   stores a percent-encoded prefix while matching against decoded request paths, causing HTTP 404s on
   `.jpg` template thumbnails and `.json` workflow fetches when no third-party static middleware is active.
2. Linux / WSL2 `ext4` unsorted `glob.glob()` ordering in `GET /workflow_templates`, which otherwise lists
   numbered starter templates out of order (`4, 2, 3, 5, 1` instead of `1, 2, 3, 4, 5`).
"""

import json
import os
import re
import urllib.parse
from typing import Any, List


_ALLOWED_TEMPLATE_EXTS = (".json", ".jpg", ".jpeg", ".png", ".webp")
_ALLOWED_WEB_EXTS = (".js", ".mjs", ".css", ".json", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".woff2")
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")


def _natural_sort_key(text: str) -> List[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in _NATURAL_SPLIT_RE.split(str(text))]


def _escape_module_route_regex(module_name: str) -> str:
    escaped = re.escape(module_name).replace(r"\ ", "(?:%20| )")
    return re.sub(r"\\?'", "(?:%27|')", escaped)


def attach_web_extension_routes(routes: Any, app: Any, module_name: str, web_dir: str) -> bool:
    """
    Attaches a space/apostrophe-safe static asset route for `/extensions/{module}/{asset:.+}`
    strictly scoped to `module_name`. Works around the upstream ComfyUI + `aiohttp >= 3.14` bug
    where `web.static('/extensions/' + name, dir)` returns 404 for folders containing spaces or
    apostrophes (e.g. `Ultimate Refiner` or `Hydra's Refiner Nodes`).
    """
    if routes is None or app is None or not module_name or not os.path.isdir(web_dir):
        return False

    from aiohttp import web  # type: ignore

    registered = getattr(app, "_ur_registered_web_modules", None)
    if registered is None:
        registered = set()
        setattr(app, "_ur_registered_web_modules", registered)
    if module_name in registered:
        return False
    registered.add(module_name)

    base_dir = os.path.realpath(web_dir)
    escaped_mod = _escape_module_route_regex(module_name)
    route_pattern = f"/extensions/{{module:{escaped_mod}}}/{{asset:.+}}"

    @routes.get(route_pattern)
    async def _ur_serve_web_extension_asset(request: Any):
        raw_mod = request.match_info.get("module", "")
        if raw_mod != module_name and urllib.parse.unquote(raw_mod) != module_name:
            raise web.HTTPNotFound()

        rel_asset = request.match_info.get("asset", "")
        if (
            not rel_asset
            or rel_asset.startswith(("/", "\\"))
            or "\\" in rel_asset
            or ".." in rel_asset.split("/")
            or not rel_asset.lower().endswith(_ALLOWED_WEB_EXTS)
        ):
            raise web.HTTPNotFound()

        target = os.path.realpath(os.path.join(base_dir, *rel_asset.split("/")))
        if not target.startswith(base_dir + os.sep) or not os.path.isfile(target):
            raise web.HTTPNotFound()

        resp = web.FileResponse(target)
        if target.lower().endswith((".js", ".mjs")):
            resp.headers["Content-Type"] = "application/javascript; charset=utf-8"
        return resp

    if not getattr(app, "frozen", False):
        mod_prefix_quoted = f"/extensions/{urllib.parse.quote(module_name)}/"
        mod_prefix_raw = f"/extensions/{module_name}/"

        @web.middleware
        async def _ur_dedup_extensions_middleware(request: Any, handler: Any):
            """
            Deduplicates duplicate `/extensions` entries when ComfyUI registers BOTH
            `pyproject.toml [tool.comfy] web` (e.g. `ultimate-refiner`) AND `__init__.py`
            `WEB_DIRECTORY` (`Ultimate Refiner`) pointing to the exact same `base_dir`,
            preventing browsers from fetching and executing all 9 extension files twice!
            """
            response = await handler(request)
            if (
                request.method == "GET"
                and request.path in ("/extensions", "/api/extensions")
                and getattr(response, "status", 0) == 200
                and getattr(response, "text", None)
            ):
                try:
                    payload = json.loads(response.text)
                    if isinstance(payload, list) and payload:
                        # Identify all registered EXTENSION_WEB_DIRS prefixes pointing to our exact base_dir
                        dup_prefixes: List[str] = []
                        try:
                            import nodes as comfy_nodes  # type: ignore

                            ext_dirs = getattr(comfy_nodes, "EXTENSION_WEB_DIRS", {}) or {}
                            for reg_name, reg_dir in ext_dirs.items():
                                if os.path.realpath(reg_dir) == base_dir:
                                    dup_prefixes.append(f"/extensions/{urllib.parse.quote(str(reg_name))}/")
                                    if " " in str(reg_name) or "'" in str(reg_name):
                                        dup_prefixes.append(f"/extensions/{reg_name}/")
                        except Exception:
                            pass

                        # Fallback detection (e.g. unit tests without ComfyUI `nodes.EXTENSION_WEB_DIRS`):
                        # detect identical relative JS files served under both module_name and a slug alias
                        if len(set(dup_prefixes)) < 2:
                            rel_to_prefixes: dict = {}
                            for item in payload:
                                if not isinstance(item, str) or not item.startswith("/extensions/"):
                                    continue
                                rest = item[len("/extensions/"):]
                                if "/" not in rest:
                                    continue
                                pfx_name, rel_path = rest.split("/", 1)
                                full_cand = os.path.realpath(os.path.join(base_dir, *rel_path.split("/")))
                                if full_cand.startswith(base_dir + os.sep) and os.path.isfile(full_cand):
                                    rel_to_prefixes.setdefault(rel_path, set()).add(f"/extensions/{pfx_name}/")
                            seen_pfxs = set()
                            for pfxs in rel_to_prefixes.values():
                                if len(pfxs) > 1 and (mod_prefix_quoted in pfxs or mod_prefix_raw in pfxs):
                                    seen_pfxs.update(pfxs)
                            if len(seen_pfxs) > 1:
                                dup_prefixes = sorted(seen_pfxs)

                        unique_pfxs = list(dict.fromkeys(dup_prefixes))
                        if len(unique_pfxs) > 1:
                            # Prefer clean URL-safe slug without spaces/percent-encoding when available
                            canonical = next(
                                (p for p in unique_pfxs if "%20" not in p and " " not in p and "%27" not in p and "'" not in p),
                                unique_pfxs[0],
                            )
                            drop_pfxs = tuple(p for p in unique_pfxs if p != canonical)
                            filtered = [
                                item for item in payload
                                if not (isinstance(item, str) and item.startswith(drop_pfxs))
                            ]
                            if len(filtered) != len(payload):
                                return web.json_response(filtered)
                except Exception:
                    pass
            return response

        app.middlewares.append(_ur_dedup_extensions_middleware)

    return True


def attach_workflow_template_routes(routes: Any, app: Any, module_name: str, workflows_dir: str) -> bool:
    """
    Attaches a space/apostrophe-safe fallback template asset route onto `routes` (`web.RouteTableDef`)
    and a natural-sort middleware onto `app` (`web.Application`) for `module_name`.
    """
    if routes is None or app is None or not module_name or not os.path.isdir(workflows_dir):
        return False

    from aiohttp import web  # type: ignore

    registered = getattr(app, "_ur_registered_template_modules", None)
    if registered is None:
        registered = set()
        setattr(app, "_ur_registered_template_modules", registered)
    if module_name in registered:
        return False
    registered.add(module_name)

    base_dir = os.path.realpath(workflows_dir)
    escaped_mod = _escape_module_route_regex(module_name)
    route_pattern = f"/workflow_templates/{{module:{escaped_mod}}}/{{filename}}"

    @routes.get(route_pattern)
    async def _ur_serve_workflow_template_asset(request: Any):
        raw_mod = request.match_info.get("module", "")
        if raw_mod != module_name and urllib.parse.unquote(raw_mod) != module_name:
            raise web.HTTPNotFound()

        fname = request.match_info.get("filename", "")
        if (
            not fname
            or "/" in fname
            or "\\" in fname
            or ".." in fname
            or not fname.lower().endswith(_ALLOWED_TEMPLATE_EXTS)
        ):
            raise web.HTTPNotFound()

        target = os.path.realpath(os.path.join(base_dir, fname))
        if not target.startswith(base_dir + os.sep) or not os.path.isfile(target):
            raise web.HTTPNotFound()
        return web.FileResponse(target)

    if not getattr(app, "frozen", False):

        @web.middleware
        async def _ur_sort_workflow_templates_middleware(request: Any, handler: Any):
            response = await handler(request)
            if (
                request.method == "GET"
                and request.path in ("/workflow_templates", "/api/workflow_templates")
                and getattr(response, "status", 0) == 200
                and getattr(response, "text", None)
            ):
                try:
                    payload = json.loads(response.text)
                    if isinstance(payload, dict) and isinstance(payload.get(module_name), list):
                        sorted_list = sorted(payload[module_name], key=_natural_sort_key)
                        if sorted_list != payload[module_name]:
                            payload[module_name] = sorted_list
                            return web.json_response(payload)
                except Exception:
                    pass
            return response

        app.middlewares.append(_ur_sort_workflow_templates_middleware)

    return True


def register_workflow_template_routes(package_dir: str) -> bool:
    """
    Registers space-safe workflow template & web extension asset serving and natural `1..5`
    template ordering when imported inside a running ComfyUI `PromptServer` process.
    Safe no-op in CLI / pytest runs.
    """
    try:
        abs_pkg = os.path.abspath(package_dir)
        workflows_dir = os.path.join(abs_pkg, "example_workflows")
        web_dir = os.path.join(abs_pkg, "web")
        module_name = os.path.basename(os.path.normpath(abs_pkg))
        import server  # type: ignore

        prompt_server = getattr(server.PromptServer, "instance", None)
        if prompt_server is None:
            return False
        routes = getattr(prompt_server, "routes", None)
        app = getattr(prompt_server, "app", None)
        ok_tpl = False
        if os.path.isdir(workflows_dir):
            ok_tpl = attach_workflow_template_routes(
                routes=routes,
                app=app,
                module_name=module_name,
                workflows_dir=workflows_dir,
            )
        ok_web = False
        if os.path.isdir(web_dir):
            ok_web = attach_web_extension_routes(
                routes=routes,
                app=app,
                module_name=module_name,
                web_dir=web_dir,
            )
        return bool(ok_tpl or ok_web)
    except Exception:
        return False
