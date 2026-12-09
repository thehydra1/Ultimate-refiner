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
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")


def _natural_sort_key(text: str) -> List[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in _NATURAL_SPLIT_RE.split(str(text))]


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

    base_dir = os.path.abspath(workflows_dir)

    @routes.get("/workflow_templates/{module}/{filename}")
    async def _ur_serve_workflow_template_asset(request: Any):
        raw_mod = request.match_info.get("module", "")
        if raw_mod != module_name and urllib.parse.unquote(raw_mod) != module_name:
            raise web.HTTPNotFound()

        fname = request.match_info.get("filename", "")
        if (
            not fname
            or "/" in fname
            or "\\" in fname
            or not fname.lower().endswith(_ALLOWED_TEMPLATE_EXTS)
        ):
            raise web.HTTPNotFound()

        target = os.path.abspath(os.path.join(base_dir, fname))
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
    Registers space-safe workflow template asset serving and natural `1..5` template ordering
    when imported inside a running ComfyUI `PromptServer` process. Safe no-op in CLI / pytest runs.
    """
    try:
        workflows_dir = os.path.join(os.path.abspath(package_dir), "example_workflows")
        if not os.path.isdir(workflows_dir):
            return False
        module_name = os.path.basename(os.path.normpath(os.path.abspath(package_dir)))
        import server  # type: ignore

        prompt_server = getattr(server.PromptServer, "instance", None)
        if prompt_server is None:
            return False
        return attach_workflow_template_routes(
            routes=getattr(prompt_server, "routes", None),
            app=getattr(prompt_server, "app", None),
            module_name=module_name,
            workflows_dir=workflows_dir,
        )
    except Exception:
        return False
