"""
ComfyUI Nodes for Hydra's Refiner Nodes — SDXL & Flow-Matching DiT Regional Prompter Studio.

Includes:
1. `UltimateRefinerRegionalPrompter` (`Ultimate Refiner - Regional Prompter (Studio)`):
   All-in-one visual SDXL Regional & Split Prompter Studio node with:
   - Compact inline canvas preview + Pop-Out Regional Studio modal
   - Dual-mode authoring (Visual Canvas + Split-Syntax parser: COUPLE / BREAK / ADDCOL / ADDROW)
   - SDXL UNet batched attn2 coupling, smooth step-window release, soft feathering,
     cutout occlusion, anti-bleed attn1 isolation, per-region negatives, isolated per-region LoRA hooks,
     and a mask-free `clean_model` output for whole-canvas Highres Fix.
2. `UltimateRefinerDiTRegionalPrompter` (`Ultimate Refiner - DiT Regional Prompter (Studio)`):
   Flow-Matching DiT Regional Studio sharing the same interactive GUI, auto-dispatching 1-Pass
   Joint-Attention masking (Krea 2, Flux 1/2, Qwen-Image, Lumina 2) and Cross-Attention coupling
   (Anima, Cosmos, Wan) with 4D/5D latent auto-detection and `clean_model` output.
3. `UltimateRefinerRegionalBinder` (`Ultimate Refiner - Regional Binder (LoRA / Mask)`):
   Optional chainable node (`REGIONAL_DATA`) to bind ComfyUI `HOOKS` (Character LoRA Hooks),
   external `MASK`s (SAM2/Florence2/etc.), or external `CONDITIONING` to any SDXL or DiT region.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from ..core.regional_syntax import (
        ASPECT_RATIO_PRESETS,
        INHERITANCE_MODES,
        LAYOUT_TEMPLATES,
        has_split_syntax,
        make_default_studio_state,
        parse_split_prompt_syntax,
        parse_studio_state,
        render_region_preview_image,
    )
    from ..core.regional_engine import (
        apply_global_lora_stack,
        apply_regional_attention_patch,
        build_regional_execution_plan,
    )
    from ..core.dit_regional_engine import (
        DIT_LATENT_TYPES,
        apply_dit_regional_attention_patch,
        build_dit_regional_execution_plan,
        resolve_dit_latent_spec,
    )
    from ..core.moss_layout import moss_draft_or_compiled_to_studio_state
    from ..core.regional_syntax import compose_region_masks, filter_active_regions
except ImportError:
    from core.regional_syntax import (
        ASPECT_RATIO_PRESETS,
        INHERITANCE_MODES,
        LAYOUT_TEMPLATES,
        compose_region_masks,
        filter_active_regions,
        has_split_syntax,
        make_default_studio_state,
        parse_split_prompt_syntax,
        parse_studio_state,
        render_region_preview_image,
    )
    from core.regional_engine import (
        apply_global_lora_stack,
        apply_regional_attention_patch,
        build_regional_execution_plan,
    )
    from core.dit_regional_engine import (
        DIT_LATENT_TYPES,
        apply_dit_regional_attention_patch,
        build_dit_regional_execution_plan,
        resolve_dit_latent_spec,
    )
    from core.moss_layout import moss_draft_or_compiled_to_studio_state

CATEGORY_NAME = "Hydra's Refiner Nodes"

_CUSTOM_PRESETS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "web",
    "regional_custom_presets.json",
)


# ---------------------------------------------------------------------------
# Custom Preset Persistence & Optional ComfyUI PromptServer Routes
# ---------------------------------------------------------------------------

def _load_custom_presets() -> Dict[str, Any]:
    if not os.path.isfile(_CUSTOM_PRESETS_PATH):
        return {}
    try:
        with open(_CUSTOM_PRESETS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_custom_presets(presets: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(_CUSTOM_PRESETS_PATH), exist_ok=True)
    with open(_CUSTOM_PRESETS_PATH, "w", encoding="utf-8") as f:
        json.dump(presets, f, indent=2)


def _register_regional_api_routes() -> None:
    """Registers lightweight HTTP routes for saving/loading Studio custom layout presets."""
    try:
        from aiohttp import web
        from server import PromptServer

        server_inst = getattr(PromptServer, "instance", None)
        if server_inst is None or getattr(server_inst, "_ur_regional_routes_registered", False):
            return

        @server_inst.routes.get("/ultimate_refiner/regional_presets")
        async def _get_regional_presets(request):
            return web.json_response({
                "builtin": LAYOUT_TEMPLATES,
                "custom": _load_custom_presets(),
            })

        @server_inst.routes.post("/ultimate_refiner/regional_presets")
        async def _post_regional_presets(request):
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "Invalid JSON body"}, status=400)

            action = str(body.get("action", "save")).lower()
            name = str(body.get("name", "")).strip()
            if not name:
                return web.json_response({"error": "Preset name is required"}, status=400)

            custom = _load_custom_presets()
            if action == "delete":
                custom.pop(name, None)
            else:
                regions = body.get("regions")
                if not isinstance(regions, list):
                    return web.json_response({"error": "regions list is required"}, status=400)
                custom[name] = regions
            _save_custom_presets(custom)
            return web.json_response({"ok": True, "custom": custom})

        @server_inst.routes.get("/ultimate_refiner/loras")
        async def _get_available_loras(request):
            try:
                import folder_paths
                loras = sorted(folder_paths.get_filename_list("loras"))
            except Exception:
                loras = []
            return web.json_response({"loras": loras})

        # Workaround for aiohttp web.static 404 bug when custom_nodes folder names contain spaces/apostrophes
        # (e.g. "Ultimate Refiner" or "Hydra's Refiner Nodes"): serve our own example_workflows cleanly!
        pack_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pack_name = os.path.basename(pack_root)
        workflows_dir = os.path.realpath(os.path.join(pack_root, "example_workflows"))
        if os.path.isdir(workflows_dir) and any(ch in pack_name for ch in (" ", "'")):
            escaped = re.escape(pack_name)
            escaped = escaped.replace(r"\ ", "(?:%20| )").replace(r"\'", "(?:%27|')").replace("'", "(?:%27|')")
            route_pat = f"/workflow_templates/{{pack_name:{escaped}}}/{{filename}}"

            @server_inst.routes.get(route_pat)
            async def _serve_our_workflow_templates(request):
                fname = request.match_info.get("filename", "")
                if not fname or "/" in fname or "\\" in fname or ".." in fname:
                    return web.Response(status=404)
                ext = os.path.splitext(fname)[1].lower()
                if ext not in (".json", ".jpg", ".jpeg", ".png", ".webp"):
                    return web.Response(status=404)
                target = os.path.realpath(os.path.join(workflows_dir, fname))
                if not target.startswith(workflows_dir + os.sep) or not os.path.isfile(target):
                    return web.Response(status=404)
                return web.FileResponse(target)

        server_inst._ur_regional_routes_registered = True
    except Exception:
        # Running outside ComfyUI server (e.g. unit tests)
        pass


_register_regional_api_routes()


# ---------------------------------------------------------------------------
# Cached Built-In Checkpoint & VAE Loaders (0.00s reuse across prompt edits)
# ---------------------------------------------------------------------------

_CKPT_CACHE: Dict[str, Any] = {"name": None, "model": None, "clip": None, "vae": None}
_VAE_CACHE: Dict[str, Any] = {"name": None, "vae": None}


def clear_regional_loader_caches() -> None:
    _CKPT_CACHE.update({"name": None, "model": None, "clip": None, "vae": None})
    _VAE_CACHE.update({"name": None, "vae": None})
    try:
        _DIT_UNET_CACHE.update({"key": None, "model": None})
        _DIT_CLIP_CACHE.update({"key": None, "clip": None})
    except NameError:
        pass


try:
    from .smart_loader_node import register_unload_cleanup_callback as _register_unload_cleanup_callback
except ImportError:
    try:
        from nodes.smart_loader_node import register_unload_cleanup_callback as _register_unload_cleanup_callback
    except ImportError:
        _register_unload_cleanup_callback = None

if _register_unload_cleanup_callback is not None:
    _register_unload_cleanup_callback(clear_regional_loader_caches)

CKPT_USE_WIRED = "None (Use Wired Model)"
VAE_BAKED = "Baked VAE"


def _list_available_checkpoints() -> List[str]:
    try:
        import folder_paths
        return [CKPT_USE_WIRED] + sorted(folder_paths.get_filename_list("checkpoints"))
    except Exception:
        return [CKPT_USE_WIRED]


def _list_available_vaes() -> List[str]:
    try:
        import folder_paths
        return [VAE_BAKED] + sorted(folder_paths.get_filename_list("vae"))
    except Exception:
        return [VAE_BAKED]


def _load_checkpoint_cached(ckpt_name: str):
    """Loads `(model, clip, vae)` with a 1-slot cache so prompt/mask edits never re-read disk."""
    if _CKPT_CACHE["name"] == ckpt_name and _CKPT_CACHE["model"] is not None:
        m = _CKPT_CACHE["model"].clone() if hasattr(_CKPT_CACHE["model"], "clone") else _CKPT_CACHE["model"]
        c = _CKPT_CACHE["clip"].clone() if hasattr(_CKPT_CACHE["clip"], "clone") else _CKPT_CACHE["clip"]
        return m, c, _CKPT_CACHE["vae"]

    # Release previous cached checkpoint cleanly before loading a new one
    _CKPT_CACHE.update({"name": None, "model": None, "clip": None, "vae": None})
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    import folder_paths
    import comfy.sd

    ckpt_path = folder_paths.get_full_path("checkpoints", ckpt_name)
    if not ckpt_path:
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_name}")

    loaded = comfy.sd.load_checkpoint_guess_config(
        ckpt_path,
        output_vae=True,
        output_clip=True,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
    )
    base_m, base_c, base_v = loaded[0], loaded[1], loaded[2]
    _CKPT_CACHE.update({"name": ckpt_name, "model": base_m, "clip": base_c, "vae": base_v})
    m = base_m.clone() if hasattr(base_m, "clone") else base_m
    c = base_c.clone() if hasattr(base_c, "clone") else base_c
    return m, c, base_v


def _load_vae_cached(vae_name: str):
    """Loads an external VAE with a 1-slot cache."""
    if _VAE_CACHE["name"] == vae_name and _VAE_CACHE["vae"] is not None:
        return _VAE_CACHE["vae"]

    _VAE_CACHE.update({"name": None, "vae": None})
    import folder_paths
    import comfy.sd
    import comfy.utils

    vae_path = folder_paths.get_full_path("vae", vae_name)
    if not vae_path:
        raise FileNotFoundError(f"VAE not found: {vae_name}")
    sd = comfy.utils.load_torch_file(vae_path)
    vae = comfy.sd.VAE(sd=sd)
    _VAE_CACHE.update({"name": vae_name, "vae": vae})
    return vae


def _apply_clip_skip(clip, clip_skip: int):
    """Applies ComfyUI `clip_layer(clip_skip)` on a cloned CLIP when available."""
    if clip is None:
        return None
    skip = int(clip_skip)
    if hasattr(clip, "clip_layer"):
        c = clip.clone() if hasattr(clip, "clone") else clip
        c.clip_layer(skip)
        return c
    return clip


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_temp_reference_preview(reference_image: torch.Tensor) -> Optional[Dict[str, Any]]:
    """
    Saves a lightweight preview PNG of `reference_image` to ComfyUI's temp directory
    so the Studio UI can automatically display the wired reference image as a canvas backdrop.
    """
    try:
        import folder_paths
        temp_dir = folder_paths.get_temp_directory()
    except Exception:
        return None

    try:
        ref = reference_image.detach().cpu().float()
        if ref.ndim == 4:
            ref = ref[0]
        h, w = int(ref.shape[0]), int(ref.shape[1])
        # Resize preview to max 1024px edge for snappy UI rendering
        scale = min(1.0, 1024.0 / max(1, max(h, w)))
        pw, ph = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        arr = (ref.clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
        pil = Image.fromarray(arr, mode="RGB")
        if (pw, ph) != (w, h):
            pil = pil.resize((pw, ph), Image.Resampling.BILINEAR)

        # Deterministic short hash so identical inputs reuse the same temp file
        sig = hashlib.sha1(arr[::max(1, h // 16), ::max(1, w // 16)].tobytes()).hexdigest()[:12]
        filename = f"ur_regional_ref_{sig}.jpg"
        os.makedirs(temp_dir, exist_ok=True)
        full_path = os.path.join(temp_dir, filename)
        pil.save(full_path, format="JPEG", quality=88)
        return {
            "filename": filename,
            "subfolder": "",
            "type": "temp",
            "width": w,
            "height": h,
        }
    except Exception:
        return None


def _resolve_target_dimensions(
    studio_state: Dict[str, Any],
    reference_image: Optional[torch.Tensor] = None,
) -> Tuple[int, int]:
    """Resolves final target `(width, height)` aligned to 8px for SDXL latents."""
    aspect = str(studio_state.get("aspect_ratio", ""))
    if aspect == "Match Reference" and reference_image is not None and isinstance(reference_image, torch.Tensor):
        ref = reference_image[0] if reference_image.ndim == 4 else reference_image
        rh, rw = max(1, int(ref.shape[0])), max(1, int(ref.shape[1]))
        # Target ~1MP SDXL pixel budget matching the reference aspect ratio
        ratio = rw / float(rh)
        target_area = 1024.0 * 1024.0
        w = int(round(math.sqrt(target_area * ratio) / 64.0)) * 64
        h = int(round(math.sqrt(target_area / ratio) / 64.0)) * 64
        return max(512, min(2048, w)), max(512, min(2048, h))

    w = max(64, int(studio_state.get("width", 1024)))
    h = max(64, int(studio_state.get("height", 1024)))
    w = max(64, (w // 8) * 8)
    h = max(64, (h // 8) * 8)
    return w, h


def _parse_region_target_key(target: str) -> Any:
    """Converts `'1'` -> 0-based int `0`, or keeps string name `'Left Subject'`."""
    s = str(target or "").strip()
    if s.isdigit():
        return max(0, int(s) - 1)
    return s


# ---------------------------------------------------------------------------
# Node 1: Ultimate Refiner - Regional Prompter (Studio)
# ---------------------------------------------------------------------------

class UltimateRefinerRegionalPrompter:
    """
    Modern SDXL / Illustrious / NoobAI Regional & Split Prompter Studio.
    Combines a full visual regional editor (Rectangles, Polygons, Brush/Eraser,
    Reference Image backdrop, Cutout occlusion, Feathering, Mute/Solo, Presets)
    with optional Split-Prompting syntax (`COUPLE`, `BREAK`, `ADDCOL`, `ADDROW`)
    and a high-precision UNet Attention Coupling + Anti-Bleed engine.
    """

    @classmethod
    def INPUT_TYPES(cls):
        default_json = json.dumps(make_default_studio_state())
        return {
            "required": {
                "ckpt_name": (_list_available_checkpoints(), {
                    "default": CKPT_USE_WIRED,
                    "tooltip": (
                        "Optional built-in SDXL checkpoint loader (cached in memory so prompt edits "
                        "do not reload disk). Select a checkpoint here or leave as 'None (Use Wired Model)' "
                        "to supply external model/clip inputs."
                    ),
                }),
                "clip_skip": ("INT", {
                    "default": -2,
                    "min": -24,
                    "max": -1,
                    "step": 1,
                    "tooltip": "CLIP stop layer (-2 is standard for SDXL / Illustrious / NoobAI; -1 uses the final layer).",
                }),
                "vae_name": (_list_available_vaes(), {
                    "default": VAE_BAKED,
                    "tooltip": "VAE to output ('Baked VAE' uses the checkpoint's built-in VAE, or pick an external VAE file).",
                }),
                "studio_json": ("STRING", {
                    "default": default_json,
                    "multiline": False,
                    "tooltip": "Serialized Regional Studio state (managed automatically by the Regional Studio UI).",
                }),
                "split_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": (
                        "Optional Quick Split-Prompting override. Supports ADDBASE / GLOBAL / "
                        "ADDCOL / ADDROW / COUPLE / BREAK plus inline MASK(x1,y1,x2,y2), "
                        "STEP(start,end), FEATHER(val), WEIGHT(w), CUTOUT, and NEG: ... "
                        "Leave empty to use the Visual Studio regions directly."
                    ),
                }),
                "batch_size": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 64,
                    "tooltip": "Batch size for the matching empty LATENT output.",
                }),
            },
            "optional": {
                "model": ("MODEL", {
                    "tooltip": "Optional external SDXL UNet model (overrides built-in ckpt_name when wired).",
                }),
                "clip": ("CLIP", {
                    "tooltip": "Optional external CLIP encoder (overrides built-in ckpt_name CLIP when wired).",
                }),
                "vae": ("VAE", {
                    "tooltip": "Optional external VAE (overrides built-in Baked/external VAE when wired).",
                }),
                "reference_image": ("IMAGE", {
                    "tooltip": "Optional composition/pose/img2img reference image. Displayed behind the canvas in the Studio UI and region_preview.",
                }),
                "extra_regions": ("REGIONAL_DATA", {
                    "tooltip": "Optional chain from 'Regional Binder' nodes to bind per-region LoRA Hooks, external SAM2/custom MASKs, or external CONDITIONING.",
                }),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "IMAGE", "MASK", "MODEL", "VAE", "CLIP")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "region_preview", "region_masks", "clean_model", "vae", "clip")
    FUNCTION = "apply_regional_studio"
    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = [
        "regional prompter",
        "attention couple",
        "split prompt",
        "regional studio",
        "multi character prompt",
        "regional loader",
    ]
    DESCRIPTION = (
        "All-in-One SDXL Regional & Split Prompter Studio with built-in cached Checkpoint/CLIP-Skip/VAE loader, "
        "Global & Per-Region LoRA Stacker, interactive canvas GUI (Rectangles, Polygons, Brush/Eraser, Reference Backdrop, "
        "Cutout occlusion), batched attn2 coupling, smooth step-window release, anti-bleed attn1 isolation, "
        "and a clean_model output tailored for Highres Fix and upscalers."
    )

    def apply_regional_studio(
        self,
        ckpt_name: str = CKPT_USE_WIRED,
        clip_skip: int = -2,
        vae_name: str = VAE_BAKED,
        studio_json: str = "",
        split_prompt: str = "",
        batch_size: int = 1,
        model=None,
        clip=None,
        vae=None,
        reference_image: Optional[torch.Tensor] = None,
        extra_regions: Optional[Dict[Any, Dict[str, Any]]] = None,
    ):
        # 1. Resolve Model / CLIP / VAE: wired inputs take precedence, otherwise load built-in cached checkpoint!
        loaded_m, loaded_c, loaded_v = None, None, None
        need_ckpt = (model is None or clip is None)
        if need_ckpt and ckpt_name and ckpt_name != CKPT_USE_WIRED:
            loaded_m, loaded_c, loaded_v = _load_checkpoint_cached(ckpt_name)

        eff_model = model if model is not None else loaded_m
        eff_clip = clip if clip is not None else loaded_c
        eff_vae = vae if vae is not None else loaded_v

        if eff_model is None or eff_clip is None:
            raise ValueError(
                "Regional Prompter Studio needs a model & clip: either pick a checkpoint in 'ckpt_name' "
                "or wire external 'model' and 'clip' inputs."
            )

        # Apply external VAE override if selected and no wired VAE was supplied
        if vae is None and vae_name and vae_name != VAE_BAKED:
            eff_vae = _load_vae_cached(vae_name)

        # Apply CLIP Skip when using built-in checkpoint loader (or if user explicitly set clip_skip < -1 on loaded clip)
        if loaded_c is not None and clip is None:
            eff_clip = _apply_clip_skip(eff_clip, clip_skip)

        state = parse_studio_state(studio_json)

        # Dual-Mode Split-Syntax Support:
        # If the user typed split syntax in `split_prompt`, parse it into live regions!
        sp_text = str(split_prompt or "").strip()
        if sp_text:
            if has_split_syntax(sp_text):
                parsed_global, parsed_regions = parse_split_prompt_syntax(sp_text)
                if parsed_global:
                    state["global_positive"] = parsed_global
                if parsed_regions:
                    state["regions"] = parsed_regions
            elif not state.get("global_positive", "").strip():
                state["global_positive"] = sp_text

        width, height = _resolve_target_dimensions(state, reference_image=reference_image)
        state["width"] = width
        state["height"] = height

        # Working mask resolution (256px max edge is crisp for UNet 16..128 layers & super fast)
        work_scale = min(1.0, 256.0 / max(1, max(width, height)))
        work_w = max(32, int(round(width * work_scale)))
        work_h = max(32, int(round(height * work_scale)))

        bindings = extra_regions if isinstance(extra_regions, dict) else {}

        # Apply Studio Global LoRA Stack first -> produces `clean_model` (Checkpoint + Global LoRAs,
        # WITHOUT regional attention masks — ready for Double Highres Fix / Tiled Upscalers!)
        clean_model, work_clip = apply_global_lora_stack(eff_model, eff_clip, state.get("global_loras"))

        plan = build_regional_execution_plan(
            clip=work_clip,
            studio_state=state,
            external_bindings=bindings,
            work_height=work_h,
            work_width=work_w,
        )

        patched_model = apply_regional_attention_patch(clean_model, plan, state)

        # Matching Empty Latent output (SDXL 4-channel)
        latent_samples = torch.zeros(
            [max(1, int(batch_size)), 4, height // 8, width // 8],
            dtype=torch.float32,
        )
        latent_out = {"samples": latent_samples}

        # Color-coded Region Preview IMAGE
        active_regions = plan["active_regions"]
        region_masks_work = plan["region_masks"]
        preview_img = render_region_preview_image(
            regions=active_regions,
            masks=region_masks_work,
            width=width,
            height=height,
            reference_image=reference_image,
        )

        # Full-resolution MASK batch (`[K, H, W]`) usable in FaceDetailer / ControlNet / Inpaint
        if region_masks_work:
            stacked = torch.stack(region_masks_work, dim=0).unsqueeze(1)  # [K, 1, work_h, work_w]
            upscaled = F.interpolate(stacked, size=(height, width), mode="bilinear", align_corners=False)[:, 0]
            masks_out = upscaled.clamp(0.0, 1.0)
        else:
            masks_out = torch.zeros((1, height, width), dtype=torch.float32)

        result = (
            patched_model,
            plan["positive"],
            plan["negative"],
            latent_out,
            preview_img,
            masks_out,
            clean_model,
            eff_vae,
            work_clip,
        )

        # Push reference preview image back to the Studio UI if wired
        if reference_image is not None and isinstance(reference_image, torch.Tensor):
            ref_info = _save_temp_reference_preview(reference_image)
            if ref_info is not None:
                return {"ui": {"reference_preview": [ref_info]}, "result": result}

        return result


# ---------------------------------------------------------------------------
# Node 2: Ultimate Refiner - Regional Binder (LoRA Hooks / Mask / Cond)
# ---------------------------------------------------------------------------

class UltimateRefinerRegionalBinder:
    """
    Optional chainable companion node for `Regional Prompter (Studio)`.
    Binds per-region ComfyUI `HOOKS` (e.g., Character LoRA via `Create Hook LoRA`),
    external `MASK`s (e.g., SAM2 / Florence2 / GroundingDINO), or external
    `CONDITIONING` to any region by 1-based index or name.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "region_target": ("STRING", {
                    "default": "1",
                    "tooltip": "Target region by 1-based index ('1', '2', ...) or exact region name (e.g. 'Left Subject').",
                }),
                "lora_strength": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 3.0,
                    "step": 0.05,
                    "tooltip": "Spatial mask strength applied to the bound LoRA Hook inside this region.",
                }),
            },
            "optional": {
                "prev_regions": ("REGIONAL_DATA", {
                    "tooltip": "Chain from an earlier Regional Binder node to bind multiple regions.",
                }),
                "hooks": ("HOOKS", {
                    "tooltip": "ComfyUI HOOKS (e.g. from Create Hook LoRA) applied exclusively to this region.",
                }),
                "mask": ("MASK", {
                    "tooltip": "Optional external MASK (e.g. SAM2 / GroundingDINO) that overrides this region's drawn canvas shape.",
                }),
                "positive": ("CONDITIONING", {
                    "tooltip": "Optional external positive CONDITIONING overriding this region's text prompt.",
                }),
                "negative": ("CONDITIONING", {
                    "tooltip": "Optional external negative CONDITIONING overriding this region's negative prompt.",
                }),
            },
        }

    RETURN_TYPES = ("REGIONAL_DATA",)
    RETURN_NAMES = ("extra_regions",)
    FUNCTION = "bind_region"
    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = [
        "regional binder",
        "regional lora hook",
        "region mask binder",
        "attention couple lora",
    ]
    DESCRIPTION = (
        "Chainable companion node for Regional Prompter Studio. Binds per-region ComfyUI "
        "LoRA HOOKS, external SAM2/custom MASKs, or external CONDITIONING to any region."
    )

    def bind_region(
        self,
        region_target: str = "1",
        lora_strength: float = 1.0,
        prev_regions: Optional[Dict[Any, Dict[str, Any]]] = None,
        hooks: Any = None,
        mask: Optional[torch.Tensor] = None,
        positive: Optional[List[List[Any]]] = None,
        negative: Optional[List[List[Any]]] = None,
    ):
        bindings: Dict[Any, Dict[str, Any]] = {}
        if isinstance(prev_regions, dict):
            for k, v in prev_regions.items():
                bindings[k] = copy.copy(v) if isinstance(v, dict) else v

        key = _parse_region_target_key(region_target)
        entry = copy.copy(bindings.get(key, {}))
        entry["lora_strength"] = float(lora_strength)
        if hooks is not None:
            entry["hooks"] = hooks
        if mask is not None:
            entry["mask"] = mask
        if positive is not None:
            entry["conditioning"] = positive
        if negative is not None:
            entry["negative_conditioning"] = negative
        bindings[key] = entry
        return (bindings,)


# ---------------------------------------------------------------------------
# Cached Built-In DiT Diffusion Model & Text Encoder Loaders (0.00s reuse)
# ---------------------------------------------------------------------------

_DIT_UNET_CACHE: Dict[str, Any] = {"key": None, "model": None}
_DIT_CLIP_CACHE: Dict[str, Any] = {"key": None, "clip": None}

DIT_UNET_USE_WIRED = "None (Use Wired Model)"
DIT_CLIP_USE_WIRED = "None (Use Wired CLIP)"
DIT_VAE_USE_WIRED = "None (Use Wired VAE)"

DIT_WEIGHT_DTYPES = [
    "default",
    "fp8_e4m3fn",
    "fp8_e4m3fn_fast",
    "fp8_e5m2",
]

_DIT_FALLBACK_CLIP_TYPES = [
    "moss_image",
    "qwen_image",
    "flux",
    "flux2",
    "ideogram4",
    "krea2",
    "sd3",
    "lumina2",
    "wan",
    "cosmos",
    "hidream",
    "hunyuan_image",
]


def _list_available_diffusion_models() -> List[str]:
    try:
        import folder_paths
        return [DIT_UNET_USE_WIRED] + sorted(folder_paths.get_filename_list("diffusion_models"))
    except Exception:
        return [DIT_UNET_USE_WIRED]


def _list_available_text_encoders(include_wired: bool = True) -> List[str]:
    prefix = [DIT_CLIP_USE_WIRED] if include_wired else ["None"]
    try:
        import folder_paths
        return prefix + sorted(folder_paths.get_filename_list("text_encoders"))
    except Exception:
        return prefix


def _list_available_dit_vaes() -> List[str]:
    try:
        import folder_paths
        return [DIT_VAE_USE_WIRED] + sorted(folder_paths.get_filename_list("vae"))
    except Exception:
        return [DIT_VAE_USE_WIRED]


def _list_available_clip_types() -> List[str]:
    try:
        import nodes as comfy_nodes
        types = list(comfy_nodes.CLIPLoader.INPUT_TYPES()["required"]["type"][0])
        if types:
            return types
    except Exception:
        pass
    return list(_DIT_FALLBACK_CLIP_TYPES)


def _load_dit_unet_cached(unet_name: str, weight_dtype: str = "default"):
    key = (str(unet_name), str(weight_dtype))
    if _DIT_UNET_CACHE["key"] == key and _DIT_UNET_CACHE["model"] is not None:
        m = _DIT_UNET_CACHE["model"]
        return m.clone() if hasattr(m, "clone") else m

    _DIT_UNET_CACHE.update({"key": None, "model": None})
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    import nodes as comfy_nodes
    base_m = comfy_nodes.UNETLoader().load_unet(unet_name, weight_dtype)[0]
    _DIT_UNET_CACHE.update({"key": key, "model": base_m})
    return base_m.clone() if hasattr(base_m, "clone") else base_m


def _load_dit_clip_cached(clip_name: str, clip_name_2: str = "None", clip_type: str = "qwen_image"):
    use_dual = bool(clip_name_2 and clip_name_2 not in ("None", DIT_CLIP_USE_WIRED))
    key = (str(clip_name), str(clip_name_2) if use_dual else "None", str(clip_type))
    if _DIT_CLIP_CACHE["key"] == key and _DIT_CLIP_CACHE["clip"] is not None:
        c = _DIT_CLIP_CACHE["clip"]
        return c.clone() if hasattr(c, "clone") else c

    _DIT_CLIP_CACHE.update({"key": None, "clip": None})
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    import nodes as comfy_nodes
    if use_dual:
        dual_types = comfy_nodes.DualCLIPLoader.INPUT_TYPES()["required"]["type"][0]
        eff_type = clip_type if clip_type in dual_types else ("flux" if "flux" in dual_types else dual_types[0])
        base_c = comfy_nodes.DualCLIPLoader().load_clip(clip_name, clip_name_2, eff_type)[0]
    else:
        base_c = comfy_nodes.CLIPLoader().load_clip(clip_name, clip_type)[0]
    _DIT_CLIP_CACHE.update({"key": key, "clip": base_c})
    return base_c.clone() if hasattr(base_c, "clone") else base_c


# ---------------------------------------------------------------------------
# Node 3: Ultimate Refiner - DiT Regional Prompter (Studio)
# ---------------------------------------------------------------------------

class UltimateRefinerDiTRegionalPrompter:
    """
    All-in-One Flow-Matching DiT Regional & Split Prompter Studio.
    Auto-dispatches across Cross-Attention DiTs (Anima / Cosmos / Wan),
    1-Pass Joint-Attention DiTs (Flux 1 / Flux 2 / Krea 2 / Ideogram 4 / Qwen-Image / Lumina 2),
    and a Universal Masked Conditioning fallback, with built-in cached DiT UNET / CLIP / VAE
    loaders, 4D & 5D latent auto-detection, Global & Per-Region LoRA stacks, and the full
    interactive Regional Studio canvas UI.
    """

    @classmethod
    def INPUT_TYPES(cls):
        default_json = json.dumps(make_default_studio_state())
        clip_types = _list_available_clip_types()
        default_clip_type = "qwen_image" if "qwen_image" in clip_types else clip_types[0]
        return {
            "required": {
                "unet_name": (_list_available_diffusion_models(), {
                    "default": DIT_UNET_USE_WIRED,
                    "tooltip": (
                        "Optional built-in DiT diffusion model loader (cached in memory so prompt/mask "
                        "edits never reload disk). Leave on 'None (Use Wired Model)' to supply an external "
                        "model from Smart Loader or UNETLoader."
                    ),
                }),
                "weight_dtype": (DIT_WEIGHT_DTYPES, {
                    "default": "default",
                    "tooltip": "Precision override for the built-in DiT UNET loader ('default' honors native safetensors weights; 'fp8_e4m3fn' reduces VRAM).",
                }),
                "clip_name": (_list_available_text_encoders(include_wired=True), {
                    "default": DIT_CLIP_USE_WIRED,
                    "tooltip": "Optional built-in primary DiT text encoder (e.g. Qwen 3, Qwen3-VL, T5-XXL). Leave on 'None (Use Wired CLIP)' when wiring CLIP externally.",
                }),
                "clip_name_2": (_list_available_text_encoders(include_wired=False), {
                    "default": "None",
                    "tooltip": "Optional second text encoder for Dual-CLIP DiT models (e.g. CLIP-L + T5-XXL on Flux 1 / SD3.5). Leave on 'None' for single-encoder DiTs.",
                }),
                "clip_type": (clip_types, {
                    "default": default_clip_type,
                    "tooltip": "ComfyUI CLIPLoader architecture type matching your DiT text encoder (e.g. qwen_image for Anima/Qwen, krea2, flux, flux2, sd3, lumina2, wan).",
                }),
                "vae_name": (_list_available_dit_vaes(), {
                    "default": DIT_VAE_USE_WIRED,
                    "tooltip": "Optional built-in external DiT VAE loader (cached in memory). Leave on 'None (Use Wired VAE)' when wiring VAE externally.",
                }),
                "latent_type": (DIT_LATENT_TYPES, {
                    "default": DIT_LATENT_TYPES[0],
                    "tooltip": "Empty latent format to output. 'Auto (Detect From Model)' inspects the active DiT's latent_format for exact 4D/5D channel count and stride.",
                }),
                "studio_json": ("STRING", {
                    "default": default_json,
                    "multiline": False,
                    "tooltip": "Serialized Regional Studio state (managed automatically by the Regional Studio UI).",
                }),
                "split_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": (
                        "Optional Quick Split-Prompting override supporting ADDBASE / GLOBAL / ADDCOL / "
                        "ADDROW / COUPLE / BREAK plus MASK(x1,y1,x2,y2), STEP(start,end), FEATHER(val), "
                        "WEIGHT(w), CUTOUT, and NEG: ... Leave empty to use the Visual Studio regions."
                    ),
                }),
                "batch_size": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 64,
                    "tooltip": "Batch size for the matching empty DiT LATENT output.",
                }),
            },
            "optional": {
                "model": ("MODEL", {
                    "tooltip": "Optional external DiT MODEL input (overrides built-in unet_name when wired).",
                }),
                "clip": ("CLIP", {
                    "tooltip": "Optional external DiT CLIP encoder (overrides built-in clip_name when wired).",
                }),
                "vae": ("VAE", {
                    "tooltip": "Optional external DiT VAE (overrides built-in vae_name when wired).",
                }),
                "reference_image": ("IMAGE", {
                    "tooltip": "Optional composition/layout reference image displayed behind the canvas in the Studio UI and region_preview.",
                }),
                "extra_regions": ("REGIONAL_DATA", {
                    "tooltip": "Optional chain from 'Regional Binder' nodes to bind per-region LoRA HOOKS, external SAM2/custom MASKs, or external CONDITIONING.",
                }),
                "layout_json_in": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Optional compiled MOSS/Kromoss layout JSON, draft JSON, or enhanced prompt from 'MOSS Prompt & Layout Enhancer' (overrides Studio prompt compilation while keeping Studio canvas/LoRAs).",
                }),
                "width_opt": ("INT", {
                    "forceInput": True,
                    "tooltip": "Optional canvas width override (e.g., wired from MOSS Prompt Enhancer 'width' output; ignored when <= 0 so Studio resolution stays active).",
                }),
                "height_opt": ("INT", {
                    "forceInput": True,
                    "tooltip": "Optional canvas height override (e.g., wired from MOSS Prompt Enhancer 'height' output; ignored when <= 0 so Studio resolution stays active).",
                }),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "IMAGE", "MASK", "MODEL", "VAE", "CLIP", "STRING", "CONDITIONING")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "region_preview", "region_masks", "clean_model", "vae", "clip", "compiled_prompt", "hires_positive")
    FUNCTION = "apply_dit_regional_studio"
    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = [
        "dit regional prompter",
        "kromoss regional prompter",
        "moss image regional",
        "flux regional prompter",
        "anima regional prompter",
        "krea2 regional",
        "ideogram4 regional",
        "regional studio dit",
        "multi character dit",
    ]
    DESCRIPTION = (
        "All-in-One Flow-Matching DiT Regional & Split Prompter Studio with built-in cached DiT UNET/CLIP/VAE "
        "loaders, native MOSS-Image / Kromoss BBox JSON compilation, Cross-Attention (Anima / Cosmos / Wan) "
        "and 1-Pass Joint-Attention (Krea 2 / Flux / Flux 2 / Qwen-Image / Lumina 2) routing, Global & Per-Region "
        "LoRA stacks, 4D/5D latent auto-detection, interactive Studio canvas UI, and a coordinate-free hires_positive "
        "+ clean_model output for DiT Highres Fix & Smart Detailer."
    )

    def apply_dit_regional_studio(
        self,
        unet_name: str = DIT_UNET_USE_WIRED,
        weight_dtype: str = "default",
        clip_name: str = DIT_CLIP_USE_WIRED,
        clip_name_2: str = "None",
        clip_type: str = "qwen_image",
        vae_name: str = DIT_VAE_USE_WIRED,
        latent_type: str = DIT_LATENT_TYPES[0],
        studio_json: str = "",
        split_prompt: str = "",
        batch_size: int = 1,
        model=None,
        clip=None,
        vae=None,
        reference_image: Optional[torch.Tensor] = None,
        extra_regions: Optional[Dict[Any, Dict[str, Any]]] = None,
        layout_json_in: str = "",
        width_opt: Optional[int] = None,
        height_opt: Optional[int] = None,
    ):
        # 1. Resolve DiT Model / CLIP / VAE (wired inputs take precedence over built-in cached loaders)
        eff_model = model
        if eff_model is None and unet_name and unet_name not in (DIT_UNET_USE_WIRED, "None"):
            eff_model = _load_dit_unet_cached(unet_name, weight_dtype)

        eff_clip = clip
        if eff_clip is None and clip_name and clip_name not in (DIT_CLIP_USE_WIRED, "None"):
            eff_clip = _load_dit_clip_cached(clip_name, clip_name_2, clip_type)

        eff_vae = vae
        if eff_vae is None and vae_name and vae_name not in (DIT_VAE_USE_WIRED, "None", VAE_BAKED):
            eff_vae = _load_vae_cached(vae_name)

        if eff_model is None or eff_clip is None:
            raise ValueError(
                "DiT Regional Prompter Studio needs a DiT model & text encoder: select them in "
                "'unet_name' / 'clip_name' or wire external 'model' and 'clip' inputs."
            )

        state = parse_studio_state(studio_json)

        sp_text = str(split_prompt or "").strip()
        if sp_text:
            if has_split_syntax(sp_text):
                parsed_global, parsed_regions = parse_split_prompt_syntax(sp_text)
                if parsed_global:
                    state["global_positive"] = parsed_global
                if parsed_regions:
                    state["regions"] = parsed_regions
            elif not state.get("global_positive", "").strip():
                state["global_positive"] = sp_text

        width, height = _resolve_target_dimensions(state, reference_image=reference_image)
        if width_opt is not None and int(width_opt) > 0:
            width = int(width_opt)
        if height_opt is not None and int(height_opt) > 0:
            height = int(height_opt)

        # Apply Studio Global LoRA Stack -> mask-free `clean_model` ready for DiT Highres Fix (Hybrid)
        clean_model, work_clip = apply_global_lora_stack(eff_model, eff_clip, state.get("global_loras"))

        # Align pixel dimensions BEFORE building the execution plan so MOSS/Kromoss centered BBox
        # coordinates match the exact generated latent pixel dimensions!
        _, pre_down, _ = resolve_dit_latent_spec(clean_model, latent_type)
        align = max(16, int(pre_down) * 2)
        width = max(align, (width // align) * align)
        height = max(align, (height // align) * align)
        state["width"] = width
        state["height"] = height

        # Working mask resolution (256px max edge is crisp for 32..128 DiT patch grids)
        work_scale = min(1.0, 256.0 / max(1, max(width, height)))
        work_w = max(32, int(round(width * work_scale)))
        work_h = max(32, int(round(height * work_scale)))

        bindings = extra_regions if isinstance(extra_regions, dict) else {}

        plan = build_dit_regional_execution_plan(
            model=clean_model,
            clip=work_clip,
            studio_state=state,
            external_bindings=bindings,
            work_height=work_h,
            work_width=work_w,
            latent_type=latent_type,
            target_width=width,
            target_height=height,
            layout_json_override=str(layout_json_in or ""),
        )

        down = int(plan["latent_downscale"])
        patched_model = apply_dit_regional_attention_patch(clean_model, plan, state)

        # Auto-shaped 4D or 5D matching empty DiT LATENT
        bs = max(1, int(batch_size))
        ch = int(plan["latent_channels"])
        h_lat = max(1, height // down)
        w_lat = max(1, width // down)
        if plan["is_5d_latent"]:
            latent_samples = torch.zeros([bs, ch, 1, h_lat, w_lat], dtype=torch.float32)
        else:
            latent_samples = torch.zeros([bs, ch, h_lat, w_lat], dtype=torch.float32)
        latent_out = {"samples": latent_samples}

        active_regions = plan["active_regions"]
        region_masks_work = plan["region_masks"]
        layout_ov_str = str(layout_json_in or "").strip()
        if layout_ov_str.startswith("{"):
            try:
                imported = moss_draft_or_compiled_to_studio_state(layout_ov_str, width=width, height=height, base_state=state)
                imp_active = [r for _, r in filter_active_regions(imported.get("regions") or [])]
                if imp_active:
                    active_regions = imp_active
                    region_masks_work = compose_region_masks(imp_active, height=work_h, width=work_w, apply_feather=True)
            except Exception:
                pass

        preview_img = render_region_preview_image(
            regions=active_regions,
            masks=region_masks_work,
            width=width,
            height=height,
            reference_image=reference_image,
        )

        if region_masks_work:
            stacked = torch.stack(region_masks_work, dim=0).unsqueeze(1)
            upscaled = F.interpolate(stacked, size=(height, width), mode="bilinear", align_corners=False)[:, 0]
            masks_out = upscaled.clamp(0.0, 1.0)
        else:
            masks_out = torch.zeros((1, height, width), dtype=torch.float32)

        compiled_prompt_out = str(plan.get("compiled_prompt") or "")
        hires_positive_out = plan.get("hires_positive", plan["positive"])

        result = (
            patched_model,
            plan["positive"],
            plan["negative"],
            latent_out,
            preview_img,
            masks_out,
            clean_model,
            eff_vae,
            work_clip,
            compiled_prompt_out,
            hires_positive_out,
        )

        if reference_image is not None and isinstance(reference_image, torch.Tensor):
            ref_info = _save_temp_reference_preview(reference_image)
            if ref_info is not None:
                return {"ui": {"reference_preview": [ref_info]}, "result": result}

        return result
