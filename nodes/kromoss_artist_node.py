"""
Ultimate Refiner - Kromoss Artist Embeddings (`UltimateRefinerKromossArtistEmbeddings`).

Clean-room ComfyUI node supporting `lodestones/kromoss-artist-embeddings`
(`artist_embeddings_nolora.safetensors`) with:
- Dual `positive` + optional `hires_positive_opt` injection (wires cleanly between
  `DiT Regional Prompter (Studio)` and both Pass 1 KSampler & Pass 2/3 Highres/Detailer!)
- Zero-weight-load `@artist` search endpoint (`/ultimate_refiner/kromoss_artists`)
- Ungated Hugging Face auto-download into `models/embeddings/`
- Zero-overhead bit-exact bypass when `artists` is empty or `strength == 0.0`
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Tuple

try:
    from ..core.kromoss_artists import (
        AUTO_DOWNLOAD_CHOICE,
        NONE_CHOICE,
        _is_hf_default_selection,
        check_and_update_default_embeddings,
        discover_kromoss_embedding_files,
        format_resolved_artists,
        inject_kromoss_artists_into_conditioning,
        load_embedding_table,
        parse_artist_spec,
        resolve_kromoss_embedding_path,
        search_artists,
    )
except ImportError:
    from core.kromoss_artists import (
        AUTO_DOWNLOAD_CHOICE,
        NONE_CHOICE,
        _is_hf_default_selection,
        check_and_update_default_embeddings,
        discover_kromoss_embedding_files,
        format_resolved_artists,
        inject_kromoss_artists_into_conditioning,
        load_embedding_table,
        parse_artist_spec,
        resolve_kromoss_embedding_path,
        search_artists,
    )

CATEGORY_NAME = "Hydra's Refiner Nodes"


def _register_kromoss_artist_routes() -> None:
    """Registers lightweight HTTP autocomplete endpoint for Kromoss artist tables."""
    try:
        from aiohttp import web  # type: ignore
        from server import PromptServer  # type: ignore

        server_inst = getattr(PromptServer, "instance", None)
        if server_inst is None or getattr(server_inst, "_ur_kromoss_artist_routes", False):
            return

        @server_inst.routes.get("/ultimate_refiner/kromoss_artists")
        async def _get_kromoss_artists(request):
            emb_file = request.rel_url.query.get("file", "") or AUTO_DOWNLOAD_CHOICE
            query = request.rel_url.query.get("q", "")
            raw_upd = str(request.rel_url.query.get("auto_update", "1")).strip().lower()
            auto_upd = raw_upd not in ("0", "false", "no", "off")
            try:
                limit = int(request.rel_url.query.get("limit", "80"))
            except Exception:
                limit = 80
            try:
                payload = search_artists(
                    emb_file,
                    query=query,
                    limit=limit,
                    auto_download=True,
                    auto_update=auto_upd,
                )
            except Exception as exc:
                payload = {"total": 0, "artists": [], "available": False, "downloading": False, "error": str(exc)}
            return web.json_response(payload)

        @server_inst.routes.post("/ultimate_refiner/kromoss_artists/check_update")
        async def _check_kromoss_artists_update(request):
            try:
                emb_file = ""
                try:
                    body = await request.json()
                    if isinstance(body, dict):
                        emb_file = str(body.get("file", "") or "")
                except Exception:
                    emb_file = str(request.rel_url.query.get("file", "") or "")
                target = None
                if emb_file and _is_hf_default_selection(emb_file):
                    target = resolve_kromoss_embedding_path(emb_file, allow_download=False, auto_update=False)
                result = await asyncio.to_thread(check_and_update_default_embeddings, target, True)
                return web.json_response(result)
            except Exception as exc:
                return web.json_response({"checked": False, "updated": False, "error": str(exc)}, status=500)

        server_inst._ur_kromoss_artist_routes = True
    except Exception:
        pass


_register_kromoss_artist_routes()


class UltimateRefinerKromossArtistEmbeddings:
    """
    Injects pure no-LoRA Kromoss / MOSS-Image artist prefix embeddings into
    `positive` (and optionally `hires_positive_opt` simultaneously).
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "STRING")
    RETURN_NAMES = ("positive", "hires_positive", "resolved_artists")
    FUNCTION = "apply_artists"
    SEARCH_ALIASES = [
        "kromoss artist embeddings",
        "moss artist embeddings",
        "kromoss artists",
        "artist prefix embeddings",
        "lodestone artist",
    ]
    DESCRIPTION = (
        "Injects pure no-LoRA Kromoss / MOSS-Image artist prefix embeddings (artist_embeddings_nolora.safetensors) "
        "into Qwen3.5-9B conditioning with live @artist autocomplete, concat/blend mixing, and long-prompt "
        "anti-drowning compensation. Optionally wires hires_positive_opt through in one node for Pass 2/3."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        files = discover_kromoss_embedding_files()
        return {
            "required": {
                "positive": ("CONDITIONING", {
                    "tooltip": "Positive MOSS-Image / Kromoss CONDITIONING (Pass 1 / KSampler). Never wire negative conditioning here.",
                }),
                "embeddings_file": (files, {
                    "default": files[0],
                    "tooltip": (
                        "Kromoss artist embedding table (.safetensors) in models/embeddings/ or "
                        "models/artist_embeddings/, or choose Auto-Download (~16 MB, ungated)."
                    ),
                }),
                "artists": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "@artistA, @artistB:0.8 (type @ for live autocomplete; empty = bypass)",
                    "tooltip": (
                        "Comma-separated artist names with live @autocomplete. Supports weights like "
                        "@wlop:1.2, @yuumei:0.8 or (@ruu (tksymkw):1.2). Leave empty for a bit-exact bypass."
                    ),
                }),
                "mode": (["concat", "blend"], {
                    "default": "concat",
                    "tooltip": (
                        "concat: prepend 1 prefix token per artist (preserves distinct cues). "
                        "blend: norm-preserving weighted average into 1 single token."
                    ),
                }),
                "strength": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 4.0,
                    "step": 0.05,
                    "tooltip": "Overall artist prefix strength (1.0 = trained strength, 0.0 = bypass).",
                }),
                "unknown_artist": (["warn_and_skip", "error"], {
                    "default": "warn_and_skip",
                    "tooltip": "Whether unrecognized @artist names log a warning and skip or raise an error with suggestions.",
                }),
            },
            "optional": {
                "hires_positive_opt": ("CONDITIONING", {
                    "tooltip": (
                        "Optional coordinate-free hires_positive from DiT Regional Prompter (Studio) — "
                        "receives the exact same artist prefix so Pass 2 Highres Fix & Pass 3 Smart Detailer stay styled!"
                    ),
                }),
                "bias_mapping": (["linear", "log"], {
                    "default": "linear",
                    "advanced": True,
                    "tooltip": "Weight-to-attention-logit mapping: linear = 2*(w-1), log = log(w).",
                }),
                "length_comp": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "advanced": True,
                    "tooltip": "Anti-drowning attention boost for long prompts (0.0 = off; try 0.30-0.50 on long MOSS BBox JSON prompts).",
                }),
                "ref_tokens": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 2048,
                    "step": 8,
                    "advanced": True,
                    "tooltip": "Baseline prompt token length for length_comp (0 = auto 64).",
                }),
                "auto_update": ("BOOLEAN", {
                    "default": True,
                    "label_on": "Auto-Update (HF)",
                    "label_off": "Local Only (Offline)",
                    "advanced": True,
                    "tooltip": (
                        "Automatically check Hugging Face once per ComfyUI session on first use (via lightweight HEAD "
                        "ETag/SHA256) and atomically pull newer releases of artist_embeddings_nolora.safetensors. Safe "
                        "offline — falls back silently to the local file; right-click the node to check manually anytime."
                    ),
                }),
            },
        }

    def apply_artists(
        self,
        positive: Any,
        embeddings_file: str,
        artists: str = "",
        mode: str = "concat",
        strength: float = 1.0,
        unknown_artist: str = "warn_and_skip",
        hires_positive_opt: Any = None,
        bias_mapping: str = "linear",
        length_comp: float = 0.0,
        ref_tokens: int = 0,
        auto_update: bool = True,
    ) -> Tuple[Any, Any, str]:
        eff_hires_in = hires_positive_opt if hires_positive_opt is not None else positive

        if (
            not str(artists or "").strip()
            or float(strength) <= 0.0
            or str(embeddings_file or "").strip() in ("", NONE_CHOICE)
        ):
            # Skip blocking HTTP HEAD update checks on bypass; only prefetch if explicitly set to
            # Auto-Download and the local table does not exist yet.
            if (
                float(strength) > 0.0
                and str(embeddings_file or "").strip().startswith("Auto-Download:")
            ):
                try:
                    resolve_kromoss_embedding_path(
                        embeddings_file,
                        allow_download=True,
                        auto_update=False,
                    )
                except Exception as exc:
                    logging.warning("[Ultimate Refiner Kromoss Artists] Prefetch skipped: %s", exc)
            return (positive, eff_hires_in, "")

        emb_path = resolve_kromoss_embedding_path(
            embeddings_file,
            allow_download=True,
            auto_update=bool(auto_update),
        )
        if emb_path is None:
            return (positive, eff_hires_in, "")

        table, vocab = load_embedding_table(emb_path)
        resolved, _ = parse_artist_spec(artists, vocab, unknown_policy=unknown_artist)
        if not resolved:
            return (positive, eff_hires_in, "")

        out_pos = inject_kromoss_artists_into_conditioning(
            positive,
            table,
            resolved,
            mode=mode,
            strength=strength,
            bias_mapping=bias_mapping,
            length_comp=length_comp,
            ref_tokens=ref_tokens,
        )
        if hires_positive_opt is not None:
            out_hires = inject_kromoss_artists_into_conditioning(
                hires_positive_opt,
                table,
                resolved,
                mode=mode,
                strength=strength,
                bias_mapping=bias_mapping,
                length_comp=length_comp,
                ref_tokens=ref_tokens,
            )
        else:
            out_hires = out_pos

        return (out_pos, out_hires, format_resolved_artists(resolved))
