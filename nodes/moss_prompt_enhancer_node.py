"""
Ultimate Refiner - MOSS Prompt & Layout Enhancer (`UltimateRefinerMossPromptEnhancer`).

Upstream prompt & spatial layout enhancer for MOSS-Image / Kromoss supporting:
1. Embedded ComfyUI `CLIP` (`Qwen3.5-9B` via `clip.generate()`) — zero extra VRAM & zero
   extra downloads when using Kromoss's already-loaded text encoder!
2. External OpenAI-compatible HTTP APIs (`llama.cpp`, `Ollama`, `OpenRouter`, `vLLM`).
3. Passthrough / Compile-Only modes (validate & compile raw LLM JSON or Studio drafts).

Implements OpenMOSS `moss-image-prompt-enhancer` authoring specs and exact
`abs`/`xyxy` -> `abs_centralized`/`yxyx` compilation, plus a "Lock Boxes" mode
that enriches regional descriptions while strictly locking user-drawn coordinates
and verbatim rendered typography.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

try:
    from ..core.moss_layout import (
        MOSS_AUTO_LAYOUT_SYSTEM_PROMPT,
        MOSS_ENHANCE_LOCKED_BOXES_SYSTEM_PROMPT,
        MOSS_FORCE_CAPTION_SYSTEM_PROMPT,
        MOSS_FORCE_LAYOUT_SYSTEM_PROMPT,
        PROMPT_KNOWLEDGE_MODES,
        build_moss_hires_global_caption,
        build_moss_system_prompt,
        compile_moss_layout_draft,
        moss_draft_or_compiled_to_studio_state,
        parse_and_repair_llm_moss_output,
        studio_state_to_moss_draft,
    )
    from ..core.regional_syntax import ASPECT_RATIO_PRESETS, parse_studio_state
except ImportError:
    from core.moss_layout import (
        MOSS_AUTO_LAYOUT_SYSTEM_PROMPT,
        MOSS_ENHANCE_LOCKED_BOXES_SYSTEM_PROMPT,
        MOSS_FORCE_CAPTION_SYSTEM_PROMPT,
        MOSS_FORCE_LAYOUT_SYSTEM_PROMPT,
        PROMPT_KNOWLEDGE_MODES,
        build_moss_hires_global_caption,
        build_moss_system_prompt,
        compile_moss_layout_draft,
        moss_draft_or_compiled_to_studio_state,
        parse_and_repair_llm_moss_output,
        studio_state_to_moss_draft,
    )
    from core.regional_syntax import ASPECT_RATIO_PRESETS, parse_studio_state

CATEGORY_NAME = "Hydra's Refiner Nodes"

ENHANCER_MODES = [
    "Off (Bypass — Use Studio Directly)",
    "Auto (Caption or Layout)",
    "Force Layout (BBox JSON)",
    "Force Caption (Prose Only)",
    "Enhance Studio Regions (Lock Boxes)",
    "Compile Draft JSON Only (No LLM)",
]

ENHANCER_RESOLUTION_PRESETS: Dict[str, Optional[Tuple[int, int]]] = {
    ("Custom (Use Width / Height)" if label == "Custom" else label): (None if label == "Custom" else dims)
    for label, dims in ASPECT_RATIO_PRESETS.items()
}
ENHANCER_RESOLUTION_CHOICES = list(ENHANCER_RESOLUTION_PRESETS.keys())

LLM_BACKENDS = [
    "Embedded CLIP (Qwen3.5-9B / Zero Extra VRAM)",
    "External OpenAI-Compatible API (llama.cpp / OpenRouter / Ollama)",
    "Passthrough Raw LLM JSON (No LLM Call)",
]

API_PROVIDER_PRESETS: Dict[str, str] = {
    "llama.cpp Local (127.0.0.1:8080)": "http://127.0.0.1:8080/v1",
    "Ollama Local (127.0.0.1:11434)": "http://127.0.0.1:11434/v1",
    "LM Studio Local (127.0.0.1:1234)": "http://127.0.0.1:1234/v1",
    "KoboldCpp Local (127.0.0.1:5001)": "http://127.0.0.1:5001/v1",
    "vLLM Local (127.0.0.1:8000)": "http://127.0.0.1:8000/v1",
    "OpenRouter (openrouter.ai)": "https://openrouter.ai/api/v1",
    "OpenAI (api.openai.com)": "https://api.openai.com/v1",
    "Google Gemini (OpenAI-compat)": "https://generativelanguage.googleapis.com/v1beta/openai",
    "DeepSeek (api.deepseek.com)": "https://api.deepseek.com/v1",
    "Groq (api.groq.com)": "https://api.groq.com/openai/v1",
    "Custom URL (Use api_base_url)": "",
}

API_PROVIDER_CHOICES = list(API_PROVIDER_PRESETS.keys())


def resolve_api_endpoint(api_provider: str, api_base_url: str) -> str:
    preset_url = API_PROVIDER_PRESETS.get(str(api_provider or ""), "")
    if preset_url:
        return preset_url
    return str(api_base_url or "").strip()


def _extract_think_and_body(generated_text: str, prompt_text: str = "") -> Tuple[str, str]:
    """Splits optional `<think>...</think>` reasoning trace from generated output."""
    text_str = str(generated_text or "")
    reasoning, sep, body = text_str.partition("</think>")
    if not sep and not reasoning.lstrip().startswith("<think>"):
        if not prompt_text.rstrip().endswith("<think>"):
            return "", text_str.strip()
    return reasoning.replace("<think>", "", 1).strip(), body.strip()


def _resize_vision_reference(reference_image: Any, max_edge: int = 768) -> Any:
    """Downsamples high-res vision reference tensors to `<= max_edge` so Qwen3.5-VL stays fast and VRAM-safe."""
    try:
        import torch
        import torch.nn.functional as F

        if not isinstance(reference_image, torch.Tensor) or reference_image.ndim != 4:
            return reference_image
        _, h, w, _ = reference_image.shape
        longest = max(int(h), int(w))
        if longest <= max_edge:
            return reference_image
        scale = float(max_edge) / float(longest)
        nh = max(32, int(round(h * scale)))
        nw = max(32, int(round(w * scale)))
        nchw = reference_image[..., :3].permute(0, 3, 1, 2).float()
        resized = F.interpolate(nchw, size=(nh, nw), mode="area").permute(0, 2, 3, 1).contiguous()
        return resized.to(dtype=reference_image.dtype)
    except Exception:
        return reference_image


def _run_embedded_clip_llm(
    clip: Any,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    thinking: bool,
    reference_image: Optional[Any] = None,
) -> Tuple[str, str]:
    """
    Runs text generation directly on ComfyUI's loaded `CLIP` (`Qwen3.5-9B` / `Gemma` / `Qwen3-VL`).
    Always passes explicit `thinking=bool(thinking)` so `MOSSImageTokenizer` does not
    fall back to its conditioning-only open `<think>` template.
    """
    if clip is None:
        raise ValueError(
            "Embedded CLIP mode requires the 'clip' input to be wired "
            "(e.g. from CLIPLoader with type='moss_image')."
        )
    if not hasattr(clip, "tokenize") or not hasattr(clip, "generate") or not hasattr(clip, "decode"):
        raise ValueError(
            "The wired CLIP object does not support clip.generate(). "
            "Use Qwen3.5-9B (moss_image), Qwen3-VL, or switch llm_backend to External API."
        )

    images_arg = None
    if reference_image is not None:
        ref_resized = _resize_vision_reference(reference_image, max_edge=768)
        try:
            images_arg = [ref_resized[i : i + 1] for i in range(ref_resized.shape[0])]
        except Exception:
            images_arg = [ref_resized]

    tok_kwargs: Dict[str, Any] = {
        "skip_template": False,
        "min_length": 1,
        "thinking": bool(thinking),
        "system_prompt": str(system_prompt or ""),
    }
    if images_arg:
        tok_kwargs["images"] = images_arg

    try:
        tokens = clip.tokenize(user_prompt, **tok_kwargs)
    except TypeError:
        # Fallback for custom/minimal tokenizers that don't accept all kwargs
        fallback_kw = {"thinking": bool(thinking), "system_prompt": str(system_prompt or "")}
        if images_arg:
            fallback_kw["images"] = images_arg
        try:
            tokens = clip.tokenize(user_prompt, **fallback_kw)
        except TypeError:
            combined = f"{system_prompt.strip()}\n\n{user_prompt}".strip() if system_prompt else user_prompt
            tokens = clip.tokenize(combined)

    do_sample = float(temperature) > 0.01
    eff_temp = max(0.01, float(temperature))
    gen_kwargs: Dict[str, Any] = {
        "do_sample": do_sample,
        "max_length": int(max_tokens),
        "temperature": eff_temp,
        "top_k": 64,
        "top_p": 0.95,
        "min_p": 0.05,
        "repetition_penalty": 1.05,
        "seed": int(seed),
        "mtp": True,
    }
    try:
        generated_ids = clip.generate(tokens, **gen_kwargs)
    except TypeError:
        # Compatibility fallback for older ComfyUI clip.generate signatures
        for drop_k in ("mtp", "min_p"):
            gen_kwargs.pop(drop_k, None)
        generated_ids = clip.generate(tokens, **gen_kwargs)

    decoded = clip.decode(generated_ids)
    thinking_trace, body = _extract_think_and_body(decoded, user_prompt)
    return body, thinking_trace


def _resolve_api_key(explicit_key: str, base_url: str, api_provider: str = "") -> str:
    k = str(explicit_key or "").strip()
    if k:
        return k
    url_l = f"{base_url} {api_provider}".lower()
    if "openrouter" in url_l:
        return os.environ.get("OPENROUTER_API_KEY", "").strip()
    if "generativelanguage.googleapis.com" in url_l or "gemini" in url_l:
        return os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
    if "deepseek" in url_l:
        return os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if "groq" in url_l:
        return os.environ.get("GROQ_API_KEY", "").strip()
    if "127.0.0.1" not in url_l and "localhost" not in url_l:
        return os.environ.get("OPENAI_API_KEY", "").strip() or os.environ.get("OPENROUTER_API_KEY", "").strip()
    return ""


def _run_openai_compatible_api(
    base_url: str,
    model_name: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    api_provider: str = "",
    thinking: bool = False,
) -> Tuple[str, str]:
    endpoint = base_url.strip().rstrip("/")
    if not endpoint:
        raise ValueError("api_base_url cannot be empty in External OpenAI-Compatible API mode.")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    base_payload: Dict[str, Any] = {
        "model": str(model_name or "local-model").strip() or "local-model",
        "messages": [
            {"role": "system", "content": str(system_prompt or "")},
            {"role": "user", "content": str(user_prompt or "")},
        ],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "seed": int(seed) & 0x7FFFFFFF,
    }
    payload = dict(base_payload)
    payload["response_format"] = {"type": "json_object"}
    payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}

    headers = {"Content-Type": "application/json"}
    resolved_key = _resolve_api_key(api_key, endpoint, api_provider=api_provider)
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    def _post(body_dict: Dict[str, Any]) -> str:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body_dict).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            return resp.read().decode("utf-8", errors="replace")

    try:
        raw_body = _post(payload)
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 422):
            # Clean fallback for servers that reject `response_format` or `chat_template_kwargs`
            try:
                raw_body = _post(base_payload)
            except urllib.error.HTTPError as exc2:
                err_msg = ""
                try:
                    err_msg = exc2.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                raise RuntimeError(f"LLM API HTTP {exc2.code} from {endpoint}: {err_msg}") from exc2
            except Exception as exc2:
                raise RuntimeError(f"Failed to contact LLM API at {endpoint}: {exc2}") from exc2
        else:
            err_msg = ""
            try:
                err_msg = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise RuntimeError(f"LLM API HTTP {exc.code} from {endpoint}: {err_msg}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to contact LLM API at {endpoint}: {exc}") from exc

    data = json.loads(raw_body)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"LLM API returned no choices: {raw_body[:300]}")
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    parsed_think, clean_body = _extract_think_and_body(content, "")
    full_think = "\n".join(p for p in (reasoning.strip(), parsed_think) if p).strip()
    return clean_body, full_think


def _build_locked_draft_from_inputs(
    studio_json_in: str,
    prompt_text: str,
    width: int,
    height: int,
) -> Dict[str, Any]:
    raw = str(studio_json_in or "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and "items" in parsed and "bbox_coord_space" in parsed:
                if parsed.get("bbox_coord_space") == "abs":
                    return parsed
                converted = moss_draft_or_compiled_to_studio_state(parsed, width=width, height=height)
                return studio_state_to_moss_draft(converted, width=width, height=height)
        except Exception:
            pass
        st = parse_studio_state(raw)
        if prompt_text.strip() and not st.get("global_positive", "").strip():
            st["global_positive"] = prompt_text.strip()
        return studio_state_to_moss_draft(st, width=width, height=height)

    return {"caption": prompt_text.strip() or "A detailed illustration."}


class UltimateRefinerMossPromptEnhancer:
    """
    Upstream MOSS-Image / Kromoss Prompt & BBox Layout Enhancer.
    Uses Kromoss's own embedded Qwen3.5-9B CLIP (`clip.generate()`) for zero extra VRAM
    or an external OpenAI-compatible API, outputting ready-to-use `compiled_prompt`,
    visual `studio_json`, and coordinate-free `hires_caption`.
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "INT", "INT")
    RETURN_NAMES = ("compiled_prompt", "studio_json", "hires_caption", "draft_json", "thinking_log", "width", "height")
    FUNCTION = "enhance_prompt"
    SEARCH_ALIASES = [
        "moss prompt enhancer",
        "kromoss prompt enhancer",
        "moss layout enhancer",
        "llm prompt enhancer",
        "qwen3.5 prompt enhancer",
        "bbox prompt enhancer",
    ]
    DESCRIPTION = (
        "Expands short prompts or Regional Studio boxes into rich MOSS-Image / Kromoss captions "
        "or compiled abs_centralized/yxyx BBox Layout JSON using Kromoss's own embedded Qwen3.5-9B "
        "CLIP (zero extra VRAM) or an external OpenAI-compatible LLM (llama.cpp / OpenRouter / Ollama)."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "mode": (ENHANCER_MODES, {
                    "default": "Auto (Caption or Layout)",
                    "tooltip": (
                        "'Off (Bypass)' outputs empty so a pre-wired DiT Regional Studio uses its own boxes. "
                        "'Auto' / 'Force Layout' / 'Force Caption' generate a prompt from a short idea. "
                        "'Enhance Studio Regions (Lock Boxes)' expands Studio boxes while locking coordinates & text."
                    ),
                }),
                "llm_backend": (LLM_BACKENDS, {
                    "default": LLM_BACKENDS[0],
                    "tooltip": (
                        "'Embedded CLIP' runs Qwen3.5-9B directly via clip.generate() with zero extra VRAM. "
                        "'External OpenAI-Compatible API' calls llama.cpp, Ollama, or OpenRouter."
                    ),
                }),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "Idea, scene request, or extra creative guidance for the LLM.",
                }),
                "resolution": (ENHANCER_RESOLUTION_CHOICES, {
                    "default": "1:1 (1024x1024)",
                    "tooltip": (
                        "Quick canvas resolution preset for LLM layout coordinates and pre-wired Regional Studio "
                        "width/height outputs. Choose 'Custom (Use Width / Height)' to use manual width/height."
                    ),
                }),
                "width": ("INT", {
                    "default": 1024,
                    "min": 256,
                    "max": 4096,
                    "step": 16,
                    "tooltip": "Target canvas width (must be a multiple of 16; must match the sampler latent).",
                }),
                "height": ("INT", {
                    "default": 1024,
                    "min": 256,
                    "max": 4096,
                    "step": 16,
                    "tooltip": "Target canvas height (must be a multiple of 16; must match the sampler latent).",
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xFFFFFFFFFFFFFFFF,
                    "tooltip": "Random seed for LLM sampling.",
                }),
                "max_tokens": ("INT", {
                    "default": 1536,
                    "min": 128,
                    "max": 8192,
                    "step": 64,
                    "tooltip": "Maximum tokens generated by the LLM.",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.65,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": "Sampling temperature (0.0 = deterministic greedy; 0.5-0.7 recommended).",
                }),
                "thinking": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable Qwen3.5 chain-of-thought reasoning before JSON output (slower, uses extra max_tokens).",
                }),
            },
            "optional": {
                "clip": ("CLIP", {
                    "tooltip": "Wire your MOSS-Image / Kromoss Qwen3.5-9B CLIP here for zero-extra-VRAM embedded LLM enhancement.",
                }),
                "reference_image": ("IMAGE", {
                    "tooltip": "Optional reference image inspected by Qwen3.5's vision encoder when generating or refining prompts.",
                }),
                "studio_json_in": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Optional Regional Studio JSON or abs/xyxy MOSS draft JSON (used by 'Enhance Studio Regions (Lock Boxes)' and 'Compile Draft JSON Only').",
                }),
                "raw_llm_output_in": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Optional raw text/JSON from an external ComfyUI LLM node (used when llm_backend='Passthrough Raw LLM JSON').",
                }),
                "api_provider": (API_PROVIDER_CHOICES, {
                    "default": API_PROVIDER_CHOICES[0],
                    "tooltip": (
                        "Quick preset for common local & cloud OpenAI-compatible endpoints "
                        "(llama.cpp, Ollama, LM Studio, KoboldCpp, vLLM, OpenRouter, OpenAI, Gemini, DeepSeek, Groq). "
                        "Choose 'Custom URL' to use api_base_url verbatim."
                    ),
                }),
                "api_base_url": ("STRING", {
                    "default": "http://127.0.0.1:8080/v1",
                    "multiline": False,
                    "tooltip": "Custom Base URL when api_provider is set to 'Custom URL (Use api_base_url)'.",
                }),
                "api_model": ("STRING", {
                    "default": "local-model",
                    "multiline": False,
                    "tooltip": "Model identifier sent to the external OpenAI-compatible API.",
                }),
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Optional API key (leave empty for local llama.cpp/Ollama, or set OPENROUTER_API_KEY / OPENAI_API_KEY env var).",
                }),
                "custom_system_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "Additional system prompt rules (appended alongside MOSS knowledge unless prompt_knowledge='Off').",
                }),
                "prompt_knowledge": (PROMPT_KNOWLEDGE_MODES, {
                    "default": PROMPT_KNOWLEDGE_MODES[0],
                    "tooltip": (
                        "Feeds MOSS-Image / Kromoss prompting & BBox layout knowledge + examples to the LLM beforehand: "
                        "'Auto' sends full skill + few-shot examples to External APIs and compact schema to Embedded Qwen3.5-9B; "
                        "'Full' forces full knowledge for all backends; 'Off' sends only custom_system_prompt."
                    ),
                }),
            },
        }

    def enhance_prompt(
        self,
        mode: str = "Auto (Caption or Layout)",
        llm_backend: str = LLM_BACKENDS[0],
        prompt: str = "",
        resolution: str = "1:1 (1024x1024)",
        width: int = 1024,
        height: int = 1024,
        seed: int = 0,
        max_tokens: int = 1536,
        temperature: float = 0.65,
        thinking: bool = False,
        clip: Any = None,
        reference_image: Optional[Any] = None,
        studio_json_in: str = "",
        raw_llm_output_in: str = "",
        api_provider: str = API_PROVIDER_CHOICES[0],
        api_base_url: str = "http://127.0.0.1:8080/v1",
        api_model: str = "local-model",
        api_key: str = "",
        custom_system_prompt: str = "",
        prompt_knowledge: str = PROMPT_KNOWLEDGE_MODES[0],
    ) -> Tuple[str, str, str, str, str, int, int]:
        if str(mode or "").startswith("Off"):
            return ("", "", "", "", "Bypassed (mode=Off).", 0, 0)

        preset_dims = ENHANCER_RESOLUTION_PRESETS.get(str(resolution or ""))
        if preset_dims is not None:
            raw_w, raw_h = int(preset_dims[0]), int(preset_dims[1])
        else:
            raw_w, raw_h = int(width), int(height)

        eff_w = max(16, (raw_w // 16) * 16)
        eff_h = max(16, (raw_h // 16) * 16)
        diag_notes: List[str] = []
        thinking_trace = ""

        is_lock_boxes = mode.startswith("Enhance Studio Regions")
        is_compile_only = mode.startswith("Compile Draft JSON Only")
        locked_draft: Optional[Dict[str, Any]] = None

        if is_lock_boxes or is_compile_only:
            locked_draft = _build_locked_draft_from_inputs(studio_json_in, prompt, eff_w, eff_h)

        # 1. Pure compile-only path (zero LLM calls)
        if is_compile_only:
            assert locked_draft is not None
            compiled = compile_moss_layout_draft(locked_draft)
            studio_state = moss_draft_or_compiled_to_studio_state(locked_draft, width=eff_w, height=eff_h)
            hires_cap = build_moss_hires_global_caption(locked_draft)
            draft_pretty = json.dumps(locked_draft, indent=2, ensure_ascii=False)
            return (compiled, json.dumps(studio_state, ensure_ascii=False), hires_cap, draft_pretty, "Compiled without LLM.", eff_w, eff_h)

        # 2. Choose system & user prompts
        if is_lock_boxes:
            base_sys = MOSS_ENHANCE_LOCKED_BOXES_SYSTEM_PROMPT
        elif mode.startswith("Force Layout"):
            base_sys = MOSS_FORCE_LAYOUT_SYSTEM_PROMPT
        elif mode.startswith("Force Caption"):
            base_sys = MOSS_FORCE_CAPTION_SYSTEM_PROMPT
        else:
            base_sys = MOSS_AUTO_LAYOUT_SYSTEM_PROMPT

        sys_prompt = build_moss_system_prompt(
            base_mode_prompt=base_sys,
            prompt_knowledge=prompt_knowledge,
            custom_system_prompt=custom_system_prompt,
            llm_backend=llm_backend,
        )

        if is_lock_boxes:
            assert locked_draft is not None
            extra_note = f"\nAdditional user direction: {prompt.strip()}" if prompt.strip() else ""
            user_prompt = (
                f"Target canvas: {eff_w}x{eff_h}.\n"
                f"Enhance the descriptions in this draft JSON while strictly preserving all boxes, "
                f"labels, item order, and literal text fields:{extra_note}\n\n"
                f"{json.dumps(locked_draft, indent=2, ensure_ascii=False)}"
            )
        else:
            user_prompt = (
                f"Target canvas dimensions: width={eff_w}, height={eff_h} (abs/xyxy pixel space).\n"
                f"User request: {prompt.strip() or 'A richly detailed illustration.'}"
            )

        # 3. Execute selected LLM backend
        if llm_backend.startswith("Passthrough"):
            raw_out = str(raw_llm_output_in or "").strip() or str(prompt or "").strip()
            if not raw_out:
                raise ValueError("Passthrough mode requires 'raw_llm_output_in' or 'prompt'.")
        elif llm_backend.startswith("External"):
            eff_endpoint = resolve_api_endpoint(api_provider, api_base_url)
            raw_out, thinking_trace = _run_openai_compatible_api(
                base_url=eff_endpoint,
                model_name=api_model,
                api_key=api_key,
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                api_provider=api_provider,
                thinking=thinking,
            )
        else:
            raw_out, thinking_trace = _run_embedded_clip_llm(
                clip=clip,
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                thinking=thinking,
                reference_image=reference_image,
            )

        # 4. Parse, repair, lock boxes (if requested), and compile
        compiled, repaired_draft, notes = parse_and_repair_llm_moss_output(
            raw_out,
            width=eff_w,
            height=eff_h,
            locked_draft=locked_draft if is_lock_boxes else None,
        )
        diag_notes.extend(notes)

        base_state = parse_studio_state(studio_json_in) if (is_lock_boxes and studio_json_in.strip()) else None
        if repaired_draft is not None:
            studio_state = moss_draft_or_compiled_to_studio_state(
                repaired_draft, width=eff_w, height=eff_h, base_state=base_state
            )
            hires_cap = build_moss_hires_global_caption(repaired_draft)
            draft_pretty = json.dumps(repaired_draft, indent=2, ensure_ascii=False)
        else:
            studio_state = base_state or parse_studio_state("")
            studio_state["width"] = eff_w
            studio_state["height"] = eff_h
            studio_state["global_positive"] = compiled
            hires_cap = build_moss_hires_global_caption(compiled)
            draft_pretty = json.dumps({"caption": compiled}, indent=2, ensure_ascii=False)

        log_parts = []
        if diag_notes:
            log_parts.append("Repair Notes:\n- " + "\n- ".join(diag_notes))
        if thinking_trace:
            log_parts.append("Thinking:\n" + thinking_trace)
        thinking_log = "\n\n".join(log_parts).strip()

        return (
            compiled,
            json.dumps(studio_state, ensure_ascii=False),
            hires_cap,
            draft_pretty,
            thinking_log,
            eff_w,
            eff_h,
        )
