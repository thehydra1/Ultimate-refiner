"""
Ultimate Refiner - Smart Detailer (SAM3) (`UltimateRefinerSmartDetailer`)

Lightweight open-vocabulary BBox & Mask detailer powered by ComfyUI's native SAM 3.1 engine
(zero extra pip dependencies, single vision-backbone pass per image, immediate VRAM offload).

Designed specifically to plug directly after `Ultimate Refiner - Highres Fix (Hybrid)` or any
`KSampler` / upscaler with curated multi-hint presets for Anthro / Furry, Anime, and Human
Faces, Paired Eyes, Hands / Paws, Feet / Paws, or custom SAM3 concept hints.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from ..core.smart_detailer import (
        CROP_SIZE_PRESETS,
        DETAILER_TARGET_PRESETS,
        SAM3_LORA_NONE_CHOICE,
        SAM3_NONE_CHOICE,
        DetectionRegion,
        build_seamless_blend_mask,
        compute_context_crop_box,
        detect_regions_sam3,
        detections_from_mask,
        discover_sam3_checkpoints,
        discover_sam3_loras,
        render_detection_preview,
        resolve_crop_size_px,
    )
    from ..core.hybrid_hires import (
        align_sdxl_conditioning_size,
        apply_halo_free_pre_sharpen,
        apply_wavelet_color_match,
        attach_frequency_structure_anchor,
        attach_highres_cfg_decay,
    )
    from ..core.detail_daemon import apply_detail_daemon_model_patch
    from ..core.inpaint_studio import apply_differential_diffusion_patch
    from ..core.patchers import detect_model_architecture
    from ..core.upscale_utils import (
        SAMPLER_LIST,
        SCHEDULER_LIST,
        _get_spatial_alignment_multiple,
        _normalize_image_tensor_4d,
        _upscale_with_optional_model,
        _vae_decode_batch,
        _vae_encode_batch,
    )
    from .hybrid_hires_node import (
        _align_latent_rank_to_model,
        _sample_dit_hybrid_latent,
        _sample_hybrid_latent,
        _strip_upstream_spatial_distortion_hooks,
    )
except ImportError:
    from core.smart_detailer import (
        CROP_SIZE_PRESETS,
        DETAILER_TARGET_PRESETS,
        SAM3_LORA_NONE_CHOICE,
        SAM3_NONE_CHOICE,
        DetectionRegion,
        build_seamless_blend_mask,
        compute_context_crop_box,
        detect_regions_sam3,
        detections_from_mask,
        discover_sam3_checkpoints,
        discover_sam3_loras,
        render_detection_preview,
        resolve_crop_size_px,
    )
    from core.hybrid_hires import (
        align_sdxl_conditioning_size,
        apply_halo_free_pre_sharpen,
        apply_wavelet_color_match,
        attach_frequency_structure_anchor,
        attach_highres_cfg_decay,
    )
    from core.detail_daemon import apply_detail_daemon_model_patch
    from core.inpaint_studio import apply_differential_diffusion_patch
    from core.patchers import detect_model_architecture
    from core.upscale_utils import (
        SAMPLER_LIST,
        SCHEDULER_LIST,
        _get_spatial_alignment_multiple,
        _normalize_image_tensor_4d,
        _upscale_with_optional_model,
        _vae_decode_batch,
        _vae_encode_batch,
    )
    from nodes.hybrid_hires_node import (
        _align_latent_rank_to_model,
        _sample_dit_hybrid_latent,
        _sample_hybrid_latent,
        _strip_upstream_spatial_distortion_hooks,
    )


CATEGORY_NAME = "Hydra's Refiner Nodes"

SMART_DETAILER_SEARCH_ALIASES = [
    "Hydra's Refiner Nodes",
    "Hydras Refiner Nodes",
    "Ultimate Refiner",
    "Smart Detailer",
    "SAM3 Detailer",
    "Face Detailer",
    "ADetailer",
    "Hand Detailer",
    "Eye Detailer",
    "Paw Detailer",
    "Furry Detailer",
]


DETAILER_MASK_MODES: List[str] = [
    "Soft Context Blend (Default)",
    "Tight Silhouette (Smart Mask + Differential Diffusion)",
]


class UltimateRefinerSmartDetailer:
    """
    Lightweight Open-Vocabulary Smart Detailer powered by ComfyUI Native SAM 3.1.
    Plugs directly after `Ultimate Refiner - Highres Fix (Hybrid)` or any `KSampler` / upscaler.
    """

    CATEGORY = CATEGORY_NAME
    ESSENTIALS_CATEGORY = CATEGORY_NAME
    SEARCH_ALIASES = SMART_DETAILER_SEARCH_ALIASES
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("image", "detail_mask", "detection_preview")
    FUNCTION = "detail_image"
    DESCRIPTION = (
        "Lightweight SAM 3.1 Smart Detailer (ADetailer-style) with single-pass multi-hint detection "
        "tuned for Human, Anime, and Anthro/Furry subjects (Faces, Paired Eyes, Hands/Paws, Feet/Paws, "
        "or custom text hints). Offloads SAM3 immediately after detection for zero VRAM overlap and "
        "blends crops seamlessly with Dual-Scale Wavelet Color Lock and border-faded masks."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        sam3_choices = discover_sam3_checkpoints()
        default_sam3 = sam3_choices[0] if sam3_choices else SAM3_NONE_CHOICE
        return {
            "required": {
                "image": (
                    "IMAGE",
                    {"tooltip": "Input image to detail (plug straight out of Highres Fix, Ultimate Upscaler, or VAE Decode)."},
                ),
                "model": (
                    "MODEL",
                    {"tooltip": "SDXL or DiT MODEL used for the cropped detail pass (upstream Refiner hooks are automatically kept partial-denoise safe)."},
                ),
                "positive": (
                    "CONDITIONING",
                    {"tooltip": "Positive conditioning (automatically aligned to crop resolution; override via detail_positive_opt if desired)."},
                ),
                "negative": (
                    "CONDITIONING",
                    {"tooltip": "Negative conditioning."},
                ),
                "vae": (
                    "VAE",
                    {"tooltip": "VAE used to encode/decode each detected crop."},
                ),
                "sam3_model": (
                    sam3_choices,
                    {
                        "default": default_sam3,
                        "tooltip": (
                            "Native ComfyUI SAM 3.1 checkpoint (auto-scans models/sams/ and models/checkpoints/ for "
                            "*sam3*.safetensors). If you do not have it yet, leave on 'Auto-Download: "
                            "sam3.1_multiplex_fp16.safetensors' to pull it automatically from Comfy-Org/sam3.1 on "
                            "Hugging Face (~1.62 GB, completely ungated / no login required), or select 'None' to use mask_opt."
                        ),
                    },
                ),
                "target_area": (
                    DETAILER_TARGET_PRESETS,
                    {
                        "default": DETAILER_TARGET_PRESETS[0],
                        "tooltip": "Curated multi-hint detection target (built for Anthro/Furry, Anime, and Human anatomy). All hints share ONE single SAM3 vision pass!",
                    },
                ),
                "custom_hint": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional custom SAM3 text hints (comma-separated, e.g. 'wolf face:2, paw:4, dragon eye:2'). Used as the sole target in 'Custom Hint' mode or appended onto any preset.",
                    },
                ),
                "confidence": (
                    "FLOAT",
                    {
                        "default": 0.42,
                        "min": 0.10,
                        "max": 0.90,
                        "step": 0.02,
                        "tooltip": "SAM3 detection confidence threshold. Lower (0.30–0.38) catches stylized/side-profile muzzles & paws; default 0.42 balances strong anthro recall with zero collar/tail false positives.",
                    },
                ),
                "max_detections": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 12,
                        "step": 1,
                        "tooltip": "Maximum number of detected regions to detail per image (ranked by prominence so main subjects come first).",
                    },
                ),
                "crop_size": (
                    CROP_SIZE_PRESETS,
                    {
                        "default": CROP_SIZE_PRESETS[2],
                        "tooltip": "Fixed 1:1 square resolution for each detected crop (1024x1024 matches SDXL native & reuses your compiled torch.compile Inductor graph with 0s recompile; 768/896 are even faster).",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "tooltip": "Random seed for the cropped detail passes (incremented deterministically per region).",
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 10,
                        "min": 1,
                        "max": 60,
                        "step": 1,
                        "tooltip": "Denoising steps per detected crop (at 0.34 denoise, 10–12 steps equals ~30–35 full-pass steps and runs in ~1s per region).",
                    },
                ),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 5.0,
                        "min": 1.0,
                        "max": 15.0,
                        "step": 0.1,
                        "tooltip": "CFG scale for the detail crop pass (match your base/Highres Fix CFG; use 1.0 for distilled Turbo DiTs).",
                    },
                ),
                "sampler_name": (
                    SAMPLER_LIST,
                    {
                        "default": "euler_ancestral" if "euler_ancestral" in SAMPLER_LIST else SAMPLER_LIST[0],
                        "tooltip": "Sampler for cropped detail passes.",
                    },
                ),
                "scheduler": (
                    SCHEDULER_LIST,
                    {
                        "default": "sgm_uniform" if "sgm_uniform" in SCHEDULER_LIST else SCHEDULER_LIST[0],
                        "tooltip": "Scheduler for cropped detail passes.",
                    },
                ),
                "denoise": (
                    "FLOAT",
                    {
                        "default": 0.34,
                        "min": 0.0,
                        "max": 0.90,
                        "step": 0.02,
                        "tooltip": "Denoising strength on each supersampled crop (0.30–0.38 preserves identity & expression while sharpening eyes, muzzles, paws, and hooves).",
                    },
                ),
                "crop_padding": (
                    "FLOAT",
                    {
                        "default": 1.35,
                        "min": 1.15,
                        "max": 2.60,
                        "step": 0.05,
                        "tooltip": "Tight 1:1 square context expansion around each detected box (1.30–1.45 maximizes pixel density on eyes/muzzles/paws while keeping smooth ear/fur margins).",
                    },
                ),
                "color_lock": (
                    "FLOAT",
                    {
                        "default": 0.75,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Dual-Scale Wavelet YCbCr color & exposure lock between the detailed crop and the original image (prevents discolored paste-back boxes).",
                    },
                ),
            },
            "optional": {
                "upscale_model": (
                    "UPSCALE_MODEL",
                    {"tooltip": "Optional neural upscaler (e.g. 4x-AnimeSharp — plug the same wire used by Hybrid Highres Fix!) to crisp-upscale each tight crop before detailing & antialiased merge-down."},
                ),
                "detail_positive_opt": (
                    "CONDITIONING",
                    {"tooltip": "Optional dedicated Positive conditioning used strictly for the cropped detail passes (e.g., extra eye/face/paw detail tags)."},
                ),
                "detail_negative_opt": (
                    "CONDITIONING",
                    {"tooltip": "Optional dedicated Negative conditioning for the cropped detail passes."},
                ),
                "mask_opt": (
                    "MASK",
                    {"tooltip": "Optional external MASK override (skips SAM3 completely and details connected regions inside this mask)."},
                ),
                "custom_sampler": (
                    "SAMPLER",
                    {"tooltip": "Optional ComfyUI custom SAMPLER override (e.g. from RES4LYF or KSamplerSelect)."},
                ),
                "sam3_lora_opt": (
                    discover_sam3_loras(),
                    {
                        "default": SAM3_LORA_NONE_CHOICE,
                        "tooltip": "Optional trained SAM 3.1 LoRA adapter from models/sams/loras/ (e.g. Furry/Anthro/Fantasy fine-tune). Leave None for Base SAM 3.1.",
                    },
                ),
                "sam3_lora_strength_opt": (
                    "FLOAT",
                    {
                        "default": 0.75,
                        "min": 0.0,
                        "max": 1.5,
                        "step": 0.05,
                        "tooltip": "Strength of the optional SAM 3.1 LoRA adapter (0.0 = exact Base SAM 3.1; 0.75 = recommended balanced Furry/General sweet spot).",
                    },
                ),
                "mask_mode_opt": (
                    DETAILER_MASK_MODES,
                    {
                        "default": DETAILER_MASK_MODES[0],
                        "tooltip": (
                            "Soft Context Blend: standard smooth feather inside the crop. "
                            "Tight Silhouette (Smart Mask + Differential Diffusion): refines SAM 3.1's pixel silhouette "
                            "and applies Differential Diffusion masked inpainting so surrounding hair, clothes, and background stay untouched."
                        ),
                    },
                ),
            },
        }

    def detail_image(
        self,
        image: torch.Tensor,
        model: Any,
        positive: Any,
        negative: Any,
        vae: Any,
        sam3_model: str = SAM3_NONE_CHOICE,
        target_area: str = DETAILER_TARGET_PRESETS[0],
        custom_hint: str = "",
        confidence: float = 0.42,
        max_detections: int = 4,
        crop_size: str = CROP_SIZE_PRESETS[2],
        seed: int = 0,
        steps: int = 10,
        cfg: float = 5.0,
        sampler_name: str = "euler_ancestral",
        scheduler: str = "sgm_uniform",
        denoise: float = 0.34,
        crop_padding: float = 1.35,
        color_lock: float = 0.75,
        upscale_model: Optional[Any] = None,
        detail_positive_opt: Any = None,
        detail_negative_opt: Any = None,
        mask_opt: Optional[torch.Tensor] = None,
        custom_sampler: Any = None,
        sam3_lora_opt: str = SAM3_LORA_NONE_CHOICE,
        sam3_lora_strength_opt: float = 0.75,
        mask_mode_opt: str = DETAILER_MASK_MODES[0],
        # Test dependency injection hooks
        _detector_override_fn: Optional[Callable] = None,
        _sample_override_fn: Optional[Callable] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_device = image.device
        img_4d = _normalize_image_tensor_4d(image).detach().float().cpu().clamp(0.0, 1.0)
        B, H, W, _ = img_4d.shape

        eff_pos = detail_positive_opt if detail_positive_opt is not None else positive
        eff_neg = detail_negative_opt if detail_negative_opt is not None else negative
        target_long_side = resolve_crop_size_px(crop_size)
        tight_silhouette = str(mask_mode_opt or "").startswith("Tight Silhouette")

        # Prepare clean partial-denoise-safe model clone ONCE (no circular references!)
        work_model = None
        is_unet = True
        is_flow_matching = False
        if float(denoise) > 1e-4 and model is not None:
            work_model = _strip_upstream_spatial_distortion_hooks(model, strip_unet_wrapper=True)
            try:
                _, is_unet, is_flow_matching = detect_model_architecture(work_model)
            except Exception:
                is_unet = True
                is_flow_matching = False

        align_mult = max(32, _get_spatial_alignment_multiple(model, vae, is_unet=is_unet)) if vae is not None else 32

        # Phase 1: SAM3-first batching across ALL B frames so SAM3 runs back-to-back without
        # VRAM ping-pong against SDXL/DiT when B > 1!
        all_detections: List[List[DetectionRegion]] = []
        all_previews: List[torch.Tensor] = []
        t_det_start = time.perf_counter()
        for b in range(B):
            frame_ref = img_4d[b]
            detections: List[DetectionRegion] = []
            if mask_opt is not None:
                m_in = mask_opt
                if m_in.ndim == 2:
                    m_b = m_in
                elif m_in.ndim == 3:
                    m_b = m_in[min(b, m_in.shape[0] - 1)]
                else:
                    m_b = m_in[min(b, m_in.shape[0] - 1), 0]
                if tuple(m_b.shape[-2:]) != (H, W):
                    m_b = F.interpolate(
                        m_b.detach().float().cpu().unsqueeze(0).unsqueeze(0),
                        size=(H, W),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                detections = detections_from_mask(m_b, max_detections=int(max_detections))
            elif _detector_override_fn is not None or (sam3_model and sam3_model != SAM3_NONE_CHOICE):
                detections = detect_regions_sam3(
                    image_hwc=frame_ref,
                    sam3_name=str(sam3_model),
                    target_area=str(target_area),
                    custom_hint=str(custom_hint),
                    confidence=float(confidence),
                    max_detections=int(max_detections),
                    sam3_lora_name=str(sam3_lora_opt),
                    sam3_lora_strength=float(sam3_lora_strength_opt),
                    refine_masks=tight_silhouette,
                    keep_resident=(b < B - 1),
                    _detector_override_fn=_detector_override_fn,
                )
            elif b == 0:
                logging.info(
                    "[Ultimate Refiner Smart Detailer] No SAM3 model selected and no mask_opt wired; passing image through."
                )

            all_detections.append(detections)
            all_previews.append(render_detection_preview(frame_ref, detections))
        t_det_total_s = time.perf_counter() - t_det_start

        # Phase 2: Detail each detected crop across all frames with SDXL/DiT resident on GPU
        out_images: List[torch.Tensor] = []
        out_masks: List[torch.Tensor] = []
        out_previews: List[torch.Tensor] = all_previews

        for b in range(B):
            frame_hwc = img_4d[b].clone()
            union_mask = torch.zeros((H, W), dtype=torch.float32)
            detections = all_detections[b]

            t_sample_start = time.perf_counter()
            detailed_count = 0
            last_work_wh = (0, 0)
            if detections and float(denoise) > 1e-4 and work_model is not None:
                for det_idx, det in enumerate(detections):
                    ix1, iy1, ix2, iy2, work_w, work_h = compute_context_crop_box(
                        det=det,
                        img_w=W,
                        img_h=H,
                        crop_padding=float(crop_padding),
                        target_long_side=target_long_side,
                        align_multiple=align_mult,
                    )
                    crop_h = iy2 - iy1
                    crop_w = ix2 - ix1
                    if crop_h < 16 or crop_w < 16:
                        continue
                    # Only skip degenerate full-frame boxes (>=85% of the entire image)
                    det_area_frac = float(det.area) / float(max(1, W * H))
                    if det_area_frac >= 0.85 and _sample_override_fn is None:
                        logging.info(
                            "[Ultimate Refiner Smart Detailer] Skipping region #%d (%s): raw box covers %.0f%% of frame.",
                            det_idx + 1, det.label, det_area_frac * 100.0,
                        )
                        continue

                    detailed_count += 1
                    last_work_wh = (work_w, work_h)
                    scale_up = float(max(work_w, work_h)) / float(max(1, max(crop_w, crop_h)))
                    # Scale pre-sharpen smoothly to 0.0 when crop is 1:1 or downscaled (scale_up <= 1.05)
                    sharpen_mult = max(0.0, min(1.0, (scale_up - 1.05) / 0.35))

                    # Extract original crop [1, crop_h, crop_w, 3] and supersample cleanly to work_w x work_h
                    orig_crop = frame_hwc[iy1:iy2, ix1:ix2, :3].unsqueeze(0)
                    # Only invoke 4x neural upscaler when the crop genuinely needs >=1.35x blow-up and is <=640px
                    use_neural_up = (upscale_model is not None) and (scale_up >= 1.35) and (max(crop_w, crop_h) <= 640)
                    if use_neural_up:
                        work_crop = _upscale_with_optional_model(
                            orig_crop, work_w, work_h, upscale_model=upscale_model
                        )
                        if sharpen_mult > 1e-4:
                            work_crop = apply_halo_free_pre_sharpen(work_crop, strength=0.14 * sharpen_mult)
                    else:
                        work_crop = (
                            F.interpolate(
                                orig_crop.permute(0, 3, 1, 2),
                                size=(work_h, work_w),
                                mode="bicubic",
                                align_corners=False,
                                antialias=True,
                            )
                            .clamp(0.0, 1.0)
                            .permute(0, 2, 3, 1)
                            .contiguous()
                        )
                        if sharpen_mult > 1e-4:
                            work_crop = apply_halo_free_pre_sharpen(work_crop, strength=0.20 * sharpen_mult)

                    # Build border-faded seamless blend mask (skipping fade on edges touching full image boundary!)
                    crop_mask_hw = det.mask[iy1:iy2, ix1:ix2] if det.mask is not None else None
                    local_xyxy = (det.x1 - ix1, det.y1 - iy1, det.x2 - ix1, det.y2 - iy1)
                    touch_edges = (ix1 == 0, ix2 == W, iy1 == 0, iy2 == H)
                    blend_mask = build_seamless_blend_mask(
                        crop_mask_hw=crop_mask_hw,
                        det_local_xyxy=local_xyxy,
                        crop_h=crop_h,
                        crop_w=crop_w,
                        feather_frac=0.10 if tight_silhouette else 0.15,
                        tight_silhouette=tight_silhouette,
                        touch_edges=touch_edges,
                    )  # [1, crop_h, crop_w, 1]

                    pos_crop = align_sdxl_conditioning_size(eff_pos, work_w, work_h)
                    neg_crop = align_sdxl_conditioning_size(eff_neg, work_w, work_h)

                    if _sample_override_fn is not None:
                        refined_work = _sample_override_fn(
                            work_crop,
                            work_model,
                            pos_crop,
                            neg_crop,
                            vae,
                            int(seed) + det_idx * 13 + b * 997,
                            int(steps),
                            float(cfg),
                            str(sampler_name),
                            str(scheduler),
                            float(denoise),
                        )
                    else:
                        z_in = _vae_encode_batch(vae, work_crop)
                        crop_model = work_model.clone() if hasattr(work_model, "clone") else work_model
                        if is_flow_matching:
                            z_in = _align_latent_rank_to_model(crop_model, z_in)
                        latent_noise_mask = None
                        if tight_silhouette:
                            crop_model = apply_differential_diffusion_patch(crop_model)
                            lat_h, lat_w = int(z_in.shape[-2]), int(z_in.shape[-1])
                            bm_nchw = blend_mask.permute(0, 3, 1, 2).float()
                            ds_mode = "area" if (lat_h <= crop_h and lat_w <= crop_w) else "bilinear"
                            ds_kw = {} if ds_mode == "area" else {"align_corners": False}
                            latent_noise_mask = F.interpolate(
                                bm_nchw,
                                size=(lat_h, lat_w),
                                mode=ds_mode,
                                **ds_kw,
                            ).clamp(0.0, 1.0)
                            if z_in.ndim == 5:
                                latent_noise_mask = latent_noise_mask.unsqueeze(2)
                        if float(cfg) > (1.15 if is_flow_matching else 1.5):
                            crop_model = attach_highres_cfg_decay(crop_model, cfg_decay=0.12)
                        crop_model = apply_detail_daemon_model_patch(
                            crop_model,
                            enabled=True,
                            amount=0.14 if is_flow_matching else 0.18,
                            start=0.35,
                            end=0.90,
                            bias=0.60,
                            exponent=1.0,
                            start_offset=0.0,
                            end_offset=0.0,
                            fade=0.15,
                            smooth=True,
                            is_flow_matching=is_flow_matching,
                        )
                        # Taper structure anchor smoothly above denoise > 0.45 so high-denoise redraws aren't fought
                        anchor_taper = max(0.0, min(1.0, (0.75 - float(denoise)) / 0.30))
                        eff_anchor = 0.35 * anchor_taper
                        if eff_anchor > 1e-4:
                            crop_model = attach_frequency_structure_anchor(
                                crop_model,
                                z_ref=z_in,
                                anchor_strength=eff_anchor,
                                scale_ratio=max(1.2, float(work_w) / float(max(1, crop_w))),
                                end_progress=0.55,
                                dc_lock_ratio=0.22,
                                anti_hallucination_midband=False,
                                dit_detail_boost=0.12 if is_flow_matching else 0.0,
                            )
                        if is_flow_matching:
                            z_out = _sample_dit_hybrid_latent(
                                model=crop_model,
                                positive=pos_crop,
                                negative=neg_crop,
                                latent_samples=z_in,
                                seed=int(seed) + det_idx * 13 + b * 997,
                                steps=int(steps),
                                cfg=float(cfg),
                                sampler_name=str(sampler_name),
                                scheduler=str(scheduler),
                                denoise=float(denoise),
                                macro_noise_suppression=0.15,
                                custom_sampler=custom_sampler,
                                custom_sigmas=None,
                                noise_mask=latent_noise_mask,
                            )
                        else:
                            z_out = _sample_hybrid_latent(
                                model=crop_model,
                                positive=pos_crop,
                                negative=neg_crop,
                                latent_samples=z_in,
                                seed=int(seed) + det_idx * 13 + b * 997,
                                steps=int(steps),
                                cfg=float(cfg),
                                sampler_name=str(sampler_name),
                                scheduler=str(scheduler),
                                denoise=float(denoise),
                                macro_noise_suppression=0.15,
                                custom_sampler=custom_sampler,
                                custom_sigmas=None,
                                noise_mask=latent_noise_mask,
                            )
                        refined_work = _vae_decode_batch(vae, z_out, tiled_decode=False)

                    refined_work = _normalize_image_tensor_4d(refined_work).detach().float().cpu().clamp(0.0, 1.0)

                    # Resize detailed crop cleanly back to exact native `(crop_h, crop_w)`
                    paste_scale = float(max(crop_w, crop_h)) / float(max(1, max(work_w, work_h)))
                    if upscale_model is not None and paste_scale >= 1.15 and _sample_override_fn is None:
                        refined_crop = _upscale_with_optional_model(
                            refined_work, crop_w, crop_h, upscale_model=upscale_model
                        )
                    else:
                        refined_crop = (
                            F.interpolate(
                                refined_work.permute(0, 3, 1, 2),
                                size=(crop_h, crop_w),
                                mode="bicubic",
                                align_corners=False,
                                antialias=True,
                            )
                            .clamp(0.0, 1.0)
                            .permute(0, 2, 3, 1)
                            .contiguous()
                        )

                    # Dual-Scale YCbCr Wavelet Color & Exposure Lock -> zero discolored paste-back box!
                    if float(color_lock) > 1e-4:
                        refined_crop = apply_wavelet_color_match(
                            target_img=refined_crop,
                            ref_img=orig_crop,
                            strength=float(color_lock),
                        ).clamp(0.0, 1.0)

                    composited = orig_crop * (1.0 - blend_mask) + refined_crop * blend_mask
                    frame_hwc[iy1:iy2, ix1:ix2, :3] = composited[0].clamp(0.0, 1.0)
                    union_mask[iy1:iy2, ix1:ix2] = torch.maximum(
                        union_mask[iy1:iy2, ix1:ix2], blend_mask[0, ..., 0]
                    )
                t_sample_s = time.perf_counter() - t_sample_start
                logging.info(
                    "[Ultimate Refiner Smart Detailer] detect=%.2fs | detailed=%d/%d region(s) in %.2fs (work=%dx%d, steps=%d)",
                    t_det_total_s, detailed_count, len(detections), t_sample_s, last_work_wh[0], last_work_wh[1], int(steps),
                )
            elif detections:
                # Denoise == 0 (preview/mask-only inspection mode)
                for det in detections:
                    if det.mask is not None and tuple(det.mask.shape) == (H, W):
                        union_mask = torch.maximum(union_mask, det.mask.detach().float().cpu())
                    else:
                        x1, y1 = max(0, int(det.x1)), max(0, int(det.y1))
                        x2, y2 = min(W, int(det.x2)), min(H, int(det.y2))
                        union_mask[y1:y2, x1:x2] = 1.0

            out_images.append(frame_hwc)
            out_masks.append(union_mask)

        final_img = torch.stack(out_images, dim=0).to(device=orig_device)
        final_mask = torch.stack(out_masks, dim=0).to(device=orig_device)
        final_preview = torch.stack(out_previews, dim=0).to(device=orig_device)
        return (final_img, final_mask, final_preview)
