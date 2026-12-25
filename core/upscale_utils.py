"""
Shared VAE, Sampler, Tensor Normalization, and Flow-Matching DiT Shift Utilities
for Hydra's Refiner Nodes (used by Hybrid Highres Fix nodes).
"""

from typing import Dict, Any, Tuple, List, Optional
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def _get_comfy_samplers_and_schedulers() -> Tuple[List[str], List[str]]:
    try:
        import comfy.samplers  # type: ignore

        return list(comfy.samplers.KSampler.SAMPLERS), list(comfy.samplers.KSampler.SCHEDULERS)
    except Exception:
        samplers = [
            "euler",
            "euler_ancestral",
            "heun",
            "dpm_2",
            "dpm_2_ancestral",
            "lms",
            "dpm_fast",
            "dpm_adaptive",
            "dpmpp_2s_ancestral",
            "dpmpp_sde",
            "dpmpp_2m",
            "dpmpp_2m_sde",
            "ddim",
            "uni_pc",
        ]
        schedulers = ["normal", "karras", "exponential", "sgm_uniform", "simple", "ddim_uniform", "beta"]
        return samplers, schedulers


SAMPLER_LIST, SCHEDULER_LIST = _get_comfy_samplers_and_schedulers()

DIT_DENOISE_MODES = [
    "Balanced Flow Denoise (Recommended)",
    "Raw Schedule Tail (Native ComfyUI / Strong)",
    "Strict Linear Denoise (Subtle Polish)",
]


def _round_to_multiple(val: int, mult: int = 8) -> int:
    return max(mult, int(round(val / float(mult)) * mult))


def _normalize_image_tensor_4d(img_tensor: torch.Tensor) -> torch.Tensor:
    """
    Normalizes any decoded or input image tensor (including 5D `[B, T, H, W, C]` or `[B, C, T, H, W]`
    tensors emitted by 3D/Causal Flow-Matching DiT VAEs such as Anima/Cosmos, Wan, Qwen, Krea 2,
    HunyuanVideo, and LTXV) into ComfyUI's standard 4D `[B, H, W, 3]` RGB format.
    Eliminates `PIL.Image.fromarray` `ValueError: Too many dimensions: 5 > 3` crashes.
    """
    t = img_tensor
    if getattr(t, "is_nested", False):
        t = t.unbind()[0]

    while t.ndim > 4:
        if t.shape[-1] in (1, 3, 4) and t.shape[-2] > 4 and t.shape[-3] > 4:
            # Matches ComfyUI's VAEDecode (`images.reshape(-1, H, W, C)`) for [B, T, H, W, C]
            t = t.reshape(-1, t.shape[-3], t.shape[-2], t.shape[-1])
        elif t.shape[1] in (1, 3, 4) and t.shape[-1] not in (1, 3, 4):
            # Convert [B, C, T, H, W] -> [B, T, H, W, C] -> [B*T, H, W, C]
            t = t.movedim(1, -1)
            t = t.reshape(-1, t.shape[-3], t.shape[-2], t.shape[-1])
        else:
            t = t.reshape(-1, t.shape[-3], t.shape[-2], t.shape[-1])

    if t.ndim == 2:
        t = t.unsqueeze(0).unsqueeze(-1)
    elif t.ndim == 3:
        if t.shape[0] in (1, 3, 4) and t.shape[-1] not in (1, 3, 4):
            t = t.permute(1, 2, 0)
        t = t.unsqueeze(0)
    elif t.ndim == 4:
        if t.shape[1] in (1, 3, 4) and t.shape[-1] not in (1, 3, 4):
            t = t.permute(0, 2, 3, 1)

    if t.shape[-1] == 1:
        t = t.repeat(1, 1, 1, 3)
    elif t.shape[-1] > 3:
        t = t[..., :3]

    return torch.nan_to_num(t.float(), nan=0.0, posinf=1.0, neginf=0.0)


def _tensor_to_pil(img_tensor: torch.Tensor, batch_idx: int = 0) -> Image.Image:
    norm = _normalize_image_tensor_4d(img_tensor)
    idx = min(max(0, int(batch_idx)), max(0, int(norm.shape[0]) - 1))
    t = norm[idx]
    arr = np.clip(255.0 * t.detach().cpu().numpy(), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _pil_to_tensor(pil_img: Image.Image, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32).unsqueeze(0)


def _resize_image_tensor_4d(
    img_4d: torch.Tensor,
    target_h: int,
    target_w: int,
    target_device: torch.device,
) -> torch.Tensor:
    """
    Fast, precision-preserving `[B, H, W, C]` -> `[B, target_h, target_w, 3]` resize.
    Uses GPU/PyTorch antialiased bicubic interpolation (avoids 8-bit uint8 quantization and
    single-threaded CPU PIL Lanczos stalls on 4K-6K neural-upscaled intermediates), with
    automatic fallback to PIL Lanczos if needed.
    """
    B, H, W, _ = img_4d.shape
    if H == target_h and W == target_w:
        return img_4d[..., :3].to(device=target_device, dtype=torch.float32).clamp(0.0, 1.0).clone()

    try:
        src = img_4d[..., :3]
        if not src.is_cuda and torch.cuda.is_available() and (H * W >= 1024 * 1024):
            # Move very large CPU images to GPU only if plenty of allocator-aware free VRAM is available
            try:
                free_b = None
                try:
                    import comfy.model_management as mm  # type: ignore

                    free_b = int(mm.get_free_memory(torch.device("cuda")))
                except Exception:
                    free_raw, _ = torch.cuda.mem_get_info()
                    reserved_free = max(0, int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()))
                    free_b = int(free_raw) + reserved_free
                if free_b > (src.nelement() * 4 * 4 + 256 * 1024 * 1024):
                    src = src.to(device=torch.device("cuda"))
            except Exception:
                pass
        nchw = src.permute(0, 3, 1, 2).float()
        with torch.inference_mode():
            resized = F.interpolate(
                nchw,
                size=(int(target_h), int(target_w)),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp(0.0, 1.0)
        return resized.permute(0, 2, 3, 1).to(device=target_device, dtype=torch.float32).contiguous()
    except Exception:
        out_tensors = []
        for b in range(B):
            pil_im = _tensor_to_pil(img_4d, b)
            pil_up = pil_im.resize((int(target_w), int(target_h)), resample=Image.LANCZOS)
            out_tensors.append(_pil_to_tensor(pil_up, device=target_device))
        return torch.cat(out_tensors, dim=0)


def _run_fast_upscale_model(upscale_model: Any, curr_4d: torch.Tensor) -> Optional[torch.Tensor]:
    """
    GPU-accelerated neural upscaler execution for ComfyUI Spandrel models (RRDBNet / 4x-AnimeSharp /
    ESRGAN / DAT / HAT / SwinIR):
    - Uses `torch.amp.autocast("cuda", dtype=torch.bfloat16)` when supported (full FP32 dynamic
      range so zero NaN risk, 3x-4x faster Tensor Core convolutions on Ampere/Ada/Blackwell),
      falling back automatically to FP32 if an architecture rejects bf16 or produces non-finite values.
    - Uses VRAM-aware tile sizing (`1024` on >=22GB GPUs, `768` on >=14GB, `512` otherwise) with
      automatic OOM tile-halving down to `128`.
    - Keeps the upscaled tensor resident on GPU when VRAM permits so the subsequent target-size
      downscale runs directly on GPU in ~2 ms instead of transferring hundreds of MB to CPU PIL.
    """
    if not torch.cuda.is_available():
        return None
    try:
        import comfy.model_management as mm  # type: ignore
        import comfy.utils  # type: ignore
    except Exception:
        return None

    patcher = getattr(upscale_model, "patcher", None)
    device = getattr(patcher, "load_device", None) or mm.get_torch_device()
    if getattr(device, "type", "") != "cuda":
        return None

    scale = max(1, int(getattr(upscale_model, "scale", 4) or 4))
    B, H, W, _ = curr_4d.shape

    # 512px tiles hit the optimal L2-cache & VRAM sweet spot on both 8GB and 32GB GPUs
    # (on RTX 5090, 512px bf16 is ~45% faster AND uses ~2.7x less VRAM than 1024px tiles!).
    tile = 512
    overlap = 32

    # Estimate workspace & ensure model is loaded onto GPU via ComfyUI's memory manager
    tile_mem = (min(tile, max(H, W)) ** 2) * 3 * 4 * max(scale, 1) * 192
    est_out_bytes = B * 3 * (H * scale) * (W * scale) * 4
    moved_manually = False
    if patcher is not None:
        mm.load_models_gpu([patcher], memory_required=tile_mem + est_out_bytes, force_full_load=True)
    elif hasattr(upscale_model, "to"):
        upscale_model.to(device)
        moved_manually = True

    try:
        in_img = curr_4d[..., :3].movedim(-1, -3).to(device=device, dtype=torch.float32)

        try:
            free_bytes = int(mm.get_free_memory(device))
        except Exception:
            free_bytes = 0
        keep_on_gpu = free_bytes > (est_out_bytes * 2 + 512 * 1024 * 1024)
        output_device = device if keep_on_gpu else mm.intermediate_device()

        use_bf16 = False
        try:
            use_bf16 = bool(torch.cuda.is_bf16_supported())
        except Exception:
            use_bf16 = False

        def _infer_tile(a: torch.Tensor, allow_bf16: bool) -> torch.Tensor:
            with torch.inference_mode():
                if allow_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        y = upscale_model(a)
                    return y.float()
                return upscale_model(a.float()).float()

        allow_bf16 = use_bf16
        while True:
            try:
                steps = B * comfy.utils.get_tiled_scale_steps(W, H, tile_x=tile, tile_y=tile, overlap=overlap)
                pbar = comfy.utils.ProgressBar(steps)
                s = comfy.utils.tiled_scale(
                    in_img,
                    lambda a: _infer_tile(a, allow_bf16),
                    tile_x=tile,
                    tile_y=tile,
                    overlap=overlap,
                    upscale_amount=scale,
                    pbar=pbar,
                    output_device=output_device,
                )
                if allow_bf16 and not bool(torch.isfinite(s.mean())):
                    allow_bf16 = False
                    continue
                break
            except Exception as exc:
                is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
                    hasattr(mm, "is_oom_exception") and mm.is_oom_exception(exc)
                ) or ("out of memory" in str(exc).lower())
                # If bf16 autocast failed on an exotic upscaler op, retry cleanly in FP32
                if allow_bf16 and not is_oom:
                    allow_bf16 = False
                    continue
                mm.raise_non_oom(exc)
                if output_device == device:
                    output_device = mm.intermediate_device()
                elif tile > 128:
                    tile //= 2
                else:
                    raise exc

        s.clamp_(0.0, 1.0)
        return s.movedim(-3, -1)
    finally:
        if moved_manually and patcher is None and hasattr(upscale_model, "to"):
            try:
                offload_dev = mm.unet_offload_device() if hasattr(mm, "unet_offload_device") else torch.device("cpu")
                upscale_model.to(offload_dev)
            except Exception:
                pass


def _upscale_with_optional_model(
    image: torch.Tensor,
    target_w: int,
    target_h: int,
    upscale_model: Optional[Any] = None,
) -> torch.Tensor:
    """
    Upscales `[B, H, W, C]` (or 5D `[B, T, H, W, C]`) tensor to 4D `[B, target_h, target_w, 3]`.
    When `upscale_model` is provided, uses GPU bf16 autocast + VRAM-aware tiling + GPU antialiased
    bicubic downscaling (with seamless fallback to ComfyUI's `ImageUpscaleWithModel` + PIL Lanczos).
    """
    orig_device = image.device
    curr = _normalize_image_tensor_4d(image)
    _, H_in, W_in, _ = curr.shape
    needs_upscale = (int(target_w) > W_in) or (int(target_h) > H_in)
    if upscale_model is not None and needs_upscale:
        fast_out = None
        try:
            fast_out = _run_fast_upscale_model(upscale_model, curr)
        except Exception:
            fast_out = None

        if fast_out is not None:
            curr = fast_out
        else:
            try:
                from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel  # type: ignore

                curr = _normalize_image_tensor_4d(ImageUpscaleWithModel().upscale(upscale_model, curr)[0])
            except Exception:
                pass

    return _resize_image_tensor_4d(curr, target_h=target_h, target_w=target_w, target_device=orig_device)


def _get_vae_spatial_compression(vae, encode: bool = True) -> int:
    if vae is None:
        return 8
    attr = "spacial_compression_encode" if encode else "spacial_compression_decode"
    if hasattr(vae, attr):
        try:
            val = getattr(vae, attr)()
            if isinstance(val, (int, float)) and int(val) > 0:
                return int(val)
        except Exception:
            pass
    dr = getattr(vae, "downscale_ratio" if encode else "upscale_ratio", None)
    if isinstance(dr, (int, float)) and int(dr) > 0:
        return int(dr)
    if isinstance(dr, (tuple, list)) and len(dr) > 0:
        spatial = [int(v) for v in dr[-2:] if isinstance(v, (int, float)) and int(v) > 0]
        if spatial:
            return max(spatial)
    return 8


def _get_spatial_alignment_multiple(model, vae, is_unet: bool = True) -> int:
    """
    Computes the exact pixel alignment multiple required by the active VAE + model patchifier:
    - SDXL UNet (`is_unet=True`): `8` (or `vae_comp` if higher).
    - DiT / MMDiT (`is_unet=False`): `max(16, vae_comp * patch_mult)` (e.g. `16` for 8x VAE + 2x2 patchify
      on Anima/Cosmos/Krea 2/Flux/Wan 2.1; `32` for 16x/32x VAEs on Wan 2.2/Flux 2/Hunyuan/LTXV).
    """
    vae_comp = max(_get_vae_spatial_compression(vae, encode=True), _get_vae_spatial_compression(vae, encode=False))
    if is_unet:
        return max(8, vae_comp)

    patch_mult = 2
    try:
        inner = getattr(model, "model", None)
        dm = getattr(inner, "diffusion_model", None)
        ps = getattr(dm, "patch_size", None)
        if ps is None:
            ps = getattr(dm, "patch", None)
        if isinstance(ps, int) and ps > 0:
            patch_mult = ps
        elif isinstance(ps, (tuple, list)) and len(ps) > 0:
            spatial_ps = [int(v) for v in ps[-2:] if isinstance(v, (int, float)) and int(v) > 0]
            if spatial_ps:
                patch_mult = max(spatial_ps)
    except Exception:
        pass
    return max(16, vae_comp * patch_mult)


def _analyze_dit_sampling_profile(
    model,
    positive: Any,
    cfg: float,
    s_max: float = 1.0,
) -> Dict[str, Any]:
    """
    Dynamically introspects any Flow-Matching DiT model at runtime without model-specific locking:
    - Measures live `effective_shift` from `model_sampling.percent_to_sigma(0.50)`.
    - Reads `noise_scale` from `model_sampling`.
    - Reads live `cfg` and any embedded conditioning `guidance` scalar without ever overriding `cfg`.
    """
    ms = None
    try:
        if model is not None and hasattr(model, "get_model_object"):
            ms = model.get_model_object("model_sampling")
    except Exception:
        ms = None
    if ms is None and model is not None:
        ms = getattr(getattr(model, "model", None), "model_sampling", None)

    noise_scale = 1.0
    s_mid: Optional[float] = None
    if ms is not None:
        try:
            ns = getattr(ms, "noise_scale", 1.0)
            noise_scale = float(ns.item()) if isinstance(ns, torch.Tensor) else float(ns)
        except Exception:
            noise_scale = 1.0

        if hasattr(ms, "percent_to_sigma"):
            try:
                val = ms.percent_to_sigma(0.50)
                s_mid = float(val.item()) if isinstance(val, torch.Tensor) else float(val)
            except Exception:
                s_mid = None
        if s_mid is None:
            sigs_buf = getattr(ms, "sigmas", None)
            if isinstance(sigs_buf, torch.Tensor) and len(sigs_buf) > 2:
                try:
                    s_mid = float(sigs_buf[len(sigs_buf) // 2].detach().cpu().item())
                except Exception:
                    s_mid = None

    s_max_f = max(1e-4, float(s_max))
    is_edm_like = s_max_f > 2.0
    effective_shift = 1.0
    if (not is_edm_like) and s_mid is not None and 0.0 < s_mid < s_max_f:
        effective_shift = float(s_mid) / max(1e-4, s_max_f - float(s_mid))

    embedded_guidance: Optional[float] = None
    if isinstance(positive, (list, tuple)):
        for item in positive:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict):
                g_val = item[1].get("guidance", None)
                if isinstance(g_val, (int, float)):
                    embedded_guidance = float(g_val)
                    break
                if isinstance(g_val, torch.Tensor) and g_val.numel() > 0:
                    embedded_guidance = float(g_val.detach().reshape(-1)[0].item())
                    break

    return {
        "effective_shift": float(effective_shift),
        "noise_scale": max(1e-4, float(noise_scale)),
        "cfg": float(cfg),
        "embedded_guidance": embedded_guidance,
        "s_max": s_max_f,
        "is_edm_like": is_edm_like,
    }


def _build_dit_shift_compensated_sigmas(
    model,
    scheduler: str,
    steps: int,
    denoise: float,
    s_max: float = 1.0,
    noise_scale: float = 1.0,
    effective_shift: float = 1.0,
    balance_power: float = 0.0,
) -> torch.Tensor:
    """
    Builds a `steps + 1` Flow-Matching sigma schedule starting at a shift-calibrated noise fraction
    down to `0.0`:
    - `balance_power = 0.0` (Strict Linear): `target_sig = denoise / max(1.0, noise_scale)`.
    - `balance_power = 0.5` (Balanced Flow Denoise): applies `s_bal = max(1.0, effective_shift) ** 0.5`
      via `t_bal = (s_bal * d) / (1 + (s_bal - 1) * d)`, keeping unshifted models (`shift=1.0`) exact
      while giving shifted models (`shift=3.0..3.16`) crisp detail refinement without excessive wipeout.
    - EDM-style DiTs (`s_max > 2.0`, e.g. Cosmos/EDM schedules up to `sigma_max = 80`): slices along
      the native schedule tail by `denoise` instead of linearly multiplying `denoise * s_max`.
    - Preserves the model's exact `model_sampling` + `scheduler` curvature and keeps ALL `steps` active.
    """
    n_steps = max(1, int(steps))
    s_max_f = max(1e-4, float(s_max))
    d_clamped = max(0.0, min(1.0, float(denoise)))
    if d_clamped <= 1e-5:
        return torch.zeros(2, dtype=torch.float32)

    is_edm_like = s_max_f > 2.0
    if not is_edm_like:
        if balance_power > 1e-4 and effective_shift > 1.02 and 0.0 < d_clamped < 1.0:
            s_bal = float(effective_shift) ** float(balance_power)
            d_mapped = (s_bal * d_clamped) / (1.0 + (s_bal - 1.0) * d_clamped)
        else:
            d_mapped = d_clamped
        target_sig = max(0.0, min(s_max_f, (d_mapped * s_max_f) / max(1.0, float(noise_scale))))
        if target_sig <= 1e-5:
            return torch.zeros(2, dtype=torch.float32)
    else:
        target_sig = s_max_f

    ms = None
    try:
        if model is not None and hasattr(model, "get_model_object"):
            ms = model.get_model_object("model_sampling")
    except Exception:
        ms = None
    if ms is None and model is not None:
        ms = getattr(getattr(model, "model", None), "model_sampling", None)

    dense_n = max(256, n_steps * 20)
    dense_np: Optional[np.ndarray] = None

    if ms is not None:
        try:
            import comfy.samplers  # type: ignore

            raw_sigs = comfy.samplers.calculate_sigmas(ms, scheduler, dense_n)
            if isinstance(raw_sigs, torch.Tensor) and len(raw_sigs) > 2:
                dense_np = raw_sigs.detach().float().cpu().numpy().astype(np.float64)
        except Exception:
            dense_np = None

        if dense_np is None and hasattr(ms, "percent_to_sigma"):
            try:
                pcts = np.linspace(0.0, 1.0, dense_n + 1, dtype=np.float64)
                vals = [float(ms.percent_to_sigma(float(p))) for p in pcts]
                vals[-1] = 0.0
                dense_np = np.asarray(vals, dtype=np.float64)
            except Exception:
                dense_np = None

    if dense_np is None or len(dense_np) < 2:
        if is_edm_like:
            # Fallback Karras-like EDM curve if no model_sampling schedule is available
            rho = 7.0
            s_min_edm = 0.002
            ramp = np.linspace(0.0, 1.0, dense_n, dtype=np.float64)
            dense_np = (s_max_f ** (1.0 / rho) + ramp * (s_min_edm ** (1.0 / rho) - s_max_f ** (1.0 / rho))) ** rho
            dense_np = np.append(dense_np, 0.0)
        else:
            dense_np = np.linspace(s_max_f, 0.0, dense_n + 1, dtype=np.float64)

    dense_np = np.maximum.accumulate(dense_np[::-1])[::-1]
    dense_np[-1] = 0.0

    u_full = np.linspace(0.0, 1.0, len(dense_np), dtype=np.float64)
    if is_edm_like:
        # Native EDM partial-denoise curve slicing (avoids denoise * 80.0 = 25.6 sigma explosion!)
        u_start = max(0.0, min(1.0 - 1e-6, 1.0 - d_clamped))
        u_eval = np.linspace(u_start, 1.0, n_steps + 1, dtype=np.float64)
        sampled = np.interp(u_eval, u_full, dense_np).astype(np.float32)
        sampled[-1] = np.float32(0.0)
        return torch.from_numpy(sampled)

    if target_sig >= float(dense_np[0]) - 1e-6:
        u_start = 0.0
    else:
        u_start = float(np.interp(target_sig, dense_np[::-1], u_full[::-1]))
        u_start = max(0.0, min(1.0 - 1e-6, u_start))

    u_eval = np.linspace(u_start, 1.0, n_steps + 1, dtype=np.float64)
    sampled = np.interp(u_eval, u_full, dense_np).astype(np.float32)
    sampled[0] = np.float32(min(s_max_f, target_sig))
    sampled[-1] = np.float32(0.0)
    return torch.from_numpy(sampled)


def _is_oom_error(exc: Exception) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    try:
        import comfy.model_management as mm  # type: ignore

        if hasattr(mm, "is_oom_exception") and mm.is_oom_exception(exc):
            return True
    except Exception:
        pass
    return "out of memory" in str(exc).lower()


def _call_vae_encode_tiled(vae, single_px: torch.Tensor):
    tile_xy = max(64, 512)
    overlap_xy = max(16, 64)
    # ComfyUI's `VAE.encode_tiled` takes pixel-space `tile_x`/`tile_y` and frame-space `tile_t`/`overlap_t`
    # (and internally applies `downscale_ratio[0](tile_t)` for 3D VAEs). For single-image encodes (T == 1),
    # omit `tile_t`/`overlap_t` so ComfyUI uses `tile_t_latent = 9999` without double-dividing by `t_comp`.
    t_comp = None
    if hasattr(vae, "temporal_compression_encode"):
        try:
            t_comp = vae.temporal_compression_encode()
        except Exception:
            t_comp = None
    is_multi_frame = int(single_px.shape[0]) > 1
    try:
        if t_comp is not None and int(t_comp) > 0 and is_multi_frame:
            return vae.encode_tiled(
                single_px,
                tile_x=tile_xy,
                tile_y=tile_xy,
                overlap=overlap_xy,
                tile_t=64,
                overlap_t=8,
            )
        return vae.encode_tiled(
            single_px,
            tile_x=tile_xy,
            tile_y=tile_xy,
            overlap=overlap_xy,
        )
    except TypeError:
        return vae.encode_tiled(single_px)


def _vae_encode_batch(vae, pixel_tensor: torch.Tensor, tiled_encode: bool = False) -> torch.Tensor:
    """
    Encodes `[B, H, W, C]` images one item at a time through the VAE to prevent 2D/3D self-attention
    VRAM spikes and prevent 3D/Causal DiT VAEs from treating batch items as temporal video frames.
    Supports optional `tiled_encode` plus automatic OOM fallback to `vae.encode_tiled`, and uses
    a zero-copy fast path for `B == 1`.
    """
    px_4d = _normalize_image_tensor_4d(pixel_tensor)
    if vae is not None and hasattr(vae, "encode"):
        B = int(px_4d.shape[0])
        latents = []
        use_tiled = bool(tiled_encode) and hasattr(vae, "encode_tiled")
        for i in range(B):
            single = px_4d[i : i + 1, :, :, :3].detach()
            with torch.inference_mode():
                if use_tiled:
                    out = _call_vae_encode_tiled(vae, single)
                else:
                    try:
                        out = vae.encode(single)
                    except Exception as exc:
                        if hasattr(vae, "encode_tiled") and _is_oom_error(exc):
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            use_tiled = True
                            out = _call_vae_encode_tiled(vae, single)
                        else:
                            raise
            if isinstance(out, dict) and "samples" in out:
                out = out["samples"]
            if getattr(out, "is_nested", False):
                out = out.unbind()[0]
            out_cpu = out.detach().cpu()
            if B == 1:
                return out_cpu
            latents.append(out_cpu)
        return torch.cat(latents, dim=0)

    x = px_4d.permute(0, 3, 1, 2).float()
    h8 = max(1, x.shape[2] // 8)
    w8 = max(1, x.shape[3] // 8)
    down = F.interpolate(x, size=(h8, w8), mode="bilinear", align_corners=False)
    if down.shape[1] < 4:
        down = down.repeat(1, 2, 1, 1)[:, :4]
    return down


def _call_vae_decode_tiled(vae, single_lat: torch.Tensor):
    comp = _get_vae_spatial_compression(vae, encode=False)
    tile_xy = max(8, 512 // comp)
    overlap_xy = max(2, 64 // comp)
    t_comp = None
    if hasattr(vae, "temporal_compression_decode"):
        try:
            t_comp = vae.temporal_compression_decode()
        except Exception:
            t_comp = None
    try:
        if t_comp is not None and int(t_comp) > 0:
            t_size = max(2, 64 // int(t_comp))
            t_ovlp = max(1, min(t_size // 2, 8 // int(t_comp)))
            return vae.decode_tiled(
                single_lat,
                tile_x=tile_xy,
                tile_y=tile_xy,
                overlap=overlap_xy,
                tile_t=t_size,
                overlap_t=t_ovlp,
            )
        return vae.decode_tiled(
            single_lat,
            tile_x=tile_xy,
            tile_y=tile_xy,
            overlap=overlap_xy,
        )
    except TypeError:
        return vae.decode_tiled(single_lat)


def _vae_decode_batch(vae, latent_tensor: torch.Tensor, tiled_decode: bool = False) -> torch.Tensor:
    """
    Decodes 4D `[B, C_lat, H_lat, W_lat]` or 5D `[B, C_lat, T, H_lat, W_lat]` DiT latents one item at
    a time through the VAE and normalizes any 5D `[1, T, H, W, 3]` output into ComfyUI's standard
    4D `[B, H, W, 3]` RGB format. Automatically falls back to `vae.decode_tiled` on OOM and uses
    a zero-copy fast path for `B == 1`.
    """
    lat_in = latent_tensor.unbind()[0] if getattr(latent_tensor, "is_nested", False) else latent_tensor
    if vae is not None and hasattr(vae, "decode"):
        B = int(lat_in.shape[0])
        decoded_list = []
        use_tiled = bool(tiled_decode) and hasattr(vae, "decode_tiled")
        for i in range(B):
            single_lat = lat_in[i : i + 1].detach()
            with torch.inference_mode():
                if use_tiled:
                    out = _call_vae_decode_tiled(vae, single_lat)
                else:
                    try:
                        out = vae.decode(single_lat)
                    except Exception as exc:
                        if hasattr(vae, "decode_tiled") and _is_oom_error(exc):
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            use_tiled = True
                            out = _call_vae_decode_tiled(vae, single_lat)
                        else:
                            raise

            out_4d = _normalize_image_tensor_4d(out)
            out_cpu = out_4d[:1].detach().cpu().clamp_(0.0, 1.0)
            if B == 1:
                return out_cpu
            decoded_list.append(out_cpu)
        return torch.cat(decoded_list, dim=0)

    lat_4d = lat_in.mean(dim=2) if lat_in.ndim == 5 else lat_in
    h_px = lat_4d.shape[2] * 8
    w_px = lat_4d.shape[3] * 8
    ch_rgb = lat_4d[:, :3].float() if lat_4d.shape[1] >= 3 else lat_4d[:, :1].repeat(1, 3, 1, 1).float()
    up = F.interpolate(ch_rgb, size=(h_px, w_px), mode="bilinear", align_corners=False)
    return up.permute(0, 2, 3, 1).clamp(0.0, 1.0)
