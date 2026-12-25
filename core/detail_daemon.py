"""
Detail Daemon (Lying Sigma Schedule Modulation), High-Frequency Micro-Noise Injection,
and CADS (Condition-Annealed Diffusion Sampling) Engine for Hydra's Refiner Nodes (Ultimate Refiner).

Portions of schedule evaluation adapted from sd-webui-detail-daemon
(Copyright (c) 2024 muerrilla, MIT License) and ComfyUI-Detail-Daemon
(Copyright (c) 2024 Jonseed, MIT License). See THIRD_PARTY_NOTICES.md.
"""

import math
import threading
import weakref
from typing import Optional, Tuple, Dict, Any
import numpy as np
import torch


def evaluate_detail_daemon_at_t(
    t: float,
    start: float = 0.2,
    end: float = 0.8,
    bias: float = 0.5,
    amount: float = 0.1,
    exponent: float = 1.0,
    start_offset: float = 0.0,
    end_offset: float = 0.0,
    fade: float = 0.0,
    smooth: bool = True,
) -> float:
    """
    Evaluates the Detail Daemon schedule curve at normalized step progress `t` in [0.0, 1.0],
    matching `muerrilla/sd-webui-detail-daemon` and `comfyui-detail-daemon`.
    """
    start_c = min(max(0.0, float(start)), 1.0)
    end_c = min(max(start_c, float(end)), 1.0)
    fade_factor = max(0.0, min(1.0, 1.0 - float(fade)))

    if end_c <= start_c + 1e-6:
        return 0.0

    if t < start_c:
        return float(start_offset * fade_factor)
    if t > end_c:
        return float(end_offset * fade_factor)

    mid = start_c + float(bias) * (end_c - start_c)
    exp_val = max(0.0, float(exponent))

    if t <= mid:
        denom = max(1e-6, mid - start_c)
        u = (t - start_c) / denom
        if smooth:
            u = 0.5 * (1.0 - math.cos(u * math.pi))
        val = (u ** exp_val) * (amount - start_offset) + start_offset
    else:
        denom = max(1e-6, end_c - mid)
        u = 1.0 - (t - mid) / denom
        if smooth:
            u = 0.5 * (1.0 - math.cos(u * math.pi))
        val = (u ** exp_val) * (amount - end_offset) + end_offset

    val *= fade_factor
    return float(max(-0.95, min(0.95, val)))


def evaluate_cads_at_t(
    t: float,
    cads_enabled: bool = False,
    cads_creativity: float = 0.15,
    cads_end: float = 0.25,
) -> float:
    """
    Evaluates the CADS (Condition-Annealed Diffusion Sampling) noise strength at step progress `t`.
    Starts at `cads_creativity` at t=0.0 and smoothly cosine-anneals to 0.0 at `t=cads_end`.
    """
    if not cads_enabled or cads_creativity <= 1e-5 or cads_end <= 1e-4:
        return 0.0
    if t < 0.0 or t >= cads_end:
        return 0.0
    ratio = t / float(cads_end)
    cosine_decay = math.cos(0.5 * math.pi * ratio) ** 2
    return float(max(0.0, min(0.85, cads_creativity * cosine_decay)))


def evaluate_weirdness_at_t(
    t: float,
    weirdness_enabled: bool = False,
    weirdness_amount: float = 0.0,
    weirdness_end: float = 0.22,
) -> float:
    """
    Evaluates the Weirdness / Unique Spectral Noise & Orthogonal Concept Drift strength at step progress `t`.
    Starts at `weirdness_amount` at t=0.0 and smoothly cosine-anneals to 0.0 at `t=weirdness_end`.
    """
    if not weirdness_enabled or weirdness_amount <= 1e-5 or weirdness_end <= 1e-4:
        return 0.0
    if t < 0.0 or t >= weirdness_end:
        return 0.0
    ratio = t / float(weirdness_end)
    cosine_decay = math.cos(0.5 * math.pi * ratio) ** 2
    return float(max(0.0, min(1.0, weirdness_amount * cosine_decay)))


def make_detail_daemon_schedule(
    steps: int,
    start: float = 0.2,
    end: float = 0.8,
    bias: float = 0.5,
    amount: float = 0.1,
    exponent: float = 1.0,
    start_offset: float = 0.0,
    end_offset: float = 0.0,
    fade: float = 0.0,
    smooth: bool = True,
) -> np.ndarray:
    """
    Exact schedule creation function matching `comfyui-detail-daemon`.
    Returns a 1D numpy array of length `steps`.
    """
    steps = max(1, int(steps))
    if steps == 1:
        return np.array([float(amount) * (1.0 - float(fade))], dtype=np.float64)

    start_c = min(float(start), float(end))
    end_c = max(float(start), float(end))
    mid = start_c + float(bias) * (end_c - start_c)
    multipliers = np.zeros(steps, dtype=np.float64)

    start_idx, mid_idx, end_idx = [
        int(round(x * (steps - 1))) for x in [start_c, mid, end_c]
    ]

    start_values = np.linspace(0.0, 1.0, max(1, mid_idx - start_idx + 1))
    if smooth:
        start_values = 0.5 * (1.0 - np.cos(start_values * np.pi))
    start_values = start_values ** max(0.0, float(exponent))
    if start_values.any():
        start_values *= float(amount) - float(start_offset)
        start_values += float(start_offset)

    end_values = np.linspace(1.0, 0.0, max(1, end_idx - mid_idx + 1))
    if smooth:
        end_values = 0.5 * (1.0 - np.cos(end_values * np.pi))
    end_values = end_values ** max(0.0, float(exponent))
    if end_values.any():
        end_values *= float(amount) - float(end_offset)
        end_values += float(end_offset)

    multipliers[start_idx : mid_idx + 1] = start_values
    multipliers[mid_idx : end_idx + 1] = end_values
    multipliers[:start_idx] = float(start_offset)
    multipliers[end_idx + 1 :] = float(end_offset)
    multipliers *= max(0.0, 1.0 - float(fade))

    return multipliers


_DD_SCHEDULE_CACHE: Dict[Tuple[int, float, float, float, float, float, float, float, float, bool], torch.Tensor] = {}


def _get_cached_dd_schedule_tensor(
    steps: int,
    start: float,
    end: float,
    bias: float,
    amount: float,
    exponent: float,
    start_offset: float,
    end_offset: float,
    fade: float,
    smooth: bool,
) -> torch.Tensor:
    key = (
        int(steps),
        round(float(start), 4),
        round(float(end), 4),
        round(float(bias), 4),
        round(float(amount), 4),
        round(float(exponent), 4),
        round(float(start_offset), 4),
        round(float(end_offset), 4),
        round(float(fade), 4),
        bool(smooth),
    )
    tensor = _DD_SCHEDULE_CACHE.get(key)
    if tensor is None:
        tensor = torch.from_numpy(
            make_detail_daemon_schedule(
                steps=steps,
                start=start,
                end=end,
                bias=bias,
                amount=amount,
                exponent=exponent,
                start_offset=start_offset,
                end_offset=end_offset,
                fade=fade,
                smooth=smooth,
            )
        ).float()
        if len(_DD_SCHEDULE_CACHE) > 64:
            _DD_SCHEDULE_CACHE.clear()
        _DD_SCHEDULE_CACHE[key] = tensor
    return tensor


def get_dd_schedule_interpolated(
    sigma: float,
    sigmas: torch.Tensor,
    dd_schedule: torch.Tensor,
) -> float:
    """
    Exact step interpolation helper from `comfyui-detail-daemon`:
    Finds where `sigma` lies inside the active sampler's `sigmas` tensor and
    interpolates `dd_schedule`.
    """
    sched_len = len(dd_schedule)
    if (
        sched_len < 2
        or len(sigmas) < 2
        or sigma <= 0
        or not (float(sigmas[-1]) <= sigma <= float(sigmas[0]) * 1.01)
    ):
        return 0.0
    deltas = (sigmas[:-1] - sigma).abs()
    idx = int(deltas.argmin())
    if (
        (idx == 0 and sigma >= float(sigmas[0]))
        or (idx == sched_len - 1 and sigma <= float(sigmas[-2]))
        or float(deltas[idx]) == 0.0
    ):
        return float(dd_schedule[idx])

    idxlow, idxhigh = (idx, idx - 1) if sigma > float(sigmas[idx]) else (idx + 1, idx)
    idxlow = max(0, min(sched_len - 1, idxlow))
    idxhigh = max(0, min(sched_len - 1, idxhigh))
    nlow, nhigh = float(sigmas[idxlow]), float(sigmas[idxhigh])
    if abs(nhigh - nlow) < 1e-8:
        return float(dd_schedule[idxlow])
    ratio = max(0.0, min(1.0, (sigma - nlow) / (nhigh - nlow)))
    return float(torch.lerp(dd_schedule[idxlow], dd_schedule[idxhigh], ratio))


def generate_simulated_base_sigmas(steps: int, is_flow_matching: bool = False) -> torch.Tensor:
    """
    Generates a realistic default sigma schedule tensor of length `steps + 1`
    when no external `sigmas_opt` tensor is connected.
    """
    steps = max(1, int(steps))
    if is_flow_matching:
        t = np.linspace(1.0, 0.0, steps + 1, dtype=np.float32)
        shift = 2.5
        sigmas = (shift * t) / (1.0 + (shift - 1.0) * t)
        sigmas[-1] = 0.0
        return torch.from_numpy(sigmas)
    else:
        sigma_min = 0.0291675
        sigma_max = 14.614642
        rho = 7.0
        ramp = np.linspace(0.0, 1.0, steps, dtype=np.float32)
        min_inv_rho = sigma_min ** (1.0 / rho)
        max_inv_rho = sigma_max ** (1.0 / rho)
        sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
        sigmas = np.append(sigmas, np.float32(0.0))
        return torch.from_numpy(sigmas)


def modify_sigmas_tensor(
    sigmas: torch.Tensor,
    enabled: bool = True,
    amount: float = 0.1,
    start: float = 0.2,
    end: float = 0.8,
    bias: float = 0.5,
    exponent: float = 1.0,
    start_offset: float = 0.0,
    end_offset: float = 0.0,
    fade: float = 0.0,
    smooth: bool = True,
    is_flow_matching: bool = False,
    cfg_scale_override: float = 0.0,
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Applies the Detail Daemon schedule to a 1D `SIGMAS` tensor of length `N + 1`.
    Returns `(modified_sigmas_tensor, dd_multipliers_array)`.
    """
    sigmas_clone = sigmas.clone().detach().float()
    num_steps = max(1, len(sigmas_clone) - 1)

    if not enabled or abs(amount) < 1e-7:
        return sigmas_clone, np.zeros(num_steps, dtype=np.float64)

    dd_schedule = make_detail_daemon_schedule(
        steps=num_steps,
        start=start,
        end=end,
        bias=bias,
        amount=amount,
        exponent=exponent,
        start_offset=start_offset,
        end_offset=end_offset,
        fade=fade,
        smooth=smooth,
    )

    default_mult = 2.5 if is_flow_matching else 3.0
    cfg_mult = float(cfg_scale_override) if float(cfg_scale_override) > 0.0 else default_mult
    for i in range(num_steps):
        mult = float(dd_schedule[i]) * 0.1 * cfg_mult
        mult = max(-0.45, min(0.45, mult))
        factor = max(0.05, 1.0 - mult)
        sigmas_clone[i] = sigmas_clone[i] * factor

    return sigmas_clone, dd_schedule


class _TensorIdentityWeakRef(weakref.ref):
    """Weak reference hashing & comparing strictly by object identity (never calls Tensor.__eq__)."""

    __slots__ = ("_obj_id",)

    def __new__(cls, ob, callback=None):
        self = super().__new__(cls, ob, callback)
        self._obj_id = id(ob)
        return self

    def __hash__(self) -> int:
        return self._obj_id

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, weakref.ref):
            return False
        a = self()
        b = other()
        return a is not None and a is b


class _TensorIdentityWeakKeyDict(weakref.WeakKeyDictionary):
    """WeakKeyDictionary safe for multi-element torch.Tensor keys (avoids Tensor.__eq__ RuntimeError & id() ABA)."""

    def get(self, key, default=None):
        try:
            wr = _TensorIdentityWeakRef(key)
        except TypeError:
            return default
        return self.data.get(wr, default)

    def __getitem__(self, key):
        return self.data[_TensorIdentityWeakRef(key)]

    def __setitem__(self, key, value):
        self.data[_TensorIdentityWeakRef(key, self._remove)] = value

    def __delitem__(self, key):
        del self.data[_TensorIdentityWeakRef(key)]

    def __contains__(self, key) -> bool:
        try:
            wr = _TensorIdentityWeakRef(key)
        except TypeError:
            return False
        return wr in self.data

    def pop(self, key, *args):
        return self.data.pop(_TensorIdentityWeakRef(key), *args)


_SIGMAS_CPU_CACHE: "weakref.WeakKeyDictionary[torch.Tensor, Tuple[int, torch.Tensor]]" = _TensorIdentityWeakKeyDict()
_SIGMAS_CPU_LOCK = threading.Lock()
_DEVICE_GEN_CACHE: Dict[Any, torch.Generator] = {}
_DEVICE_GEN_LOCK = threading.Lock()
_FREQ_FILTER_CACHE: Dict[Tuple[Any, str, int, int, float], torch.Tensor] = {}


def clear_detail_daemon_caches() -> None:
    """Clears cached GPU/CPU tensors and RNG generators on ComfyUI model unload / VRAM free."""
    _DD_SCHEDULE_CACHE.clear()
    with _SIGMAS_CPU_LOCK:
        _SIGMAS_CPU_CACHE.clear()
    with _DEVICE_GEN_LOCK:
        _DEVICE_GEN_CACHE.clear()
    _FREQ_FILTER_CACHE.clear()


def _get_cached_sigmas_cpu(
    sample_sigmas: torch.Tensor,
    transformer_options: Optional[dict] = None,
) -> torch.Tensor:
    """
    Returns a CPU float32 copy of `sample_sigmas`, using step-scoped `transformer_options["_ur_sigmas_cpu"]`
    and a `WeakKeyDictionary` keyed by the tensor object itself (eliminating raw `id()` ABA reuse bugs).
    """
    if not sample_sigmas.is_cuda and sample_sigmas.dtype == torch.float32:
        return sample_sigmas

    ver = int(sample_sigmas._version) if (not sample_sigmas.is_inference()) else 0
    if isinstance(transformer_options, dict):
        scoped = transformer_options.get("_ur_sigmas_cpu")
        if scoped is not None and scoped[0] is sample_sigmas and scoped[1] == ver:
            return scoped[2]

    with _SIGMAS_CPU_LOCK:
        try:
            entry = _SIGMAS_CPU_CACHE.get(sample_sigmas)
        except TypeError:
            entry = None
        if entry is not None and entry[0] == ver:
            cached = entry[1]
        else:
            cached = sample_sigmas.detach().to(device="cpu", dtype=torch.float32)
            try:
                _SIGMAS_CPU_CACHE[sample_sigmas] = (ver, cached)
            except TypeError:
                pass

    if isinstance(transformer_options, dict):
        transformer_options["_ur_sigmas_cpu"] = (sample_sigmas, ver, cached)
    return cached


def _seeded_randn(shape: Tuple[int, ...], device: torch.device, seed: int) -> torch.Tensor:
    """
    Generates deterministic float32 Gaussian noise directly on `device` when supported,
    thread-safe via `_DEVICE_GEN_LOCK`, eliminating per-step CPU -> PCIe stalls.
    """
    with _DEVICE_GEN_LOCK:
        try:
            gen = _DEVICE_GEN_CACHE.get(device)
            if gen is None:
                gen = torch.Generator(device=device)
                _DEVICE_GEN_CACHE[device] = gen
            gen.manual_seed(int(seed))
            return torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
        except Exception:
            gen = _DEVICE_GEN_CACHE.get("cpu")
            if gen is None:
                gen = torch.Generator(device="cpu")
                _DEVICE_GEN_CACHE["cpu"] = gen
            gen.manual_seed(int(seed))
            return torch.randn(shape, generator=gen, dtype=torch.float32).to(device)


def is_partial_denoise_schedule(
    sample_sigmas: Optional[torch.Tensor],
    s_max: float = 14.614642,
    is_flow_matching: bool = False,
    transformer_options: Optional[dict] = None,
) -> bool:
    """
    Returns True when `sample_sigmas` represents a partial-denoise schedule
    (e.g., USDU / img2img / FaceDetailer where `denoise < 0.85`, so `sigmas[0]` starts
    well below `s_max`). Returns False for full-denoise (`denoise ~ 1.0`) schedules or `None`.
    """
    if sample_sigmas is None or not isinstance(sample_sigmas, torch.Tensor) or len(sample_sigmas) <= 2:
        return False
    try:
        sigs_cpu = _get_cached_sigmas_cpu(sample_sigmas, transformer_options=transformer_options)
        first_sig = float(sigs_cpu[0])
        s_max_f = float(s_max)
        # Full-denoise Flow-Matching schedules start at sigma == 1.0 (1.0 * s_max), whereas shifted
        # partial-denoise schedules (shift=3.0..12.0 on Anima/Krea2/Lumina/H3) frequently start at 0.85..0.97!
        # On SDXL V-Prediction ZSNR checkpoints (`s_max ~ 4518.76`), valid full-denoise schedulers like
        # `ddim_uniform` (sigma[0] ~ 120.5) and `AYS` (sigma[0] ~ 14.6) are still >99.5% noise even though
        # they are far below 4518. Cap the SDXL reference at 14.614642 so ZSNR full-denoise schedules
        # never mis-trigger partial-denoise reduction, while real partial passes (denoise <= 0.80) still do.
        if is_flow_matching or s_max_f <= 1.05:
            full_thresh = s_max_f * 0.985
        else:
            full_thresh = min(s_max_f, 14.614642) * 0.78
        return first_sig < full_thresh
    except Exception:
        return False


def _global_progress_from_sigma_bounds(
    sigma_val: float,
    s_max_val: float,
    s_min_val: float,
    is_flow_matching: bool = False,
) -> float:
    """
    Computes global trajectory progress `t` in `[0.0, 1.0]` from `sigma_val` and `(s_max_val, s_min_val)`.
    For SDXL/UNet, uses `sigma^(1/3)` Karras/DDPM step density so `denoise = 0.45` (`sigma ~ 1.85`)
    maps accurately to `t ~ 0.55` instead of `0.33`.
    """
    if is_flow_matching or s_max_val <= 1.05:
        return float(max(0.0, min(1.0, 1.0 - (sigma_val / max(1e-5, s_max_val)))))
    if s_max_val <= s_min_val or sigma_val >= s_max_val:
        return 0.0
    if sigma_val <= s_min_val:
        return 1.0
    inv_rho = 1.0 / 3.0
    r_max = max(1e-5, s_max_val) ** inv_rho
    r_min = max(1e-5, s_min_val) ** inv_rho
    r_cur = max(1e-5, sigma_val) ** inv_rho
    t = (r_max - r_cur) / max(1e-6, r_max - r_min)
    return float(max(0.0, min(1.0, t)))


def estimate_step_progress_from_sigma(
    sigma_val: float,
    model_sampling: Optional[object] = None,
    is_flow_matching: bool = False,
    sample_sigmas: Optional[torch.Tensor] = None,
    s_max: Optional[float] = None,
    s_min: Optional[float] = None,
    transformer_options: Optional[dict] = None,
) -> float:
    """
    Maps a current scalar `sigma_val` during sampling to normalized progress `t` in [0.0, 1.0].
    - On full-denoise schedules (`sample_sigmas[0] >= min(s_max, 14.614642) * 0.78`), uses the exact cached index
      position in `[0.0, 1.0]`.
    - On partial-denoise schedules (e.g., USDU / BasicScheduler with `denoise = 0.45` or `0.30`),
      maps the truncated schedule across `[t_start_global, 1.0]` so early-step genesis hooks
      (FreeU V2, CADS, Weirdness) never misfire inside tiled upscaling passes!
    """
    if sigma_val <= 0.0:
        return 1.0

    s_max_val = float(s_max) if s_max is not None else (1.0 if is_flow_matching else 14.614642)
    s_min_val = float(s_min) if s_min is not None else (0.001 if is_flow_matching else 0.0291675)
    if (s_max is None or s_min is None) and model_sampling is not None:
        try:
            smx = getattr(model_sampling, "sigma_max", None)
            smn = getattr(model_sampling, "sigma_min", None)
            if smx is not None:
                s_max_val = float(smx.detach().reshape(-1)[0]) if isinstance(smx, torch.Tensor) else float(smx)
            if smn is not None:
                s_min_val = float(smn.detach().reshape(-1)[0]) if isinstance(smn, torch.Tensor) else float(smn)
        except Exception:
            pass

    if sample_sigmas is not None and isinstance(sample_sigmas, torch.Tensor) and len(sample_sigmas) > 2:
        try:
            sigs_cpu = _get_cached_sigmas_cpu(sample_sigmas, transformer_options=transformer_options)
            active_sigs = sigs_cpu[:-1]
            n_steps = len(active_sigs)
            deltas = (active_sigs - sigma_val).abs()
            idx = int(deltas.argmin())
            local_t = float(max(0.0, min(1.0, idx / float(max(1, n_steps - 1)))))

            first_sig = float(active_sigs[0])
            full_thresh = (
                (s_max_val * 0.985)
                if (is_flow_matching or s_max_val <= 1.05)
                else (min(s_max_val, 14.614642) * 0.78)
            )
            if first_sig >= full_thresh:
                return local_t

            # Partial-denoise schedule (USDU / HiresFix / FaceDetailer): map across [t_start_global, 1.0]
            t_start_global = _global_progress_from_sigma_bounds(
                first_sig, s_max_val, s_min_val, is_flow_matching=(is_flow_matching or s_max_val <= 1.05)
            )
            return float(max(0.0, min(1.0, t_start_global + local_t * (1.0 - t_start_global))))
        except Exception:
            pass

    if is_flow_matching or sigma_val <= 1.0001:
        if s_max_val <= 1.05:
            return float(max(0.0, min(1.0, 1.0 - sigma_val)))

    if s_max_val <= s_min_val or sigma_val >= s_max_val:
        return 0.0
    if sigma_val <= s_min_val:
        return 1.0

    log_max = math.log(max(1e-5, s_max_val))
    log_min = math.log(max(1e-5, s_min_val))
    log_cur = math.log(max(1e-5, sigma_val))
    t = (log_max - log_cur) / (log_max - log_min)
    return float(max(0.0, min(1.0, t)))


def _high_pass_fourier_noise(
    like_tensor: torch.Tensor,
    seed_offset: int = 0,
    t_progress: float = 0.5,
) -> torch.Tensor:
    """
    Generates a zero-mean, unit-variance 2D Fourier high-pass filtered Gaussian noise tensor.
    Supports 4D `[B, C, H, W]`, 5D `[B, C, T, H, W]` (Krea 2 / Cosmos / Wan DiT), and arbitrary
    leading dimensions, expanding across `[cond, uncond]` while generating independent spatial
    realizations per tile when `B > 2` (e.g. batched USDU tiles).
    """
    orig_dtype = like_tensor.dtype
    step_seed = int(abs(seed_offset) * 10007 + int(round(t_progress * 1000.0)) * 7919 + 1337)

    if like_tensor.ndim < 4:
        raw = _seeded_randn((1,) + like_tensor.shape[1:], like_tensor.device, step_seed)
        return raw.expand_as(like_tensor).to(dtype=orig_dtype)

    B = int(like_tensor.shape[0])
    H, W = int(like_tensor.shape[-2]), int(like_tensor.shape[-1])
    mid_shape = tuple(like_tensor.shape[1:-2])  # (C,) for 4D, or (C, T) for 5D DiT latents
    # When B > 2 and even (batched USDU tiles with [cond, uncond]), generate B//2 independent tile noises
    n_unique = (B // 2) if (B > 2 and B % 2 == 0) else 1
    raw_noise = _seeded_randn((n_unique,) + mid_shape + (H, W), like_tensor.device, step_seed)

    key = (like_tensor.device, "hp_rfft", H, W, 0.25)
    hp_mask = _FREQ_FILTER_CACHE.get(key)
    if hp_mask is None:
        radius_h = max(1, int(H * 0.25))
        radius_w = max(1, int(W * 0.25))
        fy_idx = torch.fft.fftfreq(H, d=1.0 / float(H), device=like_tensor.device).abs().view(1, 1, H, 1)
        fx_idx = torch.fft.rfftfreq(W, d=1.0 / float(W), device=like_tensor.device).abs().view(1, 1, 1, W // 2 + 1)
        low_box = (fy_idx < float(radius_h)) & (fx_idx < float(radius_w))
        hp_mask = (~low_box).to(torch.float32)
        if len(_FREQ_FILTER_CACHE) > 64:
            _FREQ_FILTER_CACHE.clear()
        _FREQ_FILTER_CACHE[key] = hp_mask

    mask_view = hp_mask.view((1,) * (like_tensor.ndim - 2) + (H, W // 2 + 1))
    freq = torch.fft.rfftn(raw_noise, dim=(-2, -1))
    hp_spatial = torch.fft.irfftn(freq * mask_view, s=(H, W), dim=(-2, -1))

    std = hp_spatial.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    hp_normalized = (hp_spatial - hp_spatial.mean(dim=(-2, -1), keepdim=True)) / std
    if n_unique > 1:
        # ComfyUI stacks [cond_0..cond_N, uncond_0..uncond_N]
        return hp_normalized.repeat((2,) + (1,) * (like_tensor.ndim - 1)).to(orig_dtype)
    return hp_normalized.expand_as(like_tensor).to(orig_dtype)


def _band_pass_fourier_noise(
    like_tensor: torch.Tensor,
    seed_offset: int = 0,
    t_progress: float = 0.1,
) -> torch.Tensor:
    """
    Generates a zero-mean, unit-variance 2D Fourier band-pass filtered noise tensor
    (targeting spatial frequencies in the 12%–42% band) directly on device.
    Supports both 4D `[B, C, H, W]` and 5D `[B, C, T, H, W]` DiT latents.
    """
    orig_dtype = like_tensor.dtype
    step_seed = int(abs(seed_offset) * 19937 + int(round(t_progress * 500.0)) * 6151 + 4242)

    if like_tensor.ndim < 4:
        raw = _seeded_randn((1,) + like_tensor.shape[1:], like_tensor.device, step_seed)
        return raw.expand_as(like_tensor).to(dtype=orig_dtype)

    H, W = int(like_tensor.shape[-2]), int(like_tensor.shape[-1])
    mid_shape = tuple(like_tensor.shape[1:-2])
    raw_noise = _seeded_randn((1,) + mid_shape + (H, W), like_tensor.device, step_seed)

    key = (like_tensor.device, "bp_rfft", H, W, 0.42)
    bp_mask = _FREQ_FILTER_CACHE.get(key)
    if bp_mask is None:
        inner_h, inner_w = max(1, int(H * 0.12)), max(1, int(W * 0.12))
        outer_h, outer_w = max(inner_h + 1, int(H * 0.42)), max(inner_w + 1, int(W * 0.42))
        fy_idx = torch.fft.fftfreq(H, d=1.0 / float(H), device=like_tensor.device).abs().view(1, 1, H, 1)
        fx_idx = torch.fft.rfftfreq(W, d=1.0 / float(W), device=like_tensor.device).abs().view(1, 1, 1, W // 2 + 1)
        in_outer = (fy_idx <= float(outer_h)) & (fx_idx <= float(outer_w))
        in_inner = (fy_idx < float(inner_h)) & (fx_idx < float(inner_w))
        bp_mask = (in_outer & (~in_inner)).to(torch.float32)
        if len(_FREQ_FILTER_CACHE) > 64:
            _FREQ_FILTER_CACHE.clear()
        _FREQ_FILTER_CACHE[key] = bp_mask

    mask_view = bp_mask.view((1,) * (like_tensor.ndim - 2) + (H, W // 2 + 1))
    freq = torch.fft.rfftn(raw_noise, dim=(-2, -1))
    bp_spatial = torch.fft.irfftn(freq * mask_view, s=(H, W), dim=(-2, -1))

    std = bp_spatial.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    bp_normalized = (bp_spatial - bp_spatial.mean(dim=(-2, -1), keepdim=True)) / std

    # Apply a cached smooth center-weighted spatial envelope so CADS mid-band pose drift nudges the main subject
    # without seeding 40-120px mid-frequency blobs in the outer background/corners!
    env_key = (like_tensor.device, "bp_env", H, W, 1.6)
    center_env_4d = _FREQ_FILTER_CACHE.get(env_key)
    if center_env_4d is None:
        cy_grid = torch.linspace(-1.0, 1.0, H, device=like_tensor.device, dtype=torch.float32).view(1, 1, H, 1)
        cx_grid = torch.linspace(-1.0, 1.0, W, device=like_tensor.device, dtype=torch.float32).view(1, 1, 1, W)
        r2 = cy_grid * cy_grid + cx_grid * cx_grid
        center_env_4d = 0.15 + 0.85 * torch.exp(-1.6 * r2)
        if len(_FREQ_FILTER_CACHE) > 64:
            _FREQ_FILTER_CACHE.clear()
        _FREQ_FILTER_CACHE[env_key] = center_env_4d
    center_env = center_env_4d.view((1,) * (like_tensor.ndim - 2) + (H, W))
    bp_normalized = bp_normalized * center_env

    return bp_normalized.expand_as(like_tensor).to(orig_dtype)


def _spectral_pink_noise(
    like_tensor: torch.Tensor,
    seed_offset: int = 0,
    t_progress: float = 0.05,
    alpha: float = 1.35,
) -> torch.Tensor:
    """
    Generates a zero-mean, unit-variance 2D Coloured / Spectral `1 / f^alpha` ('Pink / Pyramid')
    coherent spatial wave tensor directly on device with cached frequency envelope.
    Supports both 4D `[B, C, H, W]` and 5D `[B, C, T, H, W]` DiT latents.
    """
    orig_dtype = like_tensor.dtype
    step_seed = int(abs(seed_offset) * 49999 + int(round(t_progress * 400.0)) * 8191 + 7777)

    if like_tensor.ndim < 4:
        raw = _seeded_randn((1,) + like_tensor.shape[1:], like_tensor.device, step_seed)
        return raw.expand_as(like_tensor).to(dtype=orig_dtype)

    H, W = int(like_tensor.shape[-2]), int(like_tensor.shape[-1])
    mid_shape = tuple(like_tensor.shape[1:-2])
    raw_noise = _seeded_randn((1,) + mid_shape + (H, W), like_tensor.device, step_seed)

    key = (like_tensor.device, "pink_rfft", H, W, round(float(alpha), 4))
    inv_f = _FREQ_FILTER_CACHE.get(key)
    if inv_f is None:
        fy = torch.fft.fftfreq(H, device=like_tensor.device, dtype=torch.float32).view(1, 1, H, 1)
        fx = torch.fft.rfftfreq(W, device=like_tensor.device, dtype=torch.float32).view(1, 1, 1, W // 2 + 1)
        radius = torch.sqrt(fy * fy + fx * fx)
        inv_f = 1.0 / (radius.clamp(min=1.0 / float(max(H, W))) ** float(alpha))
        inv_f[..., 0, 0] = 0.0
        if len(_FREQ_FILTER_CACHE) > 64:
            _FREQ_FILTER_CACHE.clear()
        _FREQ_FILTER_CACHE[key] = inv_f

    mask_view = inv_f.view((1,) * (like_tensor.ndim - 2) + (H, W // 2 + 1))
    freq = torch.fft.rfftn(raw_noise, dim=(-2, -1))
    pink_spatial = torch.fft.irfftn(freq * mask_view, s=(H, W), dim=(-2, -1))
    std = pink_spatial.std(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    pink_norm = (pink_spatial - pink_spatial.mean(dim=(-2, -1), keepdim=True)) / std
    return pink_norm.expand_as(like_tensor).to(orig_dtype)


def _apply_orthogonal_weirdness_to_cond(
    cond_tensor: torch.Tensor,
    strength: float,
    seed_offset: int,
    t_progress: float,
) -> torch.Tensor:
    """
    Applies Orthogonal Concept Rotation ('Weirdness') to a prompt conditioning tensor.
    Projects a deterministic random vector `r` strictly orthogonal to `cond_tensor` (`r_perp`),
    scales `r_perp` to match `cond_tensor`'s token-wise standard deviation, and rotates `cond_tensor`
    by angle `theta = strength * 0.42` radians.
    This mutates secondary scene staging, camera perspective, and atmosphere while keeping core
    character/outfit prompt features intact!
    """
    if not isinstance(cond_tensor, torch.Tensor) or strength <= 1e-5:
        return cond_tensor

    orig_dtype = cond_tensor.dtype
    c_f32 = cond_tensor.float()
    orig_mean = c_f32.mean(dim=-1, keepdim=True)
    orig_std = c_f32.std(dim=-1, keepdim=True).clamp(min=1e-6)
    c_centered = c_f32 - orig_mean

    w_seed = int(abs(seed_offset) * 65537 + int(round(t_progress * 300.0)) * 5003 + 13337)

    single_shape = (1,) + c_f32.shape[1:]
    r = _seeded_randn(single_shape, c_f32.device, w_seed).expand_as(c_f32)
    r = r - r.mean(dim=-1, keepdim=True)

    # Project `r` orthogonal to `c_centered` along the embedding dimension
    dot = (r * c_centered).sum(dim=-1, keepdim=True)
    c_norm_sq = (c_centered * c_centered).sum(dim=-1, keepdim=True).clamp(min=1e-6)
    r_perp = r - (dot / c_norm_sq) * c_centered

    r_std = r_perp.std(dim=-1, keepdim=True).clamp(min=1e-6)
    r_perp_scaled = (r_perp / r_std) * orig_std

    theta = max(0.0, min(0.55, float(strength) * 0.42))
    c_rot = math.cos(theta) * c_centered + math.sin(theta) * r_perp_scaled + orig_mean
    return c_rot.to(orig_dtype)


def _apply_cads_to_tensor(
    cond_tensor: torch.Tensor,
    strength: float,
    seed_offset: int,
    t_progress: float,
) -> torch.Tensor:
    """
    Applies CADS (Condition-Annealed Diffusion Sampling) perturbation to a conditioning tensor
    while preserving mean and std. Broadcasts across batch dim so cond/uncond stay aligned.
    """
    if not isinstance(cond_tensor, torch.Tensor) or strength <= 1e-5:
        return cond_tensor

    orig_dtype = cond_tensor.dtype
    c_f32 = cond_tensor.float()
    orig_mean = c_f32.mean(dim=-1, keepdim=True)
    orig_std = c_f32.std(dim=-1, keepdim=True).clamp(min=1e-6)

    cads_seed = int(abs(seed_offset) * 31337 + int(round(t_progress * 500.0)) * 4099 + 9001)

    single_shape = (1,) + c_f32.shape[1:]
    noise = _seeded_randn(single_shape, c_f32.device, cads_seed).expand_as(c_f32)

    s = max(0.0, min(0.50, float(strength) * 0.35))
    alpha = math.sqrt(max(0.0, 1.0 - s * s))
    c_noisy = alpha * c_f32 + s * (orig_mean + orig_std * noise)

    new_mean = c_noisy.mean(dim=-1, keepdim=True)
    new_std = c_noisy.std(dim=-1, keepdim=True).clamp(min=1e-6)
    c_rescaled = ((c_noisy - new_mean) / new_std) * orig_std + orig_mean
    return (0.5 * c_noisy + 0.5 * c_rescaled).to(orig_dtype)


def apply_detail_daemon_model_patch(
    model,
    enabled: bool = True,
    amount: float = 0.1,
    start: float = 0.2,
    end: float = 0.8,
    bias: float = 0.5,
    exponent: float = 1.0,
    start_offset: float = 0.0,
    end_offset: float = 0.0,
    fade: float = 0.0,
    smooth: bool = True,
    cfg_scale_override: float = 0.0,
    hf_noise_enabled: bool = False,
    hf_noise_amount: float = 0.08,
    hf_noise_seed_offset: int = 0,
    cads_enabled: bool = False,
    cads_creativity: float = 0.15,
    cads_end: float = 0.25,
    weirdness_enabled: bool = False,
    weirdness_amount: float = 0.0,
    weirdness_end: float = 0.22,
    is_flow_matching: bool = False,
    full_denoise_overrides: Optional[Dict[str, Any]] = None,
    is_hires_polish: bool = False,
):
    """
    Patches a ComfyUI `ModelPatcher` via `set_model_unet_function_wrapper` to execute:
    1. Detail Daemon's lying-sigma schedule (using exact `* 0.1` multiplier scaling from `comfyui-detail-daemon`
       and compensating `calculate_denoised` so the outer sampler removes 100% of step noise!)
    2. High-Frequency Stochastic Micro-Noise injection (synced to the Detail Daemon bell curve)
    3. CADS Early-Step Conditioning Annealing + Mid-Frequency Pose Drift (for steps 0% -> cads_end)
    4. Weirdness / Chaos Engine: Spectral 1/f Pink Wave Injection + Orthogonal Concept Drift (0% -> weirdness_end)
    """
    fd = full_denoise_overrides or {}
    fd_amount = float(fd.get("detail_amount", amount))
    fd_start = float(fd.get("dd_start", start))
    fd_end = float(fd.get("dd_end", end))
    fd_fade = float(fd.get("dd_fade", fade))
    fd_hf_enabled = bool(fd.get("hf_noise_enabled", hf_noise_enabled))
    fd_hf_amount = float(fd.get("hf_noise_amount", hf_noise_amount))
    fd_cads_enabled = bool(fd.get("cads_enabled", cads_enabled))
    fd_cads_creativity = float(fd.get("cads_creativity", cads_creativity))
    fd_cads_end = float(fd.get("cads_end", cads_end))
    fd_weird_enabled = bool(fd.get("weirdness_enabled", weirdness_enabled))
    fd_weird_amount = float(fd.get("weirdness_amount", weirdness_amount))
    fd_weird_end = float(fd.get("weirdness_end", weirdness_end))

    active_dd = enabled and (abs(amount) > 1e-7 or abs(fd_amount) > 1e-7)
    active_hf = (hf_noise_enabled and hf_noise_amount > 1e-5) or (fd_hf_enabled and fd_hf_amount > 1e-5)
    active_cads = (cads_enabled and cads_creativity > 1e-5 and cads_end > 1e-4) or (
        fd_cads_enabled and fd_cads_creativity > 1e-5 and fd_cads_end > 1e-4
    )
    active_weird = (weirdness_enabled and weirdness_amount > 1e-5 and weirdness_end > 1e-4) or (
        fd_weird_enabled and fd_weird_amount > 1e-5 and fd_weird_end > 1e-4
    )

    if not active_dd and not active_hf and not active_cads and not active_weird:
        return model

    existing_wrapper = model.model_options.get("model_function_wrapper", None)

    s_max = 1.0 if is_flow_matching else 14.614642
    s_min = 0.001 if is_flow_matching else 0.0291675
    is_v_pred = False
    is_edm = False
    is_cosmos_rflow = False
    is_x0_pred = False
    sigma_data = 1.0
    try:
        ms = model.get_model_object("model_sampling")
        if ms is not None:
            smx = getattr(ms, "sigma_max", None)
            smn = getattr(ms, "sigma_min", None)
            sd_attr = getattr(ms, "sigma_data", None)
            if smx is not None:
                s_max = float(smx.detach().reshape(-1)[0]) if isinstance(smx, torch.Tensor) else float(smx)
            if smn is not None:
                s_min = float(smn.detach().reshape(-1)[0]) if isinstance(smn, torch.Tensor) else float(smn)
            if sd_attr is not None:
                sigma_data = float(sd_attr.detach().reshape(-1)[0]) if isinstance(sd_attr, torch.Tensor) else float(sd_attr)
                sigma_data = max(1e-5, sigma_data)
            try:
                import comfy.model_sampling  # type: ignore

                if hasattr(comfy.model_sampling, "EDM") and isinstance(ms, comfy.model_sampling.EDM):
                    is_edm = True
                    is_v_pred = True
                elif isinstance(ms, comfy.model_sampling.V_PREDICTION):
                    is_v_pred = True
                if hasattr(comfy.model_sampling, "COSMOS_RFLOW") and isinstance(ms, comfy.model_sampling.COSMOS_RFLOW):
                    is_cosmos_rflow = True
                if hasattr(comfy.model_sampling, "X0") and isinstance(ms, comfy.model_sampling.X0):
                    is_x0_pred = True
                if hasattr(comfy.model_sampling, "IMG_TO_IMG_FLOW") and isinstance(ms, comfy.model_sampling.IMG_TO_IMG_FLOW):
                    is_x0_pred = True
            except Exception:
                pass
            ms_name = type(ms).__name__.lower()
            if not is_edm and "edm" in ms_name and "continuous" not in ms_name and "discrete" not in ms_name:
                is_edm = True
                is_v_pred = True
            elif not is_edm and hasattr(ms, "calculate_denoised"):
                # Detect mock/custom EDM subclasses by class name
                if any("edm" == base.__name__.lower() for base in type(ms).__mro__):
                    is_edm = True
                    is_v_pred = True
            if not is_v_pred and ("v_pred" in ms_name or "vpred" in ms_name):
                is_v_pred = True
            if not is_cosmos_rflow and ("cosmos_rflow" in ms_name or "cosmosrflow" in ms_name):
                is_cosmos_rflow = True
            if not is_x0_pred and (ms_name == "x0" or "img_to_img_flow" in ms_name):
                is_x0_pred = True
    except Exception:
        pass

    def _recalibrate_vpred_denoised(
        denoised_eff: torch.Tensor,
        x_used: torch.Tensor,
        sigma_true: torch.Tensor,
        sigma_eff: torch.Tensor,
    ) -> torch.Tensor:
        """
        Recovers the model's exact v-prediction / EDM output from `denoised_eff` evaluated at `sigma_eff`
        and reconstructs `denoised` using exact `(c_skip, c_out)` at `sigma_true` (honoring `sigma_data`
        and EDM's `+` vs V-Prediction's `-` sign convention).
        """
        orig_dtype = denoised_eff.dtype
        s_t = sigma_true.float().view(sigma_true.shape[:1] + (1,) * (denoised_eff.ndim - 1)).clamp(min=1e-5)
        s_e = sigma_eff.float().view(sigma_eff.shape[:1] + (1,) * (denoised_eff.ndim - 1)).clamp(min=1e-5)
        x_f = x_used.float()
        d_f = denoised_eff.float()

        sd = sigma_data
        sd2 = sd * sd
        sign = 1.0 if is_edm else -1.0

        c_skip_e = sd2 / (s_e * s_e + sd2)
        c_out_e = (sign * s_e * sd) / torch.sqrt(s_e * s_e + sd2)
        v_pred = (d_f - x_f * c_skip_e) / c_out_e

        c_skip_t = sd2 / (s_t * s_t + sd2)
        c_out_t = (sign * s_t * sd) / torch.sqrt(s_t * s_t + sd2)
        return (x_f * c_skip_t + v_pred * c_out_t).to(dtype=orig_dtype)

    def detail_daemon_unet_wrapper(apply_model_fn, args_dict):
        input_x = args_dict["input"]
        timestep = args_dict["timestep"]
        c = args_dict["c"]

        transformer_options = c.get("transformer_options", {}) if isinstance(c, dict) else {}
        if (not is_hires_polish) and bool(transformer_options.get("_ur_bypass_base_dd", False)):
            if existing_wrapper is not None:
                return existing_wrapper(apply_model_fn, args_dict)
            return apply_model_fn(input_x, timestep, **c)

        try:
            sigma_val = float(timestep.detach().reshape(-1)[0])
        except Exception:
            sigma_val = 1.0

        is_fast_guidance_pass = bool(transformer_options.get("_ur_fast_guidance_pass", False))
        in_tiled_upscaler = bool(transformer_options.get("_ur_in_tiled_upscaler", False))
        sample_sigmas = transformer_options.get("sample_sigmas", None)
        has_sigmas = sample_sigmas is not None and isinstance(sample_sigmas, torch.Tensor) and len(sample_sigmas) > 2
        is_partial = in_tiled_upscaler or is_partial_denoise_schedule(
            sample_sigmas, s_max=s_max, is_flow_matching=is_flow_matching, transformer_options=transformer_options
        )
        # Unified fallback across all Refiner hooks: when sample_sigmas is absent (custom samplers),
        # keep full-denoise base settings instead of silently falling back to partial-denoise reduction.
        use_fd = bool(fd) and (not is_partial)

        cur_amount = fd_amount if use_fd else amount
        cur_start = fd_start if use_fd else start
        cur_end = fd_end if use_fd else end
        cur_fade = fd_fade if use_fd else fade
        cur_hf_enabled = (fd_hf_enabled if use_fd else hf_noise_enabled) and (not is_partial)
        cur_hf_amount = fd_hf_amount if use_fd else hf_noise_amount
        cur_cads_enabled = (fd_cads_enabled if use_fd else cads_enabled) and (not is_partial)
        cur_cads_creativity = fd_cads_creativity if use_fd else cads_creativity
        cur_cads_end = fd_cads_end if use_fd else cads_end
        cur_weird_enabled = (fd_weird_enabled if use_fd else weirdness_enabled) and (not is_partial)
        cur_weird_amount = fd_weird_amount if use_fd else weirdness_amount
        cur_weird_end = fd_weird_end if use_fd else weirdness_end

        t_progress = estimate_step_progress_from_sigma(
            sigma_val=sigma_val,
            is_flow_matching=is_flow_matching,
            sample_sigmas=sample_sigmas,
            s_max=s_max,
            s_min=s_min,
            transformer_options=transformer_options,
        )
        local_t_prog = t_progress
        if has_sigmas:
            try:
                sigs_cpu = _get_cached_sigmas_cpu(sample_sigmas, transformer_options=transformer_options)
                active_sigs = sigs_cpu[:-1]
                n_steps = max(1, len(active_sigs))
                idx = int((active_sigs - sigma_val).abs().argmin())
                local_t_prog = float(max(0.0, min(1.0, idx / float(max(1, n_steps - 1)))))
            except Exception:
                sigs_cpu = None
                n_steps = 1
        else:
            sigs_cpu = None
            n_steps = 1

        if isinstance(transformer_options, dict):
            step_sig_obj = transformer_options.get("sigmas", timestep)
            step_sig_ver = (
                int(step_sig_obj._version)
                if (isinstance(step_sig_obj, torch.Tensor) and not step_sig_obj.is_inference())
                else 0
            )
            transformer_options["_ur_step_info"] = (
                sigma_val,
                t_progress,
                local_t_prog,
                is_partial,
                has_sigmas,
                step_sig_obj,
                step_sig_ver,
            )

        dd_adjustment = 0.0
        if enabled and abs(cur_amount) > 1e-7:
            if has_sigmas and sigs_cpu is not None and not is_partial:
                dd_sched_tensor = _get_cached_dd_schedule_tensor(
                    steps=n_steps,
                    start=cur_start,
                    end=cur_end,
                    bias=bias,
                    amount=cur_amount,
                    exponent=exponent,
                    start_offset=start_offset,
                    end_offset=end_offset,
                    fade=cur_fade,
                    smooth=smooth,
                )
                raw_sched_val = get_dd_schedule_interpolated(sigma_val, sigs_cpu, dd_sched_tensor)
            else:
                raw_sched_val = evaluate_detail_daemon_at_t(
                    t=t_progress if is_partial else local_t_prog,
                    start=cur_start,
                    end=cur_end,
                    bias=bias,
                    amount=cur_amount,
                    exponent=exponent,
                    start_offset=start_offset,
                    end_offset=end_offset,
                    fade=cur_fade,
                    smooth=smooth,
                )

            # On full-denoise base passes (not is_partial), use standard Lying Sigma scaling so Stage 1
            # generations retain full crispness. On partial-denoise tile passes (is_partial == True),
            # use gentler 1.0x multiplier and compensate denoised back to true sigma so sub-tiles
            # never accumulate unremoved Gaussian noise across short 10-step schedules.
            default_cfg_mult = 1.0 if is_partial else (2.5 if is_flow_matching else 3.0)
            cfg_mult = float(cfg_scale_override) if cfg_scale_override > 0.0 else default_cfg_mult
            dd_adjustment = float(raw_sched_val) * 0.1 * cfg_mult
            dd_adjustment = max(-0.45, min(0.45, dd_adjustment))
            scale_factor = max(0.05, min(1.95, 1.0 - dd_adjustment))
            effective_timestep = timestep * scale_factor
        else:
            scale_factor = 1.0
            effective_timestep = timestep

        # Fast path for PAG/SAG perturbed passes: skip redundant 2D FFT noise & conditioning rotations
        use_vpred_safe = is_v_pred and (not bool(transformer_options.get("_ur_vpred_legacy_dd", False)))
        if is_fast_guidance_pass:
            if existing_wrapper is not None:
                fast_args = dict(args_dict)
                fast_args["timestep"] = effective_timestep
                den_eff = existing_wrapper(apply_model_fn, fast_args)
            else:
                den_eff = apply_model_fn(input_x, effective_timestep, **(c if isinstance(c, dict) else {}))
            if abs(scale_factor - 1.0) > 1e-4 and isinstance(den_eff, torch.Tensor):
                if use_vpred_safe:
                    return _recalibrate_vpred_denoised(den_eff, input_x, timestep, effective_timestep)
                if is_partial:
                    return input_x + (den_eff - input_x) / scale_factor
            return den_eff

        # 2. High-Frequency Micro-Noise Injection (synced to the active window [cur_start, cur_end])
        modified_x = input_x
        hf_delta: Optional[torch.Tensor] = None
        if cur_hf_enabled and cur_hf_amount > 1e-5 and (cur_start <= local_t_prog <= cur_end):
            envelope = evaluate_detail_daemon_at_t(
                t=local_t_prog,
                start=cur_start,
                end=cur_end,
                bias=bias,
                amount=1.0,
                exponent=exponent,
                start_offset=0.0,
                end_offset=end_offset * 0.0,
                fade=cur_fade,
                smooth=smooth,
            )
            if envelope > 1e-4:
                hp_noise = _high_pass_fourier_noise(
                    input_x, seed_offset=hf_noise_seed_offset, t_progress=t_progress
                )
                # High-pass spatial micro-texture scaled to sigma so it vanishes cleanly as sigma -> 0
                sig_view = timestep.view(timestep.shape[:1] + (1,) * (input_x.ndim - 1)).to(input_x.dtype)
                noise_scale = float(cur_hf_amount) * float(envelope) * 0.12
                hf_delta = hp_noise * sig_view * noise_scale
                modified_x = input_x + hf_delta

        # 3. CADS Early-Step Conditioning Annealing + Mid-Band Pose Drift (0.0 -> cur_cads_end)
        modified_c: Dict[str, Any] = dict(c) if isinstance(c, dict) else {}
        if cur_cads_enabled and cur_cads_creativity > 1e-5 and t_progress < cur_cads_end and isinstance(c, dict):
            cads_s = evaluate_cads_at_t(
                t_progress,
                cads_enabled=True,
                cads_creativity=cur_cads_creativity,
                cads_end=cur_cads_end,
            )
            if cads_s > 1e-5:
                for cond_key in ("c_crossattn", "y", "txt"):
                    if cond_key in modified_c and isinstance(modified_c[cond_key], torch.Tensor):
                        modified_c[cond_key] = _apply_cads_to_tensor(
                            modified_c[cond_key],
                            strength=cads_s,
                            seed_offset=hf_noise_seed_offset,
                            t_progress=t_progress,
                        )
                # Mid-frequency latent pose drift in the first 65% of the CADS window (only for higher creativity tiers)
                if t_progress < cur_cads_end * 0.65 and cur_cads_creativity > 0.15:
                    bp_pose = _band_pass_fourier_noise(
                        modified_x, seed_offset=hf_noise_seed_offset, t_progress=t_progress
                    )
                    sig_view = timestep.view(timestep.shape[:1] + (1,) * (modified_x.ndim - 1)).to(modified_x.dtype)
                    modified_x = modified_x + bp_pose * sig_view * (float(cads_s) * 0.08)

        # 4. Weirdness / Chaos Engine: Spectral 1/f Pink Waves + Orthogonal Concept Rotation
        if cur_weird_enabled and cur_weird_amount > 1e-5 and t_progress < cur_weird_end:
            w_s = evaluate_weirdness_at_t(
                t_progress,
                weirdness_enabled=True,
                weirdness_amount=cur_weird_amount,
                weirdness_end=cur_weird_end,
            )
            if w_s > 1e-5:
                pink_wave = _spectral_pink_noise(
                    modified_x, seed_offset=hf_noise_seed_offset, t_progress=t_progress
                )
                sig_view = timestep.view(timestep.shape[:1] + (1,) * (modified_x.ndim - 1)).to(modified_x.dtype)
                # Inject coherent 1/f spatial waves while preserving total latent energy
                w_lat = float(w_s) * 0.16
                alpha_w = math.sqrt(max(0.25, 1.0 - w_lat * w_lat))
                modified_x = alpha_w * modified_x + w_lat * pink_wave * sig_view

                if isinstance(c, dict):
                    for cond_key in ("c_crossattn", "y", "txt"):
                        if cond_key in modified_c and isinstance(modified_c[cond_key], torch.Tensor):
                            modified_c[cond_key] = _apply_orthogonal_weirdness_to_cond(
                                modified_c[cond_key],
                                strength=w_s,
                                seed_offset=hf_noise_seed_offset,
                                t_progress=t_progress,
                            )

        modified_args = dict(args_dict)
        modified_args["input"] = modified_x
        modified_args["timestep"] = effective_timestep
        modified_args["c"] = modified_c

        if existing_wrapper is not None:
            denoised_eff = existing_wrapper(apply_model_fn, modified_args)
        else:
            denoised_eff = apply_model_fn(
                modified_args["input"],
                modified_args["timestep"],
                **modified_args["c"],
            )

        # V-Prediction & partial-denoise compensation:
        # 1. On V-Pred models (`use_vpred_safe`), reconstruct `denoised` using exact `c_skip(sigma_true)`
        #    and `c_out(sigma_true)` so lying-sigma never leaks raw Gaussian noise into x_0.
        # 2. On EPS partial-denoise tile passes (`is_partial`), compensate denoised back to true sigma.
        # 3. Subtract any raw un-denoised `hf_delta` residual baked into `denoised` via `c_skip` so
        #    only the UNet's learned detail response enters x_0, never raw FFT static.
        out_den = denoised_eff
        if isinstance(out_den, torch.Tensor):
            if abs(scale_factor - 1.0) > 1e-4:
                if use_vpred_safe:
                    out_den = _recalibrate_vpred_denoised(out_den, modified_x, timestep, effective_timestep)
                elif is_partial:
                    out_den = modified_x + (out_den - modified_x) / scale_factor

            if hf_delta is not None and not bool(transformer_options.get("_ur_hf_legacy_leak", False)):
                if is_x0_pred:
                    pass  # X0 / IMG_TO_IMG_FLOW predict x0 directly (c_skip == 0)
                elif is_v_pred or is_edm:
                    s_t = timestep.float().view(timestep.shape[:1] + (1,) * (out_den.ndim - 1))
                    sd2 = sigma_data * sigma_data
                    c_skip_t = (sd2 / (s_t * s_t + sd2)).to(dtype=out_den.dtype)
                    out_den = out_den - hf_delta * c_skip_t
                elif is_cosmos_rflow:
                    s_t = timestep.float().view(timestep.shape[:1] + (1,) * (out_den.ndim - 1)).clamp(min=0.0)
                    c_skip_t = (1.0 / (s_t + 1.0)).to(dtype=out_den.dtype)
                    out_den = out_den - hf_delta * c_skip_t
                else:
                    # EPS (c_skip = 1.0) and Flow-Matching CONST (c_skip = 1.0)
                    out_den = out_den - hf_delta

        return out_den

    detail_daemon_unet_wrapper._ur_is_detail_daemon_wrapper = True  # type: ignore[attr-defined]
    detail_daemon_unet_wrapper._ur_is_hires_polish = bool(is_hires_polish)  # type: ignore[attr-defined]
    detail_daemon_unet_wrapper._ur_prev_wrapper = existing_wrapper  # type: ignore[attr-defined]
    model.set_model_unet_function_wrapper(detail_daemon_unet_wrapper)
    return model


try:
    from ..nodes.smart_loader_node import register_unload_cleanup_callback as _register_dd_cleanup
except Exception:
    try:
        from nodes.smart_loader_node import register_unload_cleanup_callback as _register_dd_cleanup
    except Exception:
        _register_dd_cleanup = None

if _register_dd_cleanup is not None:
    _register_dd_cleanup(clear_detail_daemon_caches)
