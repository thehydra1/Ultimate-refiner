"""
Ultimate Refiner - Resolution Selector (`UltimateRefinerResolutionSelector`):
Clean aspect-ratio and resolution selector node providing standard SDXL 1MP (1024x1024)
buckets followed directly by matching 1536x1536 (1.5x / DiT) buckets, plus custom sizes,
dimension swap, upscale_factor pass-through, and SDXL / DiT empty latent output.
"""

from typing import Any, Dict, List, Tuple
import torch


RESOLUTION_PRESETS: List[Tuple[str, int, int]] = [
    # Standard SDXL 1MP (1024x1024) buckets
    ("1:1 square 1024x1024", 1024, 1024),
    ("3:4 portrait 896x1152", 896, 1152),
    ("5:8 portrait 832x1216", 832, 1216),
    ("9:16 portrait 768x1344", 768, 1344),
    ("9:21 portrait 640x1536", 640, 1536),
    ("4:3 landscape 1152x896", 1152, 896),
    ("3:2 landscape 1216x832", 1216, 832),
    ("16:9 landscape 1344x768", 1344, 768),
    ("21:9 landscape 1536x640", 1536, 640),
    # 1536x1536 (1.5x / DiT) buckets — exact 1.5x aspect ratios, 32px-aligned
    ("1:1 square 1536x1536", 1536, 1536),
    ("3:4 portrait 1344x1728", 1344, 1728),
    ("5:8 portrait 1248x1824", 1248, 1824),
    ("9:16 portrait 1152x2016", 1152, 2016),
    ("9:21 portrait 960x2304", 960, 2304),
    ("4:3 landscape 1728x1344", 1728, 1344),
    ("3:2 landscape 1824x1248", 1824, 1248),
    ("16:9 landscape 2016x1152", 2016, 1152),
    ("21:9 landscape 2304x960", 2304, 960),
]

RESOLUTION_MAP: Dict[str, Tuple[int, int]] = {name: (w, h) for name, w, h in RESOLUTION_PRESETS}
ASPECT_RATIO_LIST: List[str] = ["custom"] + [name for name, _, _ in RESOLUTION_PRESETS]

SWAP_MODES: List[str] = ["Off", "On"]

LATENT_TYPES: List[str] = [
    "SDXL / Standard (4ch, 8x)",
    "DiT 16ch (Anima / Flux / SD3, 8x)",
    "DiT 32ch / Flux2 (16x)",
    "Anima / Wan 2.1 / Qwen 16ch 5D",
    "Wan 2.2 48ch 16x 5D",
]


def _get_intermediate_device() -> torch.device:
    try:
        import comfy.model_management as mm  # type: ignore

        return mm.intermediate_device()
    except Exception:
        return torch.device("cpu")


class UltimateRefinerResolutionSelector:
    """
    Ultimate Refiner - Resolution Selector:
    Selects standard SDXL (1024x1024) or 1536x1536 (1.5x / DiT) resolution buckets or custom
    dimensions, with dimension swap, upscale_factor pass-through, and SDXL/DiT empty latent output.
    """

    CATEGORY = "Hydra's Refiner Nodes"
    ESSENTIALS_CATEGORY = "Hydra's Refiner Nodes"
    SEARCH_ALIASES = [
        "Ultimate Refiner",
        "Hydra Refiner",
        "Resolution Selector",
        "Aspect Ratio",
        "SDXL Aspect Ratio",
        "1536",
        "Empty Latent",
        "Canvas Size",
    ]
    RETURN_TYPES = ("INT", "INT", "FLOAT", "INT", "LATENT")
    RETURN_NAMES = ("width", "height", "upscale_factor", "batch_size", "empty_latent")
    FUNCTION = "select_resolution"
    DESCRIPTION = (
        "Selects standard SDXL 1MP (1024x1024) or 1536x1536 (1.5x / DiT) resolution buckets "
        "(or custom dimensions), outputs width, height, upscale_factor, batch_size, and a ready-to-use empty latent."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "width": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 64,
                        "max": 8192,
                        "step": 8,
                        "tooltip": "Custom width in pixels (used when aspect_ratio is set to 'custom').",
                    },
                ),
                "height": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 64,
                        "max": 8192,
                        "step": 8,
                        "tooltip": "Custom height in pixels (used when aspect_ratio is set to 'custom').",
                    },
                ),
                "aspect_ratio": (
                    ASPECT_RATIO_LIST,
                    {
                        "default": "1:1 square 1024x1024",
                        "tooltip": "Select an SDXL (1024x1024) bucket, a 1536x1536 (1.5x / DiT) bucket, or 'custom' to use width and height directly.",
                    },
                ),
                "swap_dimensions": (
                    SWAP_MODES,
                    {
                        "default": "Off",
                        "tooltip": "Swap output width and height (quickly flip between portrait and landscape).",
                    },
                ),
                "upscale_factor": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.25,
                        "max": 4.0,
                        "step": 0.05,
                        "tooltip": "Pass-through upscale multiplier output for wiring directly into Highres Fix or upscaler nodes (does not alter the base empty_latent resolution).",
                    },
                ),
                "batch_size": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 64,
                        "step": 1,
                        "tooltip": "Number of empty latent images in the batch.",
                    },
                ),
                "latent_type": (
                    LATENT_TYPES,
                    {
                        "default": LATENT_TYPES[0],
                        "tooltip": "Empty latent channel, spatial alignment, and 4D/5D format: SDXL (4ch 8x), DiT 16ch (8x, 16px-aligned), DiT 32ch / Flux2 (16x, 32px-aligned), Anima / Wan 2.1 / Qwen 16ch 5D (8x, 16px-aligned), or Wan 2.2 48ch 16x 5D (32px-aligned).",
                    },
                ),
            }
        }

    def select_resolution(
        self,
        width: int = 1024,
        height: int = 1024,
        aspect_ratio: str = "1:1 square 1024x1024",
        swap_dimensions: str = "Off",
        upscale_factor: float = 1.0,
        batch_size: int = 1,
        latent_type: str = LATENT_TYPES[0],
    ) -> Tuple[int, int, float, int, Dict[str, torch.Tensor]]:
        if aspect_ratio in RESOLUTION_MAP:
            w, h = RESOLUTION_MAP[aspect_ratio]
        else:
            w, h = int(width), int(height)

        if str(swap_dimensions).strip().lower() == "on":
            w, h = h, w

        lt = str(latent_type or "").strip()
        lt_low = lt.lower()
        is_5d = "5d" in lt_low
        if "48ch" in lt_low:
            channels = 48
            downscale = 16
            align = 32
            is_5d = True
        elif "32ch" in lt_low or "16x" in lt_low:
            channels = 32
            downscale = 16
            align = 32
        elif "16ch" in lt_low:
            channels = 16
            downscale = 8
            align = 16
        else:
            channels = 4
            downscale = 8
            align = 8

        w = max(align, (int(w) // align) * align)
        h = max(align, (int(h) // align) * align)
        b = max(1, int(batch_size))

        lat_shape = (
            [b, channels, 1, h // downscale, w // downscale]
            if is_5d
            else [b, channels, h // downscale, w // downscale]
        )
        latent = torch.zeros(lat_shape, device=_get_intermediate_device())
        return (w, h, float(upscale_factor), b, {"samples": latent})
