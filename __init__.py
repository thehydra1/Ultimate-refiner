"""
Hydra's Refiner Nodes (`Ultimate Refiner`)
Unified 18-Node Model Steering, Whole-Canvas Hybrid Highres Fix, Interactive Regional Prompter Studio,
SAM3 Smart Detailer, Smart Loader, LoRA Stacker, GPU Color & Lighting, and XY Benchmark Suite for SDXL
(EPS & V-Prediction + ZSNR) and Flow-Matching DiT models (Krea 2 RAW / Turbo, Flux 1 / Flux 2,
Qwen-Image, Anima, Lumina 2, SD3.5, Wan).
"""

import os

try:
    from .core.template_routes import register_workflow_template_routes
    from .core.autocomplete_routes import register_autocomplete_routes
    from .nodes.mega_enhancer_node import (
        SDXLMegaEnhancerSimple,
        SDXLMegaEnhancerAdvanced,
        DiTMegaEnhancerSimple,
        DiTMegaEnhancerAdvanced,
    )
    from .nodes.xy_benchmark_node import (
        UltimateRefinerXYGrid,
        UltimateRefinerXYSource,
        UltimateRefinerXYCollector,
    )
    from .nodes.color_enhancer_node import (
        UltimateRefinerColorSimple,
        UltimateRefinerColorAdvanced,
    )
    from .nodes.hybrid_hires_node import (
        UltimateRefinerHybridHiresFix,
        UltimateRefinerDiTHybridHiresFix,
    )
    from .nodes.regional_prompter_node import (
        UltimateRefinerRegionalPrompter,
        UltimateRefinerDiTRegionalPrompter,
        UltimateRefinerRegionalBinder,
    )
    from .nodes.resolution_selector_node import (
        UltimateRefinerResolutionSelector,
    )
    from .nodes.lora_stacker_node import (
        UltimateRefinerLoraStacker,
    )
    from .nodes.smart_loader_node import (
        UltimateRefinerSmartLoader,
    )
    from .nodes.smart_detailer_node import (
        UltimateRefinerSmartDetailer,
    )
    from .nodes.moss_prompt_enhancer_node import (
        UltimateRefinerMossPromptEnhancer,
    )
    from .nodes.kromoss_artist_node import (
        UltimateRefinerKromossArtistEmbeddings,
    )
except ImportError:
    from core.template_routes import register_workflow_template_routes
    from core.autocomplete_routes import register_autocomplete_routes
    from nodes.mega_enhancer_node import (
        SDXLMegaEnhancerSimple,
        SDXLMegaEnhancerAdvanced,
        DiTMegaEnhancerSimple,
        DiTMegaEnhancerAdvanced,
    )
    from nodes.xy_benchmark_node import (
        UltimateRefinerXYGrid,
        UltimateRefinerXYSource,
        UltimateRefinerXYCollector,
    )
    from nodes.color_enhancer_node import (
        UltimateRefinerColorSimple,
        UltimateRefinerColorAdvanced,
    )
    from nodes.hybrid_hires_node import (
        UltimateRefinerHybridHiresFix,
        UltimateRefinerDiTHybridHiresFix,
    )
    from nodes.regional_prompter_node import (
        UltimateRefinerRegionalPrompter,
        UltimateRefinerDiTRegionalPrompter,
        UltimateRefinerRegionalBinder,
    )
    from nodes.resolution_selector_node import (
        UltimateRefinerResolutionSelector,
    )
    from nodes.lora_stacker_node import (
        UltimateRefinerLoraStacker,
    )
    from nodes.smart_loader_node import (
        UltimateRefinerSmartLoader,
    )
    from nodes.smart_detailer_node import (
        UltimateRefinerSmartDetailer,
    )
    from nodes.moss_prompt_enhancer_node import (
        UltimateRefinerMossPromptEnhancer,
    )
    from nodes.kromoss_artist_node import (
        UltimateRefinerKromossArtistEmbeddings,
    )

NODE_CLASS_MAPPINGS = {
    "SDXLMegaEnhancerSimple": SDXLMegaEnhancerSimple,
    "SDXLMegaEnhancerAdvanced": SDXLMegaEnhancerAdvanced,
    "DiTMegaEnhancerSimple": DiTMegaEnhancerSimple,
    "DiTMegaEnhancerAdvanced": DiTMegaEnhancerAdvanced,
    "UltimateRefinerXYGrid": UltimateRefinerXYGrid,
    "UltimateRefinerXYSource": UltimateRefinerXYSource,
    "UltimateRefinerXYCollector": UltimateRefinerXYCollector,
    "UltimateRefinerColorSimple": UltimateRefinerColorSimple,
    "UltimateRefinerColorAdvanced": UltimateRefinerColorAdvanced,
    "UltimateRefinerHybridHiresFix": UltimateRefinerHybridHiresFix,
    "UltimateRefinerDiTHybridHiresFix": UltimateRefinerDiTHybridHiresFix,
    "UltimateRefinerRegionalPrompter": UltimateRefinerRegionalPrompter,
    "UltimateRefinerDiTRegionalPrompter": UltimateRefinerDiTRegionalPrompter,
    "UltimateRefinerRegionalBinder": UltimateRefinerRegionalBinder,
    "UltimateRefinerResolutionSelector": UltimateRefinerResolutionSelector,
    "UltimateRefinerLoraStacker": UltimateRefinerLoraStacker,
    "UltimateRefinerSmartLoader": UltimateRefinerSmartLoader,
    "UltimateRefinerSmartDetailer": UltimateRefinerSmartDetailer,
    "UltimateRefinerMossPromptEnhancer": UltimateRefinerMossPromptEnhancer,
    "UltimateRefinerKromossArtistEmbeddings": UltimateRefinerKromossArtistEmbeddings,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SDXLMegaEnhancerSimple": "Ultimate Refiner - SDXL (Simple)",
    "SDXLMegaEnhancerAdvanced": "Ultimate Refiner - SDXL (Advanced)",
    "DiTMegaEnhancerSimple": "Ultimate Refiner - DiT (Simple)",
    "DiTMegaEnhancerAdvanced": "Ultimate Refiner - DiT (Advanced)",
    "UltimateRefinerXYGrid": "Ultimate Refiner - XY Grid Benchmark",
    "UltimateRefinerXYSource": "Ultimate Refiner - XY Pipeline Source",
    "UltimateRefinerXYCollector": "Ultimate Refiner - XY Grid Collector",
    "UltimateRefinerColorSimple": "Ultimate Refiner - Color & Lighting (Simple)",
    "UltimateRefinerColorAdvanced": "Ultimate Refiner - Color & Lighting (Advanced)",
    "UltimateRefinerHybridHiresFix": "Ultimate Refiner - Highres Fix (Hybrid)",
    "UltimateRefinerDiTHybridHiresFix": "Ultimate Refiner - DiT Highres Fix (Hybrid)",
    "UltimateRefinerRegionalPrompter": "Ultimate Refiner - Regional Prompter (Studio)",
    "UltimateRefinerDiTRegionalPrompter": "Ultimate Refiner - DiT Regional Prompter (Studio)",
    "UltimateRefinerRegionalBinder": "Ultimate Refiner - Regional Binder (LoRA / Mask)",
    "UltimateRefinerResolutionSelector": "Ultimate Refiner - Resolution Selector",
    "UltimateRefinerLoraStacker": "Ultimate Refiner - LoRA Stacker",
    "UltimateRefinerSmartLoader": "Ultimate Refiner - Smart Loader",
    "UltimateRefinerSmartDetailer": "Ultimate Refiner - Smart Detailer (SAM3)",
    "UltimateRefinerMossPromptEnhancer": "Ultimate Refiner - MOSS Prompt & Layout Enhancer",
    "UltimateRefinerKromossArtistEmbeddings": "Ultimate Refiner - Kromoss Artist Embeddings",
}

WEB_DIRECTORY = "./web"

_PACK_ROOT = os.path.dirname(os.path.abspath(__file__))
register_workflow_template_routes(_PACK_ROOT)
register_autocomplete_routes(_PACK_ROOT)

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
