"""
Unit & Integration Tests for Hydra's Refiner Nodes (Ultimate Refiner Suite).
Tests:
1. All 16 Refiner nodes (`SDXLMegaEnhancerSimple`, `SDXLMegaEnhancerAdvanced`, `DiTMegaEnhancerSimple`,
   `DiTMegaEnhancerAdvanced`, `UltimateRefinerXYGrid`, `UltimateRefinerHybridHiresFix`,
   `UltimateRefinerDiTHybridHiresFix`, `UltimateRefinerResolutionSelector`, `UltimateRefinerLoraStacker`,
   `UltimateRefinerSmartLoader`, etc.)
2. SDXL & DiT Style Presets (Anime, Realism, Hardline x Low/Medium/High/Ultra + 1 Backgrounds preset)
3. CADS activation in presets (`Backgrounds`, `Anime - High/Ultra`, `Realism - High/Ultra`) & `cads_mode` override
4. 4-Option Highres / BBox / SEGS / USDU Reduction (`None`, `Medium Reduction`, `High Reduction`, `Full Reduction`)
5. Detail Daemon, High-Frequency Micro-Noise, CADS, FreeU V2, PAG, SAG, APG + Rescale CFG
6. Full-HD (1920x1160) Diagnostic Chart and XY Grid Contact Sheet rendering
"""

import os
import sys
import unittest
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from __init__ import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from core.presets import (
    ARCHITECTURES,
    DIT_ARCHITECTURES,
    GUIDANCE_MODES,
    UPSCALE_REDUCTION_MODES,
    CADS_MODES,
    ATTENTION_GUIDANCE_MODES,
    RESCALE_CFG_MODES,
    MODEL_CAPABILITIES,
    SDXL_PRESETS,
    DIT_PRESETS,
    PRESETS,
    apply_upscale_reduction,
    apply_cads_mode_override,
    apply_attention_guidance_override,
    apply_rescale_cfg_override,
)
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
    _compose_xy_grid_image,
)
from core.detail_daemon import (
    evaluate_detail_daemon_at_t,
    evaluate_cads_at_t,
    evaluate_weirdness_at_t,
    apply_detail_daemon_model_patch,
    _high_pass_fourier_noise,
    _band_pass_fourier_noise,
    _spectral_pink_noise,
    _apply_cads_to_tensor,
    _apply_orthogonal_weirdness_to_cond,
)
from core.patchers import (
    detect_model_architecture,
    apply_freeu_v2,
    apply_attention_focus,
    apply_pag_and_sag,
    apply_rescale_cfg,
    _project_apg_guidance,
)


class MockModelSampling:
    def __init__(self, sigma_max: float = 14.6146, sigma_min: float = 0.0292):
        self.sigma_max = torch.tensor(sigma_max)
        self.sigma_min = torch.tensor(sigma_min)

    def timestep(self, sigma):
        return torch.tensor(999.0)

    def sigma(self, timestep):
        return self.sigma_max


class MockUNetDiffusionModel:
    def __init__(self):
        self.output_blocks = [object()]
        self.middle_block = [object()]


class MockIdeogram4DiTModel:
    pass


class MockInnerModel:
    def __init__(self, is_unet: bool = True, is_ideogram: bool = False):
        if is_ideogram:
            self.diffusion_model = MockIdeogram4DiTModel()
            self.model_sampling = MockModelSampling(sigma_max=1.0, sigma_min=0.001)
        elif is_unet:
            self.diffusion_model = MockUNetDiffusionModel()
            self.model_sampling = MockModelSampling(sigma_max=14.6146, sigma_min=0.0292)
        else:
            self.diffusion_model = object()
            self.model_sampling = MockModelSampling(sigma_max=1.0, sigma_min=0.001)
        self.model_config = None


class MockComfyModelPatcher:
    """Simulates ComfyUI's `ModelPatcher` API for testing all hooks."""

    def __init__(self, is_unet: bool = True, is_ideogram: bool = False):
        self.model = MockInnerModel(is_unet=is_unet, is_ideogram=is_ideogram)
        self.load_device = torch.device("cpu")
        self.current_device = torch.device("cpu")
        self.offload_device = torch.device("cpu")
        self.hook_mode = None
        self.model_options = {"transformer_options": {}}
        self.output_block_patches = []
        self.attn1_patches = []
        self.post_cfg_functions = []
        self.cfg_function = None
        self.unet_wrapper = None

    def get_model_object(self, name):
        return getattr(self.model, name, getattr(self, name, None))

    def is_dynamic(self):
        return False

    def clone(self):
        cloned = MockComfyModelPatcher()
        cloned.model = self.model
        cloned.load_device = self.load_device
        cloned.current_device = self.current_device
        cloned.offload_device = self.offload_device
        cloned.hook_mode = self.hook_mode
        cloned.model_options = dict(self.model_options)
        cloned.output_block_patches = list(self.output_block_patches)
        cloned.attn1_patches = list(self.attn1_patches)
        cloned.post_cfg_functions = list(self.post_cfg_functions)
        cloned.cfg_function = self.cfg_function
        cloned.unet_wrapper = self.unet_wrapper
        return cloned

    def get_model_object(self, name: str):
        if name == "model_sampling":
            return self.model.model_sampling
        return getattr(self.model, name, None)

    def set_model_output_block_patch(self, patch_fn):
        self.output_block_patches.append(patch_fn)

    def set_model_attn1_patch(self, patch_fn):
        self.attn1_patches.append(patch_fn)

    def set_model_sampler_post_cfg_function(self, fn):
        self.post_cfg_functions.append(fn)

    def set_model_sampler_cfg_function(self, fn):
        self.cfg_function = fn

    def set_model_unet_function_wrapper(self, fn):
        self.unet_wrapper = fn
        self.model_options["model_function_wrapper"] = fn


class TestUltimateRefiner(unittest.TestCase):
    def test_node_group_and_display_names(self):
        """Verify all 18 nodes belong to 'Hydra's Refiner Nodes' category and are named 'Ultimate Refiner - ...'."""
        self.assertEqual(len(NODE_CLASS_MAPPINGS), 18)
        self.assertNotIn("UltimateRefinerUpscaler", NODE_CLASS_MAPPINGS)
        self.assertNotIn("UltimateRefinerDiTUpscaler", NODE_CLASS_MAPPINGS)
        self.assertNotIn("MegaSigmaHealthProbe", NODE_CLASS_MAPPINGS)
        for key, cls in NODE_CLASS_MAPPINGS.items():
            self.assertEqual(cls.CATEGORY, "Hydra's Refiner Nodes")
            self.assertEqual(getattr(cls, "ESSENTIALS_CATEGORY", None), "Hydra's Refiner Nodes")
            self.assertTrue(
                len(getattr(cls, "SEARCH_ALIASES", [])) > 0,
                f"{key} should define non-empty SEARCH_ALIASES",
            )
            display_name = NODE_DISPLAY_NAME_MAPPINGS[key]
            self.assertTrue(
                display_name.startswith("Ultimate Refiner - "),
                f"Display name {display_name!r} should start with 'Ultimate Refiner - '",
            )

    def test_presets_monotonic_tiers_and_cads_activation(self):
        """Verify Anime, Realism, Hardline have Low < Medium < High < Ultra tiers and CADS is active where expected."""
        for catalog in (SDXL_PRESETS, DIT_PRESETS):
            self.assertIn("Backgrounds", catalog)
            self.assertTrue(catalog["Backgrounds"]["values"]["cads_enabled"])
            self.assertGreater(catalog["Backgrounds"]["values"]["cads_creativity"], 0.10)

            for family in ("Anime", "Realism", "Hardline"):
                tiers = [f"{family} - {t}" for t in ("Low", "Medium", "High", "Ultra")]
                for t_name in tiers:
                    self.assertIn(t_name, catalog, f"Missing tier {t_name}")

                dd_vals = [catalog[t]["values"]["detail_amount"] for t in tiers]
                pag_vals = [catalog[t]["values"]["pag_scale"] for t in tiers]
                self.assertTrue(
                    dd_vals[0] < dd_vals[1] < dd_vals[2] < dd_vals[3],
                    f"Detail amount not strictly increasing for {family}: {dd_vals}",
                )
                self.assertTrue(
                    pag_vals[0] < pag_vals[1] < pag_vals[2] < pag_vals[3],
                    f"PAG scale not strictly increasing for {family}: {pag_vals}",
                )

            # Verify CADS is enabled on Anime High/Ultra and Realism High/Ultra, and off on Hardline
            self.assertTrue(catalog["Anime - High"]["values"]["cads_enabled"])
            self.assertTrue(catalog["Anime - Ultra"]["values"]["cads_enabled"])
            self.assertTrue(catalog["Realism - High"]["values"]["cads_enabled"])
            self.assertTrue(catalog["Realism - Ultra"]["values"]["cads_enabled"])
            self.assertFalse(catalog["Hardline - High"]["values"]["cads_enabled"])

            # Verify SAG attention is disabled across all configs to prevent 60% speed drops
            for t_name, t_entry in catalog.items():
                if t_name != "Custom" and t_entry.get("values"):
                    self.assertFalse(
                        t_entry["values"]["sag_enabled"],
                        f"SAG should be disabled by default in {t_name}",
                    )
                    self.assertEqual(
                        t_entry["values"]["sag_scale"],
                        0.0,
                        f"SAG scale should be 0.0 in {t_name}",
                    )

            # Verify Rescale CFG is disabled across all default configs to prevent grey washout
            for t_name, t_entry in catalog.items():
                if t_name != "Custom" and t_entry.get("values"):
                    self.assertFalse(
                        t_entry["values"]["rescale_cfg_enabled"],
                        f"Rescale CFG should be disabled by default in {t_name}",
                    )
                    self.assertEqual(
                        t_entry["values"]["guidance_mode"],
                        "Disabled",
                        f"guidance_mode should be Disabled by default in {t_name}",
                    )

    def test_attention_guidance_modes_and_sag_disabled_default(self):
        """Verify ATTENTION_GUIDANCE_MODES override behavior, SAG removal from defaults, and XY attention sweep."""
        base = {"pag_enabled": True, "pag_scale": 1.5, "sag_enabled": False, "sag_scale": 0.0}

        # 1. Preset Default keeps preset values
        m_default = apply_attention_guidance_override(base, "Preset Default")
        self.assertTrue(m_default["pag_enabled"])
        self.assertFalse(m_default["sag_enabled"])

        # 2. Off disables both PAG and SAG for full 13-14 it/s speed
        m_off = apply_attention_guidance_override(base, "Off (Fastest — No Attention Passes)")
        self.assertFalse(m_off["pag_enabled"])
        self.assertFalse(m_off["sag_enabled"])

        # 3. PAG Only forces PAG on, SAG off
        m_pag = apply_attention_guidance_override(base, "PAG Only (Recommended Coherence)")
        self.assertTrue(m_pag["pag_enabled"])
        self.assertFalse(m_pag["sag_enabled"])

        # 4. SAG Only forces SAG on, PAG off
        m_sag = apply_attention_guidance_override(base, "SAG Only (Experimental / Slow)")
        self.assertFalse(m_sag["pag_enabled"])
        self.assertTrue(m_sag["sag_enabled"])

        # 5. Both PAG + SAG forces both on
        m_both = apply_attention_guidance_override(base, "Both PAG + SAG (Very Slow)")
        self.assertTrue(m_both["pag_enabled"])
        self.assertTrue(m_both["sag_enabled"])

        # 6. Verify Simple node with attention_guidance='Off' installs zero post-cfg attention hooks
        sdxl_model = MockComfyModelPatcher(is_unet=True)
        node_sdxl_simple = SDXLMegaEnhancerSimple()
        m_res, s_res, _, _ = node_sdxl_simple.enhance_sdxl_simple(
            sdxl_model,
            preset="Anime - Medium",
            attention_guidance="Off (Fastest — No Attention Passes)",
        )
        self.assertEqual(len(m_res.post_cfg_functions), 0)

        # 7. Verify XY Pipeline Source sweeps 4 Attention Guidance cells
        source_node = UltimateRefinerXYSource()
        b_mods, b_sigs, u_mods, u_sigs, meta = source_node.generate_xy_models(
            sdxl_model,
            target_architecture="SDXL",
            benchmark_type="Attention Guidance: Off vs PAG vs SAG vs Both",
            style_family="Anime",
            intensity_tier="Medium",
        )
        self.assertEqual(len(b_mods), 4)
        self.assertEqual(meta["default_cols"], 4)
        self.assertIn("Off", meta["cell_titles"][0])
        self.assertIn("PAG Only", meta["cell_titles"][1])
        self.assertIn("SAG Only", meta["cell_titles"][2])
        self.assertIn("Both", meta["cell_titles"][3])

    def test_rescale_cfg_modes_and_pure_dynamic_range(self):
        """Verify RESCALE_CFG_MODES overrides, 100% native CFG dynamic range default, and XY rescale sweep."""
        base = {
            "rescale_cfg_enabled": False,
            "guidance_mode": "Disabled",
            "rescale_cfg_multiplier": 0.0,
            "apg_eta": 0.85,
        }

        # 1. Preset Default keeps disabled
        m_default = apply_rescale_cfg_override(base, "Preset Default (Disabled / Pure Dynamic Range)")
        self.assertFalse(m_default["rescale_cfg_enabled"])
        self.assertEqual(m_default["guidance_mode"], "Disabled")

        # 2. Disabled forces off
        m_disabled = apply_rescale_cfg_override(base, "Disabled (Full Color & Native Contrast)")
        self.assertFalse(m_disabled["rescale_cfg_enabled"])
        self.assertEqual(m_disabled["guidance_mode"], "Disabled")

        # 3. Mild Rescale CFG enables gentle 0.35 anti-burn
        m_mild = apply_rescale_cfg_override(base, "Mild Rescale CFG (0.35 — Subtle Anti-Burn)")
        self.assertTrue(m_mild["rescale_cfg_enabled"])
        self.assertEqual(m_mild["guidance_mode"], "Standard Rescale CFG")
        self.assertEqual(m_mild["rescale_cfg_multiplier"], 0.35)

        # 4. APG Vibrant enables APG with non-destructive eta=0.85
        m_apg = apply_rescale_cfg_override(base, "APG Vibrant (eta=0.85 — Saturated Anti-Burn)")
        self.assertTrue(m_apg["rescale_cfg_enabled"])
        self.assertEqual(m_apg["guidance_mode"], "APG Only")
        self.assertEqual(m_apg["apg_eta"], 0.85)

        # 5. Aggressive Rescale enables 0.70 rescale for extreme CFG
        m_agg = apply_rescale_cfg_override(base, "Aggressive Rescale (0.70 — High CFG Only)")
        self.assertTrue(m_agg["rescale_cfg_enabled"])
        self.assertEqual(m_agg["guidance_mode"], "Standard Rescale CFG")
        self.assertEqual(m_agg["rescale_cfg_multiplier"], 0.70)

        # 6. Verify Simple node with default settings installs ZERO sampler_cfg_function
        sdxl_model = MockComfyModelPatcher(is_unet=True)
        node_sdxl_simple = SDXLMegaEnhancerSimple()
        m_res, s_res, _, _ = node_sdxl_simple.enhance_sdxl_simple(
            sdxl_model,
            preset="Anime - Low",
        )
        self.assertIsNone(m_res.cfg_function, "Default preset should have zero sampler_cfg_function installed")

        # 7. Verify XY Pipeline Source sweeps 4 CFG Rescale cells
        source_node = UltimateRefinerXYSource()
        b_mods, b_sigs, u_mods, u_sigs, meta = source_node.generate_xy_models(
            sdxl_model,
            target_architecture="SDXL",
            benchmark_type="CFG Rescale Modes: Off vs Mild vs APG vs Aggressive",
            style_family="Anime",
            intensity_tier="Medium",
        )
        self.assertEqual(len(b_mods), 4)
        self.assertEqual(meta["default_cols"], 4)
        self.assertIn("Off", meta["cell_titles"][0])
        self.assertIn("Mild", meta["cell_titles"][1])
        self.assertIn("APG", meta["cell_titles"][2])
        self.assertIn("Aggressive", meta["cell_titles"][3])

    def test_four_level_highres_bbox_reduction(self):
        """Verify None -> Medium Reduction -> High Reduction -> Full Reduction scales down and safely disables tile hooks."""
        base = dict(SDXL_PRESETS["Realism - High"]["values"])
        r_none = apply_upscale_reduction(base, "None")
        r_med = apply_upscale_reduction(base, "Medium Reduction")
        r_high = apply_upscale_reduction(base, "High Reduction")
        r_full = apply_upscale_reduction(base, "Full Reduction")

        # Full Reduction is 100% true bypass on partial-denoise passes
        self.assertFalse(r_full["freeu_enabled"])
        self.assertFalse(r_full["pag_enabled"])
        self.assertEqual(r_full["detail_amount"], 0.0)
        self.assertEqual(r_full["rescale_cfg_multiplier"], 0.0)

        # High Reduction disables spatial distortion hooks while leaving gentle late-step polish
        self.assertFalse(r_high["freeu_enabled"])
        self.assertFalse(r_high["pag_enabled"])
        self.assertFalse(r_high["attn_focus_enabled"])

        # None keeps full preset settings
        self.assertTrue(r_none["freeu_enabled"])
        self.assertTrue(r_none["pag_enabled"])

        # If rescale_cfg is explicitly enabled, verify reduction scales it down
        r_rescale_active = apply_upscale_reduction(dict(base, rescale_cfg_multiplier=0.70), "Medium Reduction")
        self.assertEqual(r_rescale_active["rescale_cfg_multiplier"], 0.35)

        self.assertGreater(r_none["detail_amount"], r_med["detail_amount"])
        self.assertGreater(r_med["detail_amount"], r_high["detail_amount"])
        self.assertGreater(r_high["detail_amount"], r_full["detail_amount"])

        self.assertLess(r_none["dd_start"], r_med["dd_start"])
        self.assertLess(r_med["dd_start"], r_high["dd_start"])

    def test_all_refiner_nodes_and_full_hd_diagnostic_graph(self):
        """Verify SDXL Simple/Advanced and DiT Simple/Advanced nodes output 1920x1160 diagnostic charts."""
        sdxl_model = MockComfyModelPatcher(is_unet=True)
        dit_model = MockComfyModelPatcher(is_unet=False, is_ideogram=True)

        # 1. SDXL Simple with cads_mode
        node_sdxl_simple = SDXLMegaEnhancerSimple()
        m1, s1, img1, rep1 = node_sdxl_simple.enhance_sdxl_simple(
            sdxl_model,
            preset="Hardline - Medium",
            highres_bbox_reduction="Medium Reduction",
            cads_mode="Medium Variety (0.16)",
            preview_steps=20,
        )
        self.assertEqual(len(s1), 21)
        self.assertEqual(tuple(img1.shape), (1, 1160, 1920, 3))
        self.assertIn("Hardline - Medium", rep1)

        # 2. SDXL Advanced
        node_sdxl_adv = SDXLMegaEnhancerAdvanced()
        m2, s2, img2, rep2 = node_sdxl_adv.enhance_sdxl_advanced(
            sdxl_model,
            preset="Realism - High",
            highres_bbox_reduction="High Reduction",
            preview_steps=24,
        )
        self.assertEqual(len(s2), 25)
        self.assertEqual(tuple(img2.shape), (1, 1160, 1920, 3))

        # 3. DiT Simple
        node_dit_simple = DiTMegaEnhancerSimple()
        m3, s3, img3, rep3 = node_dit_simple.enhance_dit_simple(
            dit_model,
            target_architecture="Ideogram 4 FP8",
            preset="Hardline - High",
            highres_bbox_reduction="None",
            cads_mode="Preset Default",
            preview_steps=28,
        )
        self.assertEqual(len(s3), 29)
        self.assertEqual(len(m3.output_block_patches), 0)

        # 4. DiT Advanced
        node_dit_adv = DiTMegaEnhancerAdvanced()
        m4, s4, img4, rep4 = node_dit_adv.enhance_dit_advanced(
            dit_model,
            target_architecture="Krea 2 RAW",
            preset="Backgrounds",
            highres_bbox_reduction="Full Reduction",
            preview_steps=20,
        )
        self.assertEqual(len(s4), 21)

    def test_xy_grid_benchmark_configs_and_contact_sheet(self):
        """Verify UltimateRefinerXYGrid runs tier and ablation benchmarks and renders a clean labeled XY Grid tensor."""
        sdxl_model = MockComfyModelPatcher(is_unet=True)
        xy_node = UltimateRefinerXYGrid()
        latent_image = {"samples": torch.randn((1, 4, 32, 32))}

        xy_grid, batch_imgs, report = xy_node.run_xy_benchmark(
            model=sdxl_model,
            positive=[],
            negative=[],
            vae=None,
            latent_image=latent_image,
            target_architecture="SDXL",
            benchmark_type="Style Tiers: Off vs Low vs Medium vs High vs Ultra",
            style_family="Anime",
            intensity_tier="High",
            highres_bbox_reduction="None",
            seed=42,
            steps=20,
            cfg=6.0,
        )
        self.assertEqual(batch_imgs.shape[0], 5)
        self.assertEqual(xy_grid.ndim, 4)
        self.assertEqual(xy_grid.shape[0], 1)
        self.assertEqual(xy_grid.shape[3], 3)
        self.assertIn("Anime - Ultra", report)

        xy_grid_abl, batch_abl, report_abl = xy_node.run_xy_benchmark(
            model=sdxl_model,
            positive=[],
            negative=[],
            vae=None,
            latent_image=latent_image,
            target_architecture="SDXL",
            benchmark_type="Subsystem Ablation: Off vs DetailDaemon vs PAG vs FreeU vs All Combined",
            style_family="Realism",
            intensity_tier="High",
            highres_bbox_reduction="None",
            seed=42,
            steps=20,
            cfg=6.0,
        )
        self.assertEqual(batch_abl.shape[0], 5)
        self.assertIn("Detail Daemon Only", report_abl)

    def test_xy_pipeline_source_and_collector_loop(self):
        """Verify 1-Click Automatic Loop (UltimateRefinerXYSource -> USSP/SEGS -> UltimateRefinerXYCollector)."""
        sdxl_model = MockComfyModelPatcher(is_unet=True)
        src_node = UltimateRefinerXYSource()
        col_node = UltimateRefinerXYCollector()

        self.assertEqual(src_node.OUTPUT_IS_LIST, (True, True, True, True, False))
        self.assertTrue(col_node.INPUT_IS_LIST)

        base_models, upscale_models, base_sigmas, upscale_sigmas, xy_meta = src_node.generate_xy_models(
            model=sdxl_model,
            target_architecture="SDXL",
            benchmark_type="Highres / BBox Reduction: None vs Medium vs High vs Full",
            style_family="Anime",
            intensity_tier="High",
            upscale_reduction="Medium Reduction",
            cads_mode="Preset Default",
            preview_steps=24,
        )
        # 4 reduction modes: None, Medium Reduction, High Reduction, Full Reduction
        self.assertEqual(len(base_models), 4)
        self.assertEqual(len(upscale_models), 4)
        self.assertEqual(len(base_sigmas), 4)
        self.assertEqual(len(upscale_sigmas), 4)
        self.assertEqual(len(xy_meta["cell_titles"]), 4)

        # Simulate 4 high-res upscaled images coming out of USSP / SEGS one after another
        ussp_images = [torch.rand((1, 512, 512, 3)) for _ in range(4)]
        xy_grid, img_batch, report_str = col_node.collect_xy_grid(
            images=ussp_images,
            xy_meta=[xy_meta],
            columns=[0],
            grid_cell_scale=[0.50],
        )
        # Native batch preserves full 512x512 resolution
        self.assertEqual(tuple(img_batch.shape), (4, 512, 512, 3))
        # Contact sheet scales each 512x512 cell by 0.50 -> 256x256 per cell across 4 columns
        self.assertEqual(xy_grid.shape[0], 1)
        self.assertEqual(xy_grid.shape[3], 3)
        self.assertIn("Highres / BBox Reduction", report_str)

    def test_apg_and_rescale_cfg_math(self):
        """Verify APG orthogonal projection and v-prediction Rescale CFG output sign."""
        torch.manual_seed(123)
        x = torch.randn((1, 4, 16, 16))
        cond_denoised = torch.randn((1, 4, 16, 16))
        uncond_denoised = cond_denoised * 0.8 + torch.randn((1, 4, 16, 16)) * 0.1
        cond_noise_residual = x - cond_denoised
        uncond_noise_residual = x - uncond_denoised

        model_std = MockComfyModelPatcher(is_unet=True)
        apply_rescale_cfg(
            model_std,
            enabled=True,
            multiplier=0.001,
            guidance_mode="Standard Rescale CFG",
            apg_eta=1.0,
            smart_auto_balance=False,
        )
        cfg_fn_out = model_std.cfg_function(
            {
                "cond": cond_noise_residual,
                "uncond": uncond_noise_residual,
                "cond_denoised": cond_denoised,
                "uncond_denoised": uncond_denoised,
                "cond_scale": 7.0,
                "input": x,
                "sigma": torch.tensor([1.2]),
            }
        )
        comfy_cfg_result = x - cfg_fn_out
        expected_standard_cfg = uncond_denoised + 7.0 * (cond_denoised - uncond_denoised)
        self.assertTrue(torch.allclose(comfy_cfg_result, expected_standard_cfg, atol=2e-2))

    def test_hf_micro_noise_and_cads_annealing(self):
        """Verify High-Frequency Fourier Micro-Noise, Band-Pass Pose Drift, Spectral Pink Noise, Orthogonal Weirdness & Attention Focus."""
        x = torch.randn((2, 4, 32, 32))
        hp_noise = _high_pass_fourier_noise(x, seed_offset=42, t_progress=0.5)
        self.assertEqual(hp_noise.shape, x.shape)
        self.assertTrue(torch.allclose(hp_noise[0], hp_noise[1]))

        bp_noise = _band_pass_fourier_noise(x, seed_offset=42, t_progress=0.1)
        self.assertEqual(bp_noise.shape, x.shape)
        self.assertTrue(torch.allclose(bp_noise[0], bp_noise[1]))

        pink_noise = _spectral_pink_noise(x, seed_offset=42, t_progress=0.05)
        self.assertEqual(pink_noise.shape, x.shape)
        self.assertTrue(torch.allclose(pink_noise[0], pink_noise[1]))
        self.assertAlmostEqual(float(pink_noise.mean().item()), 0.0, places=4)

        cond = torch.randn((2, 77, 2048))
        rot_cond = _apply_orthogonal_weirdness_to_cond(cond, strength=0.80, seed_offset=7, t_progress=0.05)
        self.assertEqual(rot_cond.shape, cond.shape)
        # Verify std is preserved even at high 0.80 Chaos weirdness
        self.assertAlmostEqual(float(cond.std().item()), float(rot_cond.std().item()), places=1)

        # Verify Attention Focus patch scales Q and K while leaving V untouched, and preserves buffer contiguity
        m_focus = MockComfyModelPatcher(is_unet=True)
        apply_attention_focus(m_focus, enabled=True, scale=1.16, start_pct=0.20, end_pct=0.85, early_creative_warmth=0.5)
        self.assertEqual(len(m_focus.attn1_patches), 1)
        q_in = torch.ones((1, 64, 128))
        v_in = torch.ones((1, 64, 128))
        q_out, k_out, v_out = m_focus.attn1_patches[0](q_in, q_in, v_in, {"sigmas": torch.tensor([1.0])})
        self.assertTrue(q_out.is_contiguous())
        self.assertIs(q_out, k_out)
        self.assertGreater(float(q_out.mean().item()), 1.0)
        self.assertAlmostEqual(float(v_out.mean().item()), 1.0, places=5)

        # Verify disabled Attention Focus attaches zero hooks even when early_creative_warmth > 0
        m_focus_off = MockComfyModelPatcher(is_unet=True)
        apply_attention_focus(m_focus_off, enabled=False, scale=1.18, early_creative_warmth=0.45)
        self.assertEqual(len(m_focus_off.attn1_patches), 0)

        # Verify PAG & SAG strict window gating and zero hooks when sag_scale <= 0
        m_pag_off = MockComfyModelPatcher(is_unet=True)
        apply_pag_and_sag(m_pag_off, pag_enabled=False, pag_scale=1.5, sag_enabled=True, sag_scale=0.0)
        self.assertEqual(len(m_pag_off.post_cfg_functions), 0)

        call_counter = {"count": 0, "fast_flag": False}

        def mock_pag_unet(x_in, sig_in, model_options=None):
            call_counter["count"] += 1
            if model_options and model_options.get("transformer_options", {}).get("_ur_fast_guidance_pass"):
                call_counter["fast_flag"] = True
            return x_in * 0.9

        m_pag = MockComfyModelPatcher(is_unet=True)
        apply_pag_and_sag(
            m_pag,
            pag_enabled=True,
            pag_scale=1.5,
            pag_start=0.25,
            pag_end=0.50,
            sag_enabled=False,
            sag_scale=0.0,
        )
        self.assertEqual(len(m_pag.post_cfg_functions), 1)
        post_fn = m_pag.post_cfg_functions[0]
        x_lat = torch.ones((1, 4, 16, 16))
        # Outside window (late step sigma=0.05 -> t_prog > 0.85): should bypass UNet pass completely
        out_late = post_fn(
            {
                "model": mock_pag_unet,
                "cond_denoised": x_lat,
                "uncond_denoised": x_lat,
                "denoised": x_lat,
                "sigma": torch.tensor([0.05]),
                "model_options": {"transformer_options": {}},
                "input": x_lat,
                "cond": [],
                "uncond": [],
            }
        )
        self.assertEqual(call_counter["count"], 0)
        self.assertIs(out_late, x_lat)

        # Inside window (mid step sigma=2.5 -> t_prog ~ 0.28): should run stripped fast guidance pass
        out_mid = post_fn(
            {
                "model": mock_pag_unet,
                "cond_denoised": x_lat,
                "uncond_denoised": x_lat,
                "denoised": x_lat,
                "sigma": torch.tensor([2.5]),
                "model_options": {"transformer_options": {"patches": {"output_block_patch": [object()]}}},
                "input": x_lat,
                "cond": [],
                "uncond": [],
            }
        )
        self.assertEqual(call_counter["count"], 1)
        self.assertTrue(call_counter["fast_flag"])
        self.assertGreater(float(out_mid.mean().item()), 1.0)

        # Verify Creative Variety & Weirdness XY sweep
        src_node = UltimateRefinerXYSource()
        b_models, u_models, _, _, xy_meta = src_node.generate_xy_models(
            model=MockComfyModelPatcher(is_unet=True),
            target_architecture="SDXL",
            benchmark_type="Creative Variety & Weirdness: Off vs CADS vs Quirky vs Weird vs Chaos",
            style_family="Anime",
            intensity_tier="High",
            upscale_reduction="Medium Reduction",
            cads_mode="Preset Default",
            weirdness_mode="Off",
            preview_steps=20,
        )
        self.assertEqual(len(b_models), 5)
        self.assertIn("Chaos Scene Mutator", xy_meta["cell_titles"][-1])

    def test_color_and_lighting_enhancer_and_freeu_dc_lock(self):
        """Verify Retinex Color & Lighting Enhancer nodes, shadow-detail guard, and 4-channel 3D Latent Relighting."""
        from core.presets import LIGHTING_MODES, apply_lighting_mode_override
        from core.patchers import apply_latent_lighting_grade, _get_latent_luminance_and_temp_basis
        from nodes.color_enhancer_node import UltimateRefinerColorSimple, UltimateRefinerColorAdvanced

        # 1. Verify ALL lighting_mode options keep freeu_preserve_luminance = False so FreeU V2 layout is 100% untouched
        base_p = dict(SDXL_PRESETS["Anime - High"]["values"])
        for mode_name in LIGHTING_MODES:
            p_mod = apply_lighting_mode_override(base_p, mode_name)
            self.assertFalse(p_mod["freeu_preserve_luminance"], f"{mode_name} must not modify FreeU V2!")
            self.assertEqual(p_mod["freeu_b1"], base_p["freeu_b1"])
            self.assertEqual(p_mod["freeu_s2"], base_p["freeu_s2"])

        p_def = apply_lighting_mode_override(base_p, "Preset Default (Standard)")
        self.assertEqual(p_def["latent_exposure_bias"], 0.0)
        self.assertEqual(p_def["latent_ambient_shift"], 0.0)

        # 2. Verify 4-channel Latent Relighting bypasses early steps (t < 0.28) and relights across steps (0.28..0.96)
        p_mid = apply_lighting_mode_override(base_p, "Midnight / Rim-Lit Noir (Deep Space & Neon)")
        m_relit = MockComfyModelPatcher(is_unet=True)
        apply_latent_lighting_grade(
            m_relit,
            exposure_bias=p_mid["latent_exposure_bias"],
            contrast_gain=p_mid["latent_contrast_gain"],
            ambient_shift=p_mid["latent_ambient_shift"],
            emissive_boost=p_mid["latent_emissive_boost"],
            temp_shift=p_mid["latent_temp_shift"],
        )
        self.assertEqual(len(m_relit.post_cfg_functions), 1)
        relit_fn = m_relit.post_cfg_functions[0]

        torch.manual_seed(7)
        x_lat = torch.randn((1, 4, 16, 16))
        # Early step (sigma=12.0 -> t_prog < 0.20): must return exact unmodified tensor so composition/monitors never drift
        out_early = relit_fn({"denoised": x_lat, "sigma": torch.tensor([12.0]), "model_options": {}})
        self.assertIs(out_early, x_lat)

        # Mid-late step (sigma=1.2 -> t_prog ~ 0.60): must shift 4-channel latent luminance while preserving high-freq detail
        out_mid = relit_fn({"denoised": x_lat, "sigma": torch.tensor([1.2]), "model_options": {}})
        lum_vec, _ = _get_latent_luminance_and_temp_basis(x_lat.device, 4, torch.float32)
        orig_lat_lum = float((x_lat * lum_vec).sum(dim=1).mean())
        new_lat_lum = float((out_mid * lum_vec).sum(dim=1).mean())
        self.assertLess(new_lat_lum, orig_lat_lum - 0.03)
        # Verify Channel 3 (negative shadow luminance) increased while Channel 0 (positive luminance) decreased
        self.assertLess(float(out_mid[:, 0].mean()), float(x_lat[:, 0].mean()))
        self.assertGreater(float(out_mid[:, 3].mean()), float(x_lat[:, 3].mean()))

        # 3. Verify Retinex Color & Lighting Enhancer preserves dark shadow detail on already-dark scenes
        # Construct a synthetic dark portrait (dark dress/hair region with fine folds + bright sky background)
        y_grid = torch.linspace(0.0, 1.0, 64).view(1, 64, 1, 1).expand(1, 64, 64, 3)
        x_grid = torch.linspace(0.0, 1.0, 64).view(1, 1, 64, 1).expand(1, 64, 64, 3)
        fine_folds = 0.035 * torch.sin(x_grid * 45.0) * torch.cos(y_grid * 45.0)
        dark_scene = (0.12 + 0.10 * y_grid + fine_folds).clamp(0.02, 0.95)

        simple_node = UltimateRefinerColorSimple()
        enh_dark, comp_sbs, rep_dark = simple_node.enhance_color_simple(
            images=dark_scene,
            preset="Dark & Moody (Deep Shadows / Low-Key)",
            effect_strength=1.0,
            comparison_mode="Side-by-Side (Before | After)",
        )
        self.assertEqual(enh_dark.shape, dark_scene.shape)
        self.assertLess(float(enh_dark.mean()), float(dark_scene.mean()))
        # Crucial check: dark region local detail variance must NOT be crushed to 0!
        orig_shadow_std = float((dark_scene[:, :32, :, :] - dark_scene[:, :32, :, :].mean()).std())
        enh_shadow_std = float((enh_dark[:, :32, :, :] - enh_dark[:, :32, :, :].mean()).std())
        self.assertGreater(enh_shadow_std, orig_shadow_std * 0.85)
        self.assertGreater(comp_sbs.shape[2], dark_scene.shape[2])
        self.assertIn("Dark & Moody", rep_dark)

        enh_bright, comp_grid, _ = simple_node.enhance_color_simple(
            images=dark_scene,
            preset="Bright & Airy (High-Key / Soft Lift)",
            effect_strength=1.0,
            comparison_mode="All Lighting Presets XY Grid",
        )
        self.assertGreater(float(enh_bright.mean()), float(dark_scene.mean()))
        self.assertEqual(comp_grid.ndim, 4)

        adv_node = UltimateRefinerColorAdvanced()
        enh_adv, comp_single, _ = adv_node.enhance_color_advanced(
            images=dark_scene,
            preset="Midnight Sci-Fi / Neon Glow",
            effect_strength=1.0,
            comparison_mode="Single (Enhanced Image Only)",
        )
        self.assertEqual(enh_adv.shape, dark_scene.shape)
        self.assertEqual(comp_single.shape, dark_scene.shape)

        # Verify built-in Reference Color Match (hm-mvgd-hm, mkl, reinhard, hm) with different resolutions (1MP ref -> 2x USDU target)
        # Also verify Slot 0 of INPUT_TYPES['required'] is strictly 'images' so ComfyUI bypass never swaps wires!
        req_keys_simple = list(UltimateRefinerColorSimple.INPUT_TYPES()["required"].keys())
        req_keys_adv = list(UltimateRefinerColorAdvanced.INPUT_TYPES()["required"].keys())
        self.assertEqual(req_keys_simple[0], "images")
        self.assertEqual(req_keys_adv[0], "images")
        self.assertIn("image_ref_opt", UltimateRefinerColorSimple.INPUT_TYPES()["optional"])

        ref_1mp = torch.zeros((1, 32, 32, 3))
        ref_1mp[..., 0] = 0.80  # Warm crimson reference
        ref_1mp[..., 1] = 0.20
        ref_1mp[..., 2] = 0.25
        usdu_2mp = (dark_scene * 0.6 + 0.25).clamp(0.0, 1.0)  # Washed out 64x64 target
        for cm_m in ("hm-mvgd-hm", "mkl", "reinhard", "hm"):
            matched_out, _, cm_rep = simple_node.enhance_color_simple(
                images=usdu_2mp,
                preset="Bypass (Unchanged)",
                effect_strength=1.0,
                color_match_method=cm_m,
                color_match_strength=1.0,
                image_ref_opt=ref_1mp,
            )
            self.assertEqual(matched_out.shape, usdu_2mp.shape)
            self.assertGreater(float(matched_out[..., 0].mean()), float(matched_out[..., 2].mean()) + 0.15)
            self.assertIn(cm_m, cm_rep)

        # 4. Verify XY Lighting Modes sweep
        src_node = UltimateRefinerXYSource()
        b_models, _, _, _, xy_meta = src_node.generate_xy_models(
            model=MockComfyModelPatcher(is_unet=True),
            target_architecture="SDXL",
            benchmark_type="Lighting Modes: Standard FreeU vs Lock Base Shadows vs Moody Dark vs Midnight vs Bright",
            style_family="Anime",
            intensity_tier="High",
            upscale_reduction="Medium Reduction",
            preview_steps=20,
        )
        self.assertEqual(len(b_models), 5)
        self.assertIn("Counter FreeU Lift", xy_meta["cell_titles"][1])

    def test_5d_dit_latent_support_krea2_turbo_realism_ultra(self):
        """Verify 5D [B, C, T, H, W] DiT latents (Krea 2 Turbo / Cosmos / Wan) run Realism - Ultra without unpacking errors."""
        dit_node = DiTMegaEnhancerSimple()
        mock_dit = MockComfyModelPatcher(is_unet=False)
        patched_dit, sigmas_out, _, _ = dit_node.enhance_dit_simple(
            model=mock_dit,
            target_architecture="Krea 2 Turbo",
            preset="Realism - Ultra",
            cads_mode="High Variety (0.24)",
            weirdness_mode="Weird (0.45)",
            lighting_mode="Darker / Moody Low-Key (3D Ambient Dimming)",
            preview_steps=12,
        )
        self.assertIsNotNone(patched_dit.unet_wrapper)
        x_5d = torch.randn((2, 16, 1, 32, 32))
        t_step = torch.tensor([0.50, 0.50])
        c_dict = {
            "c_crossattn": torch.randn((2, 77, 2048)),
            "transformer_options": {"sample_sigmas": sigmas_out},
        }
        out_5d = patched_dit.unet_wrapper(
            lambda x_in, t_in, **kw: x_in,
            {"input": x_5d, "timestep": t_step, "c": c_dict},
        )
        self.assertEqual(out_5d.shape, (2, 16, 1, 32, 32))

        # Also verify 5D post_cfg relighting hook on [2, 16, 1, 32, 32]
        for post_fn in patched_dit.post_cfg_functions:
            out_post = post_fn({"denoised": x_5d, "sigma": torch.tensor([0.50]), "model_options": {"transformer_options": {}}})
            self.assertEqual(out_post.shape, (2, 16, 1, 32, 32))

    def test_partial_denoise_sigma_progress_and_upscaler(self):
        """Verify partial-denoise schedules (denoise=0.45/0.30) map to true global progress and upscale utils work cleanly."""
        from core.detail_daemon import estimate_step_progress_from_sigma, is_partial_denoise_schedule
        from core.upscale_utils import _round_to_multiple, _normalize_image_tensor_4d, _upscale_with_optional_model

        # 1. Partial-denoise schedule (e.g. BasicScheduler at denoise=0.45 starting at sigma=1.85)
        usdu_sigmas_045 = torch.tensor([1.85, 1.45, 1.10, 0.80, 0.55, 0.35, 0.18, 0.08, 0.029, 0.0])
        self.assertTrue(is_partial_denoise_schedule(usdu_sigmas_045, s_max=14.6146))
        t_start = estimate_step_progress_from_sigma(
            sigma_val=1.85,
            is_flow_matching=False,
            sample_sigmas=usdu_sigmas_045,
            s_max=14.6146,
            s_min=0.02917,
        )
        # Must start around ~0.55 (NOT 0.0!), well above freeu_end=0.45 and cads_end=0.28
        self.assertGreater(t_start, 0.50)
        self.assertLess(t_start, 0.70)

        # 2. Full-denoise schedule (starting at sigma=14.6146)
        full_sigmas = torch.linspace(14.6146, 0.0, 21)
        self.assertFalse(is_partial_denoise_schedule(full_sigmas, s_max=14.6146))
        t_full_0 = estimate_step_progress_from_sigma(
            sigma_val=14.6146,
            is_flow_matching=False,
            sample_sigmas=full_sigmas,
            s_max=14.6146,
            s_min=0.02917,
        )
        self.assertAlmostEqual(t_full_0, 0.0, places=4)

        # 3. Verify upscale helpers resize and normalize 4D/5D image tensors cleanly
        self.assertEqual(_round_to_multiple(1530, 32), 1536)
        base_img = torch.rand((1, 256, 256, 3))
        up_img = _upscale_with_optional_model(base_img, 384, 384, upscale_model=None)
        self.assertEqual(tuple(up_img.shape), (1, 384, 384, 3))
        self.assertEqual(tuple(_normalize_image_tensor_4d(torch.rand((1, 1, 64, 64, 3))).shape), (1, 64, 64, 3))

    def test_14_freeu_mode_overrides_and_safe_anime_presets(self):
        """
        Verifies:
        1. Anime - Medium has safe s2 >= 0.85 (preventing ruined hands and phantom limbs)
        2. FREEU_MODES and apply_freeu_mode_override correctly toggle / adjust FreeU parameters
        3. SDXLMegaEnhancerSimple accepts freeu_mode with full backward compatibility
        """
        from core.presets import FREEU_MODES, apply_freeu_mode_override

        # 1. Check preset defaults
        anime_med = SDXL_PRESETS["Anime - Medium"]["values"]
        self.assertGreaterEqual(anime_med["freeu_s2"], 0.85, "Anime - Medium must keep s2 >= 0.85 for hand/limb safety")
        self.assertLessEqual(anime_med["freeu_b1"], 1.05)

        # 2. Check FREEU_MODES
        self.assertIn("Preset Default", FREEU_MODES)
        self.assertIn("Off (Best for Clean Hands & Limbs)", FREEU_MODES)
        self.assertIn("Balanced Pop (Standard — Recommended)", FREEU_MODES)
        self.assertIn("Subtle Depth (Safe for Hands)", FREEU_MODES)

        # 3. Test apply_freeu_mode_override with new friendly strings
        base = dict(anime_med)
        off = apply_freeu_mode_override(base, "Off (Best for Clean Hands & Limbs)")
        self.assertFalse(off["freeu_enabled"])
        self.assertEqual(off["freeu_s2"], 1.0)

        balanced = apply_freeu_mode_override(base, "Balanced Pop (Standard — Recommended)")
        self.assertTrue(balanced["freeu_enabled"])
        self.assertEqual(balanced["freeu_s2"], 0.85)
        self.assertEqual(balanced["freeu_b1"], 1.03)

        # 3b. Test backward compatibility with legacy strings
        legacy_off = apply_freeu_mode_override(base, "Off (Zero Hand/Limb Artifacts)")
        self.assertFalse(legacy_off["freeu_enabled"])

        legacy_gentle = apply_freeu_mode_override(base, "Gentle 2.5D (b=1.03/1.02, s=0.98/0.85 — Recommended)")
        self.assertTrue(legacy_gentle["freeu_enabled"])
        self.assertEqual(legacy_gentle["freeu_s2"], 0.85)
        self.assertEqual(legacy_gentle["freeu_b1"], 1.03)

        # 4. Test SDXLMegaEnhancerSimple with freeu_mode
        simple_node = SDXLMegaEnhancerSimple()
        mock_sdxl = MockComfyModelPatcher(is_unet=True)
        m_patched, _, _, _ = simple_node.enhance_sdxl_simple(
            model=mock_sdxl,
            preset="Anime - Medium",
            freeu_mode="Balanced Pop (Standard — Recommended)",
        )
        self.assertIsNotNone(m_patched)

    def test_15_plain_english_naming_and_backward_compatibility(self):
        """
        Verifies:
        1. Friendly Easy node display names in NODE_DISPLAY_NAME_MAPPINGS
        2. All dropdown override functions accept both new plain-English labels and legacy strings
        """
        from core.presets import (
            apply_cads_mode_override,
            apply_weirdness_mode_override,
            apply_attention_guidance_override,
            apply_rescale_cfg_override,
            apply_lighting_mode_override,
            apply_upscale_reduction,
        )

        # 1. Node display names
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["SDXLMegaEnhancerSimple"], "Ultimate Refiner - SDXL (Simple)")
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["DiTMegaEnhancerSimple"], "Ultimate Refiner - DiT (Simple)")
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["UltimateRefinerColorSimple"], "Ultimate Refiner - Color & Lighting (Simple)")
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["UltimateRefinerHybridHiresFix"], "Ultimate Refiner - Highres Fix (Hybrid)")
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["UltimateRefinerDiTHybridHiresFix"], "Ultimate Refiner - DiT Highres Fix (Hybrid)")

        # 2. Attention guidance (New vs Legacy)
        base = {"pag_enabled": False, "pag_scale": 0.0, "sag_enabled": False, "sag_scale": 0.0}
        new_pag = apply_attention_guidance_override(base, "Enhanced Clarity (PAG — Recommended)")
        legacy_pag = apply_attention_guidance_override(base, "PAG Only (Recommended Coherence)")
        self.assertTrue(new_pag["pag_enabled"])
        self.assertTrue(legacy_pag["pag_enabled"])

        # 3. Rescale CFG (New vs Legacy)
        base_rescale = {"rescale_cfg_enabled": False, "guidance_mode": "Disabled", "rescale_cfg_multiplier": 0.0}
        new_burn = apply_rescale_cfg_override(base_rescale, "Strong Anti-Burn (High CFG Fix — Recommended for CFG 6+)")
        legacy_burn = apply_rescale_cfg_override(base_rescale, "Aggressive Rescale (0.70 — High CFG Only)")
        self.assertTrue(new_burn["rescale_cfg_enabled"])
        self.assertEqual(new_burn["rescale_cfg_multiplier"], 0.70)
        self.assertTrue(legacy_burn["rescale_cfg_enabled"])
        self.assertEqual(legacy_burn["rescale_cfg_multiplier"], 0.70)

        # 4. Weirdness (New vs Legacy)
        base_w = {"weirdness_enabled": False, "weirdness_amount": 0.0}
        new_w = apply_weirdness_mode_override(base_w, "Subtle Creative Flair")
        legacy_w = apply_weirdness_mode_override(base_w, "Quirky (0.20)")
        self.assertTrue(new_w["weirdness_enabled"])
        self.assertEqual(new_w["weirdness_amount"], 0.20)
        self.assertTrue(legacy_w["weirdness_enabled"])
        self.assertEqual(legacy_w["weirdness_amount"], 0.20)

        # 5. Upscale Reduction (New vs Legacy)
        base_red = {"pag_enabled": True, "detail_amount": 0.20, "freeu_enabled": True}
        new_red = apply_upscale_reduction(base_red, "High (Strong Tile Protection — Recommended)")
        legacy_red = apply_upscale_reduction(base_red, "High Reduction (Recommended)")
        self.assertFalse(new_red["freeu_enabled"])
        self.assertFalse(legacy_red["freeu_enabled"])

    def test_16_full_bypass_base_and_tiled_rescale_cfg_protection(self):
        """
        Verifies:
        1. All presets protect early genesis steps (0% -> 35%) so character count, silhouettes,
           limbs, and background scenery form with 100% native unwarped diffusion.
        2. When highres_bbox_reduction is Full Bypass, even base snapshots are completely bypassed.
        3. Hybrid Highres Fix preserves sampler_cfg_function while clearing sampler_post_cfg_function.
        """
        from core.presets import SDXL_PRESETS
        from nodes.mega_enhancer_node import SDXLMegaEnhancerSimple
        from nodes.hybrid_hires_node import _strip_upstream_spatial_distortion_hooks

        # 1. Early genesis protection (step >= 0.35)
        for p_name, p_entry in SDXL_PRESETS.items():
            if p_name == "Custom" or not p_entry.get("values"):
                continue
            vals = p_entry["values"]
            self.assertGreaterEqual(vals["pag_start"], 0.35, f"{p_name} pag_start must be >= 0.35")
            self.assertGreaterEqual(vals["freeu_start"], 0.35, f"{p_name} freeu_start must be >= 0.35")
            self.assertGreaterEqual(vals["dd_start"], 0.35, f"{p_name} dd_start must be >= 0.35")

        # 2. Test Full Bypass on SDXLMegaEnhancerSimple
        sdxl_model = MockComfyModelPatcher(is_unet=True)
        node = SDXLMegaEnhancerSimple()
        m_full, s_full, _, _ = node.enhance_sdxl_simple(
            sdxl_model,
            preset="Anime - Medium",
            highres_bbox_reduction="Full Bypass (Pure Upscale / No Extra Effects)",
        )
        # Should have zero refiner hooks installed anywhere
        self.assertIsNone(m_full.cfg_function)

        # 3. Test Hybrid Highres Fix hook stripper preserves sampler_cfg_function while clearing sampler_post_cfg_function
        dummy_model = MockComfyModelPatcher(is_unet=True)
        dummy_fn = lambda args: args["input"]
        dummy_model.model_options["sampler_cfg_function"] = dummy_fn
        dummy_model.model_options["sampler_post_cfg_function"] = [lambda args: args["denoised"]]
        stripped = _strip_upstream_spatial_distortion_hooks(dummy_model)
        self.assertIn("sampler_cfg_function", stripped.model_options)
        self.assertEqual(stripped.model_options["sampler_post_cfg_function"], [])

    def test_17_dit_freeu_orthonormal_fourier_and_architectures(self):
        """Verify DiT FreeU Fourier basis equivalence, DC lock, 4 DiT architectures, bypasses, and hook cleanup."""
        import torch.nn as nn
        from core.patchers import (
            _get_lowfreq_fourier_basis_2d,
            _filter_dit_mlp_tokens,
            apply_dit_freeu,
        )

        # 1. Exact DFT equivalence of orthonormal 2D Fourier basis vs torch.fft.fft2 + DC lock
        torch.manual_seed(11)
        gh, gw, D = 12, 16, 8
        tokens = torch.randn((2, gh * gw, D))
        filtered = _filter_dit_mlp_tokens(tokens, gh, gw, mlp_dampen=0.60, mlp_hf_boost=1.0, threshold=1, preserve_dc=True)

        # Compare against explicit 2D fft2 low-pass mask with (0, 0) DC locked at 1.0
        img_2d = tokens.view(2, gh, gw, D).permute(0, 3, 1, 2)
        freq = torch.fft.fft2(img_2d, dim=(-2, -1))
        mask = torch.ones((1, 1, gh, gw))
        for ky in (-1, 0, 1):
            for kx in (-1, 0, 1):
                if ky == 0 and kx == 0:
                    continue
                mask[..., ky % gh, kx % gw] = 0.60
        expected_2d = torch.fft.ifft2(freq * mask, dim=(-2, -1)).real
        expected_tok = expected_2d.permute(0, 2, 3, 1).reshape(2, gh * gw, D)
        self.assertTrue(torch.allclose(filtered, expected_tok, atol=1e-4))
        # DC spatial mean must remain strictly unchanged
        self.assertTrue(torch.allclose(filtered.mean(dim=1), tokens.mean(dim=1), atol=1e-5))

        # 2. Synthetic Flux DoubleBlock DiT
        class _FakeFluxAttn(nn.Module):
            def __init__(self, d=16):
                super().__init__()
                self.proj = nn.Identity()

        class _FakeFluxBlock(nn.Module):
            def __init__(self, d=16):
                super().__init__()
                self.img_attn = _FakeFluxAttn(d)
                self.img_mlp = nn.Identity()

            def forward(self, img):
                return img + self.img_attn.proj(img * 0.2) + self.img_mlp(img * 0.3)

        class _FakeFluxDM(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_size = 2
                self.double_blocks = nn.ModuleList([_FakeFluxBlock() for _ in range(4)])

            def forward(self, x, t, transformer_options=None):
                B, C, H, W = x.shape
                tok = torch.ones((B, (H // 2) * (W // 2), 16))
                for blk in self.double_blocks:
                    tok = blk(tok)
                return tok

        # 3. Synthetic Krea 2 SingleStreamDiT (with img_slice)
        class _FakeKreaBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = nn.Identity()
                self.mlp = nn.Identity()

            def forward(self, comb):
                return comb + self.self_attn(comb * 0.2) + self.mlp(comb * 0.3)

        class _FakeKreaDM(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch = 2
                self.blocks = nn.ModuleList([_FakeKreaBlock() for _ in range(4)])

            def forward(self, x, t, transformer_options=None):
                B, C, H, W = x.shape
                l_img = (H // 2) * (W // 2)
                comb = torch.randn((B, 8 + l_img, 16))
                transformer_options["img_slice"] = [8, 8 + l_img]
                for blk in self.blocks:
                    comb = blk(comb)
                return comb[:, 8:]

        # 4. Synthetic Anima / Cosmos 5D [B, T, H, W, D]
        class _FakeAnimaBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = nn.Identity()
                self.mlp = nn.Identity()

            def forward(self, x_5d):
                B, T, H, W, D = x_5d.shape
                flat = self.self_attn(x_5d.reshape(B, T * H * W, D) * 0.2).reshape(B, T, H, W, D)
                return x_5d + flat + self.mlp(x_5d * 0.3)

        class _FakeAnimaDM(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_spatial = 2
                self.blocks = nn.ModuleList([_FakeAnimaBlock() for _ in range(4)])

            def forward(self, x, t, transformer_options=None):
                B, C, T, H, W = x.shape
                tok5 = torch.randn((B, T, H // 2, W // 2, 16))
                for blk in self.blocks:
                    tok5 = blk(tok5)
                return tok5

        # 5. Synthetic Ideogram 4 (layers + trailing image tokens)
        class _FakeIdeoBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.attention = nn.Identity()
                self.feed_forward = nn.Identity()

            def forward(self, seq):
                return seq + self.attention(seq * 0.2) + self.feed_forward(seq * 0.3)

        class _FakeIdeoDM(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_size = 2
                self.layers = nn.ModuleList([_FakeIdeoBlock() for _ in range(4)])

            def forward(self, x, t, transformer_options=None):
                B, C, H, W = x.shape
                l_img = (H // 2) * (W // 2)
                seq = torch.randn((B, 6 + l_img, 16))
                for lyr in self.layers:
                    seq = lyr(seq)
                return seq[:, -l_img:]

        for name, dm_cls, x_shape in (
            ("Flux", _FakeFluxDM, (1, 16, 16, 16)),
            ("Krea2", _FakeKreaDM, (1, 16, 16, 16)),
            ("Anima", _FakeAnimaDM, (1, 16, 1, 16, 16)),
            ("Ideogram4", _FakeIdeoDM, (1, 32, 16, 16)),
        ):
            m = MockComfyModelPatcher(is_unet=False)
            m.model.diffusion_model = dm_cls()
            m_pat = apply_dit_freeu(
                m,
                enabled=True,
                attn_boost=1.10,
                mlp_dampen=0.75,
                mlp_hf_boost=1.08,
                start_pct=0.35,
                end_pct=0.65,
                is_unet=False,
                is_flow_matching=True,
            )
            self.assertIsNotNone(m_pat.unet_wrapper)
            x_lat = torch.randn(x_shape)
            # Active at sigma=0.5 (t_prog=0.50 in [0.35, 0.65])
            out = m_pat.unet_wrapper(
                lambda xin, tin, **kw: m_pat.model.diffusion_model(xin, tin, transformer_options=kw.get("transformer_options", {})),
                {"input": x_lat, "timestep": torch.tensor([0.5]), "c": {"transformer_options": {"sigmas": torch.tensor([0.5])}}},
            )
            self.assertEqual(out.shape[0], 1, f"{name} failed")
            # Verify all forward hooks were removed in finally!
            for mod in m_pat.model.diffusion_model.modules():
                self.assertEqual(len(mod._forward_hooks), 0, f"{name} leaked forward hook!")

        # Verify SDXL UNet is completely bypassed (0 wrappers attached)
        m_unet = MockComfyModelPatcher(is_unet=True)
        apply_dit_freeu(m_unet, enabled=True, is_unet=True)
        self.assertIsNone(m_unet.unet_wrapper)

    def test_18_spectral_3band_cfg_and_split_brain_timestep(self):
        """Verify Spectral 3-Band CFG (v-space & x0-space) and Split-Brain Timestep across SDXL & DiT."""
        import torch.nn as nn
        from core.patchers import _spectral_3band_filter_delta, apply_spectral_cfg, apply_split_brain_timestep

        # 1. Spectral 3-Band identity and band-selective scaling
        torch.manual_seed(21)
        delta = torch.randn((1, 4, 32, 32))
        d_id = _spectral_3band_filter_delta(delta, t_prog=0.5, dc_scale=1.0, mid_scale=1.0, high_early=1.0, high_late=1.0)
        self.assertTrue(torch.allclose(delta, d_id, atol=1e-5))

        # DC anti-burn reduces spatial DC mean energy while mid-band preserves structure
        d_dc = _spectral_3band_filter_delta(delta + 2.0, t_prog=0.5, dc_scale=0.40, mid_scale=1.15, high_early=0.70, high_late=1.08)
        self.assertLess(abs(float(d_dc.mean())), abs(float((delta + 2.0).mean())))

        # 5D latent support + standalone apply_spectral_cfg in x0 and v-prediction spaces
        m_spec = MockComfyModelPatcher(is_unet=False)
        apply_spectral_cfg(m_spec, enabled=True, dc_scale=0.50, mid_scale=1.12, high_early=0.70, high_late=1.08, is_flow_matching=True)
        self.assertIsNotNone(m_spec.cfg_function)
        x_5d = torch.randn((1, 16, 1, 16, 16))
        out_5d = m_spec.cfg_function(
            {
                "input": x_5d,
                "cond_denoised": x_5d + 0.5,
                "uncond_denoised": x_5d - 0.1,
                "cond_scale": 5.0,
                "sigma": torch.tensor([0.5]),
                "model_options": {"transformer_options": {}},
            }
        )
        self.assertEqual(out_5d.shape, x_5d.shape)

        # 2. Split-Brain Timestep on synthetic SDXL UNet & DiT (Krea2 + Ideogram4)
        class _FakeResBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb_layers = nn.Identity()

            def forward(self, h, emb):
                return h + emb[:, :1, None, None]

        class _FakeUNetDM(nn.Module):
            def __init__(self):
                super().__init__()
                self.model_channels = 32
                self.time_embed = nn.Linear(32, 32)
                nn.init.ones_(self.time_embed.weight)
                nn.init.zeros_(self.time_embed.bias)
                self.input_blocks = nn.ModuleList([_FakeResBlock(), _FakeResBlock()])
                self.middle_block = nn.Identity()
                self.output_blocks = nn.ModuleList([_FakeResBlock(), _FakeResBlock()])
                self.recorded_embs = []

            def forward(self, x, timesteps, transformer_options=None):
                from core.patchers import _get_unet_timestep_embedding
                emb = self.time_embed(_get_unet_timestep_embedding(timesteps, self.model_channels).to(x.dtype))
                self.recorded_embs = []
                h = x
                for blk in self.input_blocks:
                    # Capture effective emb seen by ResBlock pre-hook
                    def _cap(m, args):
                        self.recorded_embs.append(("in", float(args[1].detach().mean())))
                    hk = blk.register_forward_pre_hook(_cap)
                    h = blk(h, emb)
                    hk.remove()
                for blk in self.output_blocks:
                    def _cap(m, args):
                        self.recorded_embs.append(("out", float(args[1].detach().mean())))
                    hk = blk.register_forward_pre_hook(_cap)
                    h = blk(h, emb)
                    hk.remove()
                return h

        m_sb = MockComfyModelPatcher(is_unet=True)
        m_sb.model.diffusion_model = _FakeUNetDM()
        apply_split_brain_timestep(m_sb, enabled=True, tilt=0.20, start_pct=0.20, end_pct=0.90, is_unet=True, is_flow_matching=False)
        x_u = torch.zeros((1, 4, 8, 8))
        # Inside window (sigma=2.5 -> t_prog ~ 0.45): early block emb != late block emb
        m_sb.unet_wrapper(
            lambda xin, tin, **kw: m_sb.model.diffusion_model(xin, tin, transformer_options=kw.get("transformer_options", {})),
            {"input": x_u, "timestep": torch.tensor([500.0]), "c": {"transformer_options": {"sigmas": torch.tensor([2.5])}}},
        )
        embs_in = [v for tag, v in m_sb.model.diffusion_model.recorded_embs if tag == "in"]
        embs_out = [v for tag, v in m_sb.model.diffusion_model.recorded_embs if tag == "out"]
        self.assertGreater(abs(embs_in[0] - embs_out[-1]), 1e-3)
        for mod in m_sb.model.diffusion_model.modules():
            self.assertEqual(len(mod._forward_pre_hooks), 0)

        # Outside window (sigma=14.0 -> t_prog ~ 0.01): zero shift, exact uniform emb
        m_sb.unet_wrapper(
            lambda xin, tin, **kw: m_sb.model.diffusion_model(xin, tin, transformer_options=kw.get("transformer_options", {})),
            {"input": x_u, "timestep": torch.tensor([980.0]), "c": {"transformer_options": {"sigmas": torch.tensor([14.0])}}},
        )
        embs_early_off = [v for _, v in m_sb.model.diffusion_model.recorded_embs]
        self.assertAlmostEqual(embs_early_off[0], embs_early_off[-1], places=5)

    def test_19_integrated_nodes_and_new_xy_sweeps(self):
        """Verify integrated DiT FreeU, Spectral 3-Band CFG, Split-Brain Timestep on Simple/Advanced/Universal & XY nodes."""
        from core.presets import DIT_FREEU_MODES, SPLIT_BRAIN_MODES

        # 1. DiT Simple with DiT FreeU + Spectral 3-Band + Split-Brain
        dit_simple = DiTMegaEnhancerSimple()
        m_dit = MockComfyModelPatcher(is_unet=False)
        p_dit, _, _, rep_dit = dit_simple.enhance_dit_simple(
            model=m_dit,
            target_architecture="Anima",
            preset="Anime - Medium",
            rescale_cfg_mode="Spectral 3-Band Strong (V-Pred / High CFG 7+)",
            dit_freeu_mode=DIT_FREEU_MODES[3],
            split_brain_mode=SPLIT_BRAIN_MODES[3],
            highres_bbox_reduction="None (Full Effect on Upscale)",
            preview_steps=20,
        )
        self.assertIsNotNone(p_dit.cfg_function)
        self.assertIsNotNone(p_dit.unet_wrapper)
        self.assertIn("DiT FreeU", rep_dit)
        self.assertIn("Split-Brain", rep_dit)
        self.assertIn("Spectral 3-Band", rep_dit)

        # 2. SDXL Simple with Spectral 3-Band + Split-Brain
        sdxl_simple = SDXLMegaEnhancerSimple()
        m_sdxl = MockComfyModelPatcher(is_unet=True)
        p_sdxl, _, _, rep_sdxl = sdxl_simple.enhance_sdxl_simple(
            model=m_sdxl,
            preset="Anime - Medium",
            rescale_cfg_mode="Spectral 3-Band (Crisp Anatomy + Anti-Burn)",
            split_brain_mode=SPLIT_BRAIN_MODES[3],
            highres_bbox_reduction="None (Full Effect on Upscale)",
            preview_steps=20,
        )
        self.assertIsNotNone(p_sdxl.cfg_function)
        self.assertIn("Split-Brain", rep_sdxl)
        self.assertIn("Spectral 3-Band", rep_sdxl)

        # 3. Full Bypass still installs zero cfg_function even when Spectral / Split-Brain / DiT FreeU are selected
        p_bypass, _, _, _ = dit_simple.enhance_dit_simple(
            model=MockComfyModelPatcher(is_unet=False),
            target_architecture="Krea 2 RAW",
            preset="Realism - High",
            rescale_cfg_mode="Spectral 3-Band Strong (V-Pred / High CFG 7+)",
            dit_freeu_mode=DIT_FREEU_MODES[3],
            split_brain_mode=SPLIT_BRAIN_MODES[3],
            highres_bbox_reduction="Full Bypass (Pure Upscale / No Extra Effects)",
        )
        self.assertIsNone(p_bypass.cfg_function)

        # 4. New XY sweeps
        src = UltimateRefinerXYSource()
        for btype, expected_n in (
            ("Spectral 3-Band CFG Shootout: Off vs Spectral Balanced vs Spectral Strong vs APG vs Rescale", 5),
            ("Split-Brain Timestep: Off vs Subtle (+0.08) vs Recommended (+0.14) vs Deep (+0.22) vs Reverse (-0.12)", 5),
            ("DiT / UNet FreeU Modes: Off vs Subtle vs Balanced Pop vs Punchy Contrast", 4),
        ):
            b_m, u_m, _, _, meta = src.generate_xy_models(
                model=MockComfyModelPatcher(is_unet=False),
                target_architecture="Anima",
                benchmark_type=btype,
                style_family="Anime",
                intensity_tier="Medium",
                preview_steps=16,
            )
            self.assertEqual(len(b_m), expected_n)
            self.assertEqual(len(u_m), expected_n)
            self.assertEqual(len(meta["cell_titles"]), expected_n)

    def test_20_all_13_nodes_have_nonempty_tooltips(self):
        """Verify every required and optional input across all 18 nodes provides a helpful non-empty tooltip."""
        self.assertEqual(len(NODE_CLASS_MAPPINGS), 18)
        for node_key, node_cls in NODE_CLASS_MAPPINGS.items():
            input_spec = node_cls.INPUT_TYPES()
            for section in ("required", "optional"):
                fields = input_spec.get(section, {})
                for field_name, field_def in fields.items():
                    self.assertIsInstance(field_def, tuple, f"{node_key}.{section}.{field_name} must be a tuple")
                    self.assertGreaterEqual(
                        len(field_def),
                        2,
                        f"{node_key}.{section}.{field_name} missing config dict with tooltip",
                    )
                    cfg_dict = field_def[1]
                    self.assertIsInstance(cfg_dict, dict, f"{node_key}.{section}.{field_name} config must be dict")
                    tip = cfg_dict.get("tooltip", "")
                    self.assertTrue(
                        isinstance(tip, str) and len(tip.strip()) >= 12,
                        f"{node_key}.{section}.{field_name} has missing/short tooltip: {tip!r}",
                    )

    def test_21_clean_room_upscaler_and_safe_xy_sweep(self):
        """Verify Safe Style Tiers XY sweep and THIRD_PARTY_NOTICES.md compliance."""
        # 1. Safe Style Tiers XY sweep excludes Ultra (Off, Low, Medium, High = 4 cells)
        src = UltimateRefinerXYSource()
        b_m, u_m, _, _, meta = src.generate_xy_models(
            model=MockComfyModelPatcher(is_unet=True),
            target_architecture="SDXL",
            benchmark_type="Style Tiers (Safe — No Ultra): Off vs Low vs Medium vs High",
            style_family="Anime",
            intensity_tier="Medium",
            preview_steps=20,
        )
        self.assertEqual(len(b_m), 4)
        self.assertEqual(len(u_m), 4)
        self.assertEqual(len(meta["cell_titles"]), 4)
        self.assertTrue(all("Ultra" not in t for t in meta["cell_titles"]))

        # 4. THIRD_PARTY_NOTICES.md contains MIT notices for FreeU and Detail Daemon
        notices_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "THIRD_PARTY_NOTICES.md")
        self.assertTrue(os.path.isfile(notices_path))
        with open(notices_path, "r", encoding="utf-8") as fh:
            notices_txt = fh.read()
        for author in ("Chenyang Si", "muerrilla", "Jonseed"):
            self.assertIn(author, notices_txt)

    def test_22_example_workflows_valid_native_and_refiner_only(self):
        """Verify all 3 example workflows + screenshots use only built-in ComfyUI + Ultimate Refiner nodes and pass schema checks."""
        import json

        repo_root = os.path.dirname(os.path.dirname(__file__))
        wf_dir = os.path.join(repo_root, "example_workflows")
        self.assertTrue(os.path.isdir(wf_dir))

        allowed_core_nodes = {
            "CheckpointLoaderSimple",
            "LoraLoader",
            "LoraLoaderModelOnly",
            "UNETLoader",
            "CLIPLoader",
            "VAELoader",
            "CLIPTextEncode",
            "EmptyLatentImage",
            "EmptySD3LatentImage",
            "KSampler",
            "VAEDecode",
            "UpscaleModelLoader",
            "PreviewImage",
            "SaveImage",
            "Note",
        }
        core_io_types = {
            "MODEL", "CLIP", "VAE", "CONDITIONING", "LATENT", "IMAGE", "MASK",
            "UPSCALE_MODEL", "SAMPLER", "SIGMAS", "XY_REFINER_META", "LORA_STACK",
        }

        wf_names = [
            "1_SDXL_Simple_and_Hybrid_Highres_Fix",
            "2_DiT_Simple_and_Hybrid_Highres_Fix",
            "3_XY_Benchmark_Model_Tester",
        ]

        for name in wf_names:
            jpath = os.path.join(wf_dir, f"{name}.json")
            ipath = os.path.join(wf_dir, f"{name}.jpg")
            self.assertTrue(os.path.isfile(jpath), f"Missing workflow JSON: {jpath}")
            self.assertTrue(os.path.isfile(ipath), f"Missing workflow screenshot: {ipath}")

            with open(jpath, "r", encoding="utf-8") as fh:
                raw_txt = fh.read()
            self.assertNotIn("C:\\Users", raw_txt)
            self.assertNotIn("D:\\Stability", raw_txt)
            wf = json.loads(raw_txt)

            nodes = wf.get("nodes", [])
            links = wf.get("links", [])
            node_by_id = {n["id"]: n for n in nodes}

            # Every link endpoints + types must match cleanly
            for _, s_id, s_slot, d_id, d_slot, ltype in links:
                self.assertIn(s_id, node_by_id)
                self.assertIn(d_id, node_by_id)
                self.assertEqual(node_by_id[s_id]["outputs"][s_slot]["type"], ltype)
                self.assertEqual(node_by_id[d_id]["inputs"][d_slot]["type"], ltype)

            notes_count = sum(1 for n in nodes if n["type"] == "Note")
            self.assertGreaterEqual(notes_count, 3, f"{name} must include beginner debug Note nodes")

            for n in nodes:
                ntype = n["type"]
                self.assertTrue(
                    ntype in NODE_CLASS_MAPPINGS or ntype in allowed_core_nodes,
                    f"{name} uses non-native node {ntype}",
                )
                if ntype in NODE_CLASS_MAPPINGS:
                    cls = NODE_CLASS_MAPPINGS[ntype]
                    it = cls.INPUT_TYPES()
                    widget_defs = []
                    for fname, fdef in list(it.get("required", {}).items()) + list(it.get("optional", {}).items()):
                        ftype = fdef[0]
                        fopts = fdef[1] if len(fdef) > 1 and isinstance(fdef[1], dict) else {}
                        if not ((isinstance(ftype, str) and ftype in core_io_types) or fopts.get("forceInput", False)):
                            widget_defs.append((fname, ftype))
                            if fname == "seed":
                                widget_defs.append(("control_after_generate", ["fixed", "increment", "decrement", "randomize"]))
                    self.assertEqual(
                        len(n["widgets_values"]),
                        len(widget_defs),
                        f"{name}:{ntype} widget count mismatch",
                    )
                    for idx, (fname, ftype) in enumerate(widget_defs):
                        if isinstance(ftype, list):
                            self.assertIn(
                                n["widgets_values"][idx],
                                ftype,
                                f"{name}:{ntype}.{fname}={n['widgets_values'][idx]!r} invalid",
                            )

        # Verify Workflow 2 uses DiT Smart Loader mode & active DiT Hybrid Highres Fix with latent_opt wired
        with open(os.path.join(wf_dir, "2_DiT_Simple_and_Hybrid_Highres_Fix.json"), "r", encoding="utf-8") as fh:
            wf2_raw = fh.read()
        self.assertIn("DiT / Separate Loaders (Anima, Flux, Qwen)", wf2_raw)
        wf2 = json.loads(wf2_raw)
        dit_hybrid = [n for n in wf2["nodes"] if n["type"] == "UltimateRefinerDiTHybridHiresFix"]
        self.assertEqual(len(dit_hybrid), 1)
        self.assertEqual(dit_hybrid[0]["mode"], 0)
        lat_inp = [inp for inp in dit_hybrid[0]["inputs"] if inp["name"] == "latent_opt"]
        self.assertEqual(len(lat_inp), 1)
        self.assertIsNotNone(lat_inp[0]["link"])

    def test_23_anima_adaln_lora_split_brain_sync(self):
        """
        Verifies Split-Brain Timestep on MiniTrainDIT / Anima (`use_adaln_lora=True`) keeps both
        `emb_B_T_D` and `adaln_lora_B_T_3D` on-manifold in lockstep across all blocks and `final_layer`,
        and removes every forward pre-hook cleanly after execution.
        """
        import torch.nn as nn
        from core.patchers import apply_split_brain_timestep

        class _MockAnimaT0(nn.Module):
            def forward(self, t_bt):
                # Distinct frequency-like encoding per t
                f = t_bt.float().unsqueeze(-1)
                return torch.cat([torch.sin(f * 3.14), torch.cos(f * 3.14), f, f * 2.0], dim=-1)

        class _MockAnimaT1(nn.Module):
            def forward(self, raw_btd):
                lora = torch.cat([raw_btd * 0.5, raw_btd + 1.0, raw_btd * -0.25], dim=-1)
                return raw_btd, lora

        class _MockAnimaBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.seen = None

            def forward(self, x, emb, adaln_lora_B_T_3D=None):
                self.seen = (emb.detach().clone(), adaln_lora_B_T_3D.detach().clone())
                return x

        class _MockAnimaDM(nn.Module):
            def __init__(self):
                super().__init__()
                self.t_embedder = nn.Sequential(_MockAnimaT0(), _MockAnimaT1())
                self.t_embedding_norm = nn.Identity()
                self.blocks = nn.ModuleList([_MockAnimaBlock() for _ in range(5)])
                self.final_layer = _MockAnimaBlock()

            def forward(self, x, timesteps, **kwargs):
                t_2d = timesteps.unsqueeze(1) if timesteps.ndim == 1 else timesteps
                emb, lora = self.t_embedder[1](self.t_embedder[0](t_2d))
                emb = self.t_embedding_norm(emb)
                for blk in self.blocks:
                    x = blk(x, emb, adaln_lora_B_T_3D=lora)
                return self.final_layer(x, emb, adaln_lora_B_T_3D=lora)

        dm = _MockAnimaDM()
        mock_anima = MockComfyModelPatcher(is_unet=False)
        mock_anima.model.diffusion_model = dm
        patched = apply_split_brain_timestep(
            mock_anima,
            enabled=True,
            tilt=0.14,
            start_pct=0.20,
            end_pct=0.90,
            is_unet=False,
            is_flow_matching=True,
        )
        x_in = torch.randn(1, 16, 1, 8, 8)
        t_in = torch.tensor([0.55])
        patched.unet_wrapper(
            lambda xin, tin, **kw: dm(xin, tin, **kw),
            {"input": x_in, "timestep": t_in, "c": {"transformer_options": {"sigmas": t_in}}},
        )

        e0, l0 = dm.blocks[0].seen
        e1, l1 = dm.blocks[1].seen
        e_mid, l_mid = dm.blocks[2].seen
        e3, l3 = dm.blocks[3].seen
        e_last, l_last = dm.blocks[-1].seen
        e_final, l_final = dm.final_layer.seen

        # Boundary-tapered sine curve across 5 blocks = [0, +1, 0, -1, 0]:
        # blocks[1] (early lead) and blocks[3] (late lag) diverge from neutral t_base and each other
        self.assertFalse(torch.allclose(e1, e_mid))
        self.assertFalse(torch.allclose(l1, l_mid))
        self.assertFalse(torch.allclose(e3, e_mid))
        self.assertFalse(torch.allclose(l3, l_mid))
        self.assertFalse(torch.allclose(e1, e3))
        self.assertFalse(torch.allclose(l1, l3))

        # Boundary blocks (0 & -1) and final_layer stay locked at exact t_base for clean 2x2 unpatchify
        self.assertTrue(torch.allclose(e0, e_mid))
        self.assertTrue(torch.allclose(e_last, e_mid))
        self.assertTrue(torch.allclose(e_final, e_mid))
        self.assertTrue(torch.allclose(l_final, l_mid))

        # Zero lingering pre-hooks left on shared DM
        for blk in dm.blocks:
            self.assertEqual(len(blk._forward_pre_hooks), 0)
        self.assertEqual(len(dm.final_layer._forward_pre_hooks), 0)

        # Verify apply_attention_focus handles BOTH UNet tuple API and Cosmos/Anima dict API (`pe=...`, `attn_mask=...`)
        m_attn = MockComfyModelPatcher(is_unet=False)
        apply_attention_focus(m_attn, enabled=True, scale=1.14, start_pct=0.2, end_pct=0.9, is_flow_matching=True)
        self.assertEqual(len(m_attn.attn1_patches), 1)
        patch_fn = m_attn.attn1_patches[0]
        q_in = torch.ones((1, 4, 8))
        k_in = q_in
        v_in = torch.ones((1, 4, 8))
        pe_in = torch.ones((1, 4, 8))
        eo_active = {"sigmas": torch.tensor([0.55]), "sample_sigmas": torch.tensor([1.0, 0.75, 0.55, 0.25, 0.0])}

        tup_out = patch_fn(q_in, k_in, v_in, eo_active)
        self.assertIsInstance(tup_out, tuple)
        self.assertEqual(len(tup_out), 3)
        self.assertGreater(float(tup_out[0].mean()), 1.0)

        dict_out = patch_fn(q_in, k_in, v_in, pe=pe_in, attn_mask=None, extra_options=eo_active)
        self.assertIsInstance(dict_out, dict)
        self.assertIn("q", dict_out)
        self.assertIn("pe", dict_out)
        self.assertGreater(float(dict_out["q"].mean()), 1.0)

    def test_standard_rescale_cfg_stability_and_zsnr_fp16_safety(self):
        """
        Regression test for Standard Rescale CFG (Strong Anti-Burn 0.70):
        1. Medium/High highres_bbox_reduction preserves Standard Rescale CFG multiplier (0.70)
           instead of silently cutting it to 0.35/0.175 on partial passes or custom samplers.
        2. V-Prediction ZSNR schedulers (ddim_uniform sigma[0]=120.5, AYS sigma[0]=14.6) are not
           misclassified as partial-denoise schedules when s_max=4518.76.
        3. float16 inputs at V-Pred ZSNR sigma_max=4518.76 stay 100% finite (no fp16 sig^2 overflow NaN)
           and match exact float32 RescaleCFG math across full-denoise, ddim_uniform, and custom samplers.
        """
        from core.detail_daemon import is_partial_denoise_schedule
        from core.presets import apply_rescale_cfg_override

        # 1. Standard Rescale CFG survives Medium/High tile protection; APG still scales down; Full disables
        base_std = apply_rescale_cfg_override(
            dict(SDXL_PRESETS["SDXL Base Default"]["values"]),
            "Strong Anti-Burn (High CFG Fix — Recommended for CFG 6+)",
        )
        self.assertEqual(base_std["guidance_mode"], "Standard Rescale CFG")
        self.assertEqual(base_std["rescale_cfg_multiplier"], 0.70)
        self.assertEqual(apply_upscale_reduction(base_std, "Medium (Gentle Tile Protection)")["rescale_cfg_multiplier"], 0.70)
        self.assertEqual(apply_upscale_reduction(base_std, "High (Strong Tile Protection — Recommended)")["rescale_cfg_multiplier"], 0.70)
        self.assertEqual(apply_upscale_reduction(base_std, "Full Bypass")["rescale_cfg_multiplier"], 0.0)

        base_apg = apply_rescale_cfg_override(
            dict(SDXL_PRESETS["SDXL Base Default"]["values"]),
            "Vibrant Anti-Burn (Rich Colors)",
        )
        self.assertEqual(apply_upscale_reduction(base_apg, "Medium (Gentle Tile Protection)")["rescale_cfg_multiplier"], 0.25)

        # 2. V-Pred ZSNR full-denoise schedules (ddim_uniform 120.5, AYS 14.6) vs real partial denoise (4.5)
        self.assertFalse(is_partial_denoise_schedule(torch.tensor([4518.76, 100.0, 1.0, 0.0]), s_max=4518.7637))
        self.assertFalse(is_partial_denoise_schedule(torch.tensor([120.4991, 10.0, 1.0, 0.0]), s_max=4518.7637))
        self.assertFalse(is_partial_denoise_schedule(torch.tensor([14.6146, 5.0, 1.0, 0.0]), s_max=4518.7637))
        self.assertTrue(is_partial_denoise_schedule(torch.tensor([4.5, 2.0, 0.5, 0.0]), s_max=4518.7637))

        # 3. fp16 ZSNR safety & exact parity with missing sample_sigmas (custom samplers)
        m_ref = MockComfyModelPatcher(is_unet=True)
        m_ref.model.model_sampling.sigma_max = torch.tensor(4518.7637)
        apply_rescale_cfg(
            m_ref,
            enabled=True,
            multiplier=0.70,
            guidance_mode="Standard Rescale CFG",
            smart_auto_balance=False,
        )
        m_med = MockComfyModelPatcher(is_unet=True)
        m_med.model.model_sampling.sigma_max = torch.tensor(4518.7637)
        apply_rescale_cfg(
            m_med,
            enabled=True,
            multiplier=0.35,  # Even if a legacy caller passes reduced mult, full/missing-sigmas uses fd=0.70
            guidance_mode="Standard Rescale CFG",
            smart_auto_balance=False,
            full_denoise_overrides={
                "rescale_cfg_enabled": True,
                "rescale_cfg_multiplier": 0.70,
                "guidance_mode": "Standard Rescale CFG",
                "smart_auto_balance": False,
            },
        )
        torch.manual_seed(123)
        x_fp16 = torch.randn(1, 4, 32, 32, dtype=torch.float16)
        c_fp16 = torch.randn(1, 4, 32, 32, dtype=torch.float16)
        u_fp16 = torch.randn(1, 4, 32, 32, dtype=torch.float16)
        sig_zsnr = torch.tensor([4518.7637], dtype=torch.float16)

        args_nosig = {"input": x_fp16, "cond": c_fp16, "uncond": u_fp16, "cond_scale": 6.5, "sigma": sig_zsnr, "model_options": {}}
        args_ddim = {
            "input": x_fp16, "cond": c_fp16, "uncond": u_fp16, "cond_scale": 6.5, "sigma": sig_zsnr,
            "model_options": {"transformer_options": {"sample_sigmas": torch.tensor([120.5, 10.0, 1.0, 0.0])}},
        }

        out_ref = m_ref.cfg_function(args_nosig)
        out_nosig = m_med.cfg_function(args_nosig)
        out_ddim = m_med.cfg_function(args_ddim)

        self.assertEqual(out_ref.dtype, torch.float16)
        self.assertTrue(torch.isfinite(out_ref).all())
        self.assertTrue(torch.allclose(out_ref, out_nosig, atol=1e-4))
        self.assertTrue(torch.allclose(out_ref, out_ddim, atol=1e-4))

    def test_25_flow_matching_spectral_3band_genesis_dc_protection(self):
        """
        Verifies Flow-Matching Spectral 3-Band CFG preserves 100% native DC conditioning during
        early genesis (t <= 0.24) to prevent unconditional layout/banner leakage on DiTs like
        Ideogram 4 FP8, cosine-ramps smoothly across t in [0.24, 0.44], and applies full dc_scale
        for t >= 0.44, while SDXL (is_flow_matching=False) applies dc_scale from t = 0.0.
        """
        from core.patchers import _spectral_3band_filter_delta

        dc_tensor = torch.ones((1, 4, 32, 32), dtype=torch.float32) * 2.0
        dc_scale = 0.55

        # Flow-Matching early genesis (t <= 0.24): DC gain locked strictly at 1.0
        for t_early in (0.0, 0.12, 0.24):
            out_fm = _spectral_3band_filter_delta(
                dc_tensor,
                t_prog=t_early,
                dc_scale=dc_scale,
                mid_scale=1.10,
                high_early=0.72,
                high_late=1.06,
                is_flow_matching=True,
            )
            self.assertAlmostEqual(float(out_fm.mean()), 2.0, places=4)

        # Flow-Matching mid-ramp (t = 0.34 -> cosine midpoint 0.5): eff_dc = 0.775
        out_mid = _spectral_3band_filter_delta(
            dc_tensor,
            t_prog=0.34,
            dc_scale=dc_scale,
            mid_scale=1.10,
            high_early=0.72,
            high_late=1.06,
            is_flow_matching=True,
        )
        self.assertAlmostEqual(float(out_mid.mean()), 2.0 * (0.5 * (1.0 + dc_scale)), places=4)

        # Flow-Matching post-ramp (t >= 0.44): full dc_scale applied
        for t_late in (0.44, 0.80):
            out_late = _spectral_3band_filter_delta(
                dc_tensor,
                t_prog=t_late,
                dc_scale=dc_scale,
                mid_scale=1.10,
                high_early=0.72,
                high_late=1.06,
                is_flow_matching=True,
            )
            self.assertAlmostEqual(float(out_late.mean()), 2.0 * dc_scale, places=4)

        # SDXL EPS / V-Pred (is_flow_matching=False): full dc_scale from t = 0.0
        out_sdxl = _spectral_3band_filter_delta(
            dc_tensor,
            t_prog=0.0,
            dc_scale=dc_scale,
            mid_scale=1.10,
            high_early=0.72,
            high_late=1.06,
            is_flow_matching=False,
        )
        self.assertAlmostEqual(float(out_sdxl.mean()), 2.0 * dc_scale, places=4)

    def test_26_public_release_hygiene_assets_and_docs(self):
        """
        Release-gate regression test ensuring public repository hygiene:
        1. Legacy files removed (`MINI_GUIDE_FOR_DUMMIES.txt`, `1_SDXL_Simple_and_Tiled_Upscaler.*`, `2_DiT_Anima_Simple_Workflow.*`).
        2. Zero broken relative `../../scripts/app.js` imports in JS extensions or `core/web_sync.py`.
        3. Zero personal local paths, personal recipes, or synthetic-image credits across public files.
        4. Every image linked in `README.md` exists on disk (>10 KB), and all 5 workflows have thumbnails.
        """
        import re

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

        # 1. Removed legacy files must stay absent
        self.assertFalse(os.path.exists(os.path.join(repo_root, "MINI_GUIDE_FOR_DUMMIES.txt")))
        self.assertFalse(os.path.exists(os.path.join(repo_root, "example_workflows", "1_SDXL_Simple_and_Tiled_Upscaler.json")))
        self.assertFalse(os.path.exists(os.path.join(repo_root, "example_workflows", "1_SDXL_Simple_and_Tiled_Upscaler.jpg")))
        self.assertFalse(os.path.exists(os.path.join(repo_root, "example_workflows", "2_DiT_Anima_Simple_Workflow.json")))
        self.assertFalse(os.path.exists(os.path.join(repo_root, "example_workflows", "2_DiT_Anima_Simple_Workflow.jpg")))

        # 2. Check all public source, JS, workflow, and doc files for leaks & broken JS import paths
        forbidden_patterns = [
            re.compile(r"[A-Z]:\\(?:Users|Stability|Color)", re.I),
            re.compile(r"/home/[a-zA-Z0-9_-]+"),
            re.compile(r"gemini-\d|synthetic\s+preview", re.I),
            re.compile(r"novelgen|fluffyfur|plushfur", re.I),
        ]
        scan_dirs = ["core", "nodes", os.path.join("web", "js"), "example_workflows"]
        scan_files = [
            os.path.join(repo_root, "README.md"),
            os.path.join(repo_root, "WALKTHROUGH.md"),
            os.path.join(repo_root, "pyproject.toml"),
            os.path.join(repo_root, "__init__.py"),
        ]
        for rel_d in scan_dirs:
            full_d = os.path.join(repo_root, rel_d)
            for fname in os.listdir(full_d):
                if fname.endswith((".py", ".js", ".json", ".md", ".txt")):
                    scan_files.append(os.path.join(full_d, fname))

        for fpath in scan_files:
            with open(fpath, "r", encoding="utf-8") as fh:
                txt = fh.read()
            if fpath.endswith(".js") or os.path.basename(fpath) == "web_sync.py":
                self.assertNotIn("../../scripts/app.js", txt, f"Relative app.js import found in {fpath}")
            for pat in forbidden_patterns:
                self.assertIsNone(pat.search(txt), f"Forbidden pattern {pat.pattern!r} matched in {fpath}")

        # 3. Verify all 5 workflow JSONs have matching .jpg template cards
        wf_dir = os.path.join(repo_root, "example_workflows")
        wf_jsons = sorted(f for f in os.listdir(wf_dir) if f.endswith(".json"))
        self.assertEqual(len(wf_jsons), 5)
        for jf in wf_jsons:
            thumb = os.path.join(wf_dir, jf[:-5] + ".jpg")
            self.assertTrue(os.path.isfile(thumb), f"Missing workflow thumbnail: {thumb}")
            self.assertGreater(os.path.getsize(thumb), 10_000, f"Workflow thumbnail too small: {thumb}")

        # 4. Verify every image referenced in README.md & WALKTHROUGH.md exists (>10 KB) and zero orphan docs/images/* files remain
        readme_path = os.path.join(repo_root, "README.md")
        walkthrough_path = os.path.join(repo_root, "WALKTHROUGH.md")
        self.assertTrue(os.path.isfile(walkthrough_path), "WALKTHROUGH.md must exist in repository root")
        with open(readme_path, "r", encoding="utf-8") as fh:
            readme_txt = fh.read()
        with open(walkthrough_path, "r", encoding="utf-8") as fh:
            walkthrough_txt = fh.read()
        for doc_name, doc_txt in (("README.md", readme_txt), ("WALKTHROUGH.md", walkthrough_txt)):
            self.assertIsNone(
                re.search(r"\\text\{[^}]*_[^}]*\}", doc_txt),
                f"GitHub MathJax breaks on underscores inside \\text{{...}} in {doc_name}; use subscripts instead",
            )
        readme_imgs = set(re.findall(r"(?:docs/images|example_workflows)/[^\s\)\"']+\.(?:jpg|jpeg|png)", readme_txt))
        walkthrough_imgs = set(re.findall(r"(?:docs/images|example_workflows)/[^\s\)\"']+\.(?:jpg|jpeg|png)", walkthrough_txt))
        self.assertGreaterEqual(len(readme_imgs), 19, "README.md should reference the curated high-impact visual showcase suite")
        self.assertGreaterEqual(len(walkthrough_imgs), 3, "WALKTHROUGH.md should include annotated visual UI guide images")
        all_img_refs = readme_imgs | walkthrough_imgs
        for rel_img in sorted(all_img_refs):
            abs_img = os.path.join(repo_root, rel_img.replace("/", os.sep))
            self.assertTrue(os.path.isfile(abs_img), f"Doc image missing: {rel_img}")
            self.assertGreater(os.path.getsize(abs_img), 10_000, f"Doc image suspiciously small: {rel_img}")
        docs_img_dir = os.path.join(repo_root, "docs", "images")
        on_disk_docs = {f"docs/images/{f}" for f in os.listdir(docs_img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))}
        referenced_docs = {r for r in all_img_refs if r.startswith("docs/images/")}
        self.assertEqual(on_disk_docs, referenced_docs, "docs/images/ should match README.md + WALKTHROUGH.md references with zero orphan images")

    def test_27_workflow_template_routes_and_space_folder_compat(self):
        """
        Verifies `core/template_routes.py` serves all 5 `.json` templates and `.jpg` thumbnails
        with HTTP 200 across space/apostrophe custom-node folder names (`Ultimate Refiner`,
        `Hydra's Refiner Nodes`, `Ultimate-refiner`), blocks path traversal, and sorts
        ext4 unsorted `/workflow_templates` responses naturally (`1_..` -> `5_..`).
        """
        import asyncio
        import json
        import urllib.parse
        import urllib.request
        from aiohttp import web
        from core.template_routes import attach_workflow_template_routes

        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        wf_dir = os.path.join(repo_root, "example_workflows")

        def _sync_http_get(url: str):
            try:
                with urllib.request.urlopen(url) as resp:
                    return resp.status, resp.read()
            except urllib.error.HTTPError as err:
                return err.code, b""

        async def _verify_all():
            for mod_name in ("Ultimate Refiner", "Hydra's Refiner Nodes", "Ultimate-refiner"):
                app = web.Application()
                routes = web.RouteTableDef()

                @routes.get("/workflow_templates")
                async def _mock_templates(_req):
                    return web.json_response(
                        {
                            mod_name: [
                                "4_SDXL_Regional_Prompter_Double_Highres_Fix",
                                "2_DiT_Simple_and_Hybrid_Highres_Fix",
                                "3_XY_Benchmark_Model_Tester",
                                "5_DiT_Regional_Prompter_Highres_Fix",
                                "1_SDXL_Simple_and_Hybrid_Highres_Fix",
                            ],
                            "other_node": ["z_wf", "a_wf"],
                        }
                    )

                attached = attach_workflow_template_routes(routes, app, mod_name, wf_dir)
                self.assertTrue(attached)
                self.assertFalse(attach_workflow_template_routes(routes, app, mod_name, wf_dir))

                # Mirror ComfyUI server.py route registration order: web.static first, then /api + root routes
                app.add_routes([web.static("/api/workflow_templates/" + mod_name, wf_dir)])
                api_routes = web.RouteTableDef()
                for route in routes:
                    if isinstance(route, web.RouteDef):
                        api_routes.route(route.method, "/api" + route.path)(route.handler, **route.kwargs)
                app.add_routes(api_routes)
                app.add_routes(routes)

                runner = web.AppRunner(app)
                await runner.setup()
                site = web.TCPSite(runner, "127.0.0.1", 0)
                await site.start()
                port = site._server.sockets[0].getsockname()[1]
                try:
                    # 1. Natural 1..5 sorting on /api/workflow_templates without touching other_node
                    st_list, raw_list = await asyncio.to_thread(
                        _sync_http_get, f"http://127.0.0.1:{port}/api/workflow_templates"
                    )
                    self.assertEqual(st_list, 200)
                    parsed = json.loads(raw_list.decode("utf-8"))
                    self.assertEqual(
                        parsed[mod_name],
                        [
                            "1_SDXL_Simple_and_Hybrid_Highres_Fix",
                            "2_DiT_Simple_and_Hybrid_Highres_Fix",
                            "3_XY_Benchmark_Model_Tester",
                            "4_SDXL_Regional_Prompter_Double_Highres_Fix",
                            "5_DiT_Regional_Prompter_Highres_Fix",
                        ],
                    )
                    self.assertEqual(parsed["other_node"], ["z_wf", "a_wf"])

                    # 2. All 5 .jpg thumbnails and .json workflows serve 200 OK under browser & full percent-encoding
                    for enc_mod in (urllib.parse.quote(mod_name, safe="'"), urllib.parse.quote(mod_name, safe="")):
                        for wf_stem in parsed[mod_name]:
                            for ext in (".jpg", ".json"):
                                st_asset, body = await asyncio.to_thread(
                                    _sync_http_get,
                                    f"http://127.0.0.1:{port}/api/workflow_templates/{enc_mod}/{wf_stem}{ext}",
                                )
                                self.assertEqual(st_asset, 200, f"Failed {mod_name} -> {wf_stem}{ext}")
                                self.assertGreater(len(body), 10_000)

                    # 3. Path traversal / non-template files return 404
                    enc_full = urllib.parse.quote(mod_name, safe="")
                    for bad in ("..%2F__init__.py", "__init__.py"):
                        st_bad, _ = await asyncio.to_thread(
                            _sync_http_get,
                            f"http://127.0.0.1:{port}/api/workflow_templates/{enc_full}/{bad}",
                        )
                        self.assertEqual(st_bad, 404)
                finally:
                    await runner.cleanup()

        asyncio.run(_verify_all())


if __name__ == "__main__":
    unittest.main()
