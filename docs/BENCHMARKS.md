# Benchmark Reproducibility Log (Models, Prompts & Settings)

Every comparison, magnified macro cutout, upscale benchmark, and workflow thumbnail in **Hydra's Refiner Nodes (`Ultimate Refiner`)** was generated locally in ComfyUI using fixed seeds and zero post-processing outside the documented nodes.

*(Return to [README.md](../README.md))*

---

## Generated Showcases (11 Visuals)

1. **[`hero_sdxl_before_after.jpg`](images/hero_sdxl_before_after.jpg)** (`3WolfMondAI-SDG v1.0`, SDXL V-Prediction + ZSNR via `Smart Loader` + `LoRA Stacker`: Custom Style LoRA @ `0.85`, Fur Enhancer LoRA @ `0.60`)
   * **Comparison:** Raw Baseline (`Off`) vs. `SDXL (Simple)` (`Anime - High` + `Spectral 3-Band` + `Split-Brain +0.14` + `FreeU Subtle Depth`) vs. `+ Highres Fix (Hybrid) 1.75x` (`2x Double Pass`, `4x-AnimeSharp`, `denoise=0.36/0.26`, `Crisp` detail, `Balanced` protection)
   * **Seed / Sampler / Resolution:** Seed `418207` | `30` base + `16` hires steps | CFG `6.5` base / `5.2` hires | `euler_ancestral` / `sgm_uniform` | `896×1152 → 1568×2016`
   * **Positive:** `masterpiece, best quality, newest, safe, <style_lora_triggers>, solo, female, anthro, arctic wolf, white fur, silver fur, fluffy, thick fur, amber eyes, upper body, portrait, navy hooded cloak, gold embroidery, fur-trimmed cloak, brown leather tunic, high collar, belt, gloves, holding lantern, glowing lantern, snowy pine forest, twilight, falling snow, warm rim lighting, depth of field, sharp focus, fully clothed`
   * **Negative:** `worst quality, bad quality, nsfw, explicit, questionable, nudity, naked, sexually suggestive, lingerie, underwear, revealing clothing, gore, lowres, blurry, watermark, text, signature, extra fingers, bad anatomy, human face, human ears, human skin`

2. **[`hero_dit_krea2_before_after.jpg`](images/hero_dit_krea2_before_after.jpg)** (`Krea 2 Turbo INT8` + `Qwen3-VL 4B FP8` + `Wan 2.1 VAE`, 8-Step Distilled `CFG = 1.0` DiT)
   * **Comparison:** 1 MP Base Pass (`1024×1024` Lanczos reference) vs. `+ DiT Highres Fix (Hybrid) 2.0x` (`2048×2048`, `2x Double Pass`, `6+6` steps, `CFG = 1.0`, `denoise=0.36/0.26`, `Crisp` detail, `Balanced` protection)
   * **Seed / Sampler / Resolution:** Seed `505921` | `8` base + `6+6` hires steps | CFG `1.0` | `euler` / `simple` | `1024×1024 → 2048×2048`
   * **Positive:** `Editorial medium-format close-up film portrait of a young botanist woman inside a sunlit Victorian glass greenhouse, wearing a camel corduroy overshirt and olive waxed field jacket over a linen collar, examining dewy emerald fern fronds, warm morning sunlight catching natural freckles, sharp hazel iris reflections, fine eyelashes, tactile corduroy ribs and delicate water droplets on fern veins, Hasselblad 80mm f/2.8 lens, authentic Kodak Portra film grain. Strictly PG-13 SFW framing, fully clothed subjects, no nudity, no suggestive content.`

3. **[`style_steering_showcase.jpg`](images/style_steering_showcase.jpg)** (Row 1: `WAI-Illustrious-SDXL v17.0` | Row 2: `RealVisXL V5.0`)
   * **Row 1 (`WAI-Illustrious-SDXL v17.0`, Modern Anime):** `Baseline (Off)` vs. `SDXL (Simple)` (`Anime - High` + `Split-Brain +0.14` + `FreeU Balanced Pop`, `hf_noise=Off`) | Seed `612409`, `28` steps, CFG `6.0`, `euler` / `sgm_uniform`, `896×1152`
     * **Positive:** `masterpiece, best quality, amazing quality, newest, safe, general, solo, female, close-up, upper body, long platinum blonde hair, braided hair, emerald eyes, ornate silver paladin armor, gold filigree engraving, royal blue cape, high collar blouse, crystal brooch, sunlit gothic cathedral courtyard, floating white petals, dramatic sunlight, depth of field, sharp focus, fully clothed`
   * **Row 2 (`RealVisXL V5.0`, DSLR Photorealism):** `Baseline (Off)` vs. `SDXL (Simple)` (`Realism - High` + `Split-Brain +0.14`) | Seed `741822`, `28` steps, CFG `5.5`, `dpmpp_2m` / `karras`, `896×1152`
     * **Positive:** `raw candid 85mm DSLR close-up portrait of a weathered Scottish lighthouse keeper in his 40s, salt-and-pepper beard, piercing hazel eyes, natural weathered skin, wearing a thick navy cable-knit wool sweater and olive waxed canvas storm coat with brass button collar, overcast coastal daylight, shallow depth of field, sharp focus on eyes, authentic film photography, fully clothed, safe`

4. **[`xy_rescale_cfg_modes.jpg`](images/xy_rescale_cfg_modes.jpg)** (`NoobAI-XL V-Pred v1.0`, `V-Prediction + ZSNR` via `Smart Loader`)
   * **Comparison:** Elevated CFG `8.5` — `Off` vs. `Mild Anti-Burn (0.35)` vs. `Strong Anti-Burn (0.70)` vs. `Spectral 3-Band Strong` | Seed `707331`, `28` steps, `euler_ancestral` / `sgm_uniform`, `896×1152`
   * **Positive:** `masterpiece, best quality, newest, safe, solo, female, sunlit portrait, bright golden sunlight streaming through stained glass windows, white silk blouse with gold trim, navy waistcoat, warm glowing amber highlights, crisp shadow contrast, fully clothed`

5. **[`xy_cads_weirdness.jpg`](images/xy_cads_weirdness.jpg)** (`WAI-Illustrious-SDXL v17.0`)
   * **Comparison:** `Off (Strict Prompt Match)` vs. `CADS: High Variation` vs. `Weirdness: Subtle Creative Flair` vs. `Weirdness: Bold Scene Re-Mix` | Seed `519204`, `28` steps, CFG `6.0`, `euler_ancestral` / `sgm_uniform`, `896×1152`
   * **Positive:** `masterpiece, best quality, amazing quality, newest, safe, general, solo, female, upper body, silver bob hair, amber eyes, crimson techwear jacket, black turtleneck, dark tactical trousers, gloves, holding glowing cyan katana hilt, rainy cyberpunk neon street at night, wet asphalt reflections, dramatic lighting, fully clothed`

6. **[`hybrid_vs_tiled_ghosting.jpg`](images/hybrid_vs_tiled_ghosting.jpg)** (`Hassaku XL Illustrious v3.4` + `4x-AnimeSharp`)
   * **Comparison:** Standard Pixel-Tiled Upscaling (`512×512` tiles, `denoise=0.48`, `16` steps, `40.7s`) vs. `Highres Fix (Hybrid)` (`2x Double Pass`, `denoise=0.42/0.28`, `Balanced` protection & detail, `20.0s`) | Seed `884422`, `1216×832 → 2432×1664`
   * **Positive:** `masterpiece, best quality, newest, safe, solo, female, hooded traveler wearing a dark green cloak and boots, holding a wooden walking staff, standing on the left edge of a grassy rocky cliff overlooking a wide empty sunlit valley, vast open blue sky with soft clouds, distant misty mountains, granite boulders and sparse bushes, wide landscape framing, fully clothed`

7. **[`hybrid_hires_comparison.jpg`](images/hybrid_hires_comparison.jpg)** (Row 1: `WAI-Illustrious-SDXL v17.0` | Row 2: `3WolfMondAI-SDG v1.0` + Custom Style & Fur Enhancer LoRAs)
   * **Row 1:** 1 MP Base Lanczos vs. `Highres Fix (Hybrid) 2.0x` (`2x Double Pass` + `4x-AnimeSharp`, `denoise=0.38/0.28`, `896×1152 → 1792×2304`, seed `612409`, same prompt as #3 Row 1).
   * **Row 2:** `structure_protection: Off` vs. `Strong` under extreme `denoise = 0.68` (`1.75x`, `896×1152 → 1568×2016`, base seed `418207`, hires seed `418226`, same prompt & LoRAs as #1).

8. **[`color_lighting_presets_grid.jpg`](images/color_lighting_presets_grid.jpg)** & **[`color_match_before_after.jpg`](images/color_match_before_after.jpg)** (`RealVisXL V5.0` → Live GPU `UltimateRefinerColorSimple`)
   * **Seed / Sampler / Resolution:** Seed `660912` | `28` steps | CFG `5.5` | `dpmpp_2m` / `karras` | `1216×832`
   * **Positive:** `Cinematic film still, wide medium shot of a clockmaker artisan in a layered tweed vest and linen shirt inside a stone-and-oak workshop, examining an intricate glowing brass and cyan glass astrolabe on a workbench, warm lantern rim lighting, deep shadows, neutral balanced exposure, 35mm lens, fully clothed`

9. **[`regional_prompter_showcase.jpg`](images/regional_prompter_showcase.jpg)** (`WAI-Illustrious-SDXL v17.0` + Per-Region Hook-LoRAs: Custom Style LoRA @ `0.75` & Fur Enhancer LoRA @ `0.55` isolated to Region 1)
   * **Seed / Sampler / Resolution:** Seed `334912` | `28` base + `14` hires steps | CFG `6.0` / `5.2` | `euler_ancestral` / `sgm_uniform` | `1216×832 → 1824×1248` (`base_weight=0.18`, `anti_bleed_strength=0.48`, `feather=0.09`, `end_step=0.82`)
   * **Global:** `masterpiece, best quality, amazing quality, newest, safe, general, duo, upper body, sunlit medieval stone guild courtyard, warm golden afternoon light, detailed architecture, fully clothed`
   * **Region 1 (Left — Isolated Style & Fur Enhancer LoRAs):** `<style_lora_triggers>, male, anthro, wolf, silver fur, white fur, fluffy, thick fur, wolf ears, wolf snout, amber eyes, emerald green hooded ranger cloak, brown leather chestplate, belt, holding wooden bow, calm expression, standing, fully clothed`
   * **Region 2 (Right — No Fur LoRA):** `female, human, clear human face, long crimson red hair, sapphire blue eyes, gleaming silver knight plate armor with gold filigree, white shoulder cape over navy tunic, holding steel longsword, warm confident smile, standing, fully clothed`

10. **[`dit_regional_prompter_showcase.jpg`](images/dit_regional_prompter_showcase.jpg)** (`Krea 2 Turbo INT8` + `Qwen3-VL 4B FP8` + `Wan 2.1 VAE`, 1-Pass Joint-Attention, `8` Base + `6` Hires Steps, `CFG = 1.0`, `1344×768 → 2016×1152`)
    * **Row 1 (3-Artisan Conservatory Photorealism, Seed `509831`):** 3-column layout (`0.02..0.32`, `0.35..0.65`, `0.68..0.98`), `base_weight=0.35`, `anti_bleed_strength=0.35`, `feather=0.12`, `end_step=0.78` + `1.5× DiT Highres Fix` (`denoise=0.34`).
      * **Global:** `Editorial medium-format film photograph inside a sunlit historic brick conservatory courtyard, natural morning light, stone floor, glass roof windows, 50mm lens, authentic film grain. Strictly PG-13 SFW framing, fully clothed subjects, no nudity, no suggestive content.`
      * **Regions 1 / 2 / 3:** Crimson-coat botanist holding brass watering can (`R1`) | Emerald-tweed bearded clockmaker holding golden pocket chronometer (`R2`) | Cobalt-apron ceramicist holding white porcelain vase (`R3`).
    * **Row 2 (Mixed Anthro + Human Sky-Galleon Spatial Control, Seed `618420`):** 2-column layout (`0.03..0.46`, `0.54..0.97`), `base_weight=0.30`, `anti_bleed_strength=0.38`, `feather=0.11`, `end_step=0.80` + `1.5× DiT Highres Fix` (`denoise=0.34`).
      * **Global:** `High-detail cinematic fantasy concept illustration on the wooden teak deck of a Victorian sky-galleon airship sailing above a golden sunset sea of clouds, warm golden hour sunlight, rich painterly material texture. Strictly PG-13 SFW framing, fully clothed subjects, no nudity, no suggestive content.`
      * **Region 1 (Left):** `a single anthropomorphic golden lion airship captain standing upright, thick tawny lion mane, golden fur, feline muzzle, amber eyes, brass aviator goggles resting on his forehead, wearing a dark navy blue wool naval greatcoat with gold shoulder epaulets over a buttoned cream waistcoat, holding a polished brass spyglass, noble expression, fully clothed`
      * **Region 2 (Right):** `a single young human woman sky-navigator standing upright, braided platinum silver hair, clear human face, sapphire blue eyes, wearing a crimson red leather flight jacket with cream shearling collar over a high-collar charcoal tunic and leather gloves, holding an ornate glowing cyan glass astrolabe compass, warm confident smile, fully clothed`

11. **[`kromoss_native_bbox_showcase.jpg`](images/kromoss_native_bbox_showcase.jpg)** (`kromoss_bf16_OPD-priming` + `Custom Style OPD LoRA (0.85)` + `8-Step OPD Turbo (1.0)`, Single-Pass Native `abs_centralized / yxyx` BBox, `8` Steps, `CFG = 1.0`, `euler / simple`, `1216×832`) — 4-scene Anthro Pitchdeck verifying nested held props, `"FOX & HEARTH"` literal text rendering, multi-species duo + center prop, dual nested sub-boxes, and 3-panel comic strips.

## UI & Diagnostic Captures (11 Files)

* [`ui_inpaint_studio.jpg`](images/ui_inpaint_studio.jpg) & [`ui_inpaint_studio_compare.jpg`](images/ui_inpaint_studio_compare.jpg) (Live Right-Click Inpaint Studio captured on `3wolfmondaiSDG_v10.safetensors` `V-Prediction + ZSNR`, `3wolf / Furry V-Pred` built-in Style, local prompt `red knit scarf, cozy wool scarf wrapped around neck, warm golden lighting`, `Keep Paint-Over (Refine)` + `Differential Diffusion`, `60%` step-based strength = `14/24` steps, `Auto (Smart Match)` `Crop 448×448 → Work 640×640`, `2` variations in `10.83s` on RTX 5090, Variation `#2` seed `465480892`)
* [`diagnostic_telemetry_chart.jpg`](images/diagnostic_telemetry_chart.jpg) ([`core/diagnostics.py`](../core/diagnostics.py))
* [`ui_regional_prompter_studio.jpg`](images/ui_regional_prompter_studio.jpg), [`ui_dit_kromoss_regional_studio.jpg`](images/ui_dit_kromoss_regional_studio.jpg), [`ui_smart_loader_lora_stacker.jpg`](images/ui_smart_loader_lora_stacker.jpg)
* [`workflow_1_sdxl_hybrid.jpg`](images/workflow_1_sdxl_hybrid.jpg) – [`workflow_5_kromoss_moss_bbox.jpg`](images/workflow_5_kromoss_moss_bbox.jpg) (captured at full high-DPI resolution directly from live ComfyUI `v0.48.0`)
