# Ultimate Refiner — Step-by-Step Visual Walkthrough

[← Back to Main Showcase & Benchmarks (`README.md`)](README.md)

This guide walks through **Hydra's Refiner Nodes (`Ultimate Refiner`)** in plain English—from opening your first built-in template to wiring whole-canvas **Hybrid Highres Fix**, isolating character LoRAs inside **Regional Prompter Studio**, and fixing common SDXL / Flow-Matching DiT pitfalls.

---

## Table of Contents

1. [30-Second Quick Start — Which Workflow Should I Open?](#1-30-second-quick-start--which-workflow-should-i-open)
2. [Loading Models, LoRAs & Resolutions (`Smart Loader` + `LoRA Stacker`)](#2-loading-models-loras--resolutions-smart-loader--lora-stacker)
3. [Steering Your Base Pass (`SDXL Simple` & `DiT Simple`)](#3-steering-your-base-pass-sdxl-simple--dit-simple)
4. [Upscaling Without Seams or Ghosting (`Highres Fix (Hybrid)`)](#4-upscaling-without-seams-or-ghosting-highres-fix-hybrid)
5. [Multi-Character Scenes & Isolated LoRAs (`Regional Prompter Studio`)](#5-multi-character-scenes--isolated-loras-regional-prompter-studio)
6. [10 ms Final Polish & Palette Restoration (`Color & Lighting`)](#6-10-ms-final-polish--palette-restoration-color--lighting)
7. [Testing Any Checkpoint in 1 Click (`XY Benchmark` Nodes)](#7-testing-any-checkpoint-in-1-click-xy-benchmark-nodes)
8. [Troubleshooting & Common Mistakes Cheat Sheet](#8-troubleshooting--common-mistakes-cheat-sheet)

---

## 1. 30-Second Quick Start — Which Workflow Should I Open?

You do **not** need to build graphs from scratch. After installing `Ultimate Refiner` and restarting ComfyUI:

1. Click **Workflow → Browse Templates → Ultimate Refiner** in ComfyUI's top-left menu *(or drag any `.json` from [`example_workflows/`](example_workflows/) onto the canvas)*.
2. Pick the template that matches what you want to create:

| Your Goal | Template to Open | Key Nodes Used |
| :--- | :--- | :--- |
| **Single-subject or standard SDXL scene** *(Illustrious, NoobAI, Pony, Anthro, Photoreal)* + crisp 1.5×–2.5× upscale | **[`1_SDXL_Simple_and_Hybrid_Highres_Fix.json`](example_workflows/1_SDXL_Simple_and_Hybrid_Highres_Fix.json)** | `LoRA Stacker` → `Smart Loader` → `SDXL (Simple)` → `Highres Fix (Hybrid)` → `Color & Lighting` |
| **Flow-Matching DiT scene** *(Krea 2, Flux 1/2, Qwen-Image, Anima, Lumina 2, SD3.5, Wan)* + DiT upscale | **[`2_DiT_Simple_and_Hybrid_Highres_Fix.json`](example_workflows/2_DiT_Simple_and_Hybrid_Highres_Fix.json)** | `Smart Loader (DiT)` → `DiT (Simple)` → `DiT Highres Fix (Hybrid)` → `Color & Lighting` |
| **Test which Refiner preset suits a new checkpoint** on one seed-locked contact sheet | **[`3_XY_Benchmark_Model_Tester.json`](example_workflows/3_XY_Benchmark_Model_Tester.json)** | `Smart Loader` → `XY Grid Benchmark` *(4-panel preset comparison out of the box)* |
| **2+ characters, mixed species, or separate character LoRAs on SDXL** + 2× upscale | **[`4_SDXL_Regional_Prompter_Double_Highres_Fix.json`](example_workflows/4_SDXL_Regional_Prompter_Double_Highres_Fix.json)** | `Regional Prompter (Studio)` → `SDXL (Simple)` → `Highres Fix (Hybrid)` |
| **2+ characters or spatial layout control on Flow-Matching DiTs** *(Krea 2, Flux, Qwen, Anima)* | **[`5_DiT_Regional_Prompter_Highres_Fix.json`](example_workflows/5_DiT_Regional_Prompter_Highres_Fix.json)** | `DiT Regional Prompter (Studio)` → `DiT (Simple)` → `DiT Highres Fix (Hybrid)` |

> [!TIP]
> **First-Run Checklist on Any Template:**
> 1. Select your installed checkpoint (or DiT UNET / Text Encoder / VAE) in **`Smart Loader`** or **`Regional Prompter`**.
> 2. Set **`steps`**, **`cfg`**, **`sampler_name`**, and **`scheduler`** on the **`KSampler`** according to your model author's recommended settings.
> 3. Click **Run**. Optional pixel upscaler loaders (`UpscaleModelLoader`) come **bypassed (`Ctrl + B`) by default** so every template runs immediately using built-in Lanczos scaling even if you have zero extra ESRGAN models installed.

---

## 2. Loading Models, LoRAs & Resolutions (`Smart Loader` + `LoRA Stacker`)

Instead of wiring separate Checkpoint, UNET, DualCLIP, VAE, CLIP Skip, V-Prediction, LoRA, and Positive/Negative CLIP Text Encode nodes, **`Smart Loader`**, **`LoRA Stacker`**, and **`Resolution Selector`** handle the entire front end cleanly.

<p align="center">
  <img src="docs/images/ui_smart_loader_lora_stacker.jpg" alt="Smart Loader and LoRA Stacker SDXL vs DiT Modes" width="100%" />
</p>

### Step-by-Step Setup

1. **Choose `model_mode` on `Ultimate Refiner - Smart Loader`:**
   * **`SDXL Checkpoint (All-in-One)`:** Hides DiT fields automatically. Pick your `.safetensors` file in `ckpt_name`.
     * **Standard EPS Checkpoints** *(Illustrious, Pony, RealVisXL, NoobAI-EPS)*: Leave `sampling_type` on **`Auto (Checkpoint Default)`**.
     * **V-Prediction Checkpoints** *(NoobAI-VPred, 3WolfMondAI, Illustrious V-Pred merges)*: Set `sampling_type` to **`V-Prediction + ZSNR`**. *(Leaving a V-Pred model on EPS produces flat, grey, washed-out images!)*
     * Leave `clip_skip` on **`Auto (-2 SDXL / -1 Other)`** and `vae_name` on **`Baked VAE`** unless you prefer an external VAE.
   * **`DiT / Separate Loaders (Anima, Flux, Qwen)`:** Hides SDXL fields and reveals separate loaders:
     * `unet_name` + `weight_dtype`: Pick your DiT model inside `models/diffusion_models/` (`default` for FP16/BF16/INT8, or `fp8_e4m3fn` for FP8 weights).
     * `clip_name` (+ optional `clip_name_2`) + `clip_type`: Pick your text encoder(s) inside `models/text_encoders/`. Leave `clip_name_2` on **`None`** for single-encoder DiTs (`Qwen-Image`, `Krea 2`, `Anima`, `Lumina 2`), or select the second encoder (`T5-XXL` / `CLIP-L`) for dual-encoder models (`Flux 1`, `SD3.5`).
     * `vae_name`: Select the matching external DiT VAE (e.g. `ae.safetensors` for Flux, `wan_2.1_vae.safetensors` for Krea 2 / Qwen / Wan).
2. **Stack LoRAs over 1 Wire (`Ultimate Refiner - LoRA Stacker`):**
   * Set `lora_count` (`1–10`)—unused slots hide automatically.
   * Connect **`LORA_STACK`** → **`Smart Loader.lora_stack_opt`**.
   * `Smart Loader` patches both `MODEL` and `CLIP` *before* encoding your prompts, and when `trigger_word_mode` is set to **`Prepend to Positive (Auto)`**, it reads embedded `.safetensors` training tags and merges them invisibly without cluttering your prompt text box.
3. **Pick Aspect Ratio & Latent Channels (`Ultimate Refiner - Resolution Selector`):**
   * Choose any `1024×1024` or `1536×1536` aspect-ratio preset (or `custom`) and `batch_size`.
   * Match `latent_type` to your architecture:
     * **`SDXL / Standard (4ch, 8x)`** — All SDXL / SD 1.5 checkpoints.
     * **`DiT 16ch (Anima / Flux / SD3, 8x)`** — Flux 1, Krea 2, Qwen-Image, Anima, Lumina 2, SD3.5, Wan.
     * **`DiT 32ch / Flux2 (16x)`** — Flux 2 / 16× spatial-stride DiTs.

---

## 3. Steering Your Base Pass (`SDXL Simple` & `DiT Simple`)

### How the 2-Stage Pipeline Wires Together

Notice how **`Smart Loader.MODEL`** splits into **two branches**:
* **Branch A** passes through **`SDXL (Simple)`** (or **`DiT (Simple)`**) into **Pass 1 `KSampler`** to steer your 1 MP base generation.
* **Branch B** goes **unpatched** straight into **`Highres Fix (Hybrid).model`** so base-pass sampling hooks are never double-applied during upscaling.

```mermaid
flowchart LR
    LS["LoRA Stacker"] -- "LORA_STACK" --> SL["Smart Loader"]
    RS["Resolution Selector"] -- "empty_latent" --> KS["Pass 1: KSampler"]
    SL -- "MODEL (Steered)" --> REF["SDXL / DiT (Simple)"]
    REF -- "MODEL" --> KS
    SL -- "POSITIVE / NEGATIVE" --> KS
    KS -- "LATENT" --> VD["VAE Decode"]
    VD -- "IMAGE (1 MP)" --> HR["Highres Fix (Hybrid)"]
    SL -- "MODEL (Clean Post-LoRA)" --> HR
    SL -- "POSITIVE / NEGATIVE / VAE" --> HR
    HR -- "IMAGE (Upscaled)" --> CL["Color & Lighting (Simple)"]
    VD -. "image_ref_opt (Optional)" .-> CL
```

### Plain-English Guide to the `Simple` Controls

Refiner presets **complement** your checkpoint and style LoRAs rather than forcing an artificial style over them. Start by changing **only `preset`**, leaving the override dropdowns below it on **`Preset Default`**:

| Widget | What It Does in Plain English | Recommended Starting Setting |
| :--- | :--- | :--- |
| **`preset`** | Tunes sigma schedules, guidance bands, and detail curves for your medium:<br>• **`Anime` / `Hardline`:** Keeps grain-free (`hf_noise = Off`) while sharpening cel linework, eyes, armor trim, and fur clumps.<br>• **`Realism` / `Backgrounds`:** Adds subtle late-step Fourier micro-noise on deterministic samplers (`DPM++ 2M`, `Euler`) to seed skin pores, fabric weave, and foliage relief. | **`Medium`** or **`High`** (`Low` for subtle polish; reserve `Ultra` for very soft or low-CFG models). |
| **`rescale_cfg_mode`** | Prevents blown highlights and crispy color burn when running higher CFG (`6.5–9.0`) or V-Prediction checkpoints. | **`Preset Default`** normally; switch to **`Spectral 3-Band (Crisp Anatomy + Anti-Burn)`** (or **`Spectral 3-Band Strong`**) if bright areas burn. |
| **`cads_mode`** | Gently relaxes prompt rigidity during early steps so fixed seeds show more natural posture and background variety. | **`Preset Default`** (or **`Off (Strict Prompt Match)`** when benchmarking exact prompt adherence; **`Medium` / `High Variation`** for pose variety). |
| **`weirdness_mode`** | Restages camera angles and composition on the **exact same seed** while keeping character identity intact. | **`Off (Standard)`** normally; try **`Subtle Creative Flair`** or **`Bold Scene Re-Mix`** when a seed looks too stiff. |
| **`split_brain_mode`** | Locks deep structural anatomy blocks slightly earlier while keeping surface texture blocks plastic longer (**0 extra passes**). | **`Preset Default (Off)`** or **`Crisp Anatomy + Rich Texture (+0.14 — Recommended)`**. |
| **`freeu_mode`** *(SDXL)* / **`dit_freeu_mode`** *(DiT)* | Boosts mid-depth structural separation and foreground pop (**0 extra passes**). | **`Preset Default`** / **`Balanced`**; switch SDXL `freeu_mode` to **`Off (Best for Clean Hands & Limbs)`** if complex hand poses drift. |
| **`attention_guidance`** | Runs Perturbed-Attention Guidance (**PAG**) during mid-steps to sharpen structural coherence. | **`Preset Default`** for quality, or **`Off (Fastest Speed)`** for maximum `it/s` speed. |
| **`highres_bbox_reduction`** | Safety dimmer **only** needed if you feed the Refiner's `MODEL` directly into an external partial-denoise detailer (`FaceDetailer`, etc.). | Keep on **`None (Full Effect on Upscale)`** for Pass 1 (since `Highres Fix (Hybrid)` uses the clean `MODEL` wire). |
| **`preview_steps`** | Sets the step axis on the node's live inline **Sigma & Detail Telemetry** graph. | Match your `KSampler` step count (e.g. `28` on SDXL, `8` on Krea 2 Turbo). |

> [!NOTE]
> **What to Expect on Distilled `CFG = 1.0` DiTs (e.g., Krea 2 Turbo, Flux Schnell):** Because distilled Flow-Matching DiTs follow straight 4–8 step trajectories without negative-prompt CFG amplification, base-pass sigma tweaks are intentionally gentle. On distilled DiTs, your biggest visual upgrades come from **`DiT Highres Fix (Hybrid)`** (`1 MP → 2 MP+`), **`DiT Regional Prompter (Studio)`**, and **`Color & Lighting`**.

---

## 4. Upscaling Without Seams or Ghosting (`Highres Fix (Hybrid)`)

Traditional pixel-tiled upscalers chop an image into small `512×512` squares and run your character prompt inside every square—often hallucinating tiny extra people in empty skies or walls alongside visible grid seams.

**`Highres Fix (Hybrid)`** (for SDXL) and **`DiT Highres Fix (Hybrid)`** (for Flow-Matching DiTs) refine the **entire canvas as one unified image** up to `2.1×` (running ~2× faster than pixel tiling), and automatically engage **Step-Synchronized Latent MultiDiffusion** above `2.1×` so tiles merge at *every single denoising step* rather than pasting mismatched pixel crops afterward.

<p align="center">
  <img src="docs/images/guide_hires_and_color_nodes.jpg" alt="Annotated Visual Guide to Hybrid Highres Fix and GPU Color and Lighting" width="100%" />
</p>

### Recommended Upscale Settings by Target Scale

| Target Scale (`upscale_by`) | `iterations` | Recommended `denoise` / `denoise_2nd_pass` | Notes |
| :--- | :--- | :--- | :--- |
| **`1.25× – 1.65×`** *(Fast daily polish)* | **`1x (Single Pass)`** | `denoise = 0.34 – 0.40` *(2nd pass ignored)* | Fastest whole-canvas detail pass (`12–16` steps on SDXL; `6–8` steps on Turbo DiTs). |
| **`1.75× – 2.00×`** *(High-detail 4 MP showcase)* | **`2x (Double Pass — Recommended for >= 1.75x)`** | `denoise = 0.36 – 0.42`<br>`denoise_2nd_pass = 0.25 – 0.30` | Progressive `1.0× → √S → S` pyramid builds clean intermediate anatomy before crisping fine eyelashes, fur, and fabric weave. |
| **`2.20× – 3.00×+`** *(Large poster / low VRAM)* | **`1x`** or **`2x`** | `denoise = 0.34 – 0.38`<br>`denoise_2nd_pass = 0.24 – 0.28` | Automatically switches to **Step-Synchronized Latent MultiDiffusion** + tiled VAE decode so VRAM stays bounded without ghost clones. |

### Key Tips for `Highres Fix (Hybrid)` & `DiT Highres Fix (Hybrid)`
* **Un-bypassing an ESRGAN Upscaler (`①`):** Select the purple bypassed `UpscaleModelLoader` node, choose an installed upscaler (`4x-UltraSharp`, `4x-AnimeSharp`, `RealESRGAN_x4plus`, etc.), and press **`Ctrl + B`**. If you don't have one installed, leave it bypassed—the node automatically uses clean Lanczos scaling.
* **Locking Pose & Small Emblems (`⑤`):** Leave `structure_protection` on **`Balanced (Recommended)`** for normal denoise (`<= 0.42`). If you push `denoise` higher (`0.45–0.65`) and see jewelry, fingers, or skylines shifting, switch `structure_protection` to **`Strong (Strict Pose & Detail Lock)`**.
* **DiT Turbo `CFG` Rule:** On distilled `CFG = 1.0` DiT models (**Krea 2 Turbo**, **Flux Schnell**), keep **`cfg = 1.0`** inside **`DiT Highres Fix (Hybrid)`** as well. Leave `dit_denoise_mode` on **`Balanced Flow Denoise (Recommended)`** (or switch to **`Strict Linear Denoise (Subtle Polish)`** for an ultra-gentle pass).

---

## 5. Multi-Character Scenes & Isolated LoRAs (`Regional Prompter Studio`)

When you put two different characters—or a furry/anthro LoRA alongside a human character—into one normal prompt, standard attention mixes their outfits, hair colors, species traits, and LoRA weights across the whole canvas.

**`Regional Prompter (Studio)`** (SDXL) and **`DiT Regional Prompter (Studio)`** (Flow-Matching DiTs) give you a visual layout editor that locks each character's prompt **and isolated character/style LoRAs** strictly to their assigned region.

<p align="center">
  <img src="docs/images/guide_regional_studio_tour.jpg" alt="Annotated Visual Guide to the Pop-Out Regional Prompter Studio" width="100%" />
</p>

### The Golden 2-Model Routing Rule (`model` vs. `clean_model`)

Both Regional Prompter nodes output **two** `MODEL` pins—wiring them to the right pass is the secret to seamless multi-character upscales:

```mermaid
flowchart LR
    RP["Regional Prompter (Studio)<br/>(SDXL or DiT)"]
    RP -- "model (Regional Masks + Per-Region LoRAs)" --> REF["Optional: SDXL / DiT (Simple)"]
    REF -- "MODEL" --> KS["Pass 1: Base KSampler"]
    RP -- "positive / negative / latent" --> KS
    KS -- "LATENT" --> VD["VAE Decode"]
    VD -- "IMAGE (1 MP)" --> HR["Pass 2: Highres Fix (Hybrid)"]
    RP -- "clean_model (Mask-Free Model)" --> HR
    RP -- "positive / negative / vae" --> HR
```

* **`model` → Pass 1 (`KSampler`):** Carries the spatial attention masks, anti-bleed isolation, and per-region Hook-LoRAs that place each character cleanly in their region during the 1 MP base pass.
* **`clean_model` → Pass 2 (`Highres Fix (Hybrid)`):** Once Pass 1 has drawn every character in the right spot, Pass 2 only needs to sharpen existing pixels (`denoise ~ 0.35`). Feeding **`clean_model`** into `Highres Fix` prevents hard regional mask borders during 2× refinement while keeping global lighting unified.

### Step-by-Step Recipe for Clean Multi-Character Scenes

1. **Open the Studio Editor:** Click the purple **`Open Regional Studio`** button directly on the node *(or drag boxes quickly on the inline mini-canvas)*.
2. **Pick Aspect Ratio & Layout (`①`):** Choose your canvas resolution at the top (e.g. `16:9 Wide (1344x768)`) and pick **`— Apply Split Template —`** (`2 Columns`, `3 Columns`, `Left + Right + Center`, etc.), or draw custom shapes with **Rect (`R`)**, **Poly (`P`)**, or **Brush (`B`)**. *Tip: Click **Load Ref Image** (`①`) or paste an image (`Ctrl + V`) to trace regions directly over a pose reference!*
3. **Write the Shared Scene in `GLOBAL` (`②`):**
   * **SDXL Tag Models:** Put quality tags, **total subject count** (`duo`, `trio`, `group` — **never** `solo` or `1girl`!), environment, and lighting in `GLOBAL`:
     ```text
     masterpiece, best quality, newest, safe, duo, upper body, sunlit stone guild courtyard, warm golden afternoon light, detailed architecture, fully clothed
     ```
   * **LLM-Backed DiTs (`Krea 2`, `Flux`, `Qwen-Image`):** Describe **only** the shared environment, camera style, and lighting in `GLOBAL` (leave subject count phrases like *"three people"* out of `GLOBAL` when using `Inherit Global Prefix`, and start each region prompt with `"a single ..."` so each box spawns one subject).
4. **Fill Each Region's Positive & Negative Prompts (`④`):**
   * Click `R1`, `R2`, etc. and describe only that character's appearance, outfit, and pose.
   * Use **Region Negative Prompt** to block neighbor traits locally (for example, add `fur, animal ears, snout, tail` to a human character's Region Negative when standing next to an anthro character).
5. **Isolate Character or Fur LoRAs Per Region (`⑥`):**
   * Scroll to **`Region LoRAs (Isolated)`** at the bottom right of the selected region and click **`+ Add LoRA`**.
   * Any LoRA added there applies **only inside that region's spatial mask and prompt**—zero fur, armor, or face bleed onto neighboring regions.
6. **Use Cutout (`✂`) for Overlapping Foreground Objects (`③` & `⑤`):**
   * If you place a smaller foreground prop or center character on top of a wide background box, check **`Cutout (Occlude Layers Below)`** so it punches a clean hole out of the regions underneath it instead of blending prompts together.
   * Keep **Feather Blur** around `0.08–0.12` and **End Step** around `78%–85%` so the final steps blend lighting naturally across boundaries, then click **`Apply & Close`**.

> [!TIP]
> **External SAM2 Masks or ComfyUI Hook Nodes:** If you generate dynamic masks upstream (e.g. via SAM2 / Florence2) or build custom ComfyUI `HOOKS`, chain **`Ultimate Refiner - Regional Binder (LoRA / Mask)`** into the Studio node's optional `extra_regions` pin.

---

## 6. 10 ms Final Polish & Palette Restoration (`Color & Lighting`)

Running high-denoise upscales or FreeU can subtly lift midtones or shift shadow warmth compared to your 1 MP base pass. **`Ultimate Refiner - Color & Lighting (Simple)`** fixes this in **~10 milliseconds on GPU** without re-sampling:

1. **Bypass-Safe Primary Wire:** Connect your final image to **`images`** (top pin, Slot 0). Because `images` is always Slot 0, pressing `Ctrl + B` to bypass the node always forwards your main image cleanly.
2. **Lock Exact Base-Pass Colors (`image_ref_opt`, Callout `⑥`):** Connect your 1 MP `VAE Decode` output into **`image_ref_opt`** (Slot 1) and set `color_match_method` to **`hm-mvgd-hm`** (`color_match_strength = 0.75–0.90`). This transfers the exact shadow depth and color palette of your 1 MP base generation onto the 2× upscale before applying clarity or mood grading.
3. **Preview All 14 Looks Instantly:** Switch `comparison_mode` to **`Side-by-Side (Before | After)`** to inspect your grade directly, or **`All Lighting Presets XY Grid`** to render a labeled 14-preset contact sheet in under a tenth of a second—then switch back to **`Single (Fastest — Skip Preview Sheet)`** once you pick your favorite preset.
4. **Manual Fine-Tuning:** Drop in **`Color & Lighting (Advanced)`** whenever you want full 25-slider control over exposure, shadow toe, highlight recovery, `tanh` micro-clarity, emissive neon bloom, and shadow/highlight RGB split-toning.

---

## 7. Testing Any Checkpoint in 1 Click (`XY Benchmark` Nodes)

Every SDXL merge and DiT model responds slightly differently to guidance and schedule steering. Before settling on a daily preset for a new checkpoint:

1. Open Template **`3_XY_Benchmark_Model_Tester.json`** (`Workflow → Browse Templates → Ultimate Refiner`).
2. Select your checkpoint (or switch `Smart Loader` to DiT mode) and enter a representative prompt.
3. Leave `benchmark_type` on its default **`Style Tiers (Safe — No Ultra): Off vs Low vs Medium vs High`** and click **Run**.
4. **`Ultimate Refiner - XY Grid Benchmark`** automatically runs all 4 configurations on the **exact same locked seed** and outputs a labeled **`XY_GRID_IMAGE`** contact sheet, full-resolution **`IMAGE_BATCH`**, and timing/parameter **`BENCHMARK_REPORT`**.
5. **Testing Multi-Node Pipelines (`XY Pipeline Source` + `XY Grid Collector`):** If you want to XY-test an entire multi-stage graph (such as Base Pass + `Highres Fix (Hybrid)` or `FaceDetailer`), place **`XY Pipeline Source`** before your `KSampler` and **`XY Grid Collector`** at the end—ComfyUI automatically loops through every sweep cell and stitches the finished upscales into one labeled comparison sheet.

---

## 8. Troubleshooting & Common Mistakes Cheat Sheet

| What You See | Why It Happened | Quick Fix |
| :--- | :--- | :--- |
| **Image looks flat, grey, faded, or inverted** on an SDXL checkpoint | Your checkpoint is **V-Prediction** (*NoobAI-VPred*, *3WolfMondAI*, etc.) but loaded as standard EPS. | On **`Smart Loader`**, change `sampling_type` to **`V-Prediction + ZSNR`** (or add ComfyUI's `ModelSamplingDiscrete` set to `v_prediction` + `zsnr = True` before `Regional Prompter`). |
| **Image looks deep-fried, posterized, or neon-burned on Krea 2 Turbo / Flux Schnell** | Distilled Turbo Flow-Matching DiTs are trained for **`CFG = 1.0`**; setting `cfg = 4–7` over-drives velocity predictions. | Set **`cfg = 1.0`** on **both** Pass 1 `KSampler` and **`DiT Highres Fix (Hybrid)`**, with `steps = 8` (base) and `6` (highres), `euler` + `simple`. |
| **Bright sunlight or glowing effects clip to harsh white at `CFG >= 6.5`** | High classifier-free guidance saturates low-frequency DC luminance channels. | On `SDXL (Simple)` / `DiT (Simple)`, set `rescale_cfg_mode` to **`Spectral 3-Band (Crisp Anatomy + Anti-Burn)`** or **`Spectral 3-Band Strong`**. |
| **Two characters merge, swap outfits, or one region disappears in Regional Studio** | `GLOBAL` prompt accidentally contains `"solo"` / `"1girl"` (SDXL) or conflicting counts (DiT), or `base_weight` is overpowering regional prompts. | Put `"duo"` (or environment-only on DiTs) in **`GLOBAL`**, describe one character per region, keep `base_weight` around **`0.15 – 0.35`**, and ensure regions aren't accidentally Muted (`M`) or Soloed (`S`). |
| **Character / fur LoRA affects every character on the canvas** | The LoRA was loaded globally in `LoRA Stacker` / `GLOBAL` instead of inside a specific region. | Remove character-specific LoRAs from the global stack and add them inside **`Region LoRAs (Isolated)`** (`⑥`) on only that character's region inside **Regional Studio**. |
| **Jewelry, eyes, or fingers morph during `Highres Fix (Hybrid)`** | `denoise` is set too high (`> 0.50`) with light structure anchoring, or a second Refiner node was wired into Highres Fix. | Lower `denoise` to **`0.35 – 0.42`** (`denoise_2nd_pass = 0.25 – 0.28`), set `structure_protection` to **`Balanced`** or **`Strong`**, and wire `Smart Loader.MODEL` / `Regional Prompter.clean_model` directly into `Highres Fix`. |
| **`UpscaleModelLoader` throws a "model not found" error after pressing `Ctrl + B`** | The placeholder filename (`4x-UltraSharp.pth`) isn't in your `ComfyUI/models/upscale_models/` folder yet. | Either select an upscaler `.pth` / `.safetensors` you have installed in that dropdown, or press **`Ctrl + B`** again to re-bypass it and use built-in Lanczos scaling. |
| **Unexpected Python error or node validation failure** | Edge-case model architecture, custom wrapper conflict, or ComfyUI version mismatch. | Open **[GitHub Issues](https://github.com/thehydra1/Ultimate-refiner/issues)** and paste the **full console traceback**, ComfyUI version, and model name so we can reproduce and patch it. |

---

[← Back to Main Showcase, Technical Architecture & Benchmark Reproducibility Log (`README.md`)](README.md)
