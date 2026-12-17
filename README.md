# Hydra's Refiner Nodes (`Ultimate Refiner`)

**Unified model steering, whole-canvas Hybrid Highres Fix, Interactive Regional Prompter Studio, Right-Click Krita-Style Inpaint Studio, Smart Loader, LoRA Stacker, and GPU Color & Lighting for ComfyUI.**  
Supports **SDXL / Illustrious / NoobAI / Pony / Photoreal** (EPS & V-Prediction + ZSNR) and **Flow-Matching DiTs** (**Kromoss / MOSS-Image (Native BBox)**, **Krea 2 RAW / Turbo**, **Flux 1 / Flux 2**, **Qwen-Image**, **Anima**, **Lumina 2**, **SD3.5**, **Wan**).

<p align="center">
  <img src="docs/images/hero_sdxl_before_after.jpg" alt="Ultimate Refiner SDXL Seed-Locked Style Steering + 1.75x Hybrid Highres Fix" width="100%" />
</p>

<p align="center">
  <img src="docs/images/hero_dit_krea2_before_after.jpg" alt="Flow-Matching DiT Krea 2 Turbo 8-Step + 2.0x Whole-Canvas DiT Highres Fix" width="100%" />
</p>

> [!NOTE]
> **100% Authentic Local Renders:** Every comparison, magnified macro cutout, upscale benchmark, and workflow thumbnail in this repository was rendered directly in ComfyUI on local checkpoints and LoRAs using fixed seeds—zero synthetic stand-ins and zero manual retouching. Exact models, LoRA weights, verbatim prompts, seeds, and sampler parameters for every visual are listed in **[Benchmark Reproducibility Log](#benchmark-reproducibility-log-models-prompts--settings)** below.

Instead of chaining half a dozen competing nodes (Detail Daemon, FreeU, PAG, CADS, Rescale CFG, Color Match, and tiled upscalers) and tuning step overlaps by hand, **Ultimate Refiner** coordinates step-windowed model steering, **Spectral 3-Band CFG**, whole-canvas **Hybrid Highres Fix**, an interactive **Regional Prompter Studio** (with isolated per-region LoRAs), and **~10 ms GPU Retinex grading** in one cohesive suite.

> [!TIP]
> **New to Ultimate Refiner?** Read the **[Step-by-Step Visual Walkthrough (`WALKTHROUGH.md`)](WALKTHROUGH.md)** for a plain-English starter guide covering which template to open first, annotated UI diagrams, the Regional Studio `model` vs. `clean_model` wiring rule, and quick-fix recipes.

---

## Installation

### Option 1 — Git Clone (Recommended)

1. Open a terminal inside your ComfyUI `custom_nodes` directory:
   * **Standalone ComfyUI:** `cd "C:\path\to\ComfyUI\custom_nodes"`
   * **ComfyUI Windows Portable:** `cd "C:\path\to\ComfyUI_windows_portable\ComfyUI\custom_nodes"`
   * **Stability Matrix:** `cd "C:\path\to\StabilityMatrix\Data\Packages\ComfyUI\custom_nodes"`
2. Clone the repository:
   ```bash
   git clone https://github.com/thehydra1/Ultimate-refiner.git "Ultimate Refiner"
   ```
3. **Restart ComfyUI** and hard-refresh your browser (`Ctrl + F5`). No extra `pip install` packages are required—all **17 nodes** appear under **`Hydra's Refiner Nodes`**, and all **5 starter workflows** appear under **Workflow → Browse Templates → Ultimate Refiner**.

### Option 2 — Manual ZIP Download

1. Click **`<> Code` → `Download ZIP`** on GitHub.
2. Extract inside `ComfyUI/custom_nodes/` so `__init__.py` resides at `ComfyUI/custom_nodes/Ultimate Refiner/__init__.py`.
3. **Restart ComfyUI** and press `Ctrl + F5` in your browser.

---

## Included Workflows (`example_workflows/`)

All **5 templates** use only **Ultimate Refiner + built-in ComfyUI nodes** (except optional `.gguf` support when `ComfyUI-GGUF` is installed), include built-in canvas guide notes, and run cleanly out of the box. Open them via **Workflow → Browse Templates → Ultimate Refiner** or drag any `.json` directly onto the ComfyUI canvas.

> [!TIP]
> Configure **steps, CFG, sampler, and scheduler** in each workflow's KSampler according to your checkpoint or DiT model author's recommended parameters.

### 1. SDXL Simple + Hybrid Highres Fix ([Download JSON](example_workflows/1_SDXL_Simple_and_Hybrid_Highres_Fix.json))
Full 2-stage SDXL pipeline: **`LoRA Stacker`** (1-wire `LORA_STACK`) → **`Smart Loader`** (EPS or V-Prediction + ZSNR, Auto CLIP Skip) + **`Resolution Selector`** → **`SDXL (Simple)`** → **`KSampler`** → **`Highres Fix (Hybrid)`** (whole-canvas 1x/2x/MultiDiffusion) → optional **`Smart Detailer (SAM3)`** (`Ctrl + B` to enable, 1-click ungated SAM 3.1 auto-download) → optional **`Color & Lighting (Simple)`**.

<p align="center">
  <a href="docs/images/workflow_1_sdxl_hybrid.jpg"><img src="docs/images/workflow_1_sdxl_hybrid.jpg" alt="Workflow 1: SDXL Simple + Hybrid Highres Fix" width="100%" /></a>
  <br /><sub><em>Click image to open full-resolution readable graph</em></sub>
</p>

### 2. DiT Simple + Hybrid Highres Fix ([Download JSON](example_workflows/2_DiT_Simple_and_Hybrid_Highres_Fix.json))
Unified Flow-Matching DiT pipeline: **`Smart Loader`** in DiT mode (Diffusion Model + Single/Dual Text Encoder + External VAE) + **`LoRA Stacker`** + **`Resolution Selector`** (`DiT 16ch` / `DiT 32ch Flux2`) → **`DiT (Simple)`** → **`KSampler`** → **`DiT Highres Fix (Hybrid)`** (bypassable with `Ctrl + B`) → **`Color & Lighting (Simple)`**.

<p align="center">
  <a href="docs/images/workflow_2_dit_hybrid.jpg"><img src="docs/images/workflow_2_dit_hybrid.jpg" alt="Workflow 2: DiT Simple + Hybrid Highres Fix" width="100%" /></a>
  <br /><sub><em>Click image to open full-resolution readable graph</em></sub>
</p>

### 3. SDXL Regional Prompter Studio + 2× Hybrid Highres Fix ([Download JSON](example_workflows/3_SDXL_Regional_Prompter_Double_Highres_Fix.json))
All-in-one multi-character spatial prompting workflow: **`Regional Prompter (Studio)`** (cached built-in Checkpoint/VAE loader, interactive canvas editor, isolated per-region LoRAs, anti-bleed `attn1` isolation) feeds regionalized `model` to Pass 1 and mask-free `clean_model` directly to **`Highres Fix (Hybrid)`** (`2.0x`, `2x Double Pass`) → optional **`Smart Detailer (SAM3)`** (`Ctrl + B` to enable) → **`Color & Lighting (Simple)`**.

<p align="center">
  <a href="docs/images/workflow_3_regional_prompter.jpg"><img src="docs/images/workflow_3_regional_prompter.jpg" alt="Workflow 3: SDXL Regional Prompter Studio + 2x Hybrid Highres Fix" width="100%" /></a>
  <br /><sub><em>Click image to open full-resolution readable graph</em></sub>
</p>

### 4. DiT Regional Prompter Studio + DiT Highres Fix ([Download JSON](example_workflows/4_DiT_Regional_Prompter_Highres_Fix.json))
All-in-one Flow-Matching DiT multi-subject spatial prompting workflow: **`DiT Regional Prompter (Studio)`** (cached DiT UNET / Single-or-Dual CLIP / VAE loader, 1-Pass Joint-Attention masking for **Krea 2 / Flux / Flux 2 / Qwen-Image / Lumina 2** and Cross-Attention coupling for **Anima / Cosmos / Wan**, 4D/5D latent auto-detection, interactive Studio canvas, and 4D/5D-safe per-region LoRAs) feeds regionalized `model` into Pass 1 and mask-free `clean_model` directly into **`DiT Highres Fix (Hybrid)`**.

<p align="center">
  <a href="docs/images/workflow_4_dit_regional.jpg"><img src="docs/images/workflow_4_dit_regional.jpg" alt="Workflow 4: DiT Regional Prompter Studio + DiT Highres Fix" width="100%" /></a>
  <br /><sub><em>Click image to open full-resolution readable graph</em></sub>
</p>

### 5. Kromoss / MOSS-Image Native BBox Regional Studio ([Download JSON](example_workflows/5_Kromoss_MOSS_Native_BBox_Regional_Studio.json))
Streamlined 2-group Kromoss / MOSS-Image pipeline with **8-Step OPD Turbo LoRA defaults pre-configured**: **`LoRA Stacker`** (`opd-priming-8-steps-dmd-lora_cfg-static_20000.safetensors` pre-selected) → **`Smart Loader`** in DiT **`Hide Prompts (Loader Only)`** mode (supports `.safetensors`, INT8/NVFP4, and `.gguf` auto-scanning via `ComfyUI-GGUF`) → optional pre-wired **`MOSS Prompt & Layout Enhancer`** (`Off` bypass default, or `Embedded Qwen3.5-9B` / external LLMs with automatic prompt/resolution override) → **`DiT Regional Prompter (Studio)`** (compiles Studio boxes to single-pass `abs_centralized / yxyx` JSON) → **`Kromoss Artist Embeddings`** (`@artist` autocomplete + ~16 MB ungated HF auto-download) → **`KSampler`** (`8 steps`, `CFG 1.0`, `euler / simple`) → **`VAEDecode`** → **`SaveImage`**.

<p align="center">
  <a href="docs/images/workflow_5_kromoss_moss_bbox.jpg"><img src="docs/images/workflow_5_kromoss_moss_bbox.jpg" alt="Workflow 5: Kromoss / MOSS-Image Native BBox Regional Studio" width="100%" /></a>
  <br /><sub><em>Click image to open full-resolution readable graph</em></sub>
</p>

---

## All 17 Nodes at a Glance

All nodes register under **`Hydra's Refiner Nodes`**:

| Category | Node Name | Role |
| :--- | :--- | :--- |
| **Model Refiners (Simple)** | **Ultimate Refiner - SDXL (Simple)** | Preset-driven model steering with plain-English overrides and live Sigma Telemetry for SDXL (EPS & V-Pred). |
| | **Ultimate Refiner - DiT (Simple)** | Preset-driven Flow-Matching DiT refiner with 0-pass DiT FreeU, Spectral 3-Band CFG, and Split-Brain. |
| **Model Refiners (Advanced)** | **Ultimate Refiner - SDXL (Advanced)** | Full parameter control over all 11 SDXL subsystems and step windows. |
| | **Ultimate Refiner - DiT (Advanced)** | Full parameter control over all DiT-compatible subsystems (incompatible UNet controls auto-locked). |
| **Hybrid Highres Fix** | **Ultimate Refiner - Highres Fix (Hybrid)** | Whole-canvas SDXL Highres Fix (`1x` / `2x` progressive pyramid up to `2.1x`, Step-Synchronized Latent MultiDiffusion above `2.1x`, built-in wavelet color lock). |
| | **Ultimate Refiner - DiT Highres Fix (Hybrid)** | Native 4D & 5D Flow-Matching DiT Highres Fix with shift-compensated denoise, distilled `CFG=1.0` support, and automatic MultiDiffusion above `2.1x`. |
| **Smart Detailer (SAM3)** | **Ultimate Refiner - Smart Detailer (SAM3)** | Lightweight single-pass SAM 3.1 open-vocabulary detailer for Human, Anime, and Anthro/Furry Faces, Paired Eyes, Hands/Paws, Feet/Paws/Hooves, or Custom Hints with 1-click ungated Hugging Face auto-download (`Comfy-Org/sam3.1`, no login required), fixed 1:1 square crop buckets (`768` / `896` / `1024`), pixel-mask tail exclusion, and Wavelet Color Lock paste-back. |
| **Loaders & Utilities** | **Ultimate Refiner - Smart Loader** | Unified SDXL (EPS / V-Pred ZSNR / Auto CLIP Skip / Baked or External VAE) & DiT (UNET + Single/Dual CLIP + VAE) loader with `LORA_STACK` patching, automatic `.gguf` discovery (`ComfyUI-GGUF`), **`Hide Prompts (Loader Only)`** mode, and Positive/Negative encoding. |
| | **Ultimate Refiner - LoRA Stacker** | Dynamic 1–10 slot LoRA stacker (`LORA_STACK` 1-wire or standalone `MODEL/CLIP`), per-slot mute toggles, linked CLIP weights, master `global_strength`, and `.safetensors` trigger-word extraction. |
| | **Ultimate Refiner - Resolution Selector** | Aspect-ratio bucket selector (`1024×1024` & `1536×1536` grids + custom dimensions), `batch_size`, and `4ch` / `16ch` / `32ch Flux2` empty latent creation. |
| **Regional Prompting** | **Ultimate Refiner - Regional Prompter (Studio)** | Interactive SDXL canvas editor (Rectangles, Polygons, Brush/Eraser, Cutouts, Reference Backdrop), isolated per-region LoRAs, anti-bleed `attn1` isolation, and `clean_model` output. |
| | **Ultimate Refiner - DiT Regional Prompter (Studio)** | Interactive Flow-Matching DiT Studio with cached DiT / GGUF loaders, native **Kromoss / MOSS-Image** single-pass `abs_centralized/yxyx` BBox JSON compilation (plus Single-Prompt mode and upstream `layout_json_in` / `width_opt` / `height_opt` overrides), auto 1-Pass Joint-Attention & Cross-Attention routing, and `clean_model` output. |
| | **Ultimate Refiner - MOSS Prompt & Layout Enhancer** | Upstream MOSS-Image / Kromoss prompt & BBox layout designer running zero-extra-VRAM on wired `Qwen3.5-9B` CLIP (`clip.generate()`) or external OpenAI-compatible APIs (`llama.cpp`, Ollama, LM Studio, OpenRouter, OpenAI, Gemini, DeepSeek, Groq) with built-in full MOSS/Kromoss skill knowledge + few-shot examples and canvas resolution presets. |
| | **Ultimate Refiner - Kromoss Artist Embeddings** | Pure no-LoRA prefix embedding injector (`artist_embeddings_nolora.safetensors`, ungated HF auto-download + automatic ETag/SHA-256 update checks) for Kromoss / MOSS-Image with live `@artist` autocomplete, `concat` / `blend` mixing, dual `positive` + `hires_positive` injection, and long-prompt `length_comp`. |
| | **Ultimate Refiner - Regional Binder (LoRA / Mask)** | Chainable companion binding external ComfyUI LoRA Hooks, SAM2/custom `MASK`s, or external `CONDITIONING` to any SDXL or DiT region. |
| **Color & Lighting** | **Ultimate Refiner - Color & Lighting (Simple)** | ~10 ms GPU Retinex grading (14 presets) + optional `image_ref_opt` reference color match (`hm-mvgd-hm`, `mkl`, `reinhard`). |
| | **Ultimate Refiner - Color & Lighting (Advanced)** | Full 25-parameter manual control over exposure, shadows, `tanh` clarity, emissive bloom, smart vibrance, and RGB split-toning. |

---

## Right-Click Inpaint Studio (Lightweight Krita-Style Inpainting & Touch-Up)

No extra node required—**right-click any image node in ComfyUI** (`PreviewImage`, `SaveImage`, `LoadImage`, `Highres Fix`, `Smart Detailer`, etc.) and click **`🎨 Open in Inpaint Studio (Ultimate Refiner)`** to launch a fullscreen, zero-bloat touch-up and SDXL inpainting studio directly inside ComfyUI's existing VRAM session.

* **Zero Output-Folder Bloat:** All trial passes and 1–4 candidate variations stay strictly in memory until you explicitly click **`💾 Save to Output`**, **`⬇ Download PNG`**, or **`📋 Copy`**.
* **Zero Concept-LoRA Bleed & Krita-Style Custom Styles:** Automatically harvests your clean base checkpoint (reusing Smart Loader's pre-LoRA cache in `0.00s`), V-Prediction + ZSNR / EPS mode, Clip Skip, and VAE—while keeping **Style LoRAs** (saved inside reusable custom Styles in `user_data/inpaint_studio_styles.json` alongside auto-prepended Prefix / Suffix / Negative tags) and **Extra One-Off LoRAs** completely independent from upstream graph concept LoRAs.
* **Krita-Parity SDXL Inpaint Engine:**
  * **True Step-Based Strength:** `35%` of 24 base steps executes **8 actual steps** (`60%` → 14 steps), with V-Pred ZSNR partial-denoise safety.
  * **Outward-Feathered Solid-Core Masking + Differential Diffusion:** Keeps 100% full strength inside your painted mask (eliminating paint-over ghosting) while feathering proportionally outward so small features (eyes, hands, mouths) never spill onto adjacent cheeks or clothing.
  * **Automatic Smart Region Resolution (`Auto (Smart Match)`):** Keeps wide surrounding context (`~448px`) around tiny masks and picks SDXL's crisp `640–1024px` sweet spot instead of blowing up tiny crops to `1024×1024`.
  * **Keep Paint-Over vs. Context Fill:** Refine rough painted color/shape hints cleanly, or switch to **Context Fill** (Telea pre-fill) for clean object removal.
* **Fast Touch-Up & Selection Tools:**
  * **Selection & Masking:** Mask Brush (`M`), Mask Eraser (`E`), Rect/Ellipse Marquee (`Q`), Freehand Lasso (`L`), Polygonal Select (`P`), **Sobel Edge-Snapping Magnetic Select (`A`)**, Magic Wand (`W`), plus Grow/Shrink/Invert and 1-click **`✕ Clear Mask / Box (Ctrl+D)`**.
  * **Zero-VRAM Touch-Up Layer:** Paint Brush (`B`) + Eyedropper (`I` / `Alt`-click), Eraser (`R`), **Clone Stamp (`S`)**, **Instant OpenCV Spot Healing (`J`)**, and **Smudge / Blend (`U`)**.
  * **Ergonomic Review:** Right-click anywhere on the canvas for a **Photopea-style Brush Wheel HUD**, auto-hidden mask during preview/candidate review, **`1–4`** variation switching + **`Base (0)`** instant blink-compare, **Soft-Erase Parts**, **Before/After split wipe (`\`)**, drag-and-drop / `Ctrl+V` image loading, and **`?`** shortcuts popover.

---

## Visual Feature Guide

### 1. Smart Loader & LoRA Stacker

**`Ultimate Refiner - Smart Loader`** consolidates checkpoint/DiT loading, LoRA patching, trigger-word merging, and prompt encoding into a single memory-cached node (`1-slot` cache reuses the loaded base model in `0.00s` across prompt or LoRA tweaks and releases automatically on ComfyUI **Unload Models / Free Memory**). Its dynamic UI adapts cleanly to your workflow:
* **SDXL Checkpoint Mode:** Loads unified checkpoints with EPS or **V-Prediction + ZSNR**, automatic CLIP Skip (`-2` on SDXL / Illustrious / NoobAI / Pony, `-1` on SD 1.5), Baked/External VAE, and optional hook-safe **`torch_compile`** (`Inductor` UNet / UNet+VAE; defaults to **`Off`** — recommended for Linux / WSL2 systems with PyTorch Inductor & Triton, not suited for low-VRAM cards).
* **DiT / Separate Loaders Mode:** Loads Diffusion Models (`.safetensors`, INT8/NVFP4, FP8 runtime downcasting via `weight_dtype`, plus automatic `.gguf` discovery in `models/unet_gguf/` when `ComfyUI-GGUF` is installed), Single/Dual Text Encoders (`moss_image` for Kromoss / MOSS-Image, `qwen_image`, `flux`, `sd3`, `lumina2`, `wan`), and External VAEs.
* **`Hide Prompts (Loader Only)` Toggle (`hide_prompt_boxes`):** Collapses the Positive/Negative text boxes and skips redundant CLIP encoding when feeding downstream studios like **Regional Prompter (Studio)** or **Kromoss / MOSS Native BBox**.

**`Ultimate Refiner - LoRA Stacker`** supports both **1-wire `LORA_STACK`** wiring into `Smart Loader` (applying LoRAs to `MODEL` and `CLIP` *before* encoding) and **standalone `MODEL` / optional `CLIP`** pass-through (including model-only DiT & Turbo LoRAs). It provides 1–10 dynamically hidden slots, per-slot mute toggles, linked CLIP weights, a master `global_strength` bypass/scaler (`0.0` instant A/B disable), and `.safetensors` header trigger-word extraction.

<p align="center">
  <a href="docs/images/ui_smart_loader_lora_stacker.jpg"><img src="docs/images/ui_smart_loader_lora_stacker.jpg" alt="Smart Loader and LoRA Stacker Dynamic SDXL, DiT GGUF, and Loader-Only UI Modes" width="100%" /></a>
  <br /><sub><em>Click image to open full-resolution UI capture</em></sub>
</p>

---

### 2. Style-Appropriate Model Steering (`Anime`, `Hardline`, `Realism`, `Backgrounds`)

Refiner presets do **not** overwrite a checkpoint's identity or force an alien art style onto a model. Instead, they **steer sigma schedules, guidance bands, and high-frequency residuals to complement the medium your checkpoint and style LoRAs already generate**:

* **Illustrated & Stylized Presets (`Anime`, `Hardline`):** Keep Fourier micro-noise (`hf_noise`) completely disabled so cel skin, fur gradients, and skies stay clean and grain-free while sharpening post-silhouette eye facets, fur clumps, ink contours, and armor filigree (as shown in the **Anthro + Style LoRA** hero banner at top and Row 1 below).
* **Photorealistic & Scenic Presets (`Realism`, `Backgrounds`):** Pair late-biased Detail Daemon with zero-mean 2D FFT high-pass micro-noise on deterministic samplers (`DPM++ 2M`, `Euler`) to seed natural skin pores, beard stubble, wool weave, and foliage relief without altering pose or composition (Row 2 below).

> [!TIP]
> **Note on Flow-Matching DiTs:** Because modern DiTs (especially distilled `CFG = 1.0` models like **Krea 2 Turbo**) follow near-straight velocity trajectories without high-CFG saturation burn, sampling-time sigma perturbations are intentionally subtle on DiTs. On DiT pipelines, the largest visual gains come from **`DiT Highres Fix (Hybrid)`** (`1MP → 2MP+`), **1-Pass `DiT Regional Prompter (Studio)`**, and **GPU `Color & Lighting`**.

<p align="center">
  <img src="docs/images/style_steering_showcase.jpg" alt="Style-Appropriate Model Steering Across Modern Anime and DSLR Photorealism" width="100%" />
</p>

---

### 3. High-CFG Anti-Burn Recovery & Same-Seed Pose Restaging

#### `Rescale CFG` & `Spectral 3-Band CFG` (V-Prediction & High-CFG Highlight Recovery)
Leave `rescale_cfg_mode` on **`Preset Default`** / **`Off`** for untouched native contrast at moderate CFG. When elevated CFG or V-Prediction checkpoints clip highlights and crush shadows into burned silhouettes, **Spectral 3-Band CFG** decomposes guidance via 2D `rfftn` into independent **DC Lighting** (anti-burn), **Mid Anatomy** (pose lock), and **Late High-Frequency** (crisp detail) bands—recovering full facial and garment detail where raw high CFG collapses.

<p align="center">
  <img src="docs/images/xy_rescale_cfg_modes.jpg" alt="Rescale CFG and Spectral 3-Band CFG Recovery at CFG 8.5 on NoobAI-XL V-Pred" width="100%" />
</p>

#### `CADS` & `Weirdness` (Breaking Rigid Seed Poses)
When fixed seeds produce stiff, repetitive framing, **CADS** gently relaxes posture and background detail via cosine-annealed conditioning noise, while **Weirdness** combines $1/f^\alpha$ pink latent waves with orthogonal concept rotation during genesis steps to restage camera angles while preserving character identity.

<p align="center">
  <img src="docs/images/xy_cads_weirdness.jpg" alt="CADS and Weirdness Same-Seed Pose and Camera Restaging on WAI-Illustrious-SDXL v17.0" width="100%" />
</p>

> [!TIP]
> **Routing into External Partial-Denoise Detailers (`Highres / BBox Protection`):** Keep `highres_bbox_reduction` on **`None`** for 1 MP base passes (and use `clean_model` / `Smart Loader`'s unpatched `MODEL` for `Hybrid Highres Fix`). If you feed a Refiner-patched model directly into an external partial-denoise node (`denoise < 0.85`, such as FaceDetailer), set `highres_bbox_reduction` to **`Medium`** or **`High`** so aggressive presets automatically scale down during partial denoise while leaving 1 MP base passes 100% unchanged.

---

### 4. Whole-Canvas Hybrid Highres Fix (`SDXL` & `DiT`)

#### Standard Pixel-Tiled Upscaling vs. `Highres Fix (Hybrid)` (2.0× — Zero Ghosting, 2× Faster)
Pixel-tiled upscalers run positive character prompts independently inside small local crops that lack global scene context—frequently hallucinating miniature phantom figures in empty skies, cliffs, or foliage alongside visible tile seams. **`Ultimate Refiner - Highres Fix (Hybrid)`** refines the **entire canvas seamlessly** up to `2.1x` (and switches automatically to Step-Synchronized Latent MultiDiffusion above `2.1x`), eliminating phantom clones and tile borders while running **2× faster** (`20.0s` vs. `40.7s` at `2432×1664` on an RTX 5090).

<p align="center">
  <img src="docs/images/hybrid_vs_tiled_ghosting.jpg" alt="Standard Pixel-Tiled Upscaling vs Ultimate Refiner Highres Fix (Hybrid) at 2.0x" width="100%" />
</p>

#### `2.0×` Progressive Pyramid Scaling & High-Denoise `structure_protection` Lock
For `>= 1.75x` upscales (both **SDXL** below and **Krea 2 DiT `2048×2048`** at the top of this page), **`2x (Double Pass)`** steps progressively through `1.0x → √S → S` for crisp micro-facets without distortion. Even under aggressive high-denoise (`0.68`) passes where unconstrained refinement hallucinates dark sky halos and mutates jewelry/sleeves, **`structure_protection: Strong`** anchors base silhouettes and emblem geometry strictly to the 1 MP pass.

<p align="center">
  <img src="docs/images/hybrid_hires_comparison.jpg" alt="Whole-Canvas Hybrid Highres Fix 2.0x Progressive Scaling and High-Denoise Structure Protection Lock" width="100%" />
</p>

---

### 5. GPU Color & Lighting Enhancer (~10 ms, Zero Re-Sampling)

Runs natively on GPU after `VAE Decode` or upscaling. Placing `images` in Input Slot 0 and `image_ref_opt` in Input Slot 1 guarantees bypassing the node (`Ctrl + B`) always forwards your primary image safely.

<p align="center">
  <img src="docs/images/color_lighting_presets_grid.jpg" alt="Color and Lighting Enhancer 14-Preset GPU Comparison Grid" width="100%" />
</p>

Wiring your original 1 MP base image into `image_ref_opt` runs GPU reference color transfer (`hm-mvgd-hm` default) prior to Retinex grading to restore washed-out shadows, gamma, and palette fidelity after upscaling:

<p align="center">
  <img src="docs/images/color_match_before_after.jpg" alt="GPU Reference Color Match (hm-mvgd-hm) and Retinex Clarity Restoration" width="100%" />
</p>

---

### 6. Regional Prompter Studio (`SDXL` & `DiT`)

#### Interactive In-Canvas & Pop-Out Studio GUI
Both **`Regional Prompter (Studio)`** (SDXL) and **`DiT Regional Prompter (Studio)`** embed an inline draggable mini-canvas directly on the node plus a full-screen **Pop-Out Regional Studio Modal**:
* **Multi-Shape Mask Tools:** Draw **Rectangles**, multi-vertex **Polygons**, or freehand **Brush / Eraser** masks with live **Feather Blur** previews, **Cutout (`✂`)** layer occlusion, built-in split templates, and drag-and-drop **Reference Image** backdrops.
* **Isolated Per-Region LoRA Stackers:** Assign character, species, or style LoRAs directly inside any region (`Region LoRAs (Isolated)`), scoping both UNet/DiT `HookGroup` weights and CLIP trigger-word encoding strictly to that region's spatial mask while exporting a mask-free **`clean_model`** wire for **`Hybrid Highres Fix`**.

<p align="center">
  <a href="docs/images/ui_regional_prompter_studio.jpg"><img src="docs/images/ui_regional_prompter_studio.jpg" alt="Pop-Out SDXL Regional Prompter Studio Interactive Modal GUI" width="100%" /></a>
  <br /><sub><em>SDXL Regional Studio mode (Multi-Shape Masks &amp; Isolated Per-Region LoRAs) — click image to open full-resolution UI capture</em></sub>
</p>

#### SDXL — Multi-Species Separation & Isolated Per-Region LoRAs
Applying heavy style and fur enhancer LoRAs globally in a single prompt causes fur, wolf ears, tails, and cloak colors to bleed onto human characters (left). Assigning those LoRAs strictly to **Region 1** inside **`Regional Prompter (Studio)`** renders a plush-furred Silver Wolf Ranger on the left alongside a completely fur-free Human Paladin on the right across one seamless town plaza (right).

<p align="center">
  <img src="docs/images/regional_prompter_showcase.jpg" alt="SDXL Regional Prompter Studio Multi-Species and Per-Region LoRA Isolation Showcase" width="100%" />
</p>

#### Flow-Matching DiTs — 1-Pass Joint-Attention & Cross-Attention Routing
**`Ultimate Refiner - DiT Regional Prompter (Studio)`** automatically dispatches the optimal regional backend and auto-detects 4D/5D latent dimensions (`16ch 5D` Krea 2 / Qwen-Image / Anima, `16ch 4D` Flux 1, `128ch 4D` Flux 2):
* **1-Pass Joint-Attention DiTs (`Krea 2 RAW/Turbo`, `Flux 1`, `Flux 2`, `Qwen-Image`, `Lumina 2`):** Packs `[Base/Global, Region 1, ..., Region K]` text tokens into a **single forward pass (`0` extra diffusion passes)**—working even on 8-step `CFG = 1.0` distilled models via continuous `log(w)` feathered joint attention biases, block-diagonal text-segment isolation (including `Krea 2`'s `TextFusionTransformer`), and early-step image-to-image anti-bleed.
* **Cross-Attention DiTs (`Anima`, `Cosmos`, `Wan`):** Couples per-region cross-attention via Single-Q / Batched-KV with partition-of-unity feathering and smooth cosine release.

> [!TIP]
> On LLM-backed DiTs (`Qwen3-VL`, `Qwen3`, `T5-XXL`), keep subject count phrases (such as *"three people"*) out of **Global Prompt** when using *Global Prefix* inheritance and describe `"a single ..."` per region so each box renders one clean subject. *(Note: Ideogram 4 relies on its own native JSON regional layout rather than external attention masking.)*

<p align="center">
  <img src="docs/images/dit_regional_prompter_showcase.jpg" alt="DiT Regional Prompter Studio 1-Pass Joint-Attention Showcase on Krea 2 Turbo" width="100%" />
</p>

#### Kromoss / MOSS-Image — Native BBox Layout, Upstream LLM Enhancer & `@artist` Embeddings
When **`DiT Regional Prompter (Studio)`** detects a **`MOSSImage`** / **Kromoss** checkpoint, it automatically switches into native BBox mode—converting Studio rectangles, polygons, brush masks, literal `"text"` regions, and `single` / `multi_panel` / `collage` canvas layouts into exact OpenMOSS-compatible single-line `abs_centralized / yxyx` JSON with **zero diffusion overhead** and support for nested sub-boxes (e.g., character box + held object box + shoulder companion + literal typography):
* **`MOSS Prompt & Layout Enhancer`:** Optionally sits upstream of Studio (`Off` bypass by default), using wired **Qwen3.5-9B CLIP** (`clip.generate()`, `0` extra VRAM) or **External OpenAI-compatible APIs** (`llama.cpp`, Ollama, LM Studio, KoboldCpp, vLLM, OpenRouter, OpenAI, Gemini, DeepSeek, Groq) with **`Auto` / `Full` MOSS Skill + Few-Shot Knowledge** to author full spatial layouts and drive Studio's resolution automatically (`width_opt` / `height_opt`).
* **`Kromoss Artist Embeddings`:** Injects `artist_embeddings_nolora.safetensors` (ungated Hugging Face auto-download triggered automatically on `@` typing or queue, plus a once-per-session ETag/SHA-256 check on first use via `auto_update`) with zero-weight-load header search (`@artist:1.2`), `concat` / `blend` modes, and clean bit-exact bypass when left empty.

<p align="center">
  <a href="docs/images/ui_dit_kromoss_regional_studio.jpg"><img src="docs/images/ui_dit_kromoss_regional_studio.jpg" alt="DiT / Kromoss Native BBox Regional Prompter Studio Modal GUI" width="100%" /></a>
  <br /><sub><em>DiT / Kromoss Native BBox Studio mode — click image to open full-resolution UI capture</em></sub>
</p>

<p align="center">
  <img src="docs/images/kromoss_native_bbox_showcase.jpg" alt="Kromoss Native BBox Regional Studio Anthro Showcase XY Grid with BBox Overlays" width="100%" />
</p>

---

### 7. Diagnostic Telemetry & Technical Reference

Every SDXL and DiT Refiner node renders a live inline canvas plot plus a `1920×1160` **`DIAGNOSTIC_GRAPH`** and **`HEALTH_REPORT`** detailing base vs. effective sigma schedules, active step windows, perturbation load, and architecture safety alerts.

<p align="center">
  <img src="docs/images/diagnostic_telemetry_chart.jpg" alt="Ultimate Refiner Diagnostic Telemetry Dashboard" width="100%" />
</p>

<details>
<summary><strong>Click to expand: SDXL (Advanced) &amp; DiT (Advanced) — All 11 Subsystems</strong></summary>

1. **Detail Daemon (`detail_daemon_enabled`, `detail_amount`, `dd_start`, `dd_end`, `dd_bias`, `dd_exponent`, `dd_start_offset`, `dd_end_offset`, `dd_fade`, `dd_smooth`, `dd_cfg_scale_override`)**: Modulates effective sigma passed to the denoiser (`3.5x` UNet scale, `2.5x` Flow-Matching scale) across `[dd_start, dd_end]`. Starting at `dd_start >= 0.35` preserves silhouettes and proportions.
2. **High-Frequency Micro-Noise (`hf_noise_enabled`, `hf_noise_amount`, `hf_noise_seed_offset`)**: Injects deterministic zero-mean 2D FFT high-pass Gaussian noise scaled by $\sigma \cdot \text{env}_{\text{dd}} \cdot 0.12$ to seed pores and weave on deterministic samplers (`Euler`, `DPM++ 2M`). Disabled on smooth Anime/Hardline presets.
3. **CADS (`cads_enabled`, `cads_creativity`, `cads_end`)**: Cosine-anneals Gaussian noise on prompt embeddings (`c_crossattn`, `y`, `txt`) from `t=0` to `cads_end`, plus mid-band (`12%–42%` Nyquist) latent drift at higher tiers.
4. **Weirdness Engine (`weirdness_enabled`, `weirdness_amount`, `weirdness_end`)**: Combines energy-preserving $1/f^\alpha$ spectral pink waves in latent space with orthogonal conditioning rotation ($r_\perp = r - \frac{r \cdot c}{\lVert c \rVert^2}c$) during genesis steps.
5. **Step-Gated Attention Temperature Focus (`attn_focus_enabled`, `attn_focus_scale`, `attn_focus_start`, `attn_focus_end`)**: Scales $Q, K$ in `attn1_patch` by $\sqrt{1 + 0.5(\text{scale}-1)}$ while leaving $V$ untouched (0% speed overhead, FlashAttention/SDPA safe).
6. **PAG & SAG (`pag_enabled`, `pag_scale`, `pag_start`, `pag_end`; UNet-only `sag_enabled`, `sag_scale`, `sag_blur_sigma`, `sag_start`, `sag_end`)**: Perturbed-Attention Guidance and Self-Attention Guidance, step-window gated and auto-bypassed on partial-denoise passes.
7. **FreeU V2 (SDXL UNet Only: `freeu_enabled`, `freeu_b1`, `freeu_b2`, `freeu_s1`, `freeu_s2`, `freeu_start`, `freeu_end`)**: Subtle post-silhouette (`t >= 0.35`, `s2 >= 0.80`) saliency-weighted backbone boost and 2D FFT skip attenuation inside `output_blocks` (0 extra passes).
8. **DiT FreeU (DiT Only, 0 Extra Passes: `dit_freeu_enabled`, `dit_attn_boost`, `dit_mlp_dampen`, `dit_mlp_hf_boost`, `dit_freeu_start`, `dit_freeu_end`)**: Modulates mid-depth transformer Attention and MLP residuals with an orthonormal 2D real Fourier basis and `(0,0)` DC shadow lock across 4D and 5D DiTs.
9. **Spectral 3-Band CFG, APG & Rescale CFG (`rescale_cfg_enabled`, `guidance_mode`, `rescale_cfg_multiplier`, `apg_eta`, `spectral_dc_scale`, `spectral_mid_scale`, `spectral_high_early`, `spectral_high_late`)**: Operates in float32 $v$-prediction space on SDXL (EPS & V-Pred ZSNR safe) and $x_0$ space on Flow-Matching DiTs (with Flow-Matching genesis DC ramp `t = [0.24, 0.44]`).
10. **Split-Brain Timestep (SDXL + DiT, 0 Extra Passes: `split_brain_enabled`, `split_brain_tilt`, `split_brain_start`, `split_brain_end`)**: Depth-wise timestep/AdaLN shift modulated by $\sin(\pi u)^{0.85}$ locking structural blocks earlier while keeping late surface blocks plastic longer.
11. **Smart Auto-Balance (`smart_auto_balance`)**: Softly dips effective CFG up to 15% during overlapping Detail Daemon + PAG peaks to prevent highlight clipping.

</details>

<details>
<summary><strong>Click to expand: Hybrid Highres Fix Parameters (SDXL &amp; DiT)</strong></summary>

| Parameter | Behavior |
| :--- | :--- |
| **`upscale_by`** | Target multiplier (`0.50`–`4.00`, aligned to 32px / VAE stride). Runs whole-canvas Native Highres Fix up to `~2.1x` and switches automatically to Step-Synchronized Latent MultiDiffusion above `2.1x`. |
| **`iterations`** | `1x (Single Pass)` for `1.25x–1.65x`; `2x (Double Pass)` runs a 2-stage progressive pyramid (`1.0x → √S → S`) using `denoise` then `denoise_2nd_pass` (ideal for `>= 1.75x`). |
| **`pre_upscale_mode`** | `Pixel Upscale -> VAE Encode` (sharpest, uses optional `upscale_model` or built-in Lanczos) or `Hybrid Latent + Pixel Blend` (uses optional `latent_opt`). |
| **`dit_denoise_mode`** *(DiT)* | `Balanced Flow Denoise` compensates high Flow-Matching schedule shift via a soft $\sqrt{\text{shift}}$ curve; `Strict Linear` gives gentler polish; `Raw Schedule Tail` uses native ComfyUI slicing. |
| **`detail_enhance`** | Controls built-in detail polish, halo-free pre-sharpening, cosine CFG decay (auto-disabled at `cfg <= 1.15` for distilled/Turbo models), and Dual-Scale YCbCr wavelet color lock. |
| **`structure_protection`** | Controls frequency structure anchoring, scale-aware attention entropy scaling, and low-frequency noise suppression (`Off` / `Light` / `Balanced` / `Strong`). |

</details>

<details>
<summary><strong>Click to expand: Smart Detailer (SAM 3.1) Parameters &amp; Auto-Download</strong></summary>

| Parameter | Behavior |
| :--- | :--- |
| **`sam3_model`** | Auto-scans `models/sams/` and `models/checkpoints/` for `*sam3*.safetensors`. Leave on **`Auto-Download: sam3.1_multiplex_fp16.safetensors`** to pull Comfy-Org's public, completely ungated FP16 SAM 3.1 checkpoint (`~1.62 GB`, zero Hugging Face login/token required) straight into `models/sams/` on first run, or select `None` to drive detailing with a wired `mask_opt`. |
| **`target_area` &amp; `custom_hint`** | Curated multi-hint presets (**Faces**, **Faces + Eyes**, **Eyes Only**, **Hands &amp; Paws**, **Feet, Paws &amp; Hooves**, **Anthro / Furry Head &amp; Muzzle**, or **Custom Hint**) share one single SAM 3.1 vision-backbone pass (~70–100 ms warm) with pixel-mask-accurate tail exclusion. |
| **`crop_size`** | Fixed 1:1 square diffusion buckets (`768` / `896` / `1024`) avoid `torch.compile` Inductor recompiles across varying detections (~1.0–1.5 s/region on RTX 5090), automatically taper excess padding on close-up highres faces, and use optional `upscale_model` on paste-back when the native crop is larger than the bucket. |
| **`color_lock` &amp; `crop_padding`** | Seamless border-faded Gaussian mask + Dual-Scale YCbCr Wavelet Color Lock prevents paste-back seams or exposure shifts. |

</details>

<details>
<summary><strong>Click to expand: Color &amp; Lighting (Advanced) — All 25 Parameters</strong></summary>

| Parameter Group | Controls | Technical Behavior |
| :--- | :--- | :--- |
| **Input & Blend** | `images`, `preset`, `effect_strength`, `image_ref_opt` | `images` in Slot 0 (bypass-safe); `image_ref_opt` in Slot 1; `effect_strength` interpolates from post-Color-Match baseline to graded output. |
| **Reference Color Match** | `color_match_method`, `color_match_strength` | GPU `hm-mvgd-hm`, `hm-mkl-hm`, `mvgd`, `mkl`, `hm`, or `reinhard` against `image_ref_opt` before Retinex grading. |
| **Tonal & Dynamic Range** | `exposure`, `shadow_lift`, `midtone_gamma`, `highlight_recovery`, `black_point`, `contrast_s_curve`, `auto_adaptive_tonal` | Scene-referred EV shift, detail-preserving shadow toe, power-law midtone gamma, highlight roll-off, black anchor, and `2%–98%` luminance quantile auto-curve. |
| **Detail & Glow** | `clarity_micro_contrast`, `emissive_glow_bloom` | Texture-masked multi-scale `tanh` local clarity (protects smooth gradients) + multi-radius screen-space emissive bloom. |
| **Color & Split-Tone** | `vibrance`, `saturation`, `temperature`, `tint`, `shadow_tint_r/g/b`, `highlight_tint_r/g/b` | Saturation-protected vibrance, global saturation, R/B temperature, G/M tint, and luminance-weighted shadow/highlight RGB split-toning. |
| **Preview** | `comparison_mode` | `Single (Fastest)`, `Side-by-Side (Before | After)`, or `All Lighting Presets XY Grid`. |

</details>

---

## Benchmark Reproducibility Log (Models, Prompts & Settings)

Every showcase image in this repository was generated locally in ComfyUI with fixed seeds and zero post-processing outside the documented nodes.

<details>
<summary><strong>Click to expand: Full Verbatim Model, LoRA, Prompt, Seed &amp; Parameter Table (All 20 Visuals: 11 Generated Showcases, Telemetry &amp; 9 Live UI Captures)</strong></summary>

1. **[`hero_sdxl_before_after.jpg`](docs/images/hero_sdxl_before_after.jpg)** (`3WolfMondAI-SDG v1.0`, SDXL V-Prediction + ZSNR via `Smart Loader` + `LoRA Stacker`: Custom Style LoRA @ `0.85`, Fur Enhancer LoRA @ `0.60`)
   * **Comparison:** Raw Baseline (`Off`) vs. `SDXL (Simple)` (`Anime - High` + `Spectral 3-Band` + `Split-Brain +0.14` + `FreeU Subtle Depth`) vs. `+ Highres Fix (Hybrid) 1.75x` (`2x Double Pass`, `4x-AnimeSharp`, `denoise=0.36/0.26`, `Crisp` detail, `Balanced` protection)
   * **Seed / Sampler / Resolution:** Seed `418207` | `30` base + `16` hires steps | CFG `6.5` base / `5.2` hires | `euler_ancestral` / `sgm_uniform` | `896×1152 → 1568×2016`
   * **Positive:** `masterpiece, best quality, newest, safe, <style_lora_triggers>, solo, female, anthro, arctic wolf, white fur, silver fur, fluffy, thick fur, amber eyes, upper body, portrait, navy hooded cloak, gold embroidery, fur-trimmed cloak, brown leather tunic, high collar, belt, gloves, holding lantern, glowing lantern, snowy pine forest, twilight, falling snow, warm rim lighting, depth of field, sharp focus, fully clothed`
   * **Negative:** `worst quality, bad quality, nsfw, explicit, questionable, nudity, naked, sexually suggestive, lingerie, underwear, revealing clothing, gore, lowres, blurry, watermark, text, signature, extra fingers, bad anatomy, human face, human ears, human skin`

2. **[`hero_dit_krea2_before_after.jpg`](docs/images/hero_dit_krea2_before_after.jpg)** (`Krea 2 Turbo INT8` + `Qwen3-VL 4B FP8` + `Wan 2.1 VAE`, 8-Step Distilled `CFG = 1.0` DiT)
   * **Comparison:** 1 MP Base Pass (`1024×1024` Lanczos reference) vs. `+ DiT Highres Fix (Hybrid) 2.0x` (`2048×2048`, `2x Double Pass`, `6+6` steps, `CFG = 1.0`, `denoise=0.36/0.26`, `Crisp` detail, `Balanced` protection)
   * **Seed / Sampler / Resolution:** Seed `505921` | `8` base + `6+6` hires steps | CFG `1.0` | `euler` / `simple` | `1024×1024 → 2048×2048`
   * **Positive:** `Editorial medium-format close-up film portrait of a young botanist woman inside a sunlit Victorian glass greenhouse, wearing a camel corduroy overshirt and olive waxed field jacket over a linen collar, examining dewy emerald fern fronds, warm morning sunlight catching natural freckles, sharp hazel iris reflections, fine eyelashes, tactile corduroy ribs and delicate water droplets on fern veins, Hasselblad 80mm f/2.8 lens, authentic Kodak Portra film grain. Strictly PG-13 SFW framing, fully clothed subjects, no nudity, no suggestive content.`

3. **[`style_steering_showcase.jpg`](docs/images/style_steering_showcase.jpg)** (Row 1: `WAI-Illustrious-SDXL v17.0` | Row 2: `RealVisXL V5.0`)
   * **Row 1 (`WAI-Illustrious-SDXL v17.0`, Modern Anime):** `Baseline (Off)` vs. `SDXL (Simple)` (`Anime - High` + `Split-Brain +0.14` + `FreeU Balanced Pop`, `hf_noise=Off`) | Seed `612409`, `28` steps, CFG `6.0`, `euler` / `sgm_uniform`, `896×1152`
     * **Positive:** `masterpiece, best quality, amazing quality, newest, safe, general, solo, female, close-up, upper body, long platinum blonde hair, braided hair, emerald eyes, ornate silver paladin armor, gold filigree engraving, royal blue cape, high collar blouse, crystal brooch, sunlit gothic cathedral courtyard, floating white petals, dramatic sunlight, depth of field, sharp focus, fully clothed`
   * **Row 2 (`RealVisXL V5.0`, DSLR Photorealism):** `Baseline (Off)` vs. `SDXL (Simple)` (`Realism - High` + `Split-Brain +0.14`) | Seed `741822`, `28` steps, CFG `5.5`, `dpmpp_2m` / `karras`, `896×1152`
     * **Positive:** `raw candid 85mm DSLR close-up portrait of a weathered Scottish lighthouse keeper in his 40s, salt-and-pepper beard, piercing hazel eyes, natural weathered skin, wearing a thick navy cable-knit wool sweater and olive waxed canvas storm coat with brass button collar, overcast coastal daylight, shallow depth of field, sharp focus on eyes, authentic film photography, fully clothed, safe`

4. **[`xy_rescale_cfg_modes.jpg`](docs/images/xy_rescale_cfg_modes.jpg)** (`NoobAI-XL V-Pred v1.0`, `V-Prediction + ZSNR` via `Smart Loader`)
   * **Comparison:** Elevated CFG `8.5` — `Off` vs. `Mild Anti-Burn (0.35)` vs. `Strong Anti-Burn (0.70)` vs. `Spectral 3-Band Strong` | Seed `707331`, `28` steps, `euler_ancestral` / `sgm_uniform`, `896×1152`
   * **Positive:** `masterpiece, best quality, newest, safe, solo, female, sunlit portrait, bright golden sunlight streaming through stained glass windows, white silk blouse with gold trim, navy waistcoat, warm glowing amber highlights, crisp shadow contrast, fully clothed`

5. **[`xy_cads_weirdness.jpg`](docs/images/xy_cads_weirdness.jpg)** (`WAI-Illustrious-SDXL v17.0`)
   * **Comparison:** `Off (Strict Prompt Match)` vs. `CADS: High Variation` vs. `Weirdness: Subtle Creative Flair` vs. `Weirdness: Bold Scene Re-Mix` | Seed `519204`, `28` steps, CFG `6.0`, `euler_ancestral` / `sgm_uniform`, `896×1152`
   * **Positive:** `masterpiece, best quality, amazing quality, newest, safe, general, solo, female, upper body, silver bob hair, amber eyes, crimson techwear jacket, black turtleneck, dark tactical trousers, gloves, holding glowing cyan katana hilt, rainy cyberpunk neon street at night, wet asphalt reflections, dramatic lighting, fully clothed`

6. **[`hybrid_vs_tiled_ghosting.jpg`](docs/images/hybrid_vs_tiled_ghosting.jpg)** (`Hassaku XL Illustrious v3.4` + `4x-AnimeSharp`)
   * **Comparison:** Standard Pixel-Tiled Upscaling (`512×512` tiles, `denoise=0.48`, `16` steps, `40.7s`) vs. `Highres Fix (Hybrid)` (`2x Double Pass`, `denoise=0.42/0.28`, `Balanced` protection & detail, `20.0s`) | Seed `884422`, `1216×832 → 2432×1664`
   * **Positive:** `masterpiece, best quality, newest, safe, solo, female, hooded traveler wearing a dark green cloak and boots, holding a wooden walking staff, standing on the left edge of a grassy rocky cliff overlooking a wide empty sunlit valley, vast open blue sky with soft clouds, distant misty mountains, granite boulders and sparse bushes, wide landscape framing, fully clothed`

7. **[`hybrid_hires_comparison.jpg`](docs/images/hybrid_hires_comparison.jpg)** (Row 1: `WAI-Illustrious-SDXL v17.0` | Row 2: `3WolfMondAI-SDG v1.0` + Custom Style & Fur Enhancer LoRAs)
   * **Row 1:** 1 MP Base Lanczos vs. `Highres Fix (Hybrid) 2.0x` (`2x Double Pass` + `4x-AnimeSharp`, `denoise=0.38/0.28`, `896×1152 → 1792×2304`, seed `612409`, same prompt as #3 Row 1).
   * **Row 2:** `structure_protection: Off` vs. `Strong` under extreme `denoise = 0.68` (`1.75x`, `896×1152 → 1568×2016`, base seed `418207`, hires seed `418226`, same prompt & LoRAs as #1).

8. **[`color_lighting_presets_grid.jpg`](docs/images/color_lighting_presets_grid.jpg)** & **[`color_match_before_after.jpg`](docs/images/color_match_before_after.jpg)** (`RealVisXL V5.0` → Live GPU `UltimateRefinerColorSimple`)
   * **Seed / Sampler / Resolution:** Seed `660912` | `28` steps | CFG `5.5` | `dpmpp_2m` / `karras` | `1216×832`
   * **Positive:** `Cinematic film still, wide medium shot of a clockmaker artisan in a layered tweed vest and linen shirt inside a stone-and-oak workshop, examining an intricate glowing brass and cyan glass astrolabe on a workbench, warm lantern rim lighting, deep shadows, neutral balanced exposure, 35mm lens, fully clothed`

9. **[`regional_prompter_showcase.jpg`](docs/images/regional_prompter_showcase.jpg)** (`WAI-Illustrious-SDXL v17.0` + Per-Region Hook-LoRAs: Custom Style LoRA @ `0.75` & Fur Enhancer LoRA @ `0.55` isolated to Region 1)
   * **Seed / Sampler / Resolution:** Seed `334912` | `28` base + `14` hires steps | CFG `6.0` / `5.2` | `euler_ancestral` / `sgm_uniform` | `1216×832 → 1824×1248` (`base_weight=0.18`, `anti_bleed_strength=0.48`, `feather=0.09`, `end_step=0.82`)
   * **Global:** `masterpiece, best quality, amazing quality, newest, safe, general, duo, upper body, sunlit medieval stone guild courtyard, warm golden afternoon light, detailed architecture, fully clothed`
   * **Region 1 (Left — Isolated Style & Fur Enhancer LoRAs):** `<style_lora_triggers>, male, anthro, wolf, silver fur, white fur, fluffy, thick fur, wolf ears, wolf snout, amber eyes, emerald green hooded ranger cloak, brown leather chestplate, belt, holding wooden bow, calm expression, standing, fully clothed`
   * **Region 2 (Right — No Fur LoRA):** `female, human, clear human face, long crimson red hair, sapphire blue eyes, gleaming silver knight plate armor with gold filigree, white shoulder cape over navy tunic, holding steel longsword, warm confident smile, standing, fully clothed`

10. **[`dit_regional_prompter_showcase.jpg`](docs/images/dit_regional_prompter_showcase.jpg)** (`Krea 2 Turbo INT8` + `Qwen3-VL 4B FP8` + `Wan 2.1 VAE`, 1-Pass Joint-Attention, `8` Base + `6` Hires Steps, `CFG = 1.0`, `1344×768 → 2016×1152`)
    * **Row 1 (3-Artisan Conservatory Photorealism, Seed `509831`):** 3-column layout (`0.02..0.32`, `0.35..0.65`, `0.68..0.98`), `base_weight=0.35`, `anti_bleed_strength=0.35`, `feather=0.12`, `end_step=0.78` + `1.5× DiT Highres Fix` (`denoise=0.34`).
      * **Global:** `Editorial medium-format film photograph inside a sunlit historic brick conservatory courtyard, natural morning light, stone floor, glass roof windows, 50mm lens, authentic film grain. Strictly PG-13 SFW framing, fully clothed subjects, no nudity, no suggestive content.`
      * **Regions 1 / 2 / 3:** Crimson-coat botanist holding brass watering can (`R1`) | Emerald-tweed bearded clockmaker holding golden pocket chronometer (`R2`) | Cobalt-apron ceramicist holding white porcelain vase (`R3`).
    * **Row 2 (Mixed Anthro + Human Sky-Galleon Spatial Control, Seed `618420`):** 2-column layout (`0.03..0.46`, `0.54..0.97`), `base_weight=0.30`, `anti_bleed_strength=0.38`, `feather=0.11`, `end_step=0.80` + `1.5× DiT Highres Fix` (`denoise=0.34`).
      * **Global:** `High-detail cinematic fantasy concept illustration on the wooden teak deck of a Victorian sky-galleon airship sailing above a golden sunset sea of clouds, warm golden hour sunlight, rich painterly material texture. Strictly PG-13 SFW framing, fully clothed subjects, no nudity, no suggestive content.`
      * **Region 1 (Left):** `a single anthropomorphic golden lion airship captain standing upright, thick tawny lion mane, golden fur, feline muzzle, amber eyes, brass aviator goggles resting on his forehead, wearing a dark navy blue wool naval greatcoat with gold shoulder epaulets over a buttoned cream waistcoat, holding a polished brass spyglass, noble expression, fully clothed`
      * **Region 2 (Right):** `a single young human woman sky-navigator standing upright, braided platinum silver hair, clear human face, sapphire blue eyes, wearing a crimson red leather flight jacket with cream shearling collar over a high-collar charcoal tunic and leather gloves, holding an ornate glowing cyan glass astrolabe compass, warm confident smile, fully clothed`

11. **[`kromoss_native_bbox_showcase.jpg`](docs/images/kromoss_native_bbox_showcase.jpg)** (`kromoss_bf16_OPD-priming` + `Custom Style OPD LoRA (0.85)` + `8-Step OPD Turbo (1.0)`, Single-Pass Native `abs_centralized / yxyx` BBox, `8` Steps, `CFG = 1.0`, `euler / simple`, `1216×832`) — 4-scene Anthro Pitchdeck verifying nested held props, `"FOX & HEARTH"` literal text rendering, multi-species duo + center prop, dual nested sub-boxes, and 3-panel comic strips.

12. **UI & Diagnostic Captures (9 files):** [`diagnostic_telemetry_chart.jpg`](docs/images/diagnostic_telemetry_chart.jpg) ([diagnostics.py](core/diagnostics.py)); [`ui_regional_prompter_studio.jpg`](docs/images/ui_regional_prompter_studio.jpg), [`ui_dit_kromoss_regional_studio.jpg`](docs/images/ui_dit_kromoss_regional_studio.jpg), [`ui_smart_loader_lora_stacker.jpg`](docs/images/ui_smart_loader_lora_stacker.jpg), and [`workflow_1_sdxl_hybrid.jpg`](docs/images/workflow_1_sdxl_hybrid.jpg)–[`workflow_5_kromoss_moss_bbox.jpg`](docs/images/workflow_5_kromoss_moss_bbox.jpg) (captured at full high-DPI resolution directly from live ComfyUI `v0.48.0`).

</details>

---

## Built-In Tag Autocomplete (Optional QoL)

Ultimate Refiner includes an optional, self-contained **Tag Autocomplete** engine for **Regional Prompter Studio**, **Smart Loader**, and standard ComfyUI multiline prompt boxes—no external autocomplete extension required.

> [!NOTE]
> **Zero Tag Lists Bundled:** No Danbooru/e621 CSV datasets are shipped inside this repository. Any tag list you download, upload, or import is stored locally in `user_data/autocomplete/` (gitignored).

### How to Load or Add Your Own CSV Tag Lists

1. Open **Settings → Ultimate Refiner → Tag Autocomplete → Manage / Download Tag Lists** (or click the **`Tags`** button in the top bar of **Regional Prompter Studio**).
2. Choose any of the following options:
   * **1-Click Master Downloads:** Download the community-standard **Danbooru** (`danbooru.csv`) and/or **e621** (`e621.csv`) tag lists directly from DominikDoom's `a1111-sd-webui-tagcomplete` repository.
   * **Custom URL Download:** Paste any raw `https://` URL pointing to a `.csv` or `.txt` tag list.
   * **Upload Your Own CSV / TXT:** Select a local `.csv` or `.txt` file from disk (supports standard 1- to 4-column formats: `tag`, `tag,count`, `tag,category,count`, or `tag,category,count,aliases`), or drop files directly into `Ultimate Refiner/user_data/autocomplete/`.
   * **Import from `ComfyUI-Custom-Scripts`:** If an existing `ComfyUI-Custom-Scripts/user/autocomplete.txt` is detected, a 1-click import button lets you bring it over automatically.
3. **Coexistence with `ComfyUI-Custom-Scripts`:** **`Auto-Yield to ComfyUI-Custom-Scripts`** is **off by default** so Ultimate Refiner's built-in autocomplete works immediately on modern ComfyUI frontends (and only yields if enabled while Custom-Scripts is actively attached to a non-Ultimate Refiner node).

---

## Troubleshooting & Bug Reports

For full node-by-node wiring diagrams, Regional Prompter Studio tutorials, and V-Pred / DiT setup recipes, see **[`WALKTHROUGH.md`](WALKTHROUGH.md)**.

| Symptom | Fix |
| :--- | :--- |
| Highlights blown or colors oversaturated at high CFG | Enable **`Spectral 3-Band (Crisp Anatomy + Anti-Burn)`** or **`Spectral 3-Band Strong`** in `rescale_cfg_mode`, or step down the preset tier (`Ultra` → `Medium` / `High`). |
| Tile seams or phantom background clones during upscaling | Use **`Ultimate Refiner - Highres Fix (Hybrid)`** (or **`DiT Highres Fix (Hybrid)`**) with `structure_protection` on **`Balanced`** or **`Strong`** instead of pixel-tiled upscalers. |
| Washed-out contrast or color shift after upscaling | Pass the upscaled image through **`Color & Lighting (Simple)`** with your 1 MP base image connected to `image_ref_opt` (`hm-mvgd-hm`). |
| Extra fingers or distorted hands in multi-character SDXL scenes | Set `freeu_mode` to **`Off (Best for Clean Hands & Limbs)`**. |
| Maximum sampling speed (`it/s`) | Set `attention_guidance` to **`Off (Fastest Speed)`**. **DiT FreeU**, **Spectral 3-Band CFG**, **Attention Focus**, and **Split-Brain Timestep** all add **0 extra forward passes**. |

> [!IMPORTANT]
> **Reporting Bugs & Traceback Errors:** If you encounter a runtime error, node validation issue, or unexpected model behavior, please open an issue on **[GitHub Issues](https://github.com/thehydra1/Ultimate-refiner/issues)** and paste the **full ComfyUI console traceback** along with your ComfyUI version, PyTorch/CUDA build, and the checkpoint or DiT architecture used so it can be reproduced and fixed promptly.

---

## Credits & License

Created by **Hydra**, with AI-assisted development and documentation engineering using **Google Gemini (Gemini 4 Carbon)**. Released under the [MIT License](LICENSE).

Portions of FreeU skip-connection modulation and Detail Daemon schedule interpolation incorporate MIT-licensed open-source notices detailed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). All Hybrid Highres Fix, DiT refinement, Spectral 3-Band CFG, Split-Brain Timestep, Regional Prompter, Smart Loader, LoRA Stacker, and Retinex color-grading modules are original clean-room implementations with zero GPL-3.0 code.
