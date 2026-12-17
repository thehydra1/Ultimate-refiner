# Hydra's Refiner Nodes (`Ultimate Refiner`)

**All-in-one model steering, whole-canvas Hybrid Highres Fix, Interactive Regional Prompter Studio, Right-Click Krita-Style Inpaint Studio, SAM 3.1 Smart Detailer, Smart Loader, LoRA Stacker, and ~10 ms GPU Color & Lighting for ComfyUI.**  
Supports **SDXL / Illustrious / NoobAI / Pony / Photoreal** (EPS & V-Prediction + ZSNR) and **Flow-Matching DiTs** (**Kromoss / MOSS-Image**, **Krea 2 RAW / Turbo**, **Flux 1 / Flux 2**, **Qwen-Image**, **Anima**, **Lumina 2**, **SD3.5**, **Wan**).

<p align="center">
  <a href="#core-highlights">Highlights</a> ·
  <a href="#installation">Install</a> ·
  <a href="#included-workflows">Workflows</a> ·
  <a href="#right-click-inpaint-studio">Inpaint Studio</a> ·
  <a href="#visual-showcase">Visual Showcase</a> ·
  <a href="#all-17-nodes-at-a-glance">All 17 Nodes</a> ·
  <a href="#built-in-tag-autocomplete">Tag Autocomplete</a> ·
  <a href="#troubleshooting--bug-reports">Troubleshooting</a> ·
  <a href="WALKTHROUGH.md">Walkthrough</a>
</p>

<p align="center">
  <img src="docs/images/hero_sdxl_before_after.jpg" alt="Ultimate Refiner SDXL Seed-Locked Style Steering + 1.75x Hybrid Highres Fix" width="100%" />
</p>

<p align="center">
  <img src="docs/images/hero_dit_krea2_before_after.jpg" alt="Flow-Matching DiT Krea 2 Turbo 8-Step + 2.0x Whole-Canvas DiT Highres Fix" width="100%" />
</p>

> [!NOTE]
> **100% Authentic Local Renders:** Every comparison, macro cutout, and UI capture in this repo was rendered directly in ComfyUI on fixed seeds with zero external retouching. Full verbatim models, LoRAs, prompts, and seeds live in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.  
> **New here?** Check the **[Step-by-Step Visual Walkthrough (`WALKTHROUGH.md`)](WALKTHROUGH.md)** for starter recipes and annotated UI tours.

---

## Core Highlights

Instead of chaining competing model-steering, upscaling, masking, and color-grading packs by hand, **Ultimate Refiner** coordinates the entire pipeline in one zero-dependency suite:

* **🎨 Right-Click Krita-Style Inpaint Studio:** Right-click *any* image node in ComfyUI to launch a fullscreen touch-up & SDXL inpainting studio—with Magnetic/Polygonal/Lasso selection, Paint/Clone/Spot-Heal brushes, Krita-style saved Style LoRAs, step-based strength, smart auto region resolution, and zero output-folder bloat.
* **🎛️ Style-Safe Model Steering (`SDXL` & `DiT`):** Coordinated Detail Daemon, Spectral 3-Band CFG (V-Pred & high-CFG anti-burn), Split-Brain Timestep, FreeU / DiT FreeU, CADS, and Weirdness—zero style drift and 0 extra passes on DiTs.
* **🔍 Whole-Canvas Hybrid Highres Fix:** Seamless whole-canvas refinement up to `2.1×` (auto-switching to Step-Synchronized Latent MultiDiffusion above `2.1×`)—**2× faster** than pixel-tiled upscalers with zero seams or phantom clones.
* **🧩 Interactive Regional Prompter Studio (`SDXL`, `DiT` & `Kromoss/MOSS`):** Multi-shape masks (Rects, Polygons, Brush, Cutouts), isolated per-region LoRAs, 1-pass Joint/Cross-Attention routing for DiTs, native **Kromoss / MOSS-Image** BBox JSON compilation + optional LLM layout enhancer & `@artist` embeddings.
* **🎯 SAM 3.1 Smart Detailer & ~10 ms GPU Color Grading:** Single-pass open-vocabulary detailing for faces, eyes, hands/paws, and feet (1-click ungated HF download) plus zero-resample GPU Retinex grading & reference color match.
* **⚡ Zero-Friction Loaders & Built-In Autocomplete:** Memory-cached `Smart Loader` (EPS, V-Pred ZSNR, DiT, `.gguf`), 1-wire `LoRA Stacker`, and self-contained Danbooru/e621 **Tag Autocomplete**.

---

## Installation

**Option 1 — Git Clone (Recommended):**
```bash
cd "<path-to-ComfyUI>/custom_nodes"
git clone https://github.com/thehydra1/Ultimate-refiner.git "Ultimate Refiner"
```
**Option 2 — Manual ZIP:** Download ZIP from GitHub and extract so `__init__.py` lives at `ComfyUI/custom_nodes/Ultimate Refiner/__init__.py`.

Restart ComfyUI and hard-refresh your browser (`Ctrl + F5`). **No extra `pip install` packages required**—all **17 nodes** appear under **`Hydra's Refiner Nodes`**, and all **5 starter workflows** appear under **Workflow → Browse Templates → Ultimate Refiner**.

---

## Included Workflows

All **5 starter templates** use only **Ultimate Refiner + built-in ComfyUI nodes** (plus optional `ComfyUI-GGUF` for `.gguf` DiTs). Open via **Workflow → Browse Templates → Ultimate Refiner** or drag any JSON onto the canvas.

| # | Template | Pipeline Overview |
| :-: | :--- | :--- |
| **1** | **[SDXL Simple + Hybrid Highres Fix](example_workflows/1_SDXL_Simple_and_Hybrid_Highres_Fix.json)** | `LoRA Stacker` → `Smart Loader` (EPS / V-Pred ZSNR) → `SDXL (Simple)` → `KSampler` → `Highres Fix (Hybrid)` → optional `Smart Detailer (SAM3)` & `Color & Lighting`. |
| **2** | **[DiT Simple + Hybrid Highres Fix](example_workflows/2_DiT_Simple_and_Hybrid_Highres_Fix.json)** | `Smart Loader` (DiT / `.gguf`) + `LoRA Stacker` + `Resolution Selector` → `DiT (Simple)` → `KSampler` → `DiT Highres Fix (Hybrid)` → `Color & Lighting`. |
| **3** | **[SDXL Regional Studio + 2× Highres](example_workflows/3_SDXL_Regional_Prompter_Double_Highres_Fix.json)** | `Regional Prompter (Studio)` (isolated per-region LoRAs, `model` → Pass 1, `clean_model` → `Highres Fix (Hybrid)` `2x Double Pass`) → optional `Smart Detailer (SAM3)`. |
| **4** | **[DiT Regional Studio + DiT Highres](example_workflows/4_DiT_Regional_Prompter_Highres_Fix.json)** | `DiT Regional Prompter (Studio)` (1-pass Joint-Attention for Krea 2 / Flux / Qwen / Lumina; Cross-Attention for Anima / Wan) → `DiT Highres Fix (Hybrid)`. |
| **5** | **[Kromoss / MOSS Native BBox Studio](example_workflows/5_Kromoss_MOSS_Native_BBox_Regional_Studio.json)** | 8-Step OPD Turbo LoRA + `Smart Loader` (`Loader Only`) → optional `MOSS Prompt & Layout Enhancer` → `DiT Regional Studio` (native JSON BBox) → `Kromoss Artist Embeddings` → `KSampler`. |

<details>
<summary><strong>Click to expand: Full-Resolution Workflow Graph Previews (All 5 Templates)</strong></summary>

1. **SDXL Simple + Hybrid Highres Fix** — [Full Resolution](docs/images/workflow_1_sdxl_hybrid.jpg)  
   <img src="docs/images/workflow_1_sdxl_hybrid.jpg" alt="Workflow 1" width="100%" />
2. **DiT Simple + Hybrid Highres Fix** — [Full Resolution](docs/images/workflow_2_dit_hybrid.jpg)  
   <img src="docs/images/workflow_2_dit_hybrid.jpg" alt="Workflow 2" width="100%" />
3. **SDXL Regional Prompter Studio + 2× Hybrid Highres Fix** — [Full Resolution](docs/images/workflow_3_regional_prompter.jpg)  
   <img src="docs/images/workflow_3_regional_prompter.jpg" alt="Workflow 3" width="100%" />
4. **DiT Regional Prompter Studio + DiT Highres Fix** — [Full Resolution](docs/images/workflow_4_dit_regional.jpg)  
   <img src="docs/images/workflow_4_dit_regional.jpg" alt="Workflow 4" width="100%" />
5. **Kromoss / MOSS-Image Native BBox Regional Studio** — [Full Resolution](docs/images/workflow_5_kromoss_moss_bbox.jpg)  
   <img src="docs/images/workflow_5_kromoss_moss_bbox.jpg" alt="Workflow 5" width="100%" />

</details>

---

## Right-Click Inpaint Studio

No extra node needed—**right-click any image node in ComfyUI** (`PreviewImage`, `SaveImage`, `LoadImage`, `Highres Fix`, `Smart Detailer`, etc.) and click **`🎨 Open in Inpaint Studio (Ultimate Refiner)`** to edit and inpaint directly inside ComfyUI's live VRAM session.

<p align="center">
  <img src="docs/images/ui_inpaint_studio.jpg" alt="Right-Click Inpaint Studio — Paint-Over, Auto Smart Region Box, Step-Based Strength & Right-Click Brush Wheel HUD" width="100%" /><br/>
  <sub><em><b>1. Paint-Over &amp; Masking:</b> Touch-up brush hint, auto-computed <code>Crop 448×448 → Work 640×640 (Auto)</code> box, Right-Click Brush Wheel HUD, and true step-based strength (<code>60% = 14/24 steps</code>).</em></sub>
</p>

<p align="center">
  <img src="docs/images/ui_inpaint_studio_compare.jpg" alt="Right-Click Inpaint Studio — Live Result, Auto-Hidden Mask, Variation Comparison Bar & Style LoRA Editor" width="100%" /><br/>
  <sub><em><b>2. Live Result &amp; Style Editor:</b> Mask auto-hides for review, floating <code>#1 / #2 / Base (0)</code> blink-compare bar with <b>Erase Parts</b>, and Krita-style <b>Edit Style</b> drawer with saved Style LoRAs.</em></sub>
</p>

* **Zero Output-Folder Bloat:** All trial passes and 1–4 variations stay strictly in memory until you explicitly click **`💾 Save to Output`**, **`⬇ Download PNG`**, or **`📋 Copy`** (with an unsaved-edits close guard).
* **Krita-Style Custom Styles & Zero Concept-LoRA Bleed:** Auto-harvests your clean pre-LoRA base checkpoint from `Smart Loader` (`0.00s` cache hit), V-Pred/EPS mode, Clip Skip, and VAE—while keeping **Style LoRAs** (saved at fixed weights inside reusable custom Styles in `user_data/inpaint_studio_styles.json` alongside auto-prepended Prefix/Suffix/Negative tags) and **Extra One-Off LoRAs** completely isolated from upstream graph concept LoRAs.
* **Krita-Parity SDXL Inpaint Engine:**
  * **True Step-Based Strength:** `35%` of 24 base steps executes **8 actual steps** (`60%` → 14 steps) with V-Pred ZSNR partial-denoise safety.
  * **Outward-Feathered Solid-Core Masking + Differential Diffusion:** Keeps `1.0` full strength inside your painted mask (eliminating paint-over ghosting) while proportionally capping outward feathering so small features (eyes, hands, mouths) never bleed onto adjacent cheeks or sleeves.
  * **Automatic Smart Region Resolution (`Auto (Smart Match)`):** Keeps wide surrounding context (`~448px`) around tiny masks and picks SDXL's crisp `640–1024px` sweet spot instead of blowing tiny crops up to `1024×1024`.
  * **Keep Paint-Over vs. Context Fill:** Refine rough painted hints cleanly or pre-fill with Telea context for clean object removal.
* **Touch-Up, Selection & Review Tools:**
  * **Selection & Masking:** Mask Brush (`M`), Mask Eraser (`E`), Rect/Ellipse Marquee (`Q`), Freehand Lasso (`L`), Polygonal Select (`P`), **Sobel Edge-Snapping Magnetic Select (`A`)**, Magic Wand (`W`), Grow/Shrink/Invert, and 1-click **`✕ Clear Mask / Box (Ctrl+D)`**.
  * **Zero-VRAM Touch-Up Layer:** Paint Brush (`B`) + Eyedropper (`I` / `Alt`-click), Eraser (`R`), **Clone Stamp (`S`)**, **Instant OpenCV Spot Healing (`J`)**, and **Smudge / Blend (`U`)**.
  * **Fast Review UX:** Right-click canvas for a **Photopea-style Brush Wheel HUD** (safe click-outside dismiss), auto-hidden mask on preview/variations, **`1–4`** variant switching + **`Base (0)`** blink-compare, **Soft-Erase Parts**, **Before/After split wipe (`\`)**, drag-and-drop / `Ctrl+V` loading, and **`?`** shortcuts legend.

---

## Visual Showcase

### 1. Style-Appropriate Model Steering (`Anime`, `Hardline`, `Realism`, `Backgrounds`)
Presets complement your checkpoint and style LoRAs without altering their art style: **`Anime` / `Hardline`** disable Fourier micro-noise for clean cel/fur gradients while sharpening eyes, hair, and filigree; **`Realism` / `Backgrounds`** pair late-biased Detail Daemon with subtle high-pass micro-noise for skin pores and fabric weave. *(On distilled `CFG = 1.0` DiTs, the biggest gains come from `DiT Highres Fix`, `DiT Regional Studio`, and `Color & Lighting`.)*

<p align="center">
  <img src="docs/images/style_steering_showcase.jpg" alt="Style-Appropriate Model Steering Across Modern Anime and DSLR Photorealism" width="100%" />
</p>

<details>
<summary><strong>Click to expand: High-CFG Anti-Burn Recovery (Spectral 3-Band CFG), CADS / Weirdness Pose Restaging &amp; Diagnostic Telemetry</strong></summary>

* **`Rescale CFG` & `Spectral 3-Band CFG`:** Decomposes elevated-CFG / V-Pred guidance via 2D `rfftn` into independent DC Lighting (anti-burn), Mid Anatomy, and High-Frequency bands.
  <img src="docs/images/xy_rescale_cfg_modes.jpg" alt="Rescale CFG and Spectral 3-Band CFG Recovery" width="100%" />
* **`CADS` & `Weirdness`:** Relax rigid fixed-seed framing via cosine-annealed prompt noise and orthogonal genesis restaging.
  <img src="docs/images/xy_cads_weirdness.jpg" alt="CADS and Weirdness Pose Restaging" width="100%" />
* **Live Sigma Telemetry & `DIAGNOSTIC_GRAPH`:** Every SDXL/DiT Refiner renders live step windows, sigma schedules, and architecture safety alerts.
  <img src="docs/images/diagnostic_telemetry_chart.jpg" alt="Ultimate Refiner Diagnostic Telemetry Dashboard" width="100%" />

</details>

---

### 2. Whole-Canvas Hybrid Highres Fix (`SDXL` & `DiT`)
Refines the **entire canvas seamlessly** up to `2.1×` (auto-switching to Step-Synchronized Latent MultiDiffusion above `2.1×`), eliminating the tile seams and phantom background figures common to pixel-tiled upscalers while running **2× faster** (`20.0s` vs. `40.7s` at `2432×1664` on RTX 5090).

<p align="center">
  <img src="docs/images/hybrid_vs_tiled_ghosting.jpg" alt="Standard Pixel-Tiled Upscaling vs Ultimate Refiner Highres Fix (Hybrid) at 2.0x" width="100%" />
</p>

<details>
<summary><strong>Click to expand: 2.0× Progressive Pyramid Scaling &amp; High-Denoise Structure Protection Lock</strong></summary>

`2x (Double Pass)` steps progressively (`1.0× → √S → S`), while `structure_protection: Strong` locks base silhouettes and emblem geometry even at `denoise = 0.68`:
<img src="docs/images/hybrid_hires_comparison.jpg" alt="Whole-Canvas Hybrid Highres Fix 2.0x Progressive Scaling and Structure Protection" width="100%" />

</details>

---

### 3. Interactive Regional Prompter Studio (`SDXL`, `DiT` & `Kromoss / MOSS-Image`)
Both **`Regional Prompter (Studio)`** (SDXL) and **`DiT Regional Prompter (Studio)`** provide an inline mini-canvas + fullscreen **Pop-Out Studio** with Rectangles, Polygons, Brush/Eraser masks, Cutouts (`✂`), Reference Backdrops, isolated per-region LoRAs, and a mask-free **`clean_model`** wire for Highres Fix.

* **SDXL Multi-Species & Per-Region LoRA Isolation** (fur/style LoRAs scoped strictly to Region 1, keeping Region 2 completely clean):
<p align="center">
  <img src="docs/images/regional_prompter_showcase.jpg" alt="SDXL Regional Prompter Studio Multi-Species and Per-Region LoRA Isolation Showcase" width="100%" />
</p>

* **Flow-Matching DiTs (1-Pass Joint-Attention & Cross-Attention)** — 0 extra diffusion passes on Krea 2 / Flux 1 / Flux 2 / Qwen-Image / Lumina 2, and automatic Cross-Attention coupling on Anima / Cosmos / Wan:
<p align="center">
  <img src="docs/images/dit_regional_prompter_showcase.jpg" alt="DiT Regional Prompter Studio 1-Pass Joint-Attention Showcase on Krea 2 Turbo" width="100%" />
</p>

* **Kromoss / MOSS-Image Native BBox Layout, LLM Enhancer & `@artist` Embeddings** — compiles Studio boxes, nested held props, and literal `"text"` regions into single-pass `abs_centralized / yxyx` JSON with optional zero-extra-VRAM `Qwen3.5-9B` / external LLM layout generation and ungated `@artist` prefix embeddings:
<p align="center">
  <img src="docs/images/kromoss_native_bbox_showcase.jpg" alt="Kromoss Native BBox Regional Studio Showcase" width="100%" />
</p>

<details>
<summary><strong>Click to expand: Interactive UI Captures (SDXL Studio, DiT/Kromoss Studio &amp; Smart Loader / LoRA Stacker)</strong></summary>

* **SDXL Regional Prompter Studio Modal** — [Full Resolution](docs/images/ui_regional_prompter_studio.jpg)  
  <img src="docs/images/ui_regional_prompter_studio.jpg" alt="SDXL Regional Prompter Studio GUI" width="100%" />
* **DiT / Kromoss Native BBox Studio Modal** — [Full Resolution](docs/images/ui_dit_kromoss_regional_studio.jpg)  
  <img src="docs/images/ui_dit_kromoss_regional_studio.jpg" alt="DiT Kromoss Studio GUI" width="100%" />
* **Smart Loader & LoRA Stacker Dynamic UI (SDXL / DiT GGUF / Loader-Only)** — [Full Resolution](docs/images/ui_smart_loader_lora_stacker.jpg)  
  <img src="docs/images/ui_smart_loader_lora_stacker.jpg" alt="Smart Loader and LoRA Stacker UI" width="100%" />

</details>

---

### 4. GPU Color & Lighting Enhancer (~10 ms, Zero Re-Sampling)
Runs natively on GPU after `VAE Decode` or upscaling with 14 one-click Retinex presets (`images` in Slot 0 for safe `Ctrl + B` bypass) and optional `image_ref_opt` GPU reference color match (`hm-mvgd-hm`).

<p align="center">
  <img src="docs/images/color_lighting_presets_grid.jpg" alt="Color and Lighting Enhancer 14-Preset GPU Comparison Grid" width="100%" />
</p>

<details>
<summary><strong>Click to expand: GPU Reference Color Match (hm-mvgd-hm) Before / After</strong></summary>

<img src="docs/images/color_match_before_after.jpg" alt="GPU Reference Color Match and Retinex Clarity Restoration" width="100%" />

</details>

---

## All 17 Nodes at a Glance

All nodes register under **`Hydra's Refiner Nodes`**:

| Category | Node Name | Role |
| :--- | :--- | :--- |
| **Model Refiners** | **SDXL (Simple)** / **SDXL (Advanced)** | Preset or full 11-subsystem steering + live Sigma Telemetry for SDXL (EPS & V-Pred). |
| | **DiT (Simple)** / **DiT (Advanced)** | 0-pass DiT FreeU, Spectral 3-Band CFG, and Split-Brain for Flow-Matching DiTs. |
| **Hybrid Highres Fix** | **Highres Fix (Hybrid)** | Whole-canvas SDXL `1x`/`2x` pyramid up to `2.1×` + MultiDiffusion above `2.1×` + wavelet color lock. |
| | **DiT Highres Fix (Hybrid)** | 4D/5D DiT Highres Fix with shift-compensated denoise, distilled `CFG=1.0`, and MultiDiffusion. |
| **Smart Detailer** | **Smart Detailer (SAM3)** | Single-pass SAM 3.1 detailer for Faces, Eyes, Hands/Paws, Feet, or Custom Hints (1-click ungated HF download). |
| **Loaders & Utils** | **Smart Loader** | Cached SDXL (EPS / V-Pred ZSNR / Auto CLIP Skip / optional `torch_compile`) & DiT (`.gguf` ready) loader + encoder. |
| | **LoRA Stacker** | 1–10 slot dynamic LoRA stacker (`LORA_STACK` or standalone), mute toggles, `global_strength`, trigger extraction. |
| | **Resolution Selector** | `1024×1024` & `1536×1536` aspect buckets + `4ch`/`16ch`/`32ch Flux2` empty latent output. |
| **Regional Studio** | **Regional Prompter (Studio)** | Interactive SDXL canvas editor, isolated per-region LoRAs, `attn1` anti-bleed, and `clean_model` output. |
| | **DiT Regional Prompter (Studio)** | 1-pass Joint/Cross-Attention DiT Studio + native **Kromoss / MOSS-Image** BBox JSON compiler. |
| | **MOSS Prompt & Layout Enhancer** | Zero-extra-VRAM wired `Qwen3.5-9B` or external OpenAI-compatible LLM layout & prompt designer. |
| | **Kromoss Artist Embeddings** | No-LoRA `@artist` prefix embedding injector (ungated HF auto-download + ETag/SHA-256 updates). |
| | **Regional Binder (LoRA / Mask)** | Binds external ComfyUI LoRA Hooks, SAM2/custom `MASK`s, or external `CONDITIONING` to any region. |
| **Color & Lighting** | **Color & Lighting (Simple)** / **(Advanced)** | ~10 ms GPU Retinex grading (14 presets or 25 manual controls) + GPU reference color match. |

### Technical Parameter Reference

<details>
<summary><strong>SDXL (Advanced) &amp; DiT (Advanced) — All 11 Subsystems</strong></summary>

1. **Detail Daemon:** Modulates effective sigma across `[dd_start, dd_end]` (`dd_start >= 0.35` preserves silhouettes).
2. **High-Frequency Micro-Noise:** Deterministic zero-mean 2D FFT high-pass noise for photoreal texture on deterministic samplers (off on Anime/Hardline).
3. **CADS:** Cosine-annealed prompt embedding noise + mid-band latent drift to break rigid fixed-seed framing.
4. **Weirdness Engine:** Energy-preserving $1/f^\alpha$ pink latent waves + orthogonal conditioning rotation during genesis steps.
5. **Attention Temperature Focus:** Scales $Q, K$ in `attn1_patch` with 0% speed overhead (FlashAttention/SDPA safe).
6. **PAG & SAG:** Step-windowed Perturbed/Self-Attention Guidance, auto-bypassed on partial-denoise passes.
7. **FreeU V2 (SDXL):** Post-silhouette saliency-weighted backbone boost and 2D FFT skip attenuation (0 extra passes).
8. **DiT FreeU (DiT):** Orthonormal 2D real Fourier Attention/MLP modulation with `(0,0)` DC shadow lock across 4D/5D DiTs (0 extra passes).
9. **Spectral 3-Band CFG, APG & Rescale CFG:** Float32 $v$-prediction (SDXL) / $x_0$ (DiT) frequency-banded anti-burn guidance.
10. **Split-Brain Timestep (SDXL + DiT):** Depth-wise timestep/AdaLN shift locking structure earlier while keeping surface detail plastic longer (0 extra passes).
11. **Smart Auto-Balance:** Softly dips CFG up to 15% during overlapping Detail Daemon + PAG peaks.

</details>

<details>
<summary><strong>Hybrid Highres Fix Parameters (SDXL &amp; DiT)</strong></summary>

| Parameter | Behavior |
| :--- | :--- |
| **`upscale_by`** | Target multiplier (`0.50–4.00`, 32px aligned). Whole-canvas up to `~2.1×`, automatic Latent MultiDiffusion above `2.1×`. |
| **`iterations`** | `1x` for `1.25×–1.65×`; `2x (Double Pass)` runs a progressive `1.0× → √S → S` pyramid (ideal for `>= 1.75×`). |
| **`pre_upscale_mode`** | `Pixel Upscale -> VAE Encode` (optional `upscale_model` or Lanczos) or `Hybrid Latent + Pixel Blend`. |
| **`dit_denoise_mode`** *(DiT)* | `Balanced Flow Denoise` ($\sqrt{\text{shift}}$ curve), `Strict Linear`, or `Raw Schedule Tail`. |
| **`detail_enhance` / `structure_protection`** | Halo-free pre-sharpen, cosine CFG decay (auto-off at `cfg <= 1.15`), Dual-Scale YCbCr wavelet color lock, and frequency structure anchoring. |

</details>

<details>
<summary><strong>Smart Detailer (SAM 3.1) Parameters &amp; Auto-Download</strong></summary>

| Parameter | Behavior |
| :--- | :--- |
| **`sam3_model`** | Auto-scans `models/sams/` & `models/checkpoints/`. Leave on **`Auto-Download`** to pull ungated `sam3.1_multiplex_fp16.safetensors` (~1.62 GB, no HF login), or `None` to use `mask_opt`. |
| **`target_area` & `custom_hint`** | Curated presets (Faces, Eyes, Hands/Paws, Feet/Hooves, Anthro Head, or Custom) sharing one ~80 ms vision-backbone pass with pixel-mask tail exclusion. |
| **`crop_size` & `color_lock`** | Fixed 1:1 square buckets (`768`/`896`/`1024`) to prevent `torch.compile` recompiles + seamless border-faded Wavelet Color Lock paste-back. |

</details>

<details>
<summary><strong>Color &amp; Lighting (Advanced) — All 25 Parameters</strong></summary>

| Group | Controls |
| :--- | :--- |
| **Input & Color Match** | `images`, `preset`, `effect_strength`, `image_ref_opt`, `color_match_method` (`hm-mvgd-hm`, `mkl`, `mvgd`, `reinhard`), `color_match_strength`. |
| **Tonal & Dynamic Range** | `exposure`, `shadow_lift`, `midtone_gamma`, `highlight_recovery`, `black_point`, `contrast_s_curve`, `auto_adaptive_tonal`. |
| **Detail, Color & Split-Tone** | `clarity_micro_contrast`, `emissive_glow_bloom`, `vibrance`, `saturation`, `temperature`, `tint`, `shadow_tint_r/g/b`, `highlight_tint_r/g/b`, `comparison_mode`. |

</details>

---

## Built-In Tag Autocomplete

Self-contained Danbooru / e621 / custom CSV tag autocomplete for **Regional Prompter Studio**, **Inpaint Studio**, **Smart Loader**, and standard ComfyUI prompt boxes—**zero tag datasets bundled in git** (all files live locally in gitignored `user_data/autocomplete/`).

1. Open **Settings → Ultimate Refiner → Tag Autocomplete → Manage / Download Tag Lists** (or click **`Tags`** inside Regional Studio).
2. Use **1-Click Master Downloads** (DominikDoom Danbooru / e621), paste a custom raw CSV URL, upload local `.csv`/`.txt` files, or 1-click import from `ComfyUI-Custom-Scripts`.

---

## Troubleshooting & Bug Reports

For full node-by-node wiring diagrams and setup recipes, see **[`WALKTHROUGH.md`](WALKTHROUGH.md)**.

| Symptom | Fix |
| :--- | :--- |
| Highlights blown / oversaturated at high CFG | Enable **`Spectral 3-Band`** in `rescale_cfg_mode`, or step down the preset tier (`Ultra` → `Medium` / `High`). |
| Tile seams or phantom clones while upscaling | Use **`Highres Fix (Hybrid)`** (or **`DiT Highres Fix`**) with `structure_protection` on **`Balanced`** / **`Strong`**. |
| Washed-out contrast or color shift after upscaling | Pass output through **`Color & Lighting (Simple)`** with your 1 MP base image wired to `image_ref_opt`. |
| Extra fingers / distorted hands on SDXL | Set `freeu_mode` to **`Off (Best for Clean Hands & Limbs)`**. |
| Maximum sampling speed (`it/s`) | Set `attention_guidance` to **`Off`** (`DiT FreeU`, `Spectral 3-Band`, `Attention Focus`, and `Split-Brain` add **0 extra passes**). |
| Feeding Refiner model into external detailers | Set `highres_bbox_reduction` to **`Medium`** or **`High`** (or wire `clean_model` / Smart Loader's unpatched `MODEL`). |

> [!IMPORTANT]
> **Reporting Bugs:** Open a **[GitHub Issue](https://github.com/thehydra1/Ultimate-refiner/issues)** with the full ComfyUI console traceback, ComfyUI/PyTorch/CUDA versions, and model architecture.

---

## Credits & License

Created by **Hydra**, with AI-assisted development and documentation engineering using **Google Gemini (Gemini 4 Carbon)**. Released under the [MIT License](LICENSE).

Portions of FreeU skip-connection modulation and Detail Daemon schedule interpolation incorporate MIT-licensed open-source notices detailed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). All Hybrid Highres Fix, DiT refinement, Spectral 3-Band CFG, Split-Brain Timestep, Regional Prompter, Inpaint Studio, Smart Loader, LoRA Stacker, and Retinex color-grading modules are original clean-room implementations with zero GPL-3.0 code.
