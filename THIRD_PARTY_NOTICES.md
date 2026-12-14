# Third-Party Notices & Attributions

`Hydra's Refiner Nodes (Ultimate Refiner)` is licensed under the [MIT License](LICENSE).
It incorporates or adapts portions of the following third-party MIT-licensed open-source software, as well as clean-room implementations of published diffusion research techniques:

---

## 1. FreeU (`ChenyangSi/FreeU`) — MIT License

Fourier-space UNet skip-connection scaling (`_fourier_filter` and `apply_freeu_v2` baseline math) adapts concepts and baseline weighting from **FreeU**:

```text
MIT License

Copyright (c) 2023 Chenyang Si

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Source: https://github.com/ChenyangSi/FreeU

---

## 2. Detail Daemon (`sd-webui-detail-daemon` & `ComfyUI-Detail-Daemon`) — MIT License

The Lying Sigma schedule curve and step interpolation logic (`make_detail_daemon_schedule` and `get_dd_schedule_interpolated` in `core/detail_daemon.py`) adapt MIT-licensed code from **sd-webui-detail-daemon** and **ComfyUI-Detail-Daemon**:

```text
MIT License

Copyright (c) 2024 muerrilla (sd-webui-detail-daemon)
Copyright (c) 2024 Jonseed (ComfyUI-Detail-Daemon)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Sources:
- https://github.com/muerrilla/sd-webui-detail-daemon
- https://github.com/Jonseed/ComfyUI-Detail-Daemon

---

## 3. Clean-Room Implementations & Published Research

All remaining subsystems in **Ultimate Refiner** (including **Ultimate Refiner - Highres Fix (Hybrid)**, **DiT Highres Fix (Hybrid)**, **Regional Prompter (Studio)**, **DiT Regional Prompter (Studio)**, **Regional Binder**, **Smart Loader**, **LoRA Stacker**, **Resolution Selector**, **DiT FreeU**, **Spectral 3-Band CFG**, **Split-Brain Timestep**, and **Retinex Color & Lighting**) are original or clean-room implementations compatible with ComfyUI's extension APIs, without copying GPL-3.0 code from upstream upscaler packages.

Published research concepts referenced in our clean-room implementations include:
- **FreeU**: Si et al., *"FreeU: Free Lunch in Diffusion U-Net"* (CVPR 2024)
- **PAG**: Ahn et al., *"Self-Rectifying Diffusion Sampling with Perturbed-Attention Guidance"* (ECCV 2024)
- **SAG**: Hong et al., *"Improving Sample Quality of Diffusion Models Using Self-Attention Guidance"* (ICCV 2023)
- **CADS**: Sadat et al., *"CADS: Unleashing the Diversity of Diffusion Models through Condition-Annealed Sampling"* (ICLR 2024)
- **APG**: Sadat et al., *"Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models"* (ICLR 2025)
- **Rescale CFG**: Lin et al., *"Common Diffusion Noise Schedules and Sample Steps are Flawed"* (WACV 2024)
- **MultiDiffusion**: Bar-Tal et al., *"MultiDiffusion: Fusing Diffusion Paths for Controlled Image Generation"* (ICML 2023)

---

## 4. Ecosystem Format & Schema Compatibility

- **OpenMOSS / MOSS-Image (`moss-image-prompt-enhancer`)**: `core/moss_layout.py`, `nodes/moss_prompt_enhancer_node.py`, and the DiT Regional Studio MOSS BBox compiler follow the public `abs` / `xyxy` -> `abs_centralized` / `yxyx` JSON layout schema and coordinate-enclosure convention published by OpenMOSS (<https://github.com/OpenMOSS/MOSS-Image>).
- **Lodestone (`lodestones/kromoss-artist-embeddings`)**: `core/kromoss_artists.py` and `nodes/kromoss_artist_node.py` are clean-room implementations compatible with the public `artist_embeddings_nolora.safetensors` embedding table format (`vocab_json` metadata + Qwen3.5-9B prefix-token injection contract) published at <https://huggingface.co/lodestones/kromoss-artist-embeddings>. Downloaded third-party embedding weights remain subject to their author's CC BY-NC 4.0 license.
