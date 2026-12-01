# ComfyUI Anima AFM

An experimental ComfyUI model patch for **Anima image generation**. Attention Frequency Modulation (AFM) adjusts low and high spatial frequency bands in cross-attention logits during denoising. It runs with existing model weights.

[日本語の技術解説と比較画像](docs/anima-afm-article-ja.md)

## Install

From the directory that contains your ComfyUI installation:

```sh
cd ComfyUI/custom_nodes
git clone https://github.com/Shiba-2-shiba/AFM-for-anima-experimental.git
```

Restart ComfyUI and search for **Anima AFM Model Patch**. The node uses the PyTorch and Python environment of your ComfyUI installation. Follow ComfyUI's custom node installation guide for the folder location on your installation. [ComfyUI installation guide](https://docs.comfy.org/installation/install_custom_node)

Download the starter workflow's model files separately and place them under `ComfyUI/models`. The official model card lists downloads and model terms. [Official Anima model card](https://huggingface.co/circlestone-labs/Anima)

| File | Directory |
| --- | --- |
| `anima-base-v1.0.safetensors` | `diffusion_models/` |
| `qwen_3_06b_base.safetensors` | `text_encoders/` |
| `qwen_image_vae.safetensors` | `vae/` |

## Quick start

1. Open the [Anima Base starter workflow](examples/anima_afm_generation_test.json) in ComfyUI and select your model files.
2. Connect the model loader's `MODEL` output to **Anima AFM Model Patch**, then connect the patch to `KSampler`.
3. Start with `strength=0.20`, `cutoff=0.25`, `schedule=curve`, and `entropy_preset=off`. Compare with a sampler connected directly to the loader using the same seed, prompt, and sampler settings.

| Control | What it changes |
| --- | --- |
| `strength` | Amount of AFM gain. |
| `cutoff` | Spatial frequency boundary in attention. Lower values widen the high-frequency band. Higher values widen the low-frequency band. |
| `schedule` | `curve` emphasizes lower frequencies earlier and higher frequencies later. `lf_only` and `hf_only` select one band. `constant` applies the same base gain to both bands. |
| `start_percent` / `end_percent` | Active window measured against progress through the sampler. |
| `entropy_preset` | Adaptive gain for the two bands. `off` disables the extra gain. `2B` uses beta 0.10 and gamma 4. `2.9B` uses beta 2 and gamma 0. |

`scope_mode=all` applies AFM to all eligible blocks. The node defaults select the early transformer blocks. For rectangular images, use `auto` with trusted runtime grid metadata or `explicit_pixels` with dimensions that match the latent input's image size.

## Example workflows

| Workflow | Configuration |
| --- | --- |
| [paleVeil Anima 2B](examples/anima_afm_paleveil_2b.json) | One patch with the 2B entropy preset. |
| [Anima Delta Mix 2.9B V8](examples/anima_afm_delta_mix_2.9b.json) | One patch from progress 0.45 to 1.00 with the 2.9B entropy preset. |
| [Three-way comparison with late entropy](examples/anima_afm_delta_mix_2.9b_compare_3way_chained.json) | Normal, AFM with entropy off, and AFM with the 2.9B preset in the downstream patch. |
| [Three-way comparison with early entropy and detail-only late AFM](examples/anima_afm_delta_mix_2.9b_compare_3way_early_entropy_hf_only.json) | Compares early entropy off and on. Both AFM runs use `hf_only` after progress 0.40. |

The model-specific examples use separate checkpoints. Select the corresponding file in the loader or use an Anima checkpoint you already have and evaluate the settings on it. Compare runs use a shared seed, conditioning, and initial latent. If you change the image size, use the shared dimension controls or update the patch's explicit dimensions.

### Chain patches in one sampler

```text
Model loader → AFM for early steps → AFM for late steps → KSampler
```

Set each patch's progress window independently. At a step shared by two windows, the downstream patch takes precedence. Steps outside every window use the model's original attention. The two comparison workflows save three individual images and one left-to-right comparison.

## Compatibility and validation

- The patch targets Anima's still-image cross-attention in ComfyUI. Video and parallel multi-GPU sampling are unsupported.
- ComfyUI must provide the `OUTER_SAMPLE`, `APPLY_MODEL`, and `post_input` hooks. The source contract is covered by the optional checks for [ComfyUI commit `15ef24d`](https://github.com/Comfy-Org/ComfyUI/commit/15ef24d1c0333a3eba56c5cd153d8db65363ff8f).
- AFM can chain with its own patches. A separate extension that already occupies `optimized_attention_override` conflicts with this node.
- AFM materializes attention logits. Large images can increase memory usage. The memory guards estimate temporary tensors, so leave headroom for model weights and backend workspaces.
- Older API prompts can still use `AnimaAFMModelPatch` with explicit `beta` and `gamma`. Use the [API-format example](AFM-APIワークフロー.json) for requests to ComfyUI's prompt API.

Run the CPU tests from the repository root in an environment with PyTorch and pytest:

```sh
python -m pytest tests -q
```

The bundled workflows are experimental settings. CPU regression tests and historical comparison images cover different revisions. Current GPU image quality, performance, and sampler compatibility still need hardware validation. [CPU validation record](docs/cpu-validation-2026-10-16.md) · [Hardware validation plan](docs/hardware-validation-plan-ja.md)

For troubleshooting, set `debug_level=summary` and check the ComfyUI log for edited calls and fallback reasons. The [diagnostics and log-analysis guide](examples/log_analysis/README.md) explains how to record and compare runs.

## Credits and licensing

This patch adapts *Attention Frequency Modulation: Training-Free Spectral Modulation of Diffusion Cross-Attention* by Seunghun Oh and Unsang Park to Anima's architecture. [Paper](https://arxiv.org/abs/2603.28114)

For terms covering reuse and redistribution of this repository's code, contact the maintainer. Model files are provided separately under their respective terms. [Anima model card](https://huggingface.co/circlestone-labs/Anima)
