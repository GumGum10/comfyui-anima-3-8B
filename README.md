# comfyui-anima-3-8B

Minimal ComfyUI nodes for the
[`lylogummy/Anima-3.8B`](https://huggingface.co/lylogummy/Anima-3.8B)
model, its Qwen3.5 4B text encoder, and progressive-cross adapter.

This package registers only:

- `AnimaQwen35Loader` — Load Qwen3.5 4B (Anima)
- `AnimaQwen35UnifiedPrompt` — Qwen3.5 Unified Prompt (Anima)

## Installation

Use a current ComfyUI build with native Anima support (`comfy.ldm.anima`). Update
ComfyUI first if that module is missing.

Clone the repository into `ComfyUI/custom_nodes`:

```powershell
git clone https://github.com/GumGum10/comfyui-anima-3-8B.git
```

Install its dependencies. From `ComfyUI/custom_nodes` in the Windows portable
build:

```powershell
..\..\python_embeded\python.exe -m pip install -r comfyui-anima-3-8B\requirements.txt
```

For other ComfyUI installations:

```bash
python -m pip install -r comfyui-anima-3-8B/requirements.txt
```

Restart ComfyUI after installation.

## Model files

The 3.8B release repository contains the DiT, adapter, and Qwen3.5 encoder. The
native Qwen3 0.6B encoder and VAE are shared base-Anima dependencies. Download
the five linked files below. Subfolders are allowed.

| File | ComfyUI directory |
| --- | --- |
| [`Anima-3.8B.safetensors`](https://huggingface.co/lylogummy/Anima-3.8B/blob/main/difussion_models/Anima-3.8B.safetensors) | `models/diffusion_models` |
| [`Anima-3.8B-expanded_adapter.safetensors`](https://huggingface.co/lylogummy/Anima-3.8B/blob/main/text_encoders/Anima-3.8B-expanded_adapter.safetensors) | `models/text_encoders` |
| [`qwen35_4b.safetensors`](https://huggingface.co/lylogummy/Anima-3.8B/blob/main/text_encoders/qwen35_4b.safetensors) | `models/text_encoders` |
| [`qwen_3_06b_base.safetensors`](https://huggingface.co/circlestone-labs/Anima/blob/main/split_files/text_encoders/qwen_3_06b_base.safetensors) | `models/text_encoders` |
| [`qwen_image_vae.safetensors`](https://huggingface.co/circlestone-labs/Anima/blob/main/split_files/vae/qwen_image_vae.safetensors) | `models/vae` |

The adapter dropdown identifies compatible `.safetensors` files by checkpoint
metadata, so the adapter may use a different filename. It must declare
`architecture=anima_progressive_qwen35_cross_adapter_v1` and must not contain
timestep gates or a learnable anchor.

## Workflow

1. Load `Anima-3.8B.safetensors` with ComfyUI's `UNETLoader`.
2. Load `qwen_3_06b_base.safetensors` with `CLIPLoader`, using type
   `stable_diffusion`. This is the `native_clip` input.
3. Load `qwen35_4b.safetensors` with `Load Qwen3.5 4B (Anima)`.
4. Connect the model and both CLIP outputs to `Qwen3.5 Unified Prompt (Anima)`.
5. Select the adapter, enter one prompt, and set `adapter_strength`.
6. Send `expanded` to the sampler's positive conditioning. The `native` output
   is available for comparisons or fallback workflows.

A complete API-format example is included at `examples/api_workflow.json`.

## Bundled tokenizer

The official Qwen3.5 tokenizer is included in `qwen35_tokenizer/`; users do not
need to download it separately. The node loads this bundled copy before checking
other local locations and never downloads tokenizer files at runtime.

The tokenizer files are unmodified copies from `Qwen/Qwen3.5-4B`, revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. See
`THIRD_PARTY_NOTICES.md` for attribution and license information.

## Verified configuration

The package has been tested end-to-end with the 52-block Anima 3.8B checkpoint,
`qwen_3_06b_base.safetensors`, `qwen35_4b.safetensors`, the step-3220
progressive-cross adapter, sampling, and both the base `qwen_image_vae` and
Qwen2D-Anime VAE decode paths.
