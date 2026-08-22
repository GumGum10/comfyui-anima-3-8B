# comfyui-anima-3-8B
https://huggingface.co/lylogummy/Anima-3.8B
A small ComfyUI node package for Anima 3.8B/Pro52 conditioning with the
Qwen3.5 4B text encoder and progressive-cross adapter.

- `AnimaQwen35Loader` — Load Qwen3.5 4B (Anima)
- `AnimaQwen35UnifiedPrompt` — Qwen3.5 Unified Prompt (Anima)

Place the Qwen3.5 encoder and progressive-cross adapter `.safetensors` files in
`ComfyUI/models/text_encoders`. Adapter filenames must contain
`expanded_adapter` to appear in the prompt node's dropdown.

Place the model in diffusion models.

