# Qwen-Image-2.1

[Official source](https://github.com/QwenLM/Qwen-Image-2.1)

Qwen-Image-2.1 is a single-stream DiT with the following design: Transformer: 32 layers, 7B parameters, single-stream architecture with block-causal attention ((q_idx >= kv_idx) or same_image_block). Text uses token-level causal mask; images use chunk-level bidirectional mask.

We are excited to open-source Qwen-Image-2.1, a unified text-to-image generation and image editing model in the Qwen family. With just 7B parameters in its visual generation component (32 Single-Stream DiT layers), Qwen-Image-2.1 balances generation quality, inference efficiency, and versatility.

Compact and Efficient — A lightweight architecture with mixed-granularity attention and prefix KV cache reuse delivers strong image quality at low computational cost.

Native Transparency, Unified Creation and Editing — Generate regular or transparent (RGBA) images from text, edit transparent layers, and extract subjects from photographs—all in one model.

Versatile Editing — Support up to 10 reference images, specify local edits via circles, painted annotations, or separate masks, and preserve identity for people and products.

Realistic Textures and Refined Aesthetics — Improved typography, portrait lighting, and fine details for more visually compelling results.

Text Encoder: Qwen3-VL 8B (vision-language model) — encodes both text instructions and condition images into a unified representation.

VAE: 64-channel RGBA autoencoder with 16× spatial compression, supporting native transparency.

Scheduler: Flow Matching with Euler discrete scheduling and dynamic shifting.

The mixed-granularity attention architecture enables efficient prefix KV cache reuse: input images and text instructions are computed once at the first denoising step and cached for all subsequent steps.

The transformer automatically caches the text and condition-image prefix across denoising steps when the checkpoint has causal_condition: true (the default). This provides significant speedup for image editing tasks with multiple condition images — the condition context is encoded once and reused for all denoising steps.
