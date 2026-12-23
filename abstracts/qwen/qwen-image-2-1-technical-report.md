# Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model

[Official source](https://arxiv.org/abs/2612.18943)

## Abstract

Existing open image generation models excel in specific verticals such as text render- ing, portraits, and aesthetics. Although proprietary models demonstrate preliminary general-purpose generation capability, their pipelines are opaque, often agentic, and computationally heavy. This leaves the open-source community in need of a general, fast, and strong foundation model. To this end, we present Qwen-Image-2.1, a foundation model that unifies text-to-image generation, single- and multi-image editing, and trans- parent image generation in a single framework. To support general image generation, we use latent-aligned RGB and RGBA VAEs, allowing a model trained in the RGB latent space to adopt the RGBA decoder without retraining. Building on this alignment, we propose Decoupled RGB–RGBA Post-Training: raster-centric reinforcement learning and transparency-aware continual training proceed separately, and on-policy distillation unifies their capabilities, preserving RGB quality gains without RGBA-specific rewards. For fast inference, we design a hybrid-granularity causal attention: textual tokens follow a token-level causal mask to preserve semantic coherence, while image tokens use a chunk-level causal mask, which allows the input images and editing instructions to be pre-computed once as a static KV cache and reused across all denoising steps, thereby reducing inference latency. For 1024 × 1024 generation with eight same-resolution refer- ence images, this yields a 6.70× end-to-end speedup over the full-attention baseline. The resulting model delivers strong performance, ranking first among open-source models on both text-to-image and single-image editing in LMArena.

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/f2/f20ddc2977a874e5e0e9a51edcf7a9943608a4ad0c27c7c0f7744f575a3545e2.png)

Figure 2: Showcase of Qwen-Image-2.1. Examples span photorealistic portraits and scenes, stylized illustrations, product imagery, and text-rich graphic layouts. The bottom two rows show transparent image generation, with checkerboard backgrounds indicating transparency.

p. 2

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/b8/b8039c5b7786e0441f78f913cf21918ff9b80ccf5040fdff3c56cb6e5ce7c1f9.png)

Figure 3: Showcase of Qwen-Image-2.1. Examples illustrate single- and multi-image editing, including reference- based composition and localized modifications. The bottom rows demonstrate transparent image editing and image matting; checkerboard backgrounds indicate transparency.

p. 3

![Figure 4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/67/6770c6a999af46798a252a77e0c798c2764c82408704e2f23806574a76e24a68.png)

Figure 4: Architecture of Qwen-Image-2.1. Left: The user prompt and the input images are encoded by Qwen3-VL- 8B, and the input images are additionally encoded by an RGBA VAE. Text features, input-image latents, and the noisy latent form one interleaved sequence. Right: Hybrid-granularity causal attention mask where text tokens use

p. 6

![Figure 6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/ec/ecea356b57334b98aea3d27ade7d9806bfbadcd13a319c2b06f6e40d871511fc.png)

Figure 6: Inference latency comparison. Qwen-Image-2.0 uses full attention, while Qwen-Image-2.1 utilizes hybrid- granularity causal attention. Both the output and the reference images have a resolution of 1024 × 1024. We report end-to-end latency with 40 sampling steps on an NVIDIA H800 GPU.

p. 7
