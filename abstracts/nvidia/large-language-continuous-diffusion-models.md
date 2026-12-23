# Large Language Continuous Diffusion Models

[Official source](https://arxiv.org/abs/2610.02665)

## 1. Introduction

While diffusion language models (dLMs) enable fast parallel decoding compared to autoregressive (AR) baselines (Inception Labs et al., 2025; Song et al., 2025; Fu et al., 2026; Zhu et al., 2026; DiffusionGemma Team et al., 2026), dominant discrete dLMs operate in high-dimensional, categorical state spaces (e.g., vocabulary size 𝑉 ≥ 100k) that suffer under limited step budgets and impede trajectory control for complex reasoning and coding tasks. Continuous diffusion offers a principled way to overcome these structural limitations through smooth latent geometries that natively support structured editing (Meng et al., 2022), flexible ODE trajectory steering (Zhang & Chen, 2023; Lu et al., 2022; Zhang et al., 2023), and efficient few-step distillation (Salimans & Ho, 2022; Song et al., 2023).

Recently, there has been growing interest in continuous diffusion and flow matching for text generation (Gulrajani & Hashimoto, 2023; Dieleman et al., 2022; Chen et al., 2026; Hu et al., 2026; Lee et al., 2026; Guo et al., 2026; Liang et al., 2026; Yang et al., 2026); see App. A for a review. However, existing methods remain limited in scale (< 2B parameters) or focus on unconditional generation, lacking evaluations on complex reasoning tasks. Whether continuous dLMs scale to complex conditional reasoning remains open. This is a non-trivial hurdle because continuous models update block embeddings globally, in contrast to the factorized categorical denoising of discrete dLMs that leads to semi-autoregressive token commitment per block.

To overcome these limitations, we present Nemotron-Labs-Sigma (3B/8B): scaling up Gaussian diffusion models for language. For brevity, we refer to the model family simply as Sigma throughout the remainder of the paper. We propose a family of continuous dLMs operating over a 16-dimensional embedding space trained blockwise via likelihood optimization. Within each block, the model learns to jointly denoise Gaussian- corrupted token embeddings and to structure an optimal embedding geometry. To scale training, we warm-start

the model from existing pretrained AR weights. For inference, we explore diffusion trajectory sampling, identifying embedding-space Classifier-Free Guidance (CFG) and Score Temperature (ST) as crucial ingredients for high-fidelity reasoning and coding.

Our key contributions are summarized as follows:

• First Large-Scale Continuous dLM: We present Nemotron-Labs-Sigma (3B/8B), efficiently trained by warm-starting from pretrained AR weights, and optimizing a regularized continuous diffusion ELBO. • Competitive Math & Coding: Across six base and ten instruct benchmarks, Sigma outperforms

state-of-the-art discrete dLMs/ARs on reasoning and coding.

• Inference Steering (CFG & ST): By elucidating the inference design space, we show that embedding- space CFG and ST effectively govern the quality-diversity trade-off with minimal latency overhead via single-pass block-causal attention packing.

• Distillation: We study trajectory- and distribution-matching distillation (DMD) methods and find that phased DMD delivers the strongest acceleration, speeding up inference by 8× for math and 4× for coding, reaching the equivalent of 8 and 4 tokens per forward (TPFs), respectively.

• Speculative Decoding: We apply speculative decoding to both distilled and non-distilled Sigma variants, and find that combining distillation with one-step speculative decoding is highly effective, yielding a ∼ 3× throughput improvement over AR on an NVIDIA GB200 GPU.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/5a/5a321604758b56d218de5980dc6ce91686777ca52bfc24a377e3fc47ae668700.png)

Figure 1 | Left: Inference pipeline. Sigma generates text blockwise via iterative diffusion denoising over 16D continuous latents (z𝑡) conditioned on a KV-cached prefix (c), followed by categorical readout. Predicted vocabulary probabilities x𝜃(z𝑡, 𝑡; c) map to mean predictions e𝜃(z𝑡, 𝑡; c) in 16D space via categorical

p. 2

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/d3/d3bccef806067b8b27e745911e762bf3c26f772c1bba4a3f83b2b1112051cf03.png)

Figure 2

p. 4

![Figure 6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/72/72529bbeaa8802931bcdb27c28b6edd3777c0acd412cc768fa9e8015116a076a.png)

Figure 6 | Left: Pass@𝑘accuracy on MBPP for Sigma-3B and Sigma-distill-3B. All models use pass@1 selected sampler. Right: Pass@𝑘accuracy on AIME 2025 for Sigma-3B-

p. 8

![Figure 9](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/da/da36c34f48539e86bb5944c6c33cf6db1ce267c16f0968d30fab504247180d8b.png)

Figure 9 | Self-speculative decoding at 3B (top) and 8B (bottom). (a) Throughput relative to the same model’s AR decoding. (b) Accepted draft tokens per round (AL).

p. 11
