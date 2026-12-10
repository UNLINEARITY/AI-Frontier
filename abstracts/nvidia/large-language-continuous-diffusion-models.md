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
