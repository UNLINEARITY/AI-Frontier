# DiffusionGemma Technical Report

[Official source](https://arxiv.org/abs/2608.00146)

We introduce DiffusionGemma, an experimental open-weight language model that uses discrete diffusion to generate text at exceptionally high speed. Rather than decoding one token at a time, DiffusionGemma iteratively refines blocks of 256 tokens in parallel, avoiding the sequential decoding bottleneck of conventional autoregressive (AR) large language models. Instead of training from scratch, we obtain DiffusionGemma by fine-tuning the mixture-of-experts Gemma 4 model with 3.8B activated and 25.2B total parameters. Our compute-efficient two-stage training pipeline uses fewer than 10% of the starting AR model’s total training token budget. The first stage uses supervised fine-tuning to teach bidirectional denoising, while the second stage combines reinforcement learning with sampler distillation to jointly improve generation quality and inference efficiency. DiffusionGemma establishes a new Pareto frontier for the trade-off between generation speed and model capability. Averaged across our full evaluation suite, it generates around 20 tokens per forward pass and achieves roughly 1,500 output tokens per second on a single NVIDIA H100 GPU, which is substantially faster than AR models even with state-of- the-art speculative decoding. DiffusionGemma also retains the starting model’s support for thinking mode, multimodal inputs, and long contexts. Despite diffusion fine-tuning, it remains capable of AR generation with only minor performance degradation, suggesting a path toward hybrid diffusion-AR decoding.

![Figure 1](../../figures/google/diffusiongemma-technical-report/figure-01.png)

Figure 1 | Pareto plot of quality versus output decoding speed comparing DiffusionGemma to the Gemma 4 model family and other diffusion models. Quality and output speed are calculated as the average across GPQA-Diamond and LiveCodeBench-v6 for all models. Gemma 4 and DiffusionGemma output speeds are measured on a single H100 (FP8, batch size 1).2 Nemotron 14B is measured on

p. 1

![Figure 2](../../figures/google/diffusiongemma-technical-report/figure-02.png)

Figure 2

p. 2

![Figure 13](../../figures/google/diffusiongemma-technical-report/figure-03.png)

Figure 13 | Performance by capability area* (unweighted mean of 0–100 scores across the area) and output speed. We omit models for which we do not have complete coverage. Non-thinking variants are indicated using striped bars. Output speed is averaged over the 7 benchmarks for which we have full coverage, see Table 3.

p. 20

![Figure 15](../../figures/google/diffusiongemma-technical-report/figure-04.png)

Figure 15 | Denoising trace for the math reasoning problem (zoomed in to the first 12 tokens), where color intensity indicates model confidence. DiffusionGemma initially makes the same causal estimation mistake as the AR model, assigning high probability to −1. However, through iterative bidirectional refinement, it suggests −15 in the next step before fully converging to the correct answer

p. 25
