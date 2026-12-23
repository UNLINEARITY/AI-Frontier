# MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale

[Official source](https://arxiv.org/abs/2612.07395)

## 1. Introduction

Large language models (LLMs) are increasingly deployed as long-horizon agents that read repositories, browse the web, and call tools over hundreds of interleaved steps (Anthropic, 2025; DeepSeek-AI, 2026; Google DeepMind, 2025; Moonshot AI, 2026; OpenAI, 2025a; Zhipu AI, 2026). Their contexts routinely reach hundreds of thousands to millions of tokens, making softmax attention the dominant cost of both training and serving. Sparse attention addresses this cost by letting each query attend to a fixed budget of tokens selected by a lightweight indexer (DeepSeek-AI, 2026; DeepSeek-AI et al., 2025; Lu et al., 2025; Yuan et al., 2025). Our previous work, MiniMax Sparse Attention v1 (MSA) (Lai et al., 2026), follows this paradigm with a two-branch block-sparse architecture built on grouped-query attention (GQA), where an Index Branch selects 128-token key-value (KV) blocks per group and a Main Branch computes exact attention over them. Powering MiniMax-M3 (MiniMax, 2026a,b), MSA preserves full-attention quality across million-token contexts and delivers substantial prefill and decoding speedups over dense attention.

However, reducing theoretical FLOPs does not automatically translate into end-to-end speedups. On modern GPUs, the realized efficiency of sparse attention is governed by three hardware factors. First, matrix-unit arithmetic intensity limits block granularity. Under GQA, each loaded KV token is reused only within a single query group, forcing MSA to adopt a KV-outer kernel with large 128-token blocks to saturate matrix-unit tiles. Second, special function unit (SFU) throughput bottlenecks low-precision execution. As matrix multiplications shift to lower precision, SFU-evaluated exponentials dominate latency—both in the Main Branch softmax and in multi-head index score normalization (Zadouri et al., 2026). Third, orchestrating computation, communication, and memory access remains challenging. During decoding, the indexer still scans the entire context; once the KV cache is offloaded from GPU memory, index scoring and block loading fall directly onto the critical path of every layer. Meanwhile, during ultra-long-context training, sharded KV states must be exchanged across GPUs and hidden behind computation. Maximizing hardware utilization without sacrificing model quality therefore requires co-designing the sparse attention algorithm with its underlying kernels and execution systems.

In this work, we present MiniMax Sparse Attention 2 (MSA2), which retains the two-branch design of MSA and re-architects both branches around these factors for training and serving. The Main Branch adopts a shared-KV MQA, in which all 128 query heads read a single cached vector serving as both the key and the value. This design ensures higher arithmetic intensity, making our attention kernel return to a Q-outer formulation, while simultaneously enabling fine-grained 16-token blocks. A larger head dimension of 256 amortizes the softmax exponentials and gives the shared vector enough capacity to serve both roles, while a rotary-free value keeps the FP8 KV cache numerically safe (Section 3.1). The Index Branch is similarly streamlined to eliminate SFU bottlenecks. It scores each block via a max-pooling over the logits of 16 index heads, relying solely on low-precision matrix multiplications and max reductions. To stabilize large-scale training, a shared normalizer across heads keeps raw logits comparable during KL-divergence alignment (Section 3.2). A learned Softmax Pool further compresses every four index keys into one, reducing both the index-key cache and the scoring cost by 4× (Section 3.4). Furthermore, a 2-layer lookahead feeds the Index Branch of each layer from the hidden state of an earlier layer. Index scoring then overlaps with the MoE and expert-parallel communication of the preceding layers, and the selected KV blocks are prefetched in parallel, which moves both off the critical path and enables full KV-cache offloading during decoding (Section 3.3). Notably, both lookahead and index-key compression can be introduced in the middle of training, rapidly recovering full long-context capability after a brief continual pre-training phase.

On the systems side, we develop kernels for sparse attention, Top-𝑘 selection, and the sparse KL loss that attain the highest sparse attention TFLOP/s among the compared implementations,

reaching 3.98× and 1.54× that of MSA in BF16 forward and backward, and 4.48× and 8.00× in FP8 prefill and decoding (Section 4.2). For training, our context-parallel system, MagiSparse, balances causal workloads without padding and exchanges only mask-selected KV blocks via hierarchical inter-node communication, overlapping data transfer with computation at minimal compute-unit cost. On 512K-token pre-training batches, this design reduces total KV communication volume per layer by 68.7% and remaining inter-node traffic by a further 77.2% (Section 4.3).

Main contributions.

• Hardware-aligned sparse attention. We propose MSA2, a sparse attention architecture designed around the hardware constraints of modern GPUs. It raises matrix-unit arithmetic intensity, removes exponentials limited by special-function throughput from index scoring, and moves index scoring and KV loading off the critical path, without sacrificing model quality.

• Efficient infrastructure. We develop custom kernels and the MagiSparse context-parallel training system to translate these algorithmic designs into end-to-end speedups. Our kernels maximize hardware utilization across training and inference, while MagiSparse hides KV communication behind computation for ultra-long contexts.

• Validation at frontier scale. We deploy MSA2 in every attention layer of MiniMax-M4 (MiniMax, 2026c), a 2.74T-parameter MoE model, demonstrating that the design scales to frontier models.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/b3/b31aaedeed73372bbbb6565b6c08821ce3ee8260d2d4f652c97a4ffc94b0cbb1.png)

Figure 1 | Overview of MSA2. Left: 2-layer lookahead, where the Index Branch of layer 𝑛reads the pre-MoE hidden states 𝑋′ 𝑛−2. Middle: the Index Branch with Softmax Pool key compression and

p. 1

![Figure 8](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/e7/e7d8d3d380a166b26c2c457ac92548d43ba3ef6468b11e43c39f4676588521fb.png)

Figure 8 | Index-key compression via Softmax Pool and window-level KL training (𝐶= 4). (a) Within each 4-token window, AvgPool dilutes salient keys, whereas Softmax Pool uses a probe ˆ𝒒to preserve

p. 20

![Figure 13](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/8a/8a545aee6568026dac7de7ca1ccc0fbafff25edcb6992d11c6bbe347a63024a6.png)

Figure 13 | Relative sparse attention kernel TFLOP/s across BF16 training and FP8 inference workloads for QSA, GLM DSA, DeepSeek-V4-Pro Compressed Sparse Attention (CSA), MSA, and MSA2 (MSA =

p. 26

![Figure 15](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/89/89bfbb7efd73eef780fb007cfbff5c9dd1ab9fed6d28a2e6c120d97ed3829476.png)

Figure 15 | Communication–computation overlap between the Index Branch and Main Branch in MagiSparse: (a) forward pass overlapping index and Main KV exchanges with projections and index

p. 29
