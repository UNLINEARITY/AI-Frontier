---
id: minimax:minimax-sparse-attention-2
title: MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale
source_url: https://arxiv.org/abs/2612.07395v1
source_sha256: f3016aeb706f0f06a571ad7977bb1ca3bada9b79f6cd330f025a50abef9ffaba
arxiv_id: 2612.07395
arxiv_version: v1
arxiv_eprint_sha256: d33a85511ccefe9ca898f90699f009e02d26dd995152734897363985cdfb8203
arxiv_main_tex: main.tex
---
# MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale

Xunhao Lai, Vito Zhang, Yufeng Yang, Weiqi Xu, Xiaoyu He, Xiaolong Li, Yanxi Wu, Haichao Zhu, Qingliang Zhang, Da Chen, Zihang Ma, Xingyi Han, Yulong Ao, Songquan Zhu, Jinkai Hu, Zhaowu Pan, Zekun Li, Jiayao Li, Ziyao Ren, Simin Xiong, Jingkai Zhou, Haohai Sun, Pengyu Zhao

![](images/50e2d84cf56643213a67bb3ccf9c01a00fe157e2510ebbd5d03c34d1e9477cfa.webp)

Figure 1: Overview of MSA2. Left: 2-layer lookahead, where the Index Branch of layer <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>n</mi><annotation encoding="application/x-tex">n</annotation></semantics></math> reads the pre-MoE hidden states <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi>X</mi><mrow><mi>n</mi><mo>−</mo><mn>2</mn></mrow><mo>′</mo></msubsup><annotation encoding="application/x-tex">X&#39;_{n-2}</annotation></semantics></math>. Middle: the Index Branch with Softmax Pool key compression and max-based block scoring. Right: sparse attention with shared-KV MQA over the selected blocks.

# 1 Introduction

Large language models (LLMs) are increasingly deployed as long-horizon agents that read repositories, browse the web, and call tools over hundreds of interleaved steps \[31, 3, 16, 13, 30, 51\]. Their contexts routinely reach hundreds of thousands to millions of tokens, making softmax attention the dominant cost of both training and serving. Sparse attention addresses this cost by letting each query attend to a fixed budget of tokens selected by a lightweight indexer \[11, 13, 47, 25\]. Our previous work, MiniMax Sparse Attention v1 (MSA) \[21\], follows this paradigm with a two-branch block-sparse architecture built on grouped-query attention (GQA), where an Index Branch selects 128-token key-value (KV) blocks per group and a Main Branch computes exact attention over them. Powering MiniMax-M3 \[27, 28\], MSA preserves full-attention quality across million-token contexts and delivers substantial prefill and decoding speedups over dense attention.

However, reducing theoretical FLOPs does not automatically translate into end-to-end speedups. On modern GPUs, the realized efficiency of sparse attention is governed by three hardware factors. First, matrix-unit arithmetic intensity limits block granularity. Under GQA, each loaded KV token is reused only within a single query group, forcing MSA to adopt a KV-outer kernel with large 128-token blocks to saturate matrix-unit tiles. Second, special function unit (SFU) throughput bottlenecks low-precision execution. As matrix multiplications shift to lower precision, SFU-evaluated exponentials dominate latency—both in the Main Branch softmax and in multi-head index score normalization \[48\]. Third, orchestrating computation, communication, and memory access remains challenging. During decoding, the indexer still scans the entire context; once the KV cache is offloaded from GPU memory, index scoring and block loading fall directly onto the critical path of every layer. Meanwhile, during ultra-long-context training, sharded KV states must be exchanged across GPUs and hidden behind computation. Maximizing hardware utilization without sacrificing model quality therefore requires co-designing the sparse attention algorithm with its underlying kernels and execution systems.

In this work, we present MiniMax Sparse Attention 2 (MSA2), which retains the two-branch design of MSA and re-architects both branches around these factors for training and serving. The Main Branch adopts a shared-KV MQA, in which all 128 query heads read a single cached vector serving as both the key and the value. This design ensures higher arithmetic intensity, making our attention kernel return to a Q-outer formulation, while simultaneously enabling fine-grained 16-token blocks. A larger head dimension of 256 amortizes the softmax exponentials and gives the shared vector enough capacity to serve both roles, while a rotary-free value keeps the FP8 KV cache numerically safe (Section 3.1). The Index Branch is similarly streamlined to eliminate SFU bottlenecks. It scores each block via a max-pooling over the logits of 16 index heads, relying solely on low-precision matrix multiplications and max reductions. To stabilize large-scale training, a shared normalizer across heads keeps raw logits comparable during KL-divergence alignment (Section 3.2). A learned Softmax Pool further compresses every four index keys into one, reducing both the index-key cache and the scoring cost by $4\times$ (Section 3.4). Furthermore, a 2-layer lookahead feeds the Index Branch of each layer from the hidden state of an earlier layer. Index scoring then overlaps with the MoE and expert-parallel communication of the preceding layers, and the selected KV blocks are prefetched in parallel, which moves both off the critical path and enables full KV-cache offloading during decoding (Section 3.3). Notably, both lookahead and index-key compression can be introduced in the middle of training, rapidly recovering full long-context capability after a brief continual pre-training phase.

On the systems side, we develop kernels for sparse attention, Top-$k$ selection, and the sparse KL loss that attain the highest sparse attention TFLOP/s among the compared implementations, reaching $3.98\times$ and $1.54\times$ that of MSA in BF16 forward and backward, and $4.48\times$ and $8.00\times$ in FP8 prefill and decoding (Section 4.2). For training, our context-parallel system, MagiSparse, balances causal workloads without padding and exchanges only mask-selected KV blocks via hierarchical inter-node communication, overlapping data transfer with computation at minimal compute-unit cost. On 512K-token pre-training batches, this design reduces total KV communication volume per layer by $68.7\%$ and remaining inter-node traffic by a further $77.2\%$ (Section 4.3).

**Main contributions.**

- **Hardware-aligned sparse attention.** We propose MSA2, a sparse attention architecture designed around the hardware constraints of modern GPUs. It raises matrix-unit arithmetic intensity, removes exponentials limited by special-function throughput from index scoring, and moves index scoring and KV loading off the critical path, without sacrificing model quality.

- **Efficient infrastructure.** We develop custom kernels and the MagiSparse context-parallel training system to translate these algorithmic designs into end-to-end speedups. Our kernels maximize hardware utilization across training and inference, while MagiSparse hides KV communication behind computation for ultra-long contexts.

- **Validation at frontier scale.** We deploy MSA2 in every attention layer of MiniMax-M4 \[29\], a 2.74T-parameter MoE model, demonstrating that the design scales to frontier models.

# 2 MSA2 Overview

This section recaps MSA \[21\] and the bottlenecks it faces at scale, then describes the complete MSA2 architecture and training objective (Figure 1).

## 2.1 MSA Recap

MSA is a GQA-based block-sparse attention with two branches. Let $H_q$ and $H_{kv}$ be the numbers of query and key-value heads, $G = H_q/H_{kv}$ the GQA group size, and $\{{\mathcal{B}}_b\}$ the partition of the sequence into blocks of $B$ consecutive tokens. For each GQA group, the Index Branch has one index query head ${\bm{q}}^{I}_{i} \in \mathbb{R}^{d_I}$ at position $i$, and all groups share a single index key head ${\bm{k}}^{I}_j \in \mathbb{R}^{d_I}$ at position $j$. Each block ${\mathcal{B}}_b$ is scored by the maximum index logit over its causally visible tokens, and the $k$ highest-scoring blocks are selected independently for each group: $$\begin{equation}

s_{i,b} = \max_{j \in {\mathcal{B}}_b,\, j \le i} \frac{\langle {\bm{q}}^{I}_{i}, {\bm{k}}^{I}_j \rangle}{\sqrt{d_I}},
\qquad
{\mathcal{I}}_i = \mathrm{TopK}_{b}\big(s_{i,b},\, k\big),
\end{equation}$$ where the local block containing $i$ is always included. The Main Branch computes exact softmax attention for every query head of each group over the tokens of ${\mathcal{I}}_i$, using the key-value head of that group. Since the Top-$k$ selection is not differentiable, the Index Branch is trained with a KL loss that aligns its distribution on the selected tokens with the group-averaged Main Branch distribution, and its input is detached from the backbone.

While MSA substantially reduces attention FLOPs, scaling to longer contexts and larger batch sizes exposes four bottlenecks. First, under small group size ($G = 16$), a single token position provides only $16$ query heads per key-value head, which is insufficient to fill matrix-unit MMA tiles along the head dimension; MSA circumvents this by adopting a KV-outer attention kernel that gathers queries across positions, which in turn requires a large block size ($B = 128$) to sustain high arithmetic intensity. Second, maintaining multiple key-value heads with separate key and value tensors results in a large KV cache footprint. Third, the Index Branch still computes query-key dot products and caches index keys at the token level across the entire history, making indexer computation and memory traffic a major bottleneck at long contexts. Fourth, because both index scoring and the fetching of selected KV blocks sit on the critical path of each layer, offloading the KV cache during decoding would expose substantial data-transfer latency.

## 2.2 MSA2 Architecture

MSA2 keeps the two-branch structure of MSA while redesigning both branches (Figure 1).

#### Main Branch.

The Main Branch is a shared-KV MQA with 128 query heads and a single key-value head. Each token caches a single vector ${\bm{c}}_j \in \mathbb{R}^{d_h}$ with $d_h = 256$ that serves as both the key and the value. RoPE \[35\] is applied to $d_R = 64$ dimensions, which splits ${\bm{c}}_j = [{\bm{c}}^R_j; {\bm{c}}^N_j]$ into a rotary and a non-rotary part; the key uses the full vector, whereas the value keeps only the non-rotary part of dimension $d_h - d_R = 192$: $$\begin{equation}

{\bm{k}}_j = [{\bm{R}}_j {\bm{c}}^R_j;\ {\bm{c}}^N_j]\in \mathbb{R}^{d_h}, \qquad {\bm{v}}_j = {\bm{c}}^N_j \in \mathbb{R}^{d_h - d_R},
\end{equation}$$ where ${\bm{R}}_j$ is the rotary transformation at position $j$. Given the selected block set ${\mathcal{I}}_i$, all $H_q$ query heads attend to the same token set $\mathcal{S}_i=\left\{j : j \leq i,\ j \in \bigcup_{b \in {\mathcal{I}}_i} \mathcal{B}_b\right\}$: $$\begin{equation}

{\bm{o}}_{h,i} = \sum_{j \in {\mathcal{S}}_i} \mathrm{softmax}_{j \in {\mathcal{S}}_i}\!\Big( \frac{\langle {\bm{q}}_{h,i}, {\bm{k}}_j \rangle}{\sqrt{d_h}} \Big)\, {\bm{v}}_j ,
\qquad h = 1, \dots, H_q .
\end{equation}$$ MSA2 uses $B = 16$ and $k = 128$, with a token budget of $kB = 2048$.

#### Index Branch.

The Index Branch has $H_I = 16$ index query heads and a single index key head of dimension $d_I = 128$. Under 2-layer lookahead, the Index Branch of layer $n$ reads the residual stream ${\bm{x}}'_{n-2}$ of layer $n-2$ after its attention block and before its MoE block, while the Index Branches of the first two layers read their own layer inputs. For each token, $$\begin{equation}

{\bm{q}}^I_h = \mathrm{RoPE}\big(\mathrm{Norm}({\bm{W}}^Q_h {\bm{x}}^I)\big),
\qquad
{\bm{k}}^I = \mathrm{RoPE}\big(\mathrm{Norm}({\bm{W}}^K {\bm{x}}^I)\big),
\qquad
{\bm{x}}^I = \mathrm{RMSNorm}_n\big({\bm{x}}'_{n-2}\big).
\end{equation}$$

Along the sequence, Softmax Pool partitions the index keys into non-overlapping windows ${\mathcal{W}}_g$ of $C = 4$ consecutive tokens and merges each window into one compressed key $\bar{\bm{k}}^I_g = \sum_{j \in {\mathcal{W}}_g} w_j {\bm{k}}^I_j$, with weights $w_j = \mathrm{softmax}_{j \in {\mathcal{W}}_g}(\langle \hat{\bm{q}}, {\bm{k}}^I_j \rangle / \sqrt{d_I})$ produced by a learnable per-layer probe query $\hat{\bm{q}}\in \mathbb{R}^{d_I}$. Each block ${\mathcal{B}}_b$ contains $B/C$ windows and is scored in FP16 by taking the maximum logit over the $H_I$ index heads and its compressed keys: $$\begin{equation}

s_{i,b} = \max_{h \le H_I}\ \max_{{\mathcal{W}}_g \subseteq {\mathcal{B}}_b} \frac{\langle {\bm{q}}^I_{h,i}, \bar{\bm{k}}^I_g \rangle}{\sqrt{d_I}},
\qquad
{\mathcal{I}}_i = \mathrm{TopK}_{b}\big(s_{i,b},\ k\big).
\end{equation}$$ The selection ${\mathcal{I}}_i$ is shared by all $H_q$ query heads.

In Section 3, we detail each component of MSA2, including its design rationale, analyses, and ablations: the shared-KV MQA Main Branch (Section 3.1), the multi-head Index Branch and its KL training (Section 3.2), layer lookahead (Section 3.3), and index-key compression (Section 3.4). In Section 4, we present the hardware-aware design principles (Section 4.1), GPU kernels (Section 4.2), and context-parallel training (Section 4.3) that support MSA2 in practice.

# 3 Algorithm

## 3.1 Main Branch: Shared-KV MQA

The Main Branch computes softmax attention over the blocks selected by the Index Branch (Section 3.2), accounting for most of the attention computation and KV-cache footprint. Moving beyond the GQA backbone of MSA \[21\], we redesign the Main Branch to translate sparse selection into actual wall-clock speedups and reduce serving KV-cache costs with negligible sacrifice of model quality.

### 3.1.1 Motivation and Design Space

On modern GPUs, realized kernel efficiency is largely governed by two quantities: (i) arithmetic intensity ($F_{\mathrm{MMA}} / \mathrm{IO}$), the matrix-multiplication FLOPs per byte of memory traffic, which drives matrix-unit utilization; and (ii) the MMA-to-exponential ratio ($F_{\mathrm{MMA}} / N_{\exp}$), the matrix-multiplication FLOPs available to hide slow exponential calculations in softmax. To connect these metrics to the Main Branch architecture, let $H_q$ and $H_{kv}$ denote the numbers of query and key-value heads, $G = H_q / H_{kv}$ the query group size, and $d_h$ and $d_v$ the query/key and value head dimensions ($d_v = d_h$ in standard attention). At a given precision, the two metrics satisfy (derived in Section 4.1, Equations 21 and 22):

$$\begin{equation}

\frac{F_{\mathrm{MMA}}}{\mathrm{IO}} \propto G, \qquad \frac{F_{\mathrm{MMA}}}{N_{\exp}} = 2(d_h + d_v).
\end{equation}$$ Because both compute and KV traffic scale linearly with $d_h$, $d_h$ cancels out in $F_{\mathrm{MMA}} / \mathrm{IO}$. Raising arithmetic intensity therefore requires expanding $G$ or sharing K and V to halve KV reads, whereas widening $d_h$ and $d_v$ raises $F_{\mathrm{MMA}} / N_{\exp}$ within on-chip memory limits.

Beyond kernel execution, the KV cache also constrains serving throughput and cost, straining two distinct memory tiers: on-device HBM, where runtime KV crowds out decode batch size, and off-device DRAM and SSDs, where finite capacity caps the historical tokens retained for cross-request prefix reuse. MSA2 offloads the full cache from HBM to host memory and loads only the selected blocks on demand (Section 3.3), so architectural KV compression need only account for how cache size affects prefix-cache hit rates. As more historical tokens are cached, the prefix-cache hit rate on production traffic traces an S-shaped curve which defines a clear sweet spot before diminishing returns set in. Mapping this token-capacity sweet spot onto practical host-storage budgets specifies a moderate per-token, per-layer KV budget that sustains high hit rates without over-compressing representations (Appendix A).

Motivated by these kernel and serving constraints, the Main Branch design space spans head configuration ($H_q, H_{kv}, d_h$) and four orthogonal KV-compression axes: reducing KV heads $H_{kv}$ \[34, 2\], sharing K and V representations \[10, 36\], reusing KV across layers \[6, 12\], and compressing along the context \[13\]. Balancing engineering complexity against model quality, we prioritize the head, key-value, and layer axes in the Main Branch, while deferring sequence compression to the Index Branch (Section 3.4). Cross-layer sharing only amortizes storage across layers without raising per-layer $F_{\mathrm{MMA}} / \mathrm{IO}$ and degrades downstream benchmarks (Section 3.1.4), whereas reducing $H_{kv}$ and intra-layer KV sharing directly boost $F_{\mathrm{MMA}} / \mathrm{IO}$ while remaining lossless once paired with sufficient head dimension. Guided by this analysis, MSA2 combines wide-head MQA and intra-layer KV sharing (Section 3.1.2), paired with rotary-free values for low-precision RoPE stability (Section 3.1.3); Section 3.1.4 validates these choices.

### 3.1.2 Shared-KV MQA and Head Dimension

MSA2 replaces the 4-head GQA \[2\] of MSA with MQA \[34\] using $H_q = 128$ query heads and a single KV head ($H_{kv} = 1$). Expanding $G$ by $8\times$ multiplies arithmetic intensity by $8\times$, cuts per-layer KV footprint, and packs enough query heads per group to fill hardware matmul tiles without padding overhead (Section 4.1).

Alongside MQA, MSA2 doubles the head dimension from $d_h = 128$ to $d_h = 256$. Widening $d_h$ doubles $F_{\mathrm{MMA}} / N_{\exp}$, providing enough matmul work to hide slow softmax exponentials during low-precision execution, while substantially strengthening long-context retrieval (Section 3.1.4). Pushing $d_h$ beyond 256, however, exceeds per-core on-chip memory capacity, forcing smaller compute tiles or cross-core partitioning that degrades data reuse and kernel throughput in both training and inference (Section 4.1). Additionally, MSA2 shares a single cached vector ${\bm{c}}_j \in \mathbb{R}^{d_h}$ between the key and value at each token and layer, reducing the Main-Branch cache to one quarter of MSA. In the forward pass, intra-layer KV sharing halves KV memory traffic and dequantization overhead, doubling $F_{\mathrm{MMA}} / \mathrm{IO}$ once more. In the backward pass, key and value gradients are combined on chip before global accumulation, cutting KV reads and global gradient-reduction traffic nearly in half (Section 4.1 and Section 4.2.1).

Despite these efficiency gains, directly tying keys and values does not preserve model quality unconditionally. Because a single $d_h$-dimensional vector must serve dual roles—addressing the token as a key while carrying its content as a value—it requires sufficient capacity to avoid role interference. In practice, applying KV sharing directly to a standard head width ($d_h = 128$, as in MSA) incurs a persistent training loss gap, whereas widening the head to $d_h = 256$ accommodates both roles without quality loss (see Section 3.1.4 for details).

### 3.1.3 Rotary-Free Value

Beyond the capacity requirement in Section 3.1.2, KV sharing also poses a potential issue in handling rotary positional embeddings (RoPE) \[35\]. Applying partial RoPE to $d_R$ dimensions splits the shared vector at token position $j$ into rotary and non-rotary slices, ${\bm{c}}_j = [{\bm{c}}_j^R; {\bm{c}}_j^N]$ with ${\bm{c}}_j^R \in \mathbb{R}^{d_R}$ and ${\bm{c}}_j^N \in \mathbb{R}^{d_h - d_R}$, where forming the key rotates ${\bm{c}}_j^R$ by a position-dependent orthogonal matrix ${\bm{R}}_j \in \mathbb{R}^{d_R \times d_R}$. For a query at position $i$ with softmax attention weights $P_{ij}$, reusing the rotated key directly as the value passes $\sum_j P_{ij} {\bm{R}}_j {\bm{c}}_j^R$ into the attention output, injecting absolute token positions into the residual stream. Prior work cancels this shift via VO-RoPE \[36\], applying the inverse query rotation ${\bm{R}}_i^\top$ to the output’s rotary slice so that ${\bm{R}}_i^\top \sum_j P_{ij} {\bm{R}}_j {\bm{c}}_j^R = \sum_j P_{ij} {\bm{R}}_{j-i} {\bm{c}}_j^R$ depends only on relative positions $j - i$.

However, VO-RoPE holds only in exact arithmetic. In practice, while RoPE rotations are computed in FP32, attention inputs and outputs are cast to BF16 or FP8, introducing low-precision rounding between the forward rotation ${\bm{R}}_j$ and its inverse ${\bm{R}}_i^\top$. Within each 2D rotary pair $(a, b)$, this round-trip leaks rounding noise between coordinates: when $|b| = \rho |a|$ ($\rho \gg 1$), the smaller coordinate $a$ absorbs rounding error proportional to $u |b|$, where $u$ is the unit roundoff ($2^{-8}$ for BF16, $2^{-4}$ for FP8 E4M3). As shown in Appendix B.2, while diverse relative rotation angles across attended tokens keep the relative error on $a$ at $\mathcal{O}(u)$, concentrating attention on tokens with nearly identical rotation angles causes the relative error to escalate to $\mathcal{O}(\rho u)$. In the forward pass, low-frequency pairs under local attention at late positions enter this regime. The mirrored value-gradient path in backpropagation hits the exact worst case on the final token of a sequence: attended solely by itself ($i = j$), its angle spread vanishes across all frequencies at the largest position angle, pushing relative gradient errors on $d{\bm{c}}_j$ past $10^3\%$ in BF16 and $10^4\%$ in MXFP8 at $\rho = 10^4$, versus below $1\%$ and $10\%$ without value rotation (Appendix B.2). By contrast, $QK^\top$ sums across each pair so $|b|$ dominates the dot product, keeping relative logit error at $\mathcal{O}(u)$ for any $\rho$.

MSA2 eliminates this vulnerability by construction via a rotary-free value (Equation 2), keeping the full vector ${\bm{k}}_j = [{\bm{R}}_j {\bm{c}}_j^R; {\bm{c}}_j^N] \in \mathbb{R}^{d_h}$ as the key while retaining only the non-rotary slice ${\bm{v}}_j = {\bm{c}}_j^N \in \mathbb{R}^{d_v}$ ($d_v = d_h - d_R$) as the value. With $d_h = 256$ and $d_R = 64$, keys use all 256 dimensions while values retain $d_v = 192$ dimensions, shrinking the attention output and output projection accordingly. Because no rotated tensor is ever inverted, low-precision BF16 and FP8 attention remains numerically safe.

### 3.1.4 Empirical Verification

We validate our Main-Branch architecture across the head, key-value, and layer compression axes through controlled experiments on small-scale ablation models (Tables 1, 2, and 8). Within each comparison, all runs share an identical backbone, training data, batch size, and constant learning rate, making checkpoints at equal steps directly comparable.

#### Transitioning to wider-head MQA.

We first evaluate whether consolidating narrow-head GQA into wider-head MQA preserves model quality. Comparing the two separate-KV baselines in Table 1—GQA ($H_q = 64, H_{kv} = 2, d_h = 128$) and MQA ($H_q = 32, H_{kv} = 1, d_h = 256$)—halving both $H_q$ and $H_{kv}$ while doubling $d_h$ keeps per-token compute, KV cache (512 elements per token and layer), and activated parameters identical. Across evaluations, wider-head MQA matches or slightly outperforms GQA on general benchmarks (MMLU \[17\], BBH \[37\], GSM8K \[7\], and BigCodeBench \[54\]) and 32K perplexities (AgentCompany \[42\] and SWE-bench \[19\]) while consistently improving RULER-32K retrieval \[18\], alongside doubling $F_{\mathrm{MMA}} / N_{\exp}$.

| Category | Benchmark | $d_h = 128$ | $d_h = 256$ |  |  |
|:---|:---|:--:|:--:|:--:|:--:|
| 3-4 (lr)5-6 |  | Separate | Shared | Separate | Shared |
| General | MMLU | **48.0** | 46.8 | 48.8 | **50.3** |
|  | BBH | **41.5** | 39.9 | 42.5 | **43.0** |
|  | GSM8K | **35.2** | 31.6 | 34.3 | **34.8** |
|  | BigCodeBench | **18.9** | 16.3 | 19.7 | **20.6** |
| Long-Context Retrieval | RULER-32K MK | 70.0 | **78.2** | 79.0 | **80.5** |
|  | RULER-32K QA1 | 41.8 | **51.2** | 44.1 | **45.3** |
|  | RULER-32K QA2 | 37.3 | **37.6** | 38.0 | **39.5** |
|  | RULER-32K FWE | **80.8** | 80.6 | 85.4 | **93.4** |
| Long-Context PPL ($\downarrow$) | 32K AgentCompany | **1.238** | 1.243 | 1.239 | **1.238** |
|  | 32K SWE | **1.154** | 1.157 | 1.156 | **1.155** |

Table 1: Ablations of head dimension and intra-layer KV sharing on a small-scale model under matched compute, activated parameters, and KV cache (512 elements per token and layer): $d_h = 128$ ($H_q = 64$; $H_{kv} = 2$ separate vs. $4$ shared) and $d_h = 256$ ($H_q = 32$; $H_{kv} = 1$ separate vs. $2$ shared). The best value within each head dimension is in bold.

#### Impact of KV sharing and the head-dimension bottleneck.

We next evaluate how intra-layer KV sharing affects model quality. We compare separate-KV and shared-KV models under matched per-token compute, KV cache, and activated parameters (Table 1). Starting at the standard head dimension $d_h = 128$ of MSA, sharing KV incurs a persistent $+6.6 \times 10^{-3}$ loss difference, degrades all general benchmarks, and worsens 32K perplexities. To explain this degradation, we hypothesize that requiring a single vector to serve as both key and value creates an information bottleneck when $d_h$ is narrow. Consistent with this hypothesis, doubling the head dimension to $d_h = 256$ eliminates the sharing penalty completely ($-3 \times 10^{-4}$ loss difference at 15K steps), with shared KV matching separate KV in 32K perplexity and slightly outperforming it across general benchmarks and RULER-32K retrieval tasks. We also test alternative explanations for the $d_h = 128$ gap—including query-output alignment at initialization (Appendix B.1), value normalization, and the rotary-dimension fraction—none of which eliminates this degradation when intervened upon.

We also evaluate cross-layer KV sharing (Layer Share), which splits consecutive layers into groups that reuse the first layer’s KV cache, with or without a one-token sliding window (1-SWA) for cross-layer diversity (Appendix B.3). Under a matched KV-cache size, even with 1-SWA, Layer Share consistently trails both KV-head reduction (separate-KV MQA) and intra-layer KV sharing across all general and RULER-32K retrieval benchmarks, while failing to raise per-layer $F_{\mathrm{MMA}} / \mathrm{IO}$.

#### Impact of rotary-free values.

While the rotary-free value eliminates the numerical precision risks of VO-RoPE (Section 3.1.3 and Appendix B.2), excluding the $d_R = 64$ rotary slice reduces the value dimension from $d_v = 256$ to $192$. We therefore examine whether removing these value dimensions imposes a non-negligible penalty on model quality. On a small-scale ablation model with our full head configuration ($H_q = 128$, shared $d_h = 256$) trained for 300B tokens, we compare the rotary-free value ($d_v = 192$) against VO-RoPE ($d_v = 256$) (Table 2). Despite the narrower value vector and smaller output projection, the rotary-free value achieves a slightly lower LM loss ($-9 \times 10^{-4}$) and shows no systematic degradation across general benchmarks, RULER-32K retrieval tasks, and 32K perplexity evaluations. MSA2 accordingly adopts the rotary-free value to guarantee low-precision numerical stability without sacrificing model quality.

| Category | Benchmark | VO-RoPE ($d_v = 256$) | Rotary-free ($d_v = 192$) |
|:---|:---|:--:|:--:|
| General | MMLU | **41.5** | 41.3 |
|  | BBH | **38.1** | **38.1** |
|  | GSM8K | 24.5 | **25.5** |
|  | BigCodeBench | **19.2** | 19.0 |
| Long-Context Retrieval | RULER-32K MK | **89.3** | 82.3 |
|  | RULER-32K QA1 | **47.9** | 47.4 |
|  | RULER-32K QA2 | **35.4** | 34.1 |
|  | RULER-32K FWE | 61.2 | **75.8** |
| Long-Context PPL ($\downarrow$) | 32K AgentCompany | **1.250** | 1.252 |
|  | 32K SWE | **1.160** | 1.161 |

Table 2: Comparison of VO-RoPE and the rotary-free value on a small-scale ablation model with $H_q = 128$ query heads and one shared 256-dimensional key-value vector, trained for 300B tokens. The best value in each row is in bold.

## 3.2 Index Branch: Multi-Head Indexer

To support shared-KV MQA in the Main Branch, the MSA2 Index Branch selects a unified set of key-value blocks across all query heads. Transitioning from GQA to shared-KV MQA invalidates the one-index-head-per-group paradigm of MSA; allocating a single index head for 128 query heads introduces a severe representation bottleneck that degrades retrieval capacity. Consequently, MSA2 incorporates a multi-head indexer featuring $H_I = 16$ index query heads and a single shared index key head, with an index head dimension of $d_I = 128$. Although increasing $H_I$ restores retrieval capacity, generating a unified Top-$k$ block selection requires aggregating scores across the $H_I$ index heads and intra-block tokens. Aggregating softmax probabilities introduces a critical efficiency bottleneck due to the exponential operations involved. High-speed, low-precision query-key dot products on matrix units vastly outpace exponentials on slower special-function hardware \[48\]. Furthermore, because the indexer omits values and the $PV$ multiplication, it lacks subsequent GEMMs to hide this special-function latency, causing exponential evaluations to severely stall the kernel. To bypass this limitation, we design an exp-free multi-head indexer that relies exclusively on matrix multiplications and max reductions during inference (Section 3.2.1). This architectural modification is coupled with a unified KL training objective that naturally aligns cross-head logit scales, eliminating the need for runtime normalization (Section 3.2.2), and is empirically validated across model scales in Section 3.2.3.

### 3.2.1 Exp-Free Block Scoring

In the Index Branch, the $H_I$ index query heads and the single index key head are computed with dedicated projections and RMSNorm layers (Equation 4), sharing the same RoPE configuration as the Main Branch. For clarity, we present the uncompressed token-level formulation below and defer index-key compression to Section 3.4. For a given query ${\bm{q}}^I_h$ and causally visible key ${\bm{k}}^I_j$, let $s_{h,j} = \langle {\bm{q}}^I_h, {\bm{k}}^I_j \rangle / \sqrt{d_I}$ denote the raw index logit in head $h$. Under a probabilistic view, a block ${\mathcal{B}}_b$ is important if at least one index head assigns a high attention probability to one of its tokens, which naturally leads to a max-over-heads and max-within-block reduction: $$\begin{equation}

\max_{h \le H_I}\ \max_{j \in {\mathcal{B}}_b} \frac{\exp(s_{h,j})}{\sum_{u} \exp(s_{h,u})}
\;\;\Longleftrightarrow\;\;
\max_{h \le H_I}\ \max_{j \in {\mathcal{B}}_b} \big( s_{h,j} - \mathrm{LSE}_h \big),
\qquad
\mathrm{LSE}_h = \log \sum_{u} \exp(s_{h,u}).
\end{equation}$$ In MSA, where each KV group has only a single index head ($H_I = 1$), the log-sum-exp normalizer $\mathrm{LSE}$ is a constant offset across all candidate keys $j$ for a given query. Because monotonic shifts do not alter the Top-$k$ ranking, ranking blocks by raw logits $\max_{j \in {\mathcal{B}}_b} s_j$ is mathematically identical to ranking them by softmax probabilities. When extended to multiple index heads ($H_I > 1$), however, reducing across heads converts the score into $s_{h,j} - \mathrm{LSE}_h$. Because each head $h$ has its own normalizer $\mathrm{LSE}_h$, their relative differences can shift which head wins the outer maximum.

Despite the theoretical dependence on $\mathrm{LSE}_h$, we observe that inter-head normalizer variations are typically small compared to the large logit gaps that determine Top-$k$ block selection (Section 3.2.3). Motivated by this property, MSA2 drops the normalizer entirely at inference and scores each block directly via an exp-free Max-Max reduction over raw logits: $$\begin{equation}

s_b = \max_{h \le H_I}\ \max_{j \in {\mathcal{B}}_b} s_{h,j}.
\end{equation}$$ To guarantee that the raw logits $s_{h,j}$ remain calibrated and directly comparable across heads throughout training, we impose an explicit cross-head normalizer constraint in the training objective (Section 3.2.2).

### 3.2.2 KL Training with LSE Constraint

#### Grouped per-head KL loss.

Because Top-$k$ selection is non-differentiable, the Index Branch is trained via an auxiliary loss to distill the Main Branch attention weights restricted to the selected token set ${\mathcal{S}}$ (Section 2.2), avoiding any dense teacher computation. Specifically, we partition the $H_q$ Main Branch query heads into $H_I$ contiguous groups ${\mathcal{H}}_1, \dots, {\mathcal{H}}_{H_I}$ of $|{\mathcal{H}}_h| = H_q / H_I$ heads each, and assign each index head $h$ to approximate the average attention distribution of its group ${\mathcal{H}}_h$ so that different index heads specialize to distinct query-head subsets. For a given query and key $j \in {\mathcal{S}}$, the group-averaged Main Branch teacher distribution $p_h$ and the per-head indexer student distribution $\hat p_h$ are normalized over ${\mathcal{S}}$: $$\begin{equation}

p_{h,j} = \frac{1}{|{\mathcal{H}}_h|} \sum_{\ell \in {\mathcal{H}}_h} \mathrm{softmax}_{j \in {\mathcal{S}}}\!\Big( \frac{\langle {\bm{q}}_{\ell}, {\bm{k}}_j \rangle}{\sqrt{d_h}} \Big),
\qquad
\hat p_{h,j} = \mathrm{softmax}_{j \in {\mathcal{S}}}\!\big(s_{h,j}\big).
\end{equation}$$ For each query, the distillation objective averages the Kullback–Leibler (KL) divergence from the teacher to the student across the $H_I$ index heads: $$\begin{equation}

\mathcal{L}_{\mathrm{distill}} = \frac{1}{H_I} \sum_{h=1}^{H_I} D_{\mathrm{KL}}\big(p_h \,\|\, \hat p_h\big)
= \frac{1}{H_I} \sum_{h=1}^{H_I} \sum_{j \in {\mathcal{S}}} p_{h,j} \log \frac{p_{h,j}}{\hat p_{h,j}}.
\end{equation}$$ Following MSA, both the teacher distributions $p_h$ and the hidden-state inputs to the Index Branch are detached via a stop-gradient operator, ensuring that $\mathcal{L}_{\mathrm{distill}}$ updates only the indexer parameters without perturbing the Main Branch backbone (Figure 2a). For notational simplicity, we leave the stop-gradient on $p_h$ implicit in the remainder of this section.

![](images/c6a013ec67db116a630b1a4f216c81fee74f9287879399eeeb4aadcd6a8a895c.webp)

Figure 2: Multi-head Index Branch KL training with shared LSE normalization. (a) Against the same detached Main Branch teacher <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>p</mi><mi>h</mi></msub><annotation encoding="application/x-tex">p_h</annotation></semantics></math>, per-head KL (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="script">ℒ</mi><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow></msub><annotation encoding="application/x-tex">\mathcal{L}_{\mathrm{distill}}</annotation></semantics></math>) normalizes each head with <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mi>h</mi></msub><annotation encoding="application/x-tex">L_h</annotation></semantics></math>, whereas shared LSE (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="script">ℒ</mi><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">l</mi></mrow></msub><mo>+</mo><msub><mi mathvariant="script">ℒ</mi><mrow><mi mathvariant="normal">h</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">d</mi></mrow></msub></mrow><annotation encoding="application/x-tex">\mathcal{L}_{\mathrm{distill}} + \mathcal{L}_{\mathrm{head}}</annotation></semantics></math>) shares one <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mover><mi>L</mi><mo accent="true">‾</mo></mover><annotation encoding="application/x-tex">\bar L</annotation></semantics></math> across concatenated heads. (b) Per-head logit biases flip the maximum after softmax; shared <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mover><mi>L</mi><mo accent="true">‾</mo></mover><annotation encoding="application/x-tex">\bar L</annotation></semantics></math> keeps both rankings consistent.

#### Cross-head LSE regularization.

Let $L_h = \log \sum_{u \in {\mathcal{S}}} \exp(s_{h,u})$ denote the per-head log-sum-exp normalizer over ${\mathcal{S}}$, so that $\hat p_{h,j} = \exp(s_{h,j} - L_h)$. Because adding any head-specific offset $c_h$ to the logits of head $h$ shifts $L_h$ by $c_h$ while leaving $\hat p_{h,j}$ invariant, minimizing $\mathcal{L}_{\mathrm{distill}}$ leaves $L_1, \dots, L_{H_I}$ unconstrained across heads, allowing cross-head logit drift that misaligns training with the raw-logit cross-head maximum used at inference. As illustrated in Figure 2b, a head with a large additive logit bias can dominate raw-logit Max-Max selection even though the bias cancels after softmax and reverses the winning head. To align cross-head scales without introducing inference overhead or auxiliary normalizer estimators (see Appendix C for an alternative learned LSE estimator and its limitations), we regularize the per-head normalizers directly. Specifically, we define a head-level distribution $\pi$ via a softmax over $L_1, \dots, L_{H_I}$: $$\begin{equation*}
\pi_h = \mathrm{softmax}_{h \le H_I}\!\big(L_h\big) = \frac{\exp(L_h)}{\sum_{r=1}^{H_I} \exp(L_r)}, \qquad h = 1, \dots, H_I,
\end{equation*}$$ and encourage $\pi$ toward the uniform distribution ${\bm{u}}_{H_I} = (1/H_I, \dots, 1/H_I)$ via the KL regularizer: $$\begin{equation}

\mathcal{L}_{\mathrm{head}} = D_{\mathrm{KL}}\big({\bm{u}}_{H_I} \,\|\, \pi\big)
= \frac{1}{H_I} \sum_{h=1}^{H_I} \log \frac{1 / H_I}{\pi_h}.
\end{equation}$$ Here, $\mathcal{L}_{\mathrm{head}}$ vanishes when $L_1 = \dots = L_{H_I}$, under which ranking blocks by normalized probabilities is strictly equivalent to ranking them by the raw logits $\max_{h,j} s_{h,j}$. Combining the distillation loss and the head-level LSE regularizer yields the complete training objective: $$\begin{equation*}
\mathcal{L}_{\mathrm{KL}} = \mathcal{L}_{\mathrm{distill}} + \mathcal{L}_{\mathrm{head}}.
\end{equation*}$$

#### Implementation via shared LSE.

Rather than evaluating $\mathcal{L}_{\mathrm{head}}$ as a separate loss term, we show that $\mathcal{L}_{\mathrm{KL}}$ reduces to a single KL-form objective with a shared normalizer. Using $\sum_{j \in {\mathcal{S}}} p_{h,j} = 1$ for each head $h$, Equations 10 and 11 combine into $$\begin{equation*}
\begin{aligned}
\mathcal{L}_{\mathrm{KL}}
&= \frac{1}{H_I} \sum_{h=1}^{H_I} \sum_{j \in {\mathcal{S}}} p_{h,j} \log \frac{p_{h,j}}{\hat p_{h,j}} + \frac{1}{H_I} \sum_{h=1}^{H_I} \log \frac{1 / H_I}{\pi_h} \\
&= \frac{1}{H_I} \sum_{h=1}^{H_I} \sum_{j \in {\mathcal{S}}} p_{h,j} \left( \log \frac{p_{h,j}}{\hat p_{h,j}} + \log \frac{1}{H_I \pi_h} \right) \\
&= \frac{1}{H_I} \sum_{h=1}^{H_I} \sum_{j \in {\mathcal{S}}} p_{h,j} \log \frac{p_{h,j}}{H_I \pi_h \hat p_{h,j}}.
\end{aligned}
\end{equation*}$$ Let $\tilde p_{h,j} = H_I \pi_h \hat p_{h,j}$ denote the effective student score in the denominator. Substituting $\pi_h$ and $\hat p_{h,j} = \exp(s_{h,j} - L_h)$ gives $$\begin{equation*}
\tilde p_{h,j}
= H_I \cdot \frac{\exp(L_h)}{\sum_{r=1}^{H_I} \exp(L_r)} \cdot \frac{\exp(s_{h,j})}{\exp(L_h)}
= \exp\!\left(s_{h,j} - \log\!\Big(\frac{1}{H_I} \sum_{r=1}^{H_I} \exp(L_r) \Big)\right).
\end{equation*}$$

Notably, the head-specific factor $\exp(L_h)$ cancels out, leaving a single shared log-normalizer $\bar L = \log\!\left(\frac{1}{H_I} \sum_{r=1}^{H_I} \exp(L_r)\right)$ that places all heads on a common logit scale, i.e., $\tilde p_{h,j} = \exp(s_{h,j} - \bar L)$. Substituting $\tilde p_{h,j}$ back gives the final objective: $$\begin{equation}

\mathcal{L}_{\mathrm{KL}} = \frac{1}{H_I} \sum_{h=1}^{H_I} \sum_{j \in {\mathcal{S}}} p_{h,j} \log \frac{p_{h,j}}{\tilde p_{h,j}}.
\end{equation}$$

As summarized in Figure 2a, cross-head LSE regularization thus reduces to a drop-in modification of $\mathcal{L}_{\mathrm{distill}}$ (Equation 10): against the same fixed teacher $p_h$, the objective keeps the exact same functional form while replacing each per-head normalizer $L_h$ with the shared $\bar L$, aligning raw-logit Max-Max with softmax selection (Figure 2b). In practice (Section 4.2.3), we simply reduce $L_1, \dots, L_{H_I}$ (computed over ${\mathcal{S}}$) across the $H_I = 16$ heads into a single $\bar L$ per query and feed it—in place of $L_h$—into the same sparse KL kernel, achieving cross-head scale alignment with negligible overhead.

### 3.2.3 Empirical Verification

To assess the effect of omitting per-head $\mathrm{LSE}_h$ normalization on Top-$k$ block selection, we dump the indexer logits and Main Branch attention distributions across all 68 layers of a model trained with a softmax multi-head indexer (Equation 7), and compare the selections obtained with $\mathrm{LSE}_h$ normalization against those from raw-logit Max-Max scoring (Equation 8). For a given query, let ${\mathcal{I}}$ and $\hat{{\mathcal{I}}}$ denote the candidate blocks selected with and without $\mathrm{LSE}_h$, respectively, and let ${\mathcal{I}}^\star$ denote the oracle top blocks ranked by their head-averaged Main Branch attention mass $m_b$. We evaluate the attention-weighted score recall $R_{\mathrm{score}}$ and the block change rate $\Delta_{\mathrm{block}}$: $$\begin{equation}

R_{\mathrm{score}}({\mathcal{I}}) = \frac{\sum_{b \in {\mathcal{I}}\cap {\mathcal{I}}^\star} m_b}{\sum_{b \in {\mathcal{I}}^\star} m_b},
\qquad
\Delta_{\mathrm{block}} = 1 - \frac{|{\mathcal{I}}\cap \hat{{\mathcal{I}}}|}{|{\mathcal{I}}|}.
\end{equation}$$ As shown in Table 3, although omitting $\mathrm{LSE}_h$ yields an overall block change rate of $13.24\%$ across all layers, $R_{\mathrm{score}}$ remains virtually unchanged ($90.68\%$ vs. $90.40\%$ overall), indicating that high-importance blocks continue to be selected. Decomposing $\Delta_{\mathrm{block}}$ across score-rank intervals of ${\mathcal{I}}$ confirms that replacements occur predominantly near the Top-$k$ selection boundary: blocks in Ranks $97\text{--}128$ exhibit a $39.98\%$ change rate on average, whereas the highest-scoring blocks in Ranks $1\text{--}32$ change by only $0.43\%$.

|  | Score Recall (%) | Block Change Rate (%) |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-6 Layer | With LSE | Raw Max-Max | Overall | Rank $1\text{--}32$ | Rank $97\text{--}128$ |
| L0 | 58.17 | 58.12 | 8.92 | 0.02 | 29.52 |
| L13 | 94.31 | 94.22 | 7.89 | 0.00 | 32.83 |
| L27 | 86.04 | 85.84 | 14.01 | 0.06 | 41.77 |
| L40 | 88.41 | 88.10 | 7.77 | 0.07 | 29.02 |
| L54 | 92.60 | 91.49 | 18.53 | 0.08 | 50.80 |
| L67 | 87.00 | 87.03 | 8.09 | 0.00 | 30.32 |
| All | **90.68** | **90.40** | **13.24** | **0.43** | **39.98** |

Table 3: Effect of omitting per-head $\mathrm{LSE}_h$ normalization on Top-$k$ block selection across representative shallow, middle, and deep layers on 128K-token prompts, evaluated over the $128$ blocks per query. Score recall measures the Main Branch oracle attention mass captured by ${\mathcal{I}}$ (With LSE) and $\hat{{\mathcal{I}}}$ (Raw Max-Max), and block change rate measures the fraction of blocks in ${\mathcal{I}}$ not retained in $\hat{{\mathcal{I}}}$, both overall and within specific rank intervals.

To evaluate the end-to-end impact of omitting the normalizer, we train a small-scale ablation model at a 32K context length and compare block selection using exact LSE normalization against exp-free raw-logit Max-Max scoring. As shown in Table 4, across general benchmarks, 32K retrieval tasks, and 32K perplexity evaluations, scoring blocks directly by raw maximum logits matches or slightly outperforms exact LSE normalization, confirming that exponential normalization can be safely omitted at inference.

| Category                        | Benchmark        | Exact LSE | Raw Max-Max |
|:--------------------------------|:-----------------|:---------:|:-----------:|
| General                         | MMLU             | **47.9**  |    47.7     |
|                                 | BBH              |   40.5    |  **42.1**   |
|                                 | GSM8K            | **37.4**  |    36.8     |
|                                 | BigCodeBench     |   20.8    |  **21.5**   |
| Long-Context Retrieval          | RULER-32K MK     | **83.0**  |    82.8     |
|                                 | RULER-32K QA1    |   36.0    |  **45.6**   |
|                                 | RULER-32K QA2    |   35.4    |  **40.0**   |
|                                 | RULER-32K FWE    | **84.9**  |    83.3     |
| Long-Context PPL ($\downarrow$) | 32K AgentCompany | **1.236** |  **1.236**  |
|                                 | 32K SWE          |   1.155   |  **1.153**  |

Table 4: End-to-end comparison between exact per-head LSE normalization and exp-free raw-logit Max-Max scoring on a small-scale ablation model trained at a 32K context length. The best value in each row is in bold.

While raw-logit selection performs well in controlled settings when cross-head scales remain well-behaved, leaving the per-head normalizers unconstrained can trigger severe instability in large-scale pre-training. In our large-scale model experiments, when training without $\mathcal{L}_{\mathrm{head}}$, we observe that the unconstrained Index LSE distribution may exhibit drastic shifts and nonlinear distortions across various sequence positions (Figure 3a). Under this uncontrolled scale drift, training with the LSE estimator (Appendix C) without $\mathcal{L}_{\mathrm{head}}$ exhibits significant deviation, directly degrading block selection quality and causing long-context retrieval performance to rapidly collapse (Figure 3b), whereas introducing $\mathcal{L}_{\mathrm{head}}$ stabilizes training and maintains retrieval performance when scaling up.

![](images/55bffef04739ca7705ba855c958540af9fb8b6bb973d815a62f3042627d73e3a.webp)

Figure 3: Effect of the cross-head LSE regularizer <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="script">ℒ</mi><mrow><mi mathvariant="normal">h</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">d</mi></mrow></msub><annotation encoding="application/x-tex">\mathcal{L}_{\mathrm{head}}</annotation></semantics></math> on large-scale training stability over 100B training tokens. (a) Index LSE versus log causal length <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mi mathvariant="normal">ln</mi><mo>&#8289;</mo></mrow><mi>n</mi></mrow><annotation encoding="application/x-tex">\ln n</annotation></semantics></math> at Layers 24 and 48, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>n</mi><annotation encoding="application/x-tex">n</annotation></semantics></math> is the number of visible keys, showing severe drift after 100B tokens without <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="script">ℒ</mi><mrow><mi mathvariant="normal">h</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">d</mi></mrow></msub><annotation encoding="application/x-tex">\mathcal{L}_{\mathrm{head}}</annotation></semantics></math>. (b) RULER-32K MK, VT, and QA accuracy with and without <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="script">ℒ</mi><mrow><mi mathvariant="normal">h</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">d</mi></mrow></msub><annotation encoding="application/x-tex">\mathcal{L}_{\mathrm{head}}</annotation></semantics></math>.

## 3.3 Indexer Lookahead

Restricting attention to $k$ selected blocks per query enables full KV-cache offloading during decoding: the complete cache can reside in host memory or SSDs, with only the active blocks fetched on demand to free HBM capacity for larger decoding batches. In a naive implementation, however, both the indexer scoring and the host-to-device transfer of the selected KV blocks fall directly on the critical path of each layer (Figure 4a). Prior systems mitigate this bottleneck either by maintaining an HBM-resident hot cache to reduce transfer volume, as in HiSparse \[41\], or by introducing a dedicated predictor to forecast next-layer selections, as in SparDA \[14\]. To move both indexing and KV loading off the critical path, MSA2 introduces a layer lookahead mechanism that computes each layer’s block selection in advance (Figure 4b). Rather than operating on the current layer’s input ${\bm{x}}_n$, the Index Branch of layer $n$ takes the hidden state from an earlier layer as input while retaining layer $n$’s own indexer parameters, whereas the Main Branch continues to attend over ${\bm{x}}_n$. Initiating block selection ahead of time opens a cross-layer scheduling window to overlap the prefetching of selected KV blocks with the execution of preceding layers, while also creating room to overlap the indexer computation with expert-parallel (EP) communication. We present the cross-layer lookahead design in Section 3.3.1, ablate the lookahead distance in Section 3.3.2, and analyze the mid-training transition to lookahead in Section 3.3.3.

![](images/85107b9080c0f5eb9548b8d7ddff5d6a89d08612615119aa2599e53bc6d6aa24.webp)

Figure 4: Decoding timeline of layer <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>n</mi><annotation encoding="application/x-tex">n</annotation></semantics></math> with an offloaded KV cache. (a) Without lookahead, indexing and KV loading sit on the critical path. (b) With 2-layer lookahead (from the pre-MoE state of layer <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>−</mo><mn>2</mn></mrow><annotation encoding="application/x-tex">n-2</annotation></semantics></math>), both overlap with preceding layers.

### 3.3.1 Cross-Layer Lookahead Design

A straightforward way to obtain block selections in advance is to directly reuse the Top-$k$ indices selected by an earlier layer or an earlier query token. However, because different layers attend to distinct semantic and positional patterns, directly reusing earlier selections loses layer-specific retrieval targets and causes complex multi-key retrieval to collapse (Appendix D). In contrast, the residual stream of a nearby preceding layer already carries a closely aligned representation of the context; processing this earlier hidden state through the target layer’s own Index Branch preserves layer-specific selection accuracy while decoupling index computation from the current layer’s critical path.

Concretely, layer lookahead modifies only the hidden-state source of the Index Branch, as illustrated on the left of Figure 1. Let ${\bm{x}}_n$ denote the pre-attention residual stream of layer $n$, and let ${\bm{x}}'_{n-m}$ denote the residual stream of layer $n-m$ after its attention residual connection and before its MoE block, where $m$ is the lookahead distance. For layer $n$, the indexer input ${\bm{x}}^I_n$ is obtained by feeding the detached cross-layer residual state through layer $n$’s own pre-attention normalization layer $\mathrm{RMSNorm}_n$: $$\begin{equation}
{\bm{x}}^{I}_n =
\begin{cases}
\mathrm{RMSNorm}_n\big(\mathrm{stopgrad}({\bm{x}}'_{n-m})\big), & n \ge m,\\[2pt]
\mathrm{RMSNorm}_n\big(\mathrm{stopgrad}({\bm{x}}_n)\big), & n < m.
\end{cases}
\end{equation}$$ The subsequent index projections, normalization, RoPE, and Top-$k$ block scoring all use the parameters of layer $n$ (Equations 4 and 5), while the Main Branch of layer $n$ continues to read its own residual stream ${\bm{x}}_n$ through the same $\mathrm{RMSNorm}_n$. The first $m$ layers lack a preceding layer at distance $m$ and therefore operate on their own residual states ${\bm{x}}_n$ without lookahead. During training, the KL alignment objective (Section 3.2.2) for layer $n$’s Index Branch continues to take the attention distribution of layer $n$’s own Main Branch as the teacher target.

In MSA2, we set $m = 2$ and tap the pre-MoE residual ${\bm{x}}'_{n-2}$ of layer $n-2$ (Figure 4b). Compared with tapping the pre-attention residual ${\bm{x}}_{n-1}$ of layer $n-1$, stepping back across one additional MoE block expands the scheduling window to two MoE blocks and one attention block, allowing the host-to-device prefetching of selected KV blocks to fully overlap with preceding layer execution via the copy engine. Moreover, whereas scheduling the indexer alongside an attention block would contend for GPU compute resources, launching it from ${\bm{x}}'_{n-2}$ schedules it alongside the MoE block of layer $n-2$, leaving room to overlap the indexer computation with EP communication. We further choose 16-token blocks as the unit of sparse attention for KV offloading. Under FP8 storage of the 256-dimensional shared KV vector, the KV cache of 16 consecutive tokens occupies exactly 4 KB, forming a single SSD page. In addition, compared with token-level selection, 16-token blocks reduce the number of Top-$k$ candidates by $16\times$ and keep each transfer contiguous, which sustains high bulk-copy efficiency when the selected blocks are gathered into on-chip compute tiles.

### 3.3.2 Training-Free Observations and Ablation

To examine how cross-layer representations affect block selection, we evaluate three metrics on a pretrained checkpoint without lookahead (Figure 5). Let ${\mathcal{I}}_n = f_n({\bm{x}}_n)$ and ${\mathcal{I}}_{n-m} = f_{n-m}({\bm{x}}_{n-m})$ denote the $k$ blocks independently selected by layers $n$ and $n-m$ using their own inputs and Index Branches, and let $\hat{{\mathcal{I}}}_n = f_n(\tilde{{\bm{x}}}_{n-m})$ denote the lookahead selection obtained by feeding an earlier residual state $\tilde{{\bm{x}}}_{n-m} \in \{{\bm{x}}_{n-m}, {\bm{x}}'_{n-m}\}$ into layer $n$’s Index Branch. For a lookahead distance $m$, we measure the cross-layer selection overlap, the hidden-state cosine similarity with ${\bm{x}}_n$, and the lookahead selection overlap as $$\begin{equation}

\mathrm{overlap}_{\mathrm{layer}}(n, m) = \frac{|{\mathcal{I}}_{n-m} \cap {\mathcal{I}}_n|}{k},
\quad\;
\mathrm{sim}(n, m) = \frac{\langle {\bm{x}}_n, \tilde{{\bm{x}}}_{n-m} \rangle}{\|{\bm{x}}_n\|_2 \, \|\tilde{{\bm{x}}}_{n-m}\|_2},
\quad\;
\mathrm{overlap}_{\mathrm{lookahead}}(n, m) = \frac{|\hat{{\mathcal{I}}}_n \cap {\mathcal{I}}_n|}{k}.
\end{equation}$$ As shown in Figure 5a, $\mathrm{overlap}_{\mathrm{layer}}(n, m)$ stays above $60\%$ at a 32K query-history length and decreases gradually as $m$ grows from $1$ to $4$, with full layerwise results provided in Appendix D. Despite this correlation, directly reusing ${\mathcal{I}}_{n-m}$ for layer $n$ misses critical layer-specific blocks and causes multi-key retrieval accuracy to collapse to nearly zero.

Instead of reusing ${\mathcal{I}}_{n-m}$, computing $\hat{{\mathcal{I}}}_n$ with layer $n$’s own Index Branch substantially improves selection fidelity. We compare three candidate lookahead sources ordered by their distance from ${\bm{x}}_n$: the pre-attention state of layer $n-1$, the pre-MoE state of layer $n-2$, and the pre-attention state of layer $n-2$. Both $\mathrm{sim}(n, m)$ (Figure 5b) and $\mathrm{overlap}_{\mathrm{lookahead}}(n, m)$ (Figure 5c) decrease monotonically with the distance from ${\bm{x}}_n$. Across most layers, all three candidates maintain $\mathrm{overlap}_{\mathrm{lookahead}}(n, m)$ above $80\%$, far exceeding $\mathrm{overlap}_{\mathrm{layer}}(n, m)$ and confirming the role of the layer-specific Index Branch.

![](images/2d16153140b99612bdb64f7fc29999de6b660792c192876d383c14b01044177b.webp)

Figure 5: Training-free cross-layer observations across lookahead distances: (a) cross-layer Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> overlap <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mrow><mi mathvariant="normal">o</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">p</mi></mrow><mrow><mi mathvariant="normal">l</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">y</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">r</mi></mrow></msub><mo stretchy="false" form="prefix">(</mo><mi>n</mi><mo>,</mo><mi>m</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\mathrm{overlap}_{\mathrm{layer}}(n,m)</annotation></semantics></math> (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>m</mi><mo>∈</mo><mo stretchy="false" form="prefix">{</mo><mn>1</mn><mo>,</mo><mn>2</mn><mo>,</mo><mn>3</mn><mo>,</mo><mn>4</mn><mo stretchy="false" form="postfix">}</mo></mrow><annotation encoding="application/x-tex">m \in \{1,2,3,4\}</annotation></semantics></math>) by query-history length; (b) cosine similarity <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">m</mi></mrow><mo stretchy="false" form="prefix">(</mo><mi>n</mi><mo>,</mo><mi>m</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\mathrm{sim}(n,m)</annotation></semantics></math> between <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝒙</mi><mi>n</mi></msub><annotation encoding="application/x-tex">{\bm{x}}_n</annotation></semantics></math> and candidate state <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mover><mi mathvariant="bold-italic">𝒙</mi><mo accent="true">̃</mo></mover><mrow><mi>n</mi><mo>−</mo><mi>m</mi></mrow></msub><annotation encoding="application/x-tex">\tilde{{\bm{x}}}_{n-m}</annotation></semantics></math>; (c) lookahead Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> overlap <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mrow><mi mathvariant="normal">o</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">p</mi></mrow><mrow><mi mathvariant="normal">l</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">k</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">h</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">d</mi></mrow></msub><mo stretchy="false" form="prefix">(</mo><mi>n</mi><mo>,</mo><mi>m</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\mathrm{overlap}_{\mathrm{lookahead}}(n,m)</annotation></semantics></math> using layer <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>n</mi><annotation encoding="application/x-tex">n</annotation></semantics></math>’s Index Branch.

We further evaluate the downstream quality of these three lookahead candidates at a checkpoint trained without the lookahead mechanism and without any additional retraining (Table 5). Byte perplexity on agent trajectories changes by less than $0.001$, and both RULER-32K QA2 and SWE-bench Verified remain within normal variation. Quality degradation concentrates on RULER-32K multi-key retrieval, where accuracy drops from $81.80\%$ without lookahead to $74.80\%$ at $m=1$, $70.20\%$ at $m=2$ pre-MoE, and $70.00\%$ at $m=2$ pre-attn. Although a larger lookahead distance incurs a larger training-free retrieval drop, the additional degradation from $m=1$ to $m=2$ remains moderate, and $m=2$ pre-MoE retains higher hidden-state similarity and selection overlap than $m=2$ pre-attn while providing the two-layer scheduling window required for decoding efficiency.

|                         |             |           |           |           |
|:------------------------|:-----------:|:---------:|:---------:|:---------:|
| Configuration           |             |           |           |           |
| PPL $\downarrow$        |             |           |           |           |
| MK (%) $\uparrow$       |             |           |           |           |
| QA2 (%) $\uparrow$      |             |           |           |           |
| Resolved (%) $\uparrow$ |             |           |           |           |
| No lookahead            | **1.19568** | **81.80** |   50.80   |   24.75   |
| $m=1$, pre-attn         |   1.19585   |   74.80   | **51.00** |   23.94   |
| $m=2$, pre-MoE          |   1.19599   |   70.20   |   50.00   |   24.95   |
| $m=2$, pre-attn         |   1.19601   |   70.00   |   50.20   | **25.76** |

Table 5: Training-free quality ablation of lookahead distance candidates on a large-scale model. The best value in each column is in bold.

### 3.3.3 Empirical Evaluation and Lookahead Switching

In our large-scale model, we switch the original model to layer lookahead ($m=2$, pre-MoE) midway through training and continue training. Each layer’s Index Branch retains its trained projection and normalization weights, while the optimizer states, the learning-rate schedule, and the KL alignment coefficient all remain unchanged without any learning-rate or indexer re-warmup. As shown in Figure 6a, the switch introduces no spike in the LM loss; across matched training batches, the loss after switching is higher by only $0.002$ on average and continues its downward trajectory. The global gradient norm rises over the first 100 iterations as the Index Branch adapts to the shifted input distribution ${\bm{x}}'_{n-2}$, then decays smoothly and returns to its pre-switch level (Figure 6b).

![](images/89a9f8f93fe5826abb37cb665fe59e352d320725e43474ac589e4466dbd14df8.webp)

Figure 6: Training dynamics when switching a large-scale model to layer lookahead (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>m</mi><mo>=</mo><mn>2</mn></mrow><annotation encoding="application/x-tex">m=2</annotation></semantics></math>, pre-MoE) at 14.5K iterations (vertical dotted line): (a) LM loss; (b) global gradient norm; (c) RULER-32K and RULER-128K multi-key (MK) retrieval accuracy.

Whereas applying lookahead without retraining degrades retrieval ability, continued training under lookahead rapidly restores long-context retrieval accuracy (Figure 6c). On the RULER-32K MK benchmark, accuracy matches the saturated no-lookahead baseline from the first evaluation after the switch at 15K iterations and remains stable thereafter. On the more demanding RULER-128K MK benchmark, accuracy starts slightly below the pre-switch level and climbs steadily as training proceeds, reaching $99.8\%$ at 17.5K iterations and surpassing the no-lookahead baseline.

## 3.4 Index-Key Compression

While sparse attention and layer lookahead (Section 3.3) restrict Main Branch computation and HBM residency to the $k$ selected blocks, the Index Branch must still scan the entire historical context to score all candidate blocks. In the original indexer, all historical index keys remain resident in HBM as a persistent cache, while the query-key dot-product computation scales linearly with history length for each query and quadratically over full-sequence prefill. As the context grows, the indexer’s runtime and memory overheads quickly dominate prefill execution, making the indexer itself the primary long-context bottleneck (Table 6). Because block selection operates at the block granularity ($B = 16$ tokens per block), maintaining fine-grained token-level index keys introduces substantial redundancy. MSA2 compresses the index keys along the sequence dimension via Softmax Pool, which merges every four consecutive index keys within a window into a single representative using a lightweight learnable probe query, reducing both indexer computation and persistent key-cache storage by $4\times$. We analyze the limitations of uniform pooling in Section 3.4.1, present the Softmax Pool architecture and its window-level KL training objective in Section 3.4.2, and evaluate the compressed indexer in Section 3.4.3.

| History length          |   64K    |   128K   |   256K   |   384K   |   512K   |  1008K   |
|:------------------------|:--------:|:--------:|:--------:|:--------:|:--------:|:--------:|
| Indexer time (ms)       |   27.5   |   43.8   |   76.5   |  109.1   |  141.8   |  268.3   |
| Total prefill time (ms) |  165.5   |  181.8   |  214.5   |  247.1   |  279.8   |  406.3   |
| Indexer time share (%)  | **16.6** | **24.1** | **35.7** | **44.2** | **50.7** | **66.0** |

Table 6: Indexer prefill time and its share of total prefill time across history lengths in our large-scale model, measured with a 16K-token input chunk before index-key compression.

### 3.4.1 Limitations of Uniform Pooling

A straightforward way to compress index keys along the sequence dimension is uniform average pooling (AvgPool), which replaces consecutive keys in each window with their arithmetic mean. To understand how uniform pooling affects block selection, we examine the attention distributions of the original Index Branch within the oracle blocks ${\mathcal{I}}^\star$ (Section 3.2.3). For a given index query ${\bm{q}}^I$ and keys $\{{\bm{k}}^I_j\}$ with logits $s_j = \langle {\bm{q}}^I, {\bm{k}}^I_j \rangle / \sqrt{d_I}$ and probabilities $p_j = \mathrm{softmax}_j(s_j)$, let $P_b = \sum_{j\in{\mathcal{B}}_b} p_j$ denote the probability mass in block ${\mathcal{B}}_b$ and ${\bm{p}}_b = \mathrm{softmax}_{j\in{\mathcal{B}}_b}(s_j)$ the within-block distribution. Defining Shannon entropy as $H({\bm{p}}) = -\sum_j p_j \log p_j$, we evaluate the score recall $R_{\mathrm{score}}({\mathcal{I}})$ (Equation 13) alongside the normalized within-block entropy $H_{\mathrm{block}}$, averaged across queries and the $H_I$ index heads: $$\begin{equation}

H_{\mathrm{block}}
= \frac{1}{\log B}
\frac{\sum_{b\in{\mathcal{I}}^\star} P_b H({\bm{p}}_b)}
{\sum_{b\in{\mathcal{I}}^\star} P_b}.
\end{equation}$$

![](images/98fe9c5259feca266f266ddeed2877021da477a2cccb14fa50886ba9bd533323.webp)

Figure 7: Layerwise statistics of the Index Branch: (a) normalized within-block indexer entropy; (b) score recall with original keys (Baseline) and uniform average pooling (AvgPool); (c) entropy versus recall change (AvgPool minus Baseline).

As shown in Figure 7a, the indexer exhibits sharply peaked token distributions within ${\mathcal{I}}^\star$ across most middle and deep layers, indicating that block-level importance is typically governed by a few salient tokens rather than distributed uniformly across the block. Averaging consecutive keys with equal weights dilutes these salient keys with uninformative neighbors, causing a substantial drop in score recall across the middle and deep layers (Figure 7b). Across layers, the recall degradation correlates closely with within-block entropy (Figure 7c), confirming that uniform pooling fails primarily in low-entropy layers where intra-block attention is concentrated. We further formalize this degradation in Appendix E, deriving that AvgPool underestimates windows with peaked distributions.

### 3.4.2 Softmax Pool and KL Training

To assign non-uniform weights within fixed windows, MSA2 introduces Softmax Pool (see Appendix G for an alternative K-means clustering design). Within each document, we partition the post-RoPE index keys into non-overlapping windows ${\mathcal{W}}_g$ of $C = 4$ consecutive tokens and score the keys in each window with a shared learnable probe $\hat{\bm{q}}\in \mathbb{R}^{d_I}$ per layer (Figure 8a): $$\begin{equation}

w_j = \mathrm{softmax}_{j\in{\mathcal{W}}_g}\!\left(\frac{\langle \hat{\bm{q}}, {\bm{k}}^I_j \rangle}{\sqrt{d_I}}\right),
\qquad
\bar{\bm{k}}^I_g = \sum_{j\in{\mathcal{W}}_g} w_j {\bm{k}}^I_j.
\end{equation}$$ Letting ${\bm{w}}_g = (w_j)_{j\in{\mathcal{W}}_g}$ denote the pooling weights in ${\mathcal{W}}_g$ and ${\bm{p}}_g = \mathrm{softmax}_{j\in{\mathcal{W}}_g}(s_j)$ the within-window attention distribution, this parameterization interpolates between uniform pooling ($\|\hat{\bm{q}}\|_2 = 0$) and attention-aligned weighting (${\bm{w}}_g \approx {\bm{p}}_g$), where aligning $\hat{\bm{q}}$ with query directions moves ${\bm{w}}_g$ toward ${\bm{p}}_g$ and $\|\hat{\bm{q}}\|_2$ controls the pooling temperature. Only the compressed keys $\bar{\bm{k}}^I_g$ are stored in the persistent index-key cache, reducing storage and scoring compute by $4\times$, and each block is scored via Max-Max reduction over its compressed keys and the $H_I$ index heads (Equation 5).

![](images/94414049d2bcae2f2978adc133d5cf94ada3e72b3142e40aa7087287a2b3b965.webp)

Figure 8: Index-key compression via Softmax Pool and window-level KL training (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>C</mi><mo>=</mo><mn>4</mn></mrow><annotation encoding="application/x-tex">C = 4</annotation></semantics></math>). (a) Within each <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4</mn><annotation encoding="application/x-tex">4</annotation></semantics></math>-token window, AvgPool dilutes salient keys, whereas Softmax Pool uses a probe <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mover><mi mathvariant="bold-italic">𝒒</mi><mo accent="true">̂</mo></mover><annotation encoding="application/x-tex">\hat{\bm{q}}</annotation></semantics></math> to preserve window scores at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>4</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">4\times</annotation></semantics></math> smaller cache. (b) Excluding the local block to prevent leakage, the detached Main Branch teacher pools after softmax to supervise the compressed student via window-level KL.

As shown in Appendix E, weighting by ${\bm{w}}_g = {\bm{p}}_g$ inverts AvgPool’s bias by favoring low-entropy windows over high-entropy background windows; because Max-Max scoring ranks each block by its peak window logit, starting in the ${\bm{w}}_g \approx {\bm{p}}_g$ regime preserves high-attention blocks under Top-$k$ selection before training. Matching ${\bm{p}}_g$ in expectation yields the closed-form initializer $\hat{\bm{q}}= \mathbb{E}[{\bm{q}}^I]$ (Appendix E), computed by averaging calibration index queries across token positions and all $H_I$ heads.

Starting from this initialization, we jointly optimize $\hat{\bm{q}}$ and the Index Branch query/key projections to fit the Main Branch attention map by adapting the KL objective of Section 3.2.2 from tokens to windows (Figure 8b). First, because pooling a $C$-token window inside the local block containing the current query can mix the current token with future tokens, we exclude the local block from the selected set ${\mathcal{S}}$ when computing both the teacher and student distributions. Second, over the remaining windows ${\mathcal{W}}_g \subseteq {\mathcal{S}}$ with compressed logits $\bar s_{h,g} = \langle {\bm{q}}^I_h, \bar{\bm{k}}^I_g \rangle / \sqrt{d_I}$, the Main Branch teacher pools after softmax by summing the group-averaged probabilities $p_{h,j}$ (Equation 9) within each window ${\mathcal{W}}_g$, whereas the compressed Index Branch student pools keys before softmax: $$\begin{equation}

P_{h,g} = \sum_{j\in{\mathcal{W}}_g} p_{h,j},
\qquad
\tilde P_{h,g} = \exp\big(\bar s_{h,g} - \bar L\big),
\end{equation}$$ where $\bar L = \log\!\big(\frac{1}{H_I}\sum_{r=1}^{H_I}\exp(L_r)\big)$ is the shared log-normalizer computed from the per-head window normalizers $L_h = \log \sum_{{\mathcal{W}}_g \subseteq {\mathcal{S}}} \exp(\bar s_{h,g})$. Substituting $P_{h,g}$ and $\tilde P_{h,g}$ into the KL loss of Equation 12 aligns the compressed indexer with the Main Branch at the window level.

### 3.4.3 Empirical Evaluation and Compression Switching

We first evaluate the training-free impact of direct $4\times$ compression on a pretrained checkpoint before compression training (Table 7). Whereas uniform AvgPool severely degrades training-free retrieval accuracy across compression ratios (Table 12 in Appendix G), initializing Softmax Pool from the calibration query mean closely matches the uncompressed baseline across all tasks even without training, providing a strong initialization for compression switching.

| Method       |  CWE  |  FWE  |  MK   |   MQ   |  MV   |  QA1  |  QA2  |   VT   |
|:-------------|:-----:|:-----:|:-----:|:------:|:-----:|:-----:|:-----:|:------:|
| Baseline     | 99.72 | 99.47 | 98.60 | 99.90  | 97.65 | 72.00 | 58.60 | 100.00 |
| Softmax Pool | 99.96 | 98.73 | 99.20 | 100.00 | 96.50 | 73.40 | 59.60 | 100.00 |

Table 7: Training-free $4\times$ compression exact-match accuracy on RULER-24K across 500 examples per task, with Softmax Pool initialized from the calibration query mean.

On our large-scale model, we switch the uncompressed Index Branch to $4\times$ Softmax Pool compression during training, initializing each layer’s shared probe $\hat{\bm{q}}$ from the calibration query mean and continuing training with the window-level KL objective (Section 3.4.2). As shown in Figure 9, relative to the pre-switch trajectory, the switch introduces only a minor transient in the LM loss before it resumes its downward trajectory, while the global gradient norm briefly rises as the Index Branch adapts to the compressed keys and returns to its pre-switch level within ${\sim}160$B training tokens. Across 256K and 512K long-context benchmarks (Figure 10), RULER-256K, RULER-512K, and LongBio-512K \[45\] experience a brief dip immediately after the switch but recover within ${\sim}420$B training tokens to match or slightly exceed their pre-switch levels, while MRCR-512K \[38, 32\] remains stable throughout. We provide further experiments and analysis on the behaviors of the compressed indexer, including edge cases such as single-token retrieval, in Appendix F.

![](images/a8062af8c2ab148e7848282bff3e1e03140eee2e5e7f1f23b7ef2181da260eec.webp)

Figure 9: Training dynamics when switching to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>4</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">4\times</annotation></semantics></math> Softmax Pool compression (vertical dotted line at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0</mn><annotation encoding="application/x-tex">0</annotation></semantics></math> B tokens; pre-switch trajectory shown on the left): (a) LM loss; (b) global gradient norm.

![](images/d9522768d54e58c4ddd38f935168a2e9f0c077a4bc281e5e37d6cead58fe7c04.webp)

Figure 10: Long-context evaluations across 256K and 512K benchmarks when switching to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>4</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">4\times</annotation></semantics></math> Softmax Pool compression (vertical dotted line at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0</mn><annotation encoding="application/x-tex">0</annotation></semantics></math> B tokens; pre-switch baseline shown on the left): (a) RULER-256K average; (b) RULER-512K average; (c) LongBio-512K; (d) MRCR-512K.

# 4 Infrastructure

## 4.1 Hardware-Aware Design Principles

Selecting fewer tokens does not necessarily make sparse attention faster. Sparse attention reduces computation, but low execution efficiency can prevent these savings from translating into actual speedups. Insufficient KV reuse reduces arithmetic intensity, while underutilized MMA tiles and extra computation introduced by padding or masking can diminish the gains from sparsity. In the experiments reported by \[44\], the evaluated NSA implementation runs slower than full attention in some cases despite performing fewer useful operations.

To align with GPU hardware, MSA2 accounts for data reuse, matrix-unit MMA shapes, and the relative costs of MMA and special-function computation in its attention structure. We consider four design choices: GQA group size, head dimension, shared KV representation, and KV block size, in that order.

#### Q/KV head ratio.

In GQA-based sparse attention, query heads at the same position within a group can share the selected KV blocks. Packing these heads along the row dimension of the score matrix enables KV reuse across heads. If the group contains too few heads, padding may be needed along this dimension to satisfy the MMA shape requirements. A larger group improves both KV reuse and MMA tile utilization.

We denote the sequence length by $N$, the numbers of query and KV heads by $H_q$ and $H_{kv}$, and the GQA group size by $G=H_q/H_{kv}$. At each query position, each GQA group selects $k$ KV blocks of $B$ tokens each. The query/key and value dimensions are $d_h$ and $d_v$, respectively. With two FLOPs counted per multiply-accumulate, the two forward matrix multiplications require $$\begin{equation}

\begin{aligned}
F_{\mathrm{MMA}}
&=2H_qNkBd_h+2H_qNkBd_v\\
&=2H_qNkB(d_h+d_v).
\end{aligned}
\end{equation}$$ Reading $Q$ once and writing $O$ once per query position, while reusing the selected KV data within each group, gives the memory traffic $$\begin{equation}
\mathrm{IO}=H_qN(s_Q+s_O)+H_{kv}NkB s_{\mathrm{KV}},
\end{equation}$$ where $s_Q$, $s_O$, and $s_{\mathrm{KV}}$ denote the bytes per query vector, output vector, and selected KV token, respectively, with $s_{\mathrm{KV}}$ accounting for the shared KV representation. If selected KV reads dominate the traffic, the arithmetic intensity becomes $$\begin{equation}

\frac{F_{\mathrm{MMA}}}{\mathrm{IO}}
\approx \frac{2G(d_h+d_v)}{s_{\mathrm{KV}}}.
\end{equation}$$ For fixed dimensions and precision, a larger $G$ allows more matrix computation per KV read. MSA2 adopts $G=128$ to improve KV reuse and satisfy the MMA shape requirements for efficient matrix-unit execution.

#### Head dimension.

The throughput of matrix-units has increased faster than that of non-matrix operations such as exponential evaluation, moving attention bottlenecks toward softmax \[48\]. Lower-precision MMA reduces matrix computation latency further, but exponential throughput does not increase correspondingly. As a result, special-function throughput can limit the end-to-end gains from low-precision inference. Across all query positions and heads, the number of exponential evaluations for the attention scores and the MMA FLOPs per exponential evaluation are $$\begin{equation}

N_{\exp}=H_qNkB,
\qquad
\frac{F_{\mathrm{MMA}}}{N_{\exp}}=2(d_h+d_v).
\end{equation}$$ Increasing the head dimension increases MMA work per attention score without changing the number of exponential evaluations.

On-chip resource requirements in training and inference also constrain the head dimension. During the backward pass, operands, intermediate results, and gradient accumulators must be held concurrently. A larger head dimension increases the size of these buffers and may require smaller compute tiles, reducing data reuse and matrix throughput. Further increases in head dimension can therefore reduce training efficiency.

MSA2 adopts a head dimension of 256 to balance MMA work with exponential evaluation, preserve larger backward tiles, and enable shared KV reuse during inference.

#### Shared-KV.

The backward iteration order determines data reuse and which gradients require reduction across workgroups. In Q-outer / KV-inner iteration, each workgroup handles the GQA group at one query position, reusing $Q$ and $dO$ while iterating over the selected KV blocks and accumulating $dQ$ on chip. Gradients contributed by different queries to the same KV positions must be accumulated globally. In KV-outer / Q-inner iteration, tasks are assigned by logical KV block. Within each block, $K$, $V$, and their gradients are reused and reduced, while contributions from different blocks to the same $dQ$ must be accumulated globally.

Let $T=kB$ be the number of selected KV tokens per query and GQA group. With Q-outer / KV-inner iteration, $Q$ and $dO$ are reused, $dQ$ is accumulated on chip and written once, and global atomic operations accumulate $dK$ and $dV$:

$$\begin{equation}

\begin{aligned}
\mathrm{IO}_{Q\text{-outer}}
={}&\underbrace{2H_qN(2d_h+d_v)}_{\mathrm{read}\ Q,dO+\mathrm{write}\ dQ}+\underbrace{2H_{kv}NT(d_h+d_v)}_{\mathrm{read}\ K,V}+\underbrace{8H_{kv}NT(d_h+d_v)}_{\mathrm{atomic}\ dK,dV}.
\end{aligned}
\end{equation}$$

With KV-outer / Q-inner iteration and one logical KV block per task, $K$, $V$, and their gradients are reused and reduced locally. Each selected block requires another read of the queries and output gradients, and $dQ$ contributions are accumulated across blocks:

$$\begin{equation}

\begin{aligned}
\mathrm{IO}_{KV\text{-outer}}
={}&\underbrace{4H_{kv}N(d_h+d_v)}_{\mathrm{read}\ K,V+\mathrm{write}\ dK,dV}+\underbrace{2H_qN\frac{T}{B}(d_h+d_v)}_{\mathrm{read}\ Q,dO}+\underbrace{8H_qN\frac{T}{B}d_h}_{\mathrm{atomic}\ dQ}.
\end{aligned}
\end{equation}$$

For fixed $G$, the Q-outer traffic above is independent of the logical block size. In KV-outer iteration, however, repeated reads of $Q,dO$ and atomic accumulation of $dQ$ grow as $1/B$. The ratio of inner-loop operand reads is $$\begin{equation}
\frac{\mathrm{IO}_{\mathrm{read}\ Q,dO}^{KV\text{-outer}}}
{\mathrm{IO}_{\mathrm{read}\ K,V}^{Q\text{-outer}}}
=\frac{G}{B}.
\end{equation}$$ For our large GQA group and small logical blocks, Q-outer iteration thus reduces repeated memory traffic. Sparse gather also combines multiple logical blocks into a larger compute tile. Conversely, restricting a compute tile to one small KV block constrains the MMA shape and limits matrix-unit throughput.

Global KV-gradient accumulation is then a major cost of Q-outer iteration. Equation 23 shows that the logical read–modify–write traffic of the FP32 $dK,dV$ atomics is four times the inner-loop read traffic for $K,V$. By sharing the underlying key and value tensor, MSA2 combines their gradient contributions on chip before accumulating them into one `dKVAccm`. The corresponding logical atomic traffic is $$\begin{equation}
\begin{aligned}
\mathrm{IO}_{\mathrm{atomic}}^{\mathrm{separate}}
=8H_{kv}NT(d_h+d_v),\quad
\mathrm{IO}_{\mathrm{atomic}}^{\mathrm{shared}}
=8H_{kv}NTd_h.
\end{aligned}
\end{equation}$$ Shared-KV reduces this traffic to a $d_h/(d_h+d_v)$ fraction of the separate-KV baseline, lowering the cost of global gradient accumulation in Q-outer backward and supporting a schedule that reuses $Q$ and $dO$ across compute tiles larger than one logical KV block.

#### KV block size.

Separating logical selection blocks from compute tiles allows both forward and backward computation to retain larger matrix tiles while using fine-grained selection. MSA2 uses 16-token KV blocks to balance model quality against Top-$k$ cost. While index-key compression reduces the index-key cache and indexer GEMM work, it does not reduce the Top-$k$ candidate count, since Top-$k$ continues to select blocks from the original sequence. With a context of 1M tokens, 16-token blocks give $65{,}536$ candidates whose IDs fit in 16 bits, supporting the compact candidate representation used in Top-$k$. At this context length, smaller blocks would increase the candidate count and selection overhead and require wider block IDs.

## 4.2 Kernels

### 4.2.1 Sparse Attention

The forward and backward kernels both gather selected logical KV blocks into contiguous on-chip compute tiles. Sparse gather thereby separates the granularity of sparse selection from that of matrix computation.

#### Forward.

To hide softmax latency, the forward pipeline overlaps softmax for one KV tile with either the $QK^\top$ computation of a subsequent tile or the $PV$ accumulation of a preceding tile, while scheduling exponential evaluation and output correction separately (Figure 11). The kernel keeps intermediate scores and weights on chip and normalizes the output after processing all selected tiles.

![](images/d09acf7cb28c2d619d99bb7010ad5be1f96043bc3d84d0051fe5b218f0f22093.webp)

Figure 11: MSA2 sparse attention forward pipeline. Softmax overlaps with MMA, with output correction scheduled separately. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>P</mi><annotation encoding="application/x-tex">P</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>U</mi><annotation encoding="application/x-tex">U</annotation></semantics></math> denote the unnormalized weights and output accumulator; <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>α</mi><annotation encoding="application/x-tex">\alpha</annotation></semantics></math> is the softmax scale, and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>m</mi><annotation encoding="application/x-tex">m</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>ℓ</mi><annotation encoding="application/x-tex">\ell</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>r</mi><annotation encoding="application/x-tex">r</annotation></semantics></math> are the row-wise normalization reference, denominator, and rescaling factor.

#### Backward.

The backward kernel uses Q-outer / KV-inner iteration, recomputes attention probabilities from the saved normalization statistics, and accumulates $dQ$ on chip. Before updating the single FP32 accumulator `dKVAccm`, each workgroup merges the key and value gradient contributions on chip.

After allocating operand and pipeline buffers, the remaining shared memory is insufficient to stage KV gradients for bulk-copy reduction. We instead load the combined gradients into registers and perform global atomic add updates. Under the thread-value (TV) mapping, each thread owns gradient components that are strided along the head dimension. The “fake” accumulator layout maps groups of four such components to contiguous, aligned addresses for vectorized atomic updates on four FP32 elements without changing thread ownership. A separate postprocessing kernel loads these four-element FP32 groups and redistributes the gradients through shared memory into adjacent-dimension pairs, enabling contiguous writes in the original layout. Pipelining overlaps MMA, elementwise computation, and atomic accumulation (Figure 12).

![](images/9f1a0a3b9f4ac288e5a9801dc9c9392bcbcd5816a460a5db0c11f1aeba659fe5.webp)

Figure 12: MSA2 sparse attention backward. (a) Backward pipeline. (b) Fake accumulator layout for vectorized atomic updates on four FP32 elements and postprocessing that restores the original layout. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>P</mi><annotation encoding="application/x-tex">P</annotation></semantics></math> denotes normalized probabilities, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>δ</mi><mo>=</mo><mrow><mi mathvariant="normal">rowsum</mi><mo>&#8289;</mo></mrow><mo stretchy="false" form="prefix">(</mo><mi>O</mi><mo>⊙</mo><mi>d</mi><mi>O</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\delta=\operatorname{rowsum}(O\odot dO)</annotation></semantics></math>, and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>C</mi><mi>A</mi></msub><mo>,</mo><msub><mi>C</mi><mi>B</mi></msub></mrow><annotation encoding="application/x-tex">C_A,C_B</annotation></semantics></math> are transposed KV-gradient accumulators.

### 4.2.2 Top-$k$

To accelerate Top-$k$ selection, MSA2 computes selection scores in FP16 and packs each order-preserving 16-bit score code with its 16-bit block ID into a compact 32-bit key. This representation reduces candidate storage and memory traffic while enabling native 32-bit comparisons and subgroup-level reductions to jointly select scores and block IDs.

Selection uses sampling-based threshold filtering before exact selection. We estimate filtering thresholds through sampling, verify them over the full candidate set, and refine them when necessary. This leaves fewer candidates for subsequent exact selection while retaining exact Top-$k$ results with respect to the input scores.

### 4.2.3 Sparse KL Loss

During KL backward, teacher probabilities and student weights are reconstructed using normalization statistics saved from the Main Branch and indexer forward passes \[21\]. When index keys are compressed, both normalizers are computed over the selected blocks excluding the local block containing the query, with the indexer using the shared LSE normalizer and the teacher distribution kept detached.

KL backward is implemented as a single fused kernel organized by query. It traverses the retained blocks, recomputes scores for the Main Branch and indexer, and averages teacher probabilities across the query heads assigned to each index head. Within each four-token compression window, score gradients are reduced and fed straight into the gradient matrix multiplications, while the kernel reads compact index keys directly and writes their gradients in the same compact layout. Fusing probability reconstruction, head and window reductions, and gradient computation keeps intermediate probabilities and score gradients on chip; index-query gradients are accumulated on chip, whereas index-key gradients are combined via global atomic updates, with the pipeline overlapping matrix computation and exponential evaluation.

### 4.2.4 Performance

Figure 13 compares the achieved sparse attention kernel TFLOP/s of QSA \[33\], GLM DSA \[15\], DeepSeek-V4-Pro Compressed Sparse Attention (CSA) \[13\], MSA \[21\], and MSA2, with each method evaluated under its respective model’s head configuration. Throughput is calculated from useful attention FLOPs, including probability recomputation during the backward pass. MSA2 reaches $3.98\times$ and $1.54\times$ the BF16 forward and backward TFLOP/s of MSA, respectively, and $4.48\times$ and $8.00\times$ its FP8 prefill and decoding TFLOP/s. Across all four workloads, MSA2 achieves the highest throughput among the implementations and configurations evaluated.

![](images/dc3d1e49ac790d6c4f1864acda6817e0578e2616d86790c7e5e8dc6dc3cac859.webp)

Figure 13: Relative sparse attention kernel TFLOP/s across BF16 training and FP8 inference workloads for QSA, GLM DSA, DeepSeek-V4-Pro Compressed Sparse Attention (CSA), MSA, and MSA2 (MSA = <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">1\times</annotation></semantics></math>).

## 4.3 Context Parallelism

For MSA2 with only one KV head, context parallelism (CP) is more efficient than KV-replicated tensor parallelism, so we use CP in both pre-training and post-training. Building on MagiAttention \[26\], we design MagiSparse, a CP framework tailored to the indexer–sparse–KL attention pattern; it achieves balanced CP computation without padding tokens and fully overlaps communication via volume reduction and an implementation with low compute-unit usage.

### 4.3.1 Load Balancing

Contiguous sequence sharding can produce uneven workloads across CP ranks under a causal mask, especially for the indexer. Conventional per-document zigzag sharding \[23, 52\] uses $2\times\mathrm{CP}$ equal-sized splits, potentially incurring substantial padding overhead at large CP sizes. We therefore adopt a chunk-based CP dispatcher to shard sequences across CP ranks, including min-heap and topology-aware dispatch algorithms, both of which ensure even per-rank token budgets and balance compute workloads. Under the min-heap dispatch algorithm, chunks are ordered by decreasing causal-mask area and greedily assigned to the least-loaded CP rank with remaining token capacity, while the topology-aware dispatch algorithm keeps short documents within a single node to reduce inter-node communication.

To enable mask indexing within the kernel under the load-balanced mask, we pass an extra per-chunk `fragment_indices` array alongside `cu_seqlen_q` and `cu_seqlen_k`. Each entry identifies the first chunk of the same document in the packed metadata, allowing chunks from that document to reuse a single physical KV prefix, as illustrated in Figure 14. For chunk $b$, the packed-KV left boundary $\ell_b$ and the inclusive document-relative causal right boundary $r_{b,i}$ are $$\begin{equation}
\begin{aligned}
\ell_b
&= \mathtt{cu\_seqlen\_k}
   [\mathtt{fragment\_indices}[b]],
\\
r_{b,i}
&= \mathtt{cu\_seqlen\_k}[b+1]
\\
&\quad -
   \mathtt{cu\_seqlen\_k}
   [\mathtt{fragment\_indices}[b]]
\\
&\quad -
   \bigl(
       \mathtt{cu\_seqlen\_q}[b+1]
       - \mathtt{cu\_seqlen\_q}[b]
   \bigr) + i,
\end{aligned}
\end{equation}$$ where $i$ is the zero-based token index within chunk $b$. Its causally eligible packed-KV token indices $k$ satisfy $\ell_b\leq k\leq\ell_b+r_{b,i}$. This bottom-right alignment preserves causal semantics despite query packing and KV-prefix sharing.

![](images/e3d2bd74ba25d75d38a87e52f46140394be4faf611ed7209cbb1092e1db96acb.webp)

Figure 14: Balanced context-parallel partitioning with shared-prefix KV. (a) CP0 and CP1 each receive 360 query tokens and 45<span>,</span>180 valid causal query–key pairs. (b) CP1 packs four query chunks and locates their shared KV starts via `fragment_indices` (hatching: prefix reused by <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>c</mi><mn>0</mn></msub><annotation encoding="application/x-tex">c_0</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>c</mi><mn>1</mn></msub><annotation encoding="application/x-tex">c_1</annotation></semantics></math>; squares/dots: KV starts and representative causal endpoints).

### 4.3.2 Communication Overlap

Both MSA2 branches—the Index Branch and the Main Branch—contain computation stages that do not depend on remote history, which we exploit to overlap communication (Figure 15). In the forward pass, index-key exchange runs in parallel with the Main Branch projection, and Main Branch KV exchange runs in parallel with indexer scoring and block selection. Once both exchanges complete, the Main Branch immediately proceeds to sparse attention computation. The backward pass likewise exploits the dependencies between the two branches, running history exchanges and gradient reductions in parallel with the backward computation of the other branch.

![](images/0cfa94faaffc65a8734eaac4ebde64ba58028c2d823c2da31a3928c9fc34dde9.webp)

Figure 15: Communication–computation overlap between the Index Branch and Main Branch in MagiSparse: (a) forward pass overlapping index and Main KV exchanges with projections and index scoring; (b) backward pass with core-attention recomputation overlapping KV exchanges and gradient reductions with branch backward computation.

### 4.3.3 Reducing Redundant Communication

As the sequence length grows, the communication volume of KV all-gather and reduce-scatter scales linearly; however, the computation cost of sparse attention remains bounded by Top-$k$ selection and does not grow accordingly. In addition, concurrent EP communication further reduces the bandwidth budget for cross-node CP communication. For MSA2, the conventional all-gather approach cannot be fully overlapped on sequences exceeding 512K tokens. To ensure that CP communication is fully overlapped with computation under 1M sequences, we adopt two schemes to reduce redundant communication.

#### Clipping redundant KV communication by the attention mask.

Using custom `all-to-all-v` cast and reduce communication primitives in the forward and backward passes, we only exchange the KV entries between CP ranks that are actually attended under the variable-length causal mask, instead of all-gathering the full-sequence KV. On 1,000 real 512K packing samples from training, clipping sends $68.7\%$ fewer KV tokens than full-sequence all-gather.

Zero-redundancy KV communication would further require communicating only the union of KV blocks selected by the Top-$k$ indices of the query tokens on each CP rank. In practice, however, such fine-grained filtering yields negligible benefit under 100K sequences as this union already covers more than 95% of the visible KV set (Figure 16). Although it saves an additional 10.9% of the full KV communication volume on top of the variable-length causal-mask clipping under 512K sequences (Figure 17), it requires a complex device-initiated communication kernel to avoid CPU–GPU synchronization in each layer. By contrast, mask-based clipping precomputes its communication metadata during the get-batch stage and shares it across layers, keeping metadata overhead minimal.

![](images/d36d3f91666d4d3b9bfa6b337d1fe0e85d1c5db8f60a375172a6a5ac1beb3f42.webp)

Figure 16: Visible-KV coverage of the per-rank Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> union in short contexts. (a) Causal Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> map on one CP rank (dark: forced sink/local blocks; light: indexer selections). (b) Fraction of visible KV blocks covered vs. chunk end position on 200 24K samples (lines: 68-layer mean; bands: P10–P90 across layers).

![](images/e60e776e4852c1bf9e214b34905ee4ac0e110c5f9e921add6fa8a5b4169e1557.webp)

Figure 17: Per-rank KV communication volume under <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">P</mi></mrow><mo>=</mo><mn>64</mn></mrow><annotation encoding="application/x-tex">\mathrm{CP}=64</annotation></semantics></math> comparing Full KV set, Varlen causal mask, and Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> idx union (mean and P10–P90 over all layers and 1<span>,</span>000 512K packing microbatches). Relative to Full KV set, Varlen causal mask and Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> idx union reduce volume by 68.7% and 79.6%, respectively.

#### Avoiding redundant and imbalanced inter-node KV communication.

When CP spans multiple nodes, the same history segment is typically needed by several GPUs within a destination node. In *2-stage hierarchical* exchange, we coalesce these requests at the node level so that each segment traverses the inter-node network at most once per destination node before being distributed over the intra-node interconnect; symmetrically, backward gradients are reduced within each node before returning across nodes to the owning rank. Even after node-level coalescing, however, outgoing load can remain skewed within a source node: ranks holding early chunks of long documents transmit heavily through their own NICs while sibling NICs holding document tails finish early and sit idle. *3-stage hierarchical* exchange eliminates this bottleneck by first striping outgoing inter-node traffic across the intra-node interconnect so that all NICs within the same scale-up domain transmit almost equal volume concurrently.

Figure 18 quantifies both stages across 1,000 512K packing microbatches ($\mathrm{CP}=64$). On top of clipping, node-level coalescing removes a further $77.2\%$ of total inter-node volume, lowering the per-rank mean from 135.8K to 31.0K KV tokens per layer. On the critical path, whereas direct exchange suffers severe cross-rank skew that pushes the average per-NIC maximum to 266.9K tokens, 2-stage hierarchical exchange cuts this maximum by $80.8\%$ to 51.4K, and 3-stage pre-balancing further reduces it by $23.7\%$ to 39.2K ($85.3\%$ lower than direct) without increasing total inter-node traffic.

![](images/1a3dfc679f54bc221acc208eba4fe2b199de30044fb47208ed28eb883dba2a2c.webp)

Figure 18: Inter-node KV sent by each CP rank for one 512K packing microbatch from training, under direct (orange), 2-stage hierarchical (blue), and 3-stage hierarchical (green) exchange (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0</mn><mtext mathvariant="normal">–</mtext><mn>60</mn></mrow><annotation encoding="application/x-tex">0\text{--}60</annotation></semantics></math>K magnified <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>4</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">4\times</annotation></semantics></math>). Dashed lines mark the per-rank maximums of this microbatch, dotted lines separate the eight nodes of the CP group, and across 1,000 microbatches, the average per-rank maximums are 266.9K, 51.4K, and 39.2K.

#### Reducing communication compute-unit usage.

Unlike expert parallelism (EP), which exchanges small, non-contiguous token slices in MoE, context parallelism (CP) primarily communicates large contiguous token chunks, making intra-node transfers naturally suited to the GPU copy engine. For inter-node communication, we use a host-initiated one-sided communication API to avoid additional compute-unit usage.

# 5 Related Works

Modern language models need to process increasingly long contexts, making the quadratic cost of full attention during training and inference a major bottleneck. Hybrid architectures and sparse attention are two common approaches to improving efficiency. Hybrid models combine linear attention with full or sparse softmax attention, as in Kimi K3 \[20\] and Qwen3.8-Flash-Next \[33\]. Sparse attention restricts each query to part of the context through fixed patterns, such as the sliding windows in Longformer \[5\], or input-dependent token or block selection, as in MoBA \[25\], NSA \[47\], DSA \[11, 15\], and MSA \[21\].

A common sparse-attention design has two components: an indexer that selects relevant tokens or blocks, and a main attention branch that computes attention over the selected context. Beyond reducing main-attention computation, recent work targets indexing computation and the total KV-cache footprint. To reduce indexing computation, QSA in Qwen3.8-Flash-Next compresses indexer keys along the sequence dimension \[33\], while HISA and the hierarchical indexer in LongCat Sparse Attention first filter candidate regions using pooled keys and then score tokens within them \[43, 50\]. For chunked KV-cache compression, \[53\] report retrieval sensitivity to a target’s position within a compression chunk. Other methods reuse indexing results across layers or queries. IndexCache, adopted as IndexShare in GLM-5.2, reuses selected indices across layers \[4, 49\]. PIVOT shares a proxy scan across nearby queries, with either direct index reuse or refinement for each query \[24\]. To reduce cache storage, DeepSeek-V4 (including DeepSeek-V4-Pro) compresses the KV sequence in its Compressed Sparse Attention (CSA) layers and uses shared-KV MQA, where each compressed entry serves as both key and value \[13\]. HySparse2 reduces KV-cache storage through cross-layer KV sharing \[39\]. DeepSeek-V4.1-Flash combines cross-layer KV sharing with shared candidate pools for later indexers, reducing both cache storage and indexing computation \[12\]. MSA2 combines index-key sequence compression with shared-KV MQA to reduce indexing computation and cache storage, with all attention query heads sharing one selected block set for each query within a layer.

Efficient attention also depends on GPU kernel design and the scheduling of computation and data transfers. At the kernel level, FlashAttention reduces memory traffic through tiled computation \[8\], and FlashMoBA provides efficient block-sparse attention kernels \[40\]. At the system level, prefetching offloaded KV entries enables data transfers to overlap with computation during decoding. InfiniGen identifies important KV entries in advance \[22\], HiSparse exploits selections shared across layers \[41\], and SparDA learns a Forecast projection for next-layer block selection \[14\]. Inspired by HiSparse, MSA2 computes the Top-$k$ block indices for a later layer’s sparse attention during the current layer’s execution. The selected KV entries can then be prefetched in parallel with the intervening computation, hiding KV transfer latency (Section 3.3).

# 6 Conclusion

We have presented MSA2, which retains the two-branch paradigm of MSA while co-designing both branches around the hardware constraints of modern GPUs. Specifically, a wide-head shared-KV MQA Main Branch raises matrix-unit arithmetic intensity, enables fine-grained 16-token blocks, and reduces the KV cache footprint by $4\times$. Meanwhile, an exponential-free multi-head Index Branch paired with Softmax Pool eliminates exponentials limited by special-function throughput and cuts indexing overhead by $4\times$. Furthermore, a 2-layer lookahead mechanism moves index scoring and KV loading off the critical path to enable full KV-cache offloading during decoding. Coupled with custom kernels and the MagiSparse context-parallel training framework, MSA2 achieves $4.48\times$ and $8.00\times$ the FP8 prefill and decoding sparse attention TFLOP/s of MSA, and is successfully deployed across all attention layers of MiniMax-M4.

**Outlook.** For future work, fixed-window index-key compression remains sensitive to the exact position of single-token retrieval targets, motivating boundary-robust or content-adaptive compression schemes. Moreover, because lookahead decouples HBM residency from context length, it naturally paves the way for deeper memory hierarchies such as SSD-backed KV storage. Finally, as matrix-unit throughput continues to outpace special-function throughput and memory bandwidth, we expect such hardware-aligned co-design to become increasingly essential for long-context foundation models.

10

Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and LINGMING ZHANG. Is your code generated by chatgpt really correct? rigorous evaluation of large language models for code generation. In A. Oh, T. Naumann, A. Globerson, K. Saenko, M. Hardt, and S. Levine, editors, *Advances in Neural Information Processing Systems*, volume 36, pages 21558–21572. Curran Associates, Inc., 2023.

Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. : Training generalized multi-query transformer models from multi-head checkpoints. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2023.

Anthropic. Opus 4.6 and Sonnet 4.6 model card. <https://www.anthropic.com/news/claude-4-6>, 2025.

Yushi Bai, Qian Dong, Ting Jiang, Xin Lv, Zhengxiao Du, Aohan Zeng, Jie Tang, and Juanzi Li. , 2026.

Iz Beltagy, Matthew E. Peters, and Arman Cohan. : The long-document transformer. , 2020.

William Brandon, Mayank Mishra, Aniruddha Nrusimha, Rameswar Panda, and Jonathan Ragan-Kelley. Reducing transformer key-value cache size with cross-layer attention. In *Advances in Neural Information Processing Systems*, 2024.

Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems, 2021.

Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. : Fast and memory-efficient exact attention with IO-awareness. In *Advances in Neural Information Processing Systems*, 2022.

Tri Dao. : Faster attention with better parallelism and work partitioning. In *International Conference on Learning Representations (ICLR)*, 2024.

DeepSeek-AI. : A strong, economical, and efficient mixture-of-experts language model. , 2024.

DeepSeek-AI, Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue, Bingxuan Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, Chen Dong, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenhao Xu, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Erhang Li, Fangqi Zhou, Fangyun Lin, Fucong Dai, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Hanwei Xu, Hao Li, Haofen Liang, Haoran Wei, Haowei Zhang, Haowen Luo, Haozhe Ji, Honghui Ding, Hongxuan Tang, Huanqi Cao, Huazuo Gao, Hui Qu, Hui Zeng, Jialiang Huang, Jiashi Li, Jiaxin Xu, Jiewen Hu, Jingchang Chen, Jingting Xiang, Jingyang Yuan, Jingyuan Cheng, Jinhua Zhu, Jun Ran, Junguang Jiang, Junjie Qiu, Junlong Li, Junxiao Song, Kai Dong, Kaige Gao, Kang Guan, Kexin Huang, Kexing Zhou, Kezhao Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Wang, Liang Zhao, Liangsheng Yin, Lihua Guo, Lingxiao Luo, Linwang Ma, Litong Wang, Liyue Zhang, M. S. Di, M. Y Xu, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingxu Zhou, Panpan Huang, Peixin Cong, Peiyi Wang, Qiancheng Wang, Qihao Zhu, Qingyang Li, Qinyu Chen, Qiushi Du, Ruiling Xu, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runqiu Yin, Runxin Xu, Ruomeng Shen, Ruoyu Zhang, S. H. Liu, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaofei Cai, Shaoyuan Chen, Shengding Hu, Shengyu Liu, Shiqiang Hu, Shirong Ma, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, Songyang Zhou, Tao Ni, Tao Yun, Tian Pei, Tian Ye, Tianyuan Yue, Wangding Zeng, Wen Liu, Wenfeng Liang, Wenjie Pang, Wenjing Luo, Wenjun Gao, Wentao Zhang, Xi Gao, Xiangwen Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaokang Zhang, Xiaotao Nie, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingkai Yu, Xingyou Li, Xinyu Yang, Xinyuan Li, Xu Chen, Xuecheng Su, Xuehai Pan, Xuheng Lin, Xuwei Fu, Y. Q. Wang, Yang Zhang, Yanhong Xu, Yanru Ma, Yao Li, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Qian, Yi Yu, Yichao Zhang, Yifan Ding, Yifan Shi, Yiliang Xiong, Ying He, Ying Zhou, Yinmin Zhong, Yishi Piao, Yisong Wang, Yixiao Chen, Yixuan Tan, Yixuan Wei, Yiyang Ma, Yiyuan Liu, Yonglun Yang, Yongqiang Guo, Yongtong Wu, Yu Wu, Yuan Cheng, Yuan Ou, Yuanfan Xu, Yuduan Wang, Yue Gong, Yuhan Wu, Yuheng Zou, Yukun Li, Yunfan Xiong, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Z. F. Wu, Z. Z. Ren, Zehua Zhao, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhixian Huang, Zhiyu Wu, Zhuoshu Li, Zhuping Zhang, Zian Xu, Zihao Wang, Zihui Gu, Zijia Zhu, Zilin Li, Zipeng Zhang, Ziwei Xie, Ziyi Gao, Zizheng Pan, Zongqing Yao, Bei Feng, Hui Li, J. L. Cai, Jiaqi Ni, Lei Xu, Meng Li, Ning Tian, R. J. Chen, R. L. Jin, S. S. Li, Shuang Zhou, Tianyu Sun, X. Q. Li, Xiangyue Jin, Xiaojin Shen, Xiaosha Chen, Xinnan Song, Xinyi Zhou, Y. X. Zhu, Yanping Huang, Yaohui Li, Yi Zheng, Yuchen Zhu, Yunxian Ma, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, Dongjie Ji, Jian Liang, Jianzhong Guo, Jin Chen, Leyi Xia, Miaojun Wang, Mingming Li, Peng Zhang, Ruyi Chen, Shangmian Sun, Shaoqing Wu, Shengfeng Ye, T. Wang, W. L. Xiao, Wei An, Xianzu Wang, Xiaowen Sun, Xiaoxiang Wang, Ying Tang, Yukun Zha, Zekai Zhang, Zhe Ju, Zhen Zhang, and Zihua Qu. Deepseek-v3.2: Pushing the frontier of open large language models, 2025.

DeepSeek-AI, Anyi Xu, B. Li, Bangcai Lin, Bing Xue, BingCheng Xian, Bingzheng Xu, Bochao Wu, Bowei Zhang, Boyi Deng, C. C. Yu, Chao Jin, Chaofan Lin, Chen Dong, Chenbing Wang, Chenfan Feng, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chengyuan Zhang, Chenhao Xu, Chenqi Zhao, Chenze Shao, Chuhao Wang, Chuqi Zhang, Damai Dai, Dejian Yang, Deli Chen, Di Huang, Di Wu, Donghao Li, Erhang Li, Eric Fu, F. Zhou, Fangwei Zhou, Fangyun Lin, Fangzhou Yuan, Feiyu Xia, Fucong Dai, Guangbo Hao, Guanglin Li, Guanting Chen, Guoai Cao, Guofan Fan, Guolai Meng, Guowei Li, Haichuan Zhang, Haiyang Ma, Haiyang Shen, Han Li, Han Yu, Han Zhang, Hangyuan Deng, Hanwei Xu, Hanxiang Xu, Hanxun Zhong, Hao Guo, Hao Jiang, Hao Li, Hao Qin, Haodong Wen, Haofen Liang, Haofeng Huang, Haohua Liu, Haoling Zhang, Haoming Luo, Haoran Yang, Haotian Xu, Haotian Yuan, Haoting Huang, Haowen Luo, Haoyang Cai, Haoyu Chen, Haozhe Ji, Hengran Zhang, Hengrui Wang, Hengxu Wu, Honghui Ding, Hongxuan Tang, Huadong Wang, Huanqi Cao, Huazuo Gao, Hui Qu, Hui Zeng, J. Yang, J. H. Jin, J. H. Zhang, J. X. Zou, Jia Yu, Jiahui Zhou, Jiajun Chen, Jialiang Huang, Jialin Zhao, Jiamin Tang, Jian Zhou, Jianan Tong, Jianwen Li, Jiaqi Zhu, Jiarui Wang, Jiasheng Ye, Jiashi Li, Jiaxin Xu, Jiaying Ding, Jibai Lu, Jiewen Hu, Jin Yan, Jincheng Zhai, Jingchang Chen, Jingcheng Hu, Jingli Zhou, Jingsheng Xu, Jingting Xiang, Jingyan Yun, Jingyang Yuan, Jingyuan Cheng, Jinhua Zhu, Jinpeng Wang, Jinyi Chen, Jinyi Hu, Jiping Yu, Jueliang Guo, Junbo Pei, Junbo Sun, Junguang Jiang, Junjie Qiu, Junkang Zhou, Junqi Liu, Junren Li, Junxian Li, Junxiao Song, Junyi Guo, Kai Dong, Kaifeng Chen, Kaige Gao, Kang Guan, Kangdong Yuan, Ke Hong, Ke Xu, Kefan Zhao, Kexin Ji, Kexin Zhang, Kexing Zhou, Kuai Yu, Lan Zhang, Lean Wang, Lecong Zhang, Lei Wang, Letian Gao, Liang Zhao, Liansheng Xu, Lihua Guo, Lingxiao Luo, Lingyue Fu, Litao Deng, Litong Wang, Liyue Zhang, Longhao Chen, Lu Chen, Luotian Huang, Luyao Ma, Luyao Wang, M. S. Di, Max Mei, Menghao Ye, Miao Cui, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingjing Zhang, Mingqi Wei, Mingshu Chen, Mingxing Liu, Mingxu Zhou, Mingyu Xu, Mingyu Yang, Mingze Wang, Muyang Chen, Ni Shentu, Ning Wang, Niufang Ning, Panpan Huang, Peixin Cong, Peiyi Wang, Peiyuan Xin, Pengfei Ren, Pengfei Yan, Pengle Zhang, Qi Kang, Qi Tang, Qiancheng Wang, Qiang Li, Qihao Zhu, Qingyang Li, Qinyu Chen, Qiushi Du, Qizhou Guo, Rongxian Xu, Rui Ding, Rui Hu, Rui Tian, Rui Yu, Ruidong Zhu, Ruifan Xu, Ruihan Yang, Ruihang Xia, Ruijie Lu, Ruilin Geng, Ruipeng Hong, Ruiqi Ge, Ruisong Zhang, Ruize Sun, Ruizhe Pan, Runji Wang, Runqian Chen, Runxin Xu, Ruohong Tian, Ruomeng Shen, Ruoyu Zhang, Ryan X., S. H. Liu, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaofei Cai, Shaoheng Nie, Shaoyuan Chen, Shengding Hu, Shengkai Lin, Shengwen Ran, Shengyu Liu, Shengyuan Jia, Shi Bai, Shi Feng, Shicheng Xu, Shichun Liu, Shiqiang Hu, Shirong Ma, Shiyu Wang, Shiyuan Feng, Shufan Gong, Shuhan Lin, Shuiping Yu, Shunfeng Zhou, Shuo Yang, Shuomeng Wang, Shuting Guo, Shuting Pan, Shuying Yu, Sinuo Cao, Siyi Lin, Sizhe Chen, Songyang Chen, Songyang Zhou, Tao Ni, Tao Yun, Tian Jin, Tian Pei, Tian Ye, Tianle Lin, Tianran Ji, Tianyi Cui, Tianyuan Yue, Tingting Yu, Tongrui Xiong, Wangding Zeng, Wei Liu, Wei Zhang, Weibin Xu, Weihao Zeng, Weilin Zhao, Wen Liu, Wenfeng Liang, Wenjie Pang, Wenjing Luo, Wenjing Yao, Wenjun Gao, Wenkai Shao, Wenkai Yang, Wenli Zhang, Wenlu Wang, Wenlve Huang, Wenqian Yan, Wentao Zhang, Xi Gao, Xiang He, Xiang Li, Xiangli Li, Xiangwen Wang, Xiangying Zhang, Xiankui Wei, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaojian Qu, Xiaokang Chen, Xiaokang Zhang, Xiaotao Nie, Xiaoyao Zou, Xiaoyuan Li, Xicheng Guo, Xieting Chu, Xin Cheng, Xin Liu, Xin Xie, Xinbo Xu, Xingchao Liu, Xingchen Liu, Xingkai Yu, Xingyou Li, Xintong Yao, Xinyang Chen, Xinyong Jiang, Xinyu Yang, Xinyu Yang, Xu Chen, Xuanyu Wang, Xubei Zhong, Xuecheng Su, Xuejie Liu, Xuheng Lin, Xujie Fan, Xuncheng Zhao, Xuwei Fu, Y. C. Yan, Y. H. Jiang, Y. T. Wu, Y. W. M., Y. Z. Wang, Yafei Gao, Yang Yang, Yang Zhang, Yanru Ma, Yanwen Huang, Yao Li, Yao Li, Yao Meng, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yaoyang Ye, Yehang Yin, Yexinrui Wu, Yi Qian, Yi Tao, Yi Yu, Yichao Zhang, Yichen Jiang, Yicheng Wang, Yifan Ding, Yifan Shi, Yifeng Peng, Yifeng Zhai, Yijia Wu, Yiliang Xiong, Yilun Wang, Ying He, Ying Zhou, Yingjia Luo, Yinmin Zhong, Yiping Wang, Yisong Wang, Yixiang Zhang, Yixiao Chen, Yixuan Tan, Yixuan Wei, Yiyang Ma, Yiyao Yang, Yiyuan Liu, Yizai Cai, Yizhen Wei, Yizhi Wang, Yonglun Yang, Yongqi Zhuo, Yongqiang Guo, Yongtong Wu, Yu Wu, Yu Zhang, Yuan Bian, Yuan Cheng, Yuan Ou, Yuan Sun, Yuanfan Xu, Yuanhang Sun, Yuanhao Li, Yuchen Liu, Yuchen Yao, Yudong Han, Yuduan Wang, Yuhan Wu, Yuhao Meng, Yuheng Zou, YuKun Li, Yunchuan Wang, Yunfan Xiao, Yunfan Xiong, Yupeng Chen, Yuqian Cao, Yuqian Wang, Yuqing Chen, Yushun Zhang, Yutong Lin, Yuwei Xiao, Yuxian Gu, Yuxiang Chen, Yuxiang Huang, Yuxiang Luo, Yuxiang You, Yuxin Chen, Yuxin Xiang, Yuxuan Liu, Yuxuan Zhou, Yuyang Zhou, Yuzhe Guo, Yuzhen Huang, Yuzhuo Bai, Z. Y. Z., Zanlin Ni, Zehao Wang, Zehua Zhao, Zehui Ren, Zejun Zhao, Zhangli Sha, Zhanying Wang, Zhaochen Zhang, Zhaoshuai Du, Zhe Fu, Zhean Xu, Zhenda Xie, Zheng Liu, Zhengyan Zhang, Zhenhua Dong, Zhewen Hao, Zhibang Wang, Zhibin Gou, Zhicheng Ma, Zhihao Li, Zhihong Shao, Zhihuan Huang, Zhijie Li, Zhirui Lu, Zhixian Huang, Zhixuan Chen, Zhixuan Chen, Zhixuan Pan, Zhiyu Wu, Zhizhou Ren, Zhu He, Zhuoshu Li, Zhuping Zhang, Zian Xu, Zihao Wang, Zihui Gu, Zijia Zhu, Zili Zhang, Zilin Li, Zilong Hou, Zilong Lyu, Ziqiao Wang, Ziwei Xie, Ziya Zhang, Ziyi Gao, Zizheng Pan, Zonglin Li, Zongqing Yao, Zui Chen, Zuofan Wu, Chenchen Ling, Chengyu Hou, Chong Chen, D. Li, Di Qi, Dongjie Ji, Fang Wei, Fanyi Xia, Fei Xie, Feiyi Tan, Hailong Guo, Haiyan Zhai, Hui Zhou, Huihui Tan, Huijie Li, Jia Luo, Jia Song, Jialu Cai, Jian Liang, Jiangting Zhou, Jiaqi Gao, Jiayi Shao, Jie Chen, Jieyu Yang, Jin Chen, Jingde Zhang, Jingzi Zhou, Jinqian Wang, Jinyang Liu, JinZhao Sun, Junhua Ling, Junmin Zheng, Kaicheng Yang, Ke Xu, Le Su, Leyi Xia, Liangfeng Ding, Lin Zhuo, Linwang Ma, Linyan Zhu, Liyu Cai, Luqi Yao, M. K. Zhang, Meng Li, Miao Lin, Miaojun Wang, Min Zhang, Mingming Li, Mingming Wang, Mingze Yin, Minmin Han, Nan Cao, Ning Wang, Ningxin Ma, Panpan Wang, Peihan Lin, Peng Sun, Peng Zhang, Qian Ying, Qiang Xiang, Qiao Wang, Qingmiao Mao, Qiwei Jiang, Rongli Jin, Ruyi Chen, Sha Tao, Shangmian Sun, Shaoqing Wu, Shichao Zou, Si Lei, Tianyang Zhang, Tianyu Sun, Tingting Yin, W. L. Xiao, Wei An, Wei Li, Wei Wang, Weiwei Lin, Wenqing Hou, X. Lin, Xiangfei Meng, Xianzhu Huang, Xiao Peng, Xiaoqian Li, Xiaoting Zhang, Xiaowen Sun, Xiaoxiang Wang, Xiaoyu Ye, Xinrou Zhang, Xinyu Zhang, Xue Cao, Xueyin Chen, Yanan Zhou, Yanhong Xu, Yao Xia, Yao Xu, Yi Shao, Yihong Zhang, Yiling Ma, Ying Tang, Yining Lou, Yiru Chen, Yishi Piao, Yixuan Chen, Yong Xiong, Yuchen Xuan, Yuehan Yang, Yuer Xu, Yukun Zha, Yunxian Ma, Yuping Lin, Yuting Yan, Yutong Xie, Yuwen Sheng, Yuxuan Zhu, Zekai Zhang, Zhe Ju, Zhenzhen Lin, Zheren Gao, Zheyang Sun, Zhigang Yan, Zhongyu Wu, Zi Wang, Zihua Qu, Ziling Yan, and Ziyi Wan. , 2026.

## References

[1] DeepSeek-AI. : Towards highly efficient million-token context intelligence, 2026. Technical report (preview).

[2] Yaosheng Fu, Guangxuan Xiao, Xin Dong, Song Han, and Oreste Villa. Sparda: Sparse decoupled attention for efficient long-context LLM inference. , abs/2606.04511, 2026.

[3] GLM-5-Team, Aohan Zeng, Xin Lv, Zhenyu Hou, Zhengxiao Du, Qinkai Zheng, Bin Chen, Da Yin, Chendi Ge, Chenghua Huang, Chengxing Xie, Chenzheng Zhu, Congfeng Yin, Cunxiang Wang, Gengzheng Pan, Hao Zeng, Haoke Zhang, Haoran Wang, Huilong Chen, Jiajie Zhang, Jian Jiao, Jiaqi Guo, Jingsen Wang, Jingzhao Du, Jinzhu Wu, Kedong Wang, Lei Li, Lin Fan, Lucen Zhong, Mingdao Liu, Mingming Zhao, Pengfan Du, Qian Dong, Rui Lu, Shuang-Li, Shulin Cao, Song Liu, Ting Jiang, Xiaodong Chen, Xiaohan Zhang, Xuancheng Huang, Xuezhen Dong, Yabo Xu, Yao Wei, Yifan An, Yilin Niu, Yitong Zhu, Yuanhao Wen, Yukuo Cen, Yushi Bai, Zhongpei Qiao, Zihan Wang, Zikang Wang, Zilin Zhu, Ziqiang Liu, Zixuan Li, Bojie Wang, Bosi Wen, Can Huang, Changpeng Cai, Chao Yu, Chen Li, Chengwei Hu, Chenhui Zhang, Dan Zhang, Daoyan Lin, Dayong Yang, Di Wang, Ding Ai, Erle Zhu, Fangzhou Yi, Feiyu Chen, Guohong Wen, Hailong Sun, Haisha Zhao, Haiyi Hu, Hanchen Zhang, Hanrui Liu, Hanyu Zhang, Hao Peng, Hao Tai, Haobo Zhang, He Liu, Hongwei Wang, Hongxi Yan, Hongyu Ge, Huan Liu, Huanpeng Chu, Jia’ni Zhao, Jiachen Wang, Jiajing Zhao, Jiamin Ren, Jiapeng Wang, Jiaxin Zhang, Jiayi Gui, Jiayue Zhao, Jijie Li, Jing An, Jing Li, Jingwei Yuan, Jinhua Du, Jinxin Liu, Junkai Zhi, Junwen Duan, Kaiyue Zhou, Kangjian Wei, Ke Wang, Keyun Luo, Laiqiang Zhang, Leigang Sha, Liang Xu, Lindong Wu, Lintao Ding, Lu Chen, Minghao Li, Nianyi Lin, Pan Ta, Qiang Zou, Rongjun Song, Ruiqi Yang, Shangqing Tu, Shangtong Yang, Shaoxiang Wu, Shengyan Zhang, Shijie Li, Shuang Li, Shuyi Fan, Wei Qin, Wei Tian, Weining Zhang, Wenbo Yu, Wenjie Liang, Xiang Kuang, Xiangmeng Cheng, Xiangyang Li, Xiaoquan Yan, Xiaowei Hu, Xiaoying Ling, Xing Fan, Xingye Xia, Xinyuan Zhang, Xinze Zhang, Xirui Pan, Xu Zou, Xunkai Zhang, Yadi Liu, Yandong Wu, Yanfu Li, Yidong Wang, Yifan Zhu, Yijun Tan, Yilin Zhou, Yiming Pan, Ying Zhang, Yinpei Su, Yipeng Geng, Yong Yan, Yonglin Tan, Yuean Bi, Yuhan Shen, Yuhao Yang, Yujiang Li, Yunan Liu, Yunqing Wang, Yuntao Li, Yurong Wu, Yutao Zhang, Yuxi Duan, Yuxuan Zhang, Zezhen Liu, Zhengtao Jiang, Zhenhe Yan, Zheyu Zhang, Zhixiang Wei, Zhuo Chen, Zhuoer Feng, Zijun Yao, Ziwei Chai, Ziyuan Wang, Zuzhou Zhang, Bin Xu, Minlie Huang, Hongning Wang, Juanzi Li, Yuxiao Dong, and Jie Tang. , 2026.

[4] Google DeepMind. 3.1 pro. <https://deepmind.google/technologies/gemini/>, 2025.

[5] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *International Conference on Learning Representations*, 2021.

[6] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, and Boris Ginsburg. : What’s the real context size of your long-context language models? In *First Conference on Language Modeling*, 2024.

[7] Carlos E. Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik R. Narasimhan. : Can language models resolve real-world GitHub issues? In *International Conference on Learning Representations (ICLR)*, 2024.

[8] Kimi Team, Tongtong Bai, Yifan Bai, Yiping Bao, M. C., Jianfeng Cai, Xinyuan Cai, Peizhou Cao, Yuxuan Cao, Ziwei Chai, Y. Charles, H. S. Che, Guanduo Chen, Guangyu Chen, Guanzheng Chen, Huarong Chen, Jia Chen, Jianlong Chen, Jun Chen, Kexin Chen, Peng Chen, Ruijue Chen, Wentao Chen, Xin Chen, Yang Chen, Yanru Chen, Yifei Chen, Yingjiang Chen, Yuankun Chen, Yujie Chen, Yutian Chen, Zhirong Chen, Dazhi Cheng, Yean Cheng, Jialei Cui, Jingbing Cui, Anqi Dai, Jiaqi Deng, Hao Ding, Rui Ding, Shaofeng Ding, Mengfan Dong, Mengnan Dong, Yuhao Dong, Yuxin Dong, Angang Du, Chenzhuang Du, Dikang Du, Jusen Du, Yulun Du, Yu Fan, Jing Feng, Qiulin Feng, Yichen Feng, Kelin Fu, Qiang Fu, Fuxuan Gao, Hongcheng Gao, Jingyue Gao, Tong Gao, Weijia Gao, Shangyi Geng, Jie Gong, Linhu Gong, Shengao Gong, Xiaochen Gong, Qizheng Gu, Yicheng Gu, Shuhao Guan, Haiqing Guo, Shiqi Guo, Xiang Guo, Zhengyan Guo, Beixi Hao, Wenxin Hao, Xiaoru Hao, Dailan He, Haotian He, Lehan He, Qi He, Weiran He, Xinran He, Xinyi He, Yibo He, Yunjia He, Chao Hong, Tiange Hong, Hao Hu, Jiaxi Hu, Ruikun Hu, Weiming Hu, Yangyang Hu, Zhenxing Hu, Liang Hua, Jinbin Huang, Ke Huang, Ruiyuan Huang, Siying Huang, Weixiao Huang, Yan Huang, Zhengjie Huang, Zhiqi Huang, Yulong Hui, Chaobo Jia, Yutong Jiang, Zhejun Jiang, Zuoyou Jiang, Wenyi Jin, Xinyi Jin, Yu Jing, Huanjun Kong, Guokun Lai, Aidi Li, Cheng Li, Chengyuan Li, Cong Li, Fang Li, Guanyu Li, Haoyang Li, Jia Li, Junxiong Li, Lei Li, Letian Li, Lincan Li, Weihong Li, Wentao Li, Xintong Li, Yang Li, Yishen Li, Yiwei Li, Yuxiao Li, Zhaowei Li, Zhaoxi Li, Zheming Li, Zhengxiao Li, Zhiyuan Li, Jiawei Lin, Xiaohan Lin, Yibo Lin, Zichao Lin, Ziyan Lin, Bill Liu, Boxiao Liu, Chuan Liu, Liang Liu, Shaowei Liu, Shudong Liu, Shuran Liu, Tianwei Liu, Weizhou Liu, Yangyang Liu, Yanming Liu, Yibo Liu, Yipeng Liu, Zhengying Liu, Zhiheng Liu, Enzhe Lu, Haoyu Lu, Linqiang Lu, Tingzhan Lu, Zhiyuan Lu, Aotian Luo, G. Luo, Junyu Luo, Yifan Luo, B. Lyu, Wenzhou Lyu, Shaoguang Mao, Yuan Mei, Xin Men, Minqing Ni, Yixuan Niu, Siyuan Pan, Shujun Peng, Zhangyang Qi, Ruoyu Qin, ZeChao Qin, Zeyu Qin, Haiquan Qiu, Jianxin Qiu, Jiezhong Qiu, Bowen Qu, Yuhao Qu, Zeyu Shang, Youbo Shao, Han Shen, Jincheng Shi, Juanfeng Shi, Lidong Shi, Shengyuan Shi, Wingchun Siu, Pengwei Song, Xiaoxi Song, Jianlin Su, Yunfeng Su, Zhaochen Su, Lin Sui, Jingsong Sun, Junyao Sun, Shaoning Sun, Shuzhe Sun, Tongyu Sun, Yujun Sun, Yunpeng Tai, Chuning Tang, Heyi Tang, Sirui Tang, Zecheng Tang, Chaoran Tian, Rongpeng Tian, Yu Tian, Wei Tu, Chensi Wang, Chuang Wang, Chunjie Wang, Dinglu Wang, Feng Wang, Hailong Wang, Haiming Wang, Hao Wang, Hao Wang, Huaqing Wang, Hui Wang, Jiayi Wang, Jinglong Wang, Jinhong Wang, Jiuzheng Wang, Linian Wang, Shaobo Wang, Shenzhi Wang, Shuyi Wang, Si Wang, Siyuan Wang, Tianfu Wang, Wenjue Wang, Xingran Wang, Xinmei Wang, Xinyuan Wang, Xusheng Wang, Yalin Wang, Yangkun Wang, Yao Wang, Yaoyu Wang, Yejie Wang, Yiqin Wang, Yucheng Wang, Yuzhi Wang, Zhaoji Wang, Zhaowei Wang, Zhengtao Wang, Zhenhao Wang, Zhongsheng Wang, Zifan Wang, Chu Wei, Ming Wei, Shouxin Wei, Zichen Wen, Fan Wu, Haoning Wu, Rucong Wu, Wenhao Wu, Xiaoxue Wu, Yingcong Wu, Yongqi Wu, Yuxin Wu, Zijian Wu, Xinglang Xian, Chenxuan Xiang, Yuye Xiang, Bocheng Xiao, Chenjun Xiao, Xin Xiao, Jin Xie, Xiaotong Xie, Yifeng Xie, Zhe Xie, Bowei Xing, Yiming Xiong, Baosheng Xu, Boyu Xu, Jiale Xu, Jianfan Xu, Jing Xu, Jinjing Xu, L. H. Xu, Qingtao Xu, Shuyao Xu, Suting Xu, Tiantian Xu, Tianxiang Xu, Weixin Xu, Xinran Xu, Yangchuan Xu, Ye Xu, Yueni Xu, Ziyao Xu, Haonan Xue, Junjie Yan, Yaoyao Yan, Fan Yang, Guangyao Yang, Hao Yang, Junwei Yang, Ruoyu Yang, Wenjie Yang, Xiaofei Yang, Xinyu Yang, Yi Yang, Yiling Yang, Ying Yang, Yuchen Yang, Zhen Yang, Zhilin Yang, Zian Yang, Zuhao Yang, Haotian Yao, Dan Ye, Haoran Ye, Wenjie Ye, Zhanbo Ye, Bohong Yin, Haoxiang Yin, Xietong Yin, Chengzhen Yu, Haozhen Yu, Longhui Yu, Shengnan Yu, Shuying Yu, Tianxiang Yu, Enming Yuan, Mengjie Yuan, Tongtian Yue, Wei Yue, Yang Yue, Dunyuan Zha, Haobing Zhan, B. H. Zhang, Dehao Zhang, Fei Zhang, Hao Zhang, Haoyuan Zhang, Huanyu Zhang, Jiapei Zhang, Jiaxuan Zhang, Jin Zhang, Kaiyi Zhang, Miaozhen Zhang, Puqi Zhang, Qinglei Zhang, Rong Zhang, Rui Zhang, Shaoshuai Zhang, Shiyi Zhang, Xiaobin Zhang, Xiaoyun Zhang, Y. Zhang, Yangkun Zhang, Ye Zhang, Yichi Zhang, Yikun Zhang, Yizhi Zhang, Yongting Zhang, Yu Zhang, Yutao Zhang, Yutong Zhang, Zheng Zhang, Zijing Zhang, Bin Zhao, Chenguang Zhao, Feifan Zhao, Jinglun Zhao, Jinxiang Zhao, Shuai Zhao, Wenshuo Zhao, Xiangyu Zhao, Xuanle Zhao, Yikai Zhao, Zijia Zhao, Haozhi Zheng, Huabin Zheng, Ruihan Zheng, Shaojie Zheng, Tengyang Zheng, Haofeng Zhong, Lei Zhong, Longguang Zhong, M. Zhou, Qiankang Zhou, Runjie Zhou, Ruozhang Zhou, Xinyu Zhou, Yiqiao Zhou, Zaida Zhou, Jinguo Zhu, Liya Zhu, Xinhao Zhu, Yangjunfeng Zhu, Yuxuan Zhu, Zhen Zhu, Chen Zhuang, Weiyu Zhuang, and Xinxing Zu. , 2026.

[9] Xunhao Lai, Weiqi Xu, Yufeng Yang, Qiaorui Chen, Yang Xu, Lunbin Zeng, Xiaolong Li, Haohai Sun, Haichao Zhu, Vito Zhang, and Pengyu Zhao. . , 2026.

[10] Wonbeom Lee, Jungi Lee, Junghwan Seo, and Jaewoong Sim. : Efficient generative inference of large language models with dynamic KV cache management. In *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)*, pages 155–172, Santa Clara, CA, July 2024. USENIX Association.

[11] Hao Liu, Matei Zaharia, and Pieter Abbeel. with blockwise transformers for near-infinite context. In *International Conference on Learning Representations (ICLR)*, 2024.

[12] Hong Liu, Yuan Cheng, Lin Niu, Yi Su, Yufei Xue, Anmin Liu, Guanghua Yu, and Jianchen Zhu. , 2026.

[13] Enzhe Lu, Zhejun Jiang, Jingyuan Liu, Yulun Du, Tao Jiang, Chao Hong, Shaowei Liu, Weiran He, Enming Yuan, Yuzhi Wang, Zhiqi Huang, Huan Yuan, Suting Xu, Xinran Xu, Guokun Lai, Yanru Chen, Huabin Zheng, Junjie Yan, Jianlin Su, Yuxin Wu, Neo Y. Zhang, Zhilin Yang, Xinyu Zhou, Mingxing Zhang, and Jiezhong Qiu. Moba: Mixture of block attention for long-context llms, 2025.

[14] Zewei Tao and Yunpeng Huang. Magiattention: A distributed attention towards linear scalability for ultra-long context, heterogeneous mask training. <https://github.com/SandAI-org/MagiAttention/>, 2025. SandAI.

[15] MiniMax. . <https://huggingface.co/MiniMaxAI/MiniMax-M3>, 2026.

[16] MiniMax. . <https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash>, 2026.

[17] MiniMax. . <https://github.com/MiniMax-AI/MiniMax-M4>, 2026.

[18] Moonshot AI. : Open agentic foundation model. <https://moonshotai.github.io/Kimi-K2/>, 2026.

[19] OpenAI. Introducing GPT-5. <https://openai.com/gpt-5/>, 2025.

[20] OpenAI. : Long context multiple needle in a haystack benchmark. <https://huggingface.co/datasets/openai/mrcr>, 2025.

[21] Zihan Qiu, Zekun Wang, Xiao Li, Yanpeng Li, Yang Xu, Yixuan Wang, Huaqing Zhang, Rui Men, Bochao Mao, Chengruidong Zhang, Fan Zhou, Hao Luo, Haofeng Huang, Haoran Lian, Haoyan Huang, Hongqing Chen, Jianwei Zhang, Jing Xu, Junjie Wang, Langshi Chen, Liangyu Wang, Linlang Jiang, Man Yuan, Minmin Sun, Peng Jin, Siqi Zhang, Siyu Wang, Xingzhang Ren, Yakai Wang, Yi Zhang, Yiming Dong, Yizhong Cao, Yubo Ma, Yunfei Mao, Bo Zheng, and Dayiheng Liu. , 2026.

[22] Noam Shazeer. Fast transformer decoding: One write-head is all you need. , 2019.

[23] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. : Enhanced transformer with rotary position embedding. , 568:127063, 2024.

[24] Jianlin Su. Transformer upgrade path: 19. rotary position embedding of the second kind. <https://spaces.ac.cn/archives/10862>, April 2025. Scientific Spaces (Blog post, in Chinese).

[25] Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V. Le, Ed H. Chi, Denny Zhou, and Jason Wei. Challenging big-bench tasks and whether chain-of-thought can solve them, 2022.

[26] Kiran Vodrahalli, Santiago Ontañón, Nilesh Tripuraneni, Kelvin Xu, Sanil Jain, Rakesh Shivanna, Jeffrey Hui, Nishanth Dikkala, Mehran Kazemi, Bahare Fatemi, Rohan Anil, Ethan Dyer, Siamak Shakeri, Roopali Vij, Harsh Mehta, Vinay Ramasesh, Quoc Le, Ed Chi, Yifeng Lu, Orhan Firat, Angeliki Lazaridou, Jean-Baptiste Lespiau, Nithya Attaluri, and Kate Olszewska. Michelangelo: Long context evaluations beyond haystacks via latent structure queries. , 2024.

[27] Jianyu Wei, Yizhao Gao, Qihao Zhang, Shimao Chen, Zhengju Tang, Yu Cheng, Shengjie Zhou, Zihan Jiang, Yifan Song, Hailin Zhang, Liang Zhao, Bo Yang, Gang Wang, Shijie Cao, and Fuli Luo. , 2026.

[28] Guangxuan Xiao, Junxian Guo, Kasra Mazaheri, and Song Han. Optimizing mixture of block attention. , 2025.

[29] Zhiqiang Xie, Zhangheng Huang, Tingwei Huang, Ziyi Xu, Ruiyang Ma, and Christos Kozyrakis. , 2026.

[30] Frank F. Xu, Yufan Song, Boxuan Li, Yuxuan Tang, Kritanjali Jain, Mengxue Bao, Zora Z. Wang, Xuhui Zhou, Zhitong Guo, Murong Cao, et al. : Benchmarking LLM agents on consequential real world tasks. , 2024.

[31] Yufei Xu, Fanxu Meng, Fan Jiang, Yuxuan Wang, Ruijie Zhou, Zhaohui Wang, Jiexi Wu, Zhixin Pan, Xiaojuan Tang, Wenjie Pei, Tongxuan Liu, Di Yin, Xing Sun, and Muhan Zhang. , 2026.

[32] Ran Yan, Youhe Jiang, and Binhang Yuan. Flash sparse attention: More efficient natively trainable sparse attention. , 2025.

[33] Yijun Yang, Zeyu Huang, Wenhao Zhu, Zihan Qiu, Fei Yuan, Jeff Z. Pan, and Ivan Titov. A controllable examination for long-context language models. In *Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track*, 2025.

[34] Howard Yen, Tianyu Gao, Minmin Hou, Ke Ding, Daniel Fleischer, Peter Izsak, Moshe Wasserblat, and Danqi Chen. : How to evaluate long-context models effectively and thoroughly. In *The Thirteenth International Conference on Learning Representations*, 2025.

[35] Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, Zhenda Xie, Y. X. Wei, Lean Wang, Zhiping Xiao, Yuqing Wang, Chong Ruan, Ming Zhang, Wenfeng Liang, and Wangding Zeng. Native sparse attention: Hardware-aligned and natively trainable sparse attention. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL)*, 2025. arXiv:2502.11089.

[36] Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, and Tri Dao. : Algorithm and kernel pipelining co-design for asymmetric hardware scaling. , 2026.

[37] Z.ai. . Official GitHub project documentation, 2026. IndexShare architecture description. Accessed October 26, 2026.

[38] Wen Zan, Jiaqi Zhang, Jianchao Tan, Hong Liu, Cunguang Wang, Xiang Li, Duyue Ma, Guanyu Wu, Yifan Lu, Fengcun Li, Yerui Sun, Peng Pei, Yuchen Xie, and Xunliang Cai. , 2026.

[39] Zhipu AI. : Open foundation models from Zhipu AI. <https://github.com/THUDM/GLM-5>, 2026.

[40] Zilin Zhu. ring-flash-attention: Ring attention implementation with FlashAttention. <https://github.com/zhuzilin/ring-flash-attention>, 2024.

[41] Xingyu Zhu, Pu Yi, Ziheng Cheng, Ang Lv, Jing Liu, Lexing Ying, Yiyuan Ma, and Xin Dong. , 2026.

[42] Terry Yue Zhuo, Vu Minh Chien, Jenny Chim, Han Hu, Wenhao Yu, Ratnadira Widyasari, Imam Nur Bani Yusuf, Haolan Zhan, Junda He, Indraneil Paul, Simon Brunner, Chen GONG, James Hoang, Armel Randy Zebaze, Xiaoheng Hong, Wen-Ding Li, Jean Kaddour, Ming Xu, Zhihan Zhang, Prateek Yadav, Naman Jain, Alex Gu, Zhoujun Cheng, Jiawei Liu, Qian Liu, Zijian Wang, David Lo, Binyuan Hui, Niklas Muennighoff, Daniel Fried, Xiaoning Du, Harm de Vries, and Leandro Von Werra. Bigcodebench: Benchmarking code generation with diverse function calls and complex instructions. In *The Thirteenth International Conference on Learning Representations*, 2025.

# A Determining the KV Budget

We derive the per-token KV budget of the Main Branch (Section 3.1.1) from prefix-cache hit dynamics in online serving rather than from on-device HBM capacity. Consider prefill–decode disaggregated serving on an $N$-card cluster with a shared prefix KV cache held in host memory and SSDs, where each card contributes $M_{\mathrm{card}}$ bytes of cache storage and each token occupies $s_{\mathrm{tok}}$ KV bytes across all layers. Under a fixed cluster storage budget $N M_{\mathrm{card}}$, the cache holds $K = N M_{\mathrm{card}}/s_{\mathrm{tok}}$ tokens, so halving the per-token KV size doubles the cached token capacity. For a given serving workload, the token-weighted prefix-cache hit rate $h(K)$ traces an S-shaped curve as $K$ grows (Figure 19). When $K$ is small, cached prefixes are evicted before typical multi-turn and agentic reuse can occur, keeping $h(K)$ low. As $K$ expands to retain these active prefixes, adding capacity converts a large share of misses into hits and drives a steep rise in $h(K)$. Beyond this range, $h(K)$ saturates at a ceiling $h_\infty < 1$ set by cold misses—tokens seen for the first time and prefixes that are never reused—which no amount of storage can eliminate.

A smaller per-token cache is therefore not always better. In the steep, capacity-bound regime, compressing cached representations raises the hit rate substantially and eliminates recomputed prefill tokens. Past the knee of the curve—which marks the sweet spot $K^{*}$—$h(K)$ is already close to $h_\infty$: compressing further yields minimal hit-rate gains while removing attention capacity and putting model quality at risk. Reaching at least $K^{*}$ cached tokens under the storage budget $N M_{\mathrm{card}}$ caps the whole-model footprint at $s_{\max} = N M_{\mathrm{card}}/K^{*}$ bytes per token; dividing $s_{\max}$ by the number of layers directly sets the per-token, per-layer KV cache budget across the Main and Index Branches. We meet this per-layer budget through the design of MSA2, placing its operating point at $K^{*}$.

![](images/2f6933132e09f68759d93ce7c9c17322eef72371c20ad37e09ec2c3288e43286.webp)

Figure 19: Schematic of the prefix-cache hit rate <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>h</mi><annotation encoding="application/x-tex">h</annotation></semantics></math> versus the number of cached tokens <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>K</mi><annotation encoding="application/x-tex">K</annotation></semantics></math>. On the capacity-bound side, increasing <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>K</mi><annotation encoding="application/x-tex">K</annotation></semantics></math> raises <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>h</mi><annotation encoding="application/x-tex">h</annotation></semantics></math> sharply; on the diminishing-returns side, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>h</mi><annotation encoding="application/x-tex">h</annotation></semantics></math> saturates at the cold-miss ceiling <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>h</mi><mi>∞</mi></msub><annotation encoding="application/x-tex">h_\infty</annotation></semantics></math> and further KV compression adds few hits while putting model quality at risk.

A high hit rate also puts pressure on data transfer, because moving cached KV for every hit token from the cache pool to a prefill card can still bottleneck on bandwidth. Therefore, we also check the per-GPU read bandwidth. With cluster input-token rate $\lambda_{\text{in}}$ and per-card prefill throughput $\mu_p$, prefill recomputes only the $(1-h)\lambda_{\text{in}}$ missed tokens across $N_p = (1-h)\lambda_{\text{in}}/\mu_p$ prefill cards, requiring each prefill card to load $$\begin{equation}

b_p = \frac{h \lambda_{\text{in}} s_{\mathrm{tok}}}{N_p} = \frac{h}{1-h}\, \mu_p s_{\mathrm{tok}} \le B_{\mathrm{io}},
\end{equation}$$ where $B_{\mathrm{io}}$ is the effective per-card network or SSD read bandwidth. This per-card demand is independent of cluster size but grows sharply as $h$ approaches one, so this bound must hold at the sweet spot $h(K^{*})$ itself. At any given hit rate, $b_p$ scales linearly with $s_{\mathrm{tok}}$, meaning that shrinking $s_{\mathrm{tok}}$ to reach $K^{*}$ helps offset the larger $h/(1-h)$ factor at $h(K^{*})$. Under the MSA2 budget, $b_p$ remains well within the per-card bandwidth limit.

# B Analysis for Shared-KV

## B.1 Query–Output Alignment under Shared-KV

Before settling on the head-dimension hypothesis of Section 3.1.2, we considered a different explanation for the loss gap of shared KV at $d_h=128$: an inductive bias that aligns the attention output with the query. This appendix describes the bias, the ablations that tested it, and why we rejected it as the cause of the gap.

#### The bias.

Consider one query ${\bm{q}}$ and shared vectors ${\bm{c}}_1,\dots,{\bm{c}}_n$, used both as keys and as values. With $s_j=\langle{\bm{q}},{\bm{c}}_j\rangle/\sqrt{d_h}$ and $p_j=\mathrm{softmax}_j(s_j)$, the output ${\bm{o}}=\sum_jp_j{\bm{c}}_j$ satisfies $$\begin{equation}
  {\bm{o}}=\sqrt{d_h}\,\nabla_{{\bm{q}}}\,\phi({\bm{q}}),\qquad \phi({\bm{q}})=\log\sum_j e^{s_j},\qquad
  \frac{\partial{\bm{o}}}{\partial{\bm{q}}}=\frac{1}{\sqrt{d_h}}\mathrm{Cov}_p({\bm{c}}).
\end{equation}$$ The map ${\bm{q}}\mapsto{\bm{o}}$ is thus the gradient of a convex function: it is monotone, $\langle{\bm{o}}({\bm{q}}_1)-{\bm{o}}({\bm{q}}_2),{\bm{q}}_1-{\bm{q}}_2\rangle\ge0$, and its Jacobian is symmetric positive semidefinite. With separate keys and values, the Jacobian is $\big(\sum_jp_j{\bm{v}}_j{\bm{k}}_j^\top-\bar{{\bm{v}}}\bar{{\bm{k}}}^\top\big)/\sqrt{d_h}$, which in general is neither symmetric nor semidefinite. Moreover, the component of the output along the query is the softmax-tilted mean of the scores, $$\begin{equation}
  \frac{\langle{\bm{q}},{\bm{o}}\rangle}{\sqrt{d_h}}=\sum_jp_js_j=A(1),\qquad
  A(\beta)=\frac{\sum_js_je^{\beta s_j}}{\sum_je^{\beta s_j}},\qquad
  A'(\beta)=\mathrm{Var}_{p(\beta)}(s)\ge0,
\end{equation}$$ so $\langle{\bm{q}},{\bm{o}}\rangle/\sqrt{d_h}\ge\frac1n\sum_js_j$: the output is always tilted toward the query relative to the unweighted mean of the shared vectors.

#### Strength at initialization.

At initialization, RMSNorm places ${\bm{q}}$ and ${\bm{c}}_j$ on the sphere of radius $\sqrt{d_h}$ in independent random directions, so $s_j$ is approximately standard normal. For large $n$, $$\begin{equation}
  \frac{\langle{\bm{q}},{\bm{o}}\rangle}{\sqrt{d_h}}\to\frac{\mathbb{E}[se^s]}{\mathbb{E}[e^s]}=1,
  \qquad
  \cos({\bm{q}},{\bm{o}})\approx\Big(1+\frac{e\,d_h}{n}\Big)^{-1/2},
\end{equation}$$ where the second expression decomposes ${\bm{c}}_j$ into its component along ${\bm{q}}$ and an orthogonal remainder whose weighted sum has squared norm $\approx(d_h-1)\sum_jp_j^2\approx d_h\,e/n$. For $d_h=128$ and $n=8192$, it predicts $\cos({\bm{q}},{\bm{o}})=0.979$, and a simulation gives $0.979\pm0.002$, against $-0.003\pm0.089$ with separate keys and values; the projection $\langle{\bm{q}},{\bm{o}}\rangle/\sqrt{d_h}$ is $0.992$ against $-0.001$. At initialization, a shared-KV attention layer therefore acts largely as a map from the query to itself.

#### Ablations.

If this alignment caused the gap, removing it should close the gap. We tested three corrections on a small-scale ablation model with shared KV and $d_h=128$ (Figure 20):

- *Hard projection.* ${\bm{o}}\leftarrow{\bm{o}}-\alpha\frac{\langle{\bm{o}},{\bm{q}}\rangle}{\|{\bm{q}}\|_2^2}{\bm{q}}$ with $\alpha=1$, which removes the query direction from the output entirely.

- *Learned projection.* The same with a learnable $\alpha$.

- *$\beta$ shift.* ${\bm{o}}\leftarrow{\bm{o}}-\beta{\bm{q}}$ with a learnable $\beta$, a weaker correction that subtracts a multiple of the query.

All three lower the loss in the first few hundred steps, when the alignment is strongest, but the gains do not persist. At 2K steps, the hard projection is level with the uncorrected model ($+1\times10^{-4}$) and the learned projection is slightly worse ($+2.3\times10^{-3}$), while the gap of shared KV to separate KV at the same cache is still $2.9\times10^{-2}$. The $\beta$ shift lasts longer but shrinks steadily, to $8.0\times10^{-3}$ at 2K steps and $2.6\times10^{-3}$ at 5K steps, when the gap to separate KV is $1.25\times10^{-2}$. At $d_h=256$, where the sharing penalty vanishes, the $\beta$ shift made no difference in a 200-step run.

#### Conclusion.

The query–output alignment is a real property of shared KV and shapes early training, but it does not explain the persistent gap at $d_h=128$: correcting it leaves most of the gap in place, while doubling the head dimension removes the gap without any correction (Section 3.1.2). MSA2 therefore uses no correction.

![](images/713884ddb7b849e88efa75b0dccecddce2410b9c73b7cdab00ec250d40e1bb9c.webp)

Figure 20: LM-loss differences on a small-scale ablation model with <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>d</mi><mi>h</mi></msub><mo>=</mo><mn>128</mn></mrow><annotation encoding="application/x-tex">d_h=128</annotation></semantics></math> against cumulative training tokens, relative to shared KV without correction, averaged over 100-step windows: three corrections of the query–output alignment, and separate KV at the same cache for reference. Negative values are better.

## B.2 VO-RoPE Precision Analysis

This appendix derives the error that VO-RoPE introduces when the rotated values are stored in low precision (Section 3.1.3) and validates the derivation through both numerical simulation and GPU training kernels.

#### Rounding model.

Rounding a value $x$ to a floating-point format with $t$ significand bits (including the implicit leading bit, round to nearest) gives $\hat x = x(1+\eta)$ with $|\eta|\le u=2^{-t}$; $u=2^{-8}$ for BF16 and $u=2^{-4}$ for FP8 E4M3. For values whose significand $m\in[1,2)$ is logarithmically distributed, $\eta$ is uniform on $[-u/m,u/m]$, so $$\begin{equation}
  \mathbb{E}[\eta^2] = \kappa^2u^2,\qquad
  \kappa^2=\frac13\,\mathbb{E}\!\left[m^{-2}\right]=\frac{1}{8\ln 2},\qquad \kappa\approx0.425 .
\end{equation}$$ We measure $\kappa=0.4249$ on random FP32 values, and treat the rounding errors of different elements as independent.

#### One rotary pair.

RoPE acts on each rotary pair separately, so it suffices to consider a single pair with frequency $\omega$. Let ${\bm{c}}_j=(a_j,b_j)$ be the pair of the shared vector at position $j$, $\theta_j=\omega j$ its rotation angle, and ${\bm{x}}_j={\bm{R}}(\theta_j){\bm{c}}_j$ the rotated pair stored in the KV cache. VO-RoPE computes $$\begin{equation}
  {\bm{o}}_i={\bm{R}}(\theta_i)^{\top}\,{\bm{z}}_i,\qquad {\bm{z}}_i=\sum_j P_{ij}\,{\bm{x}}_j ,
\end{equation}$$ where ${\bm{z}}_i$ is the attention output written by the kernel. In exact arithmetic, ${\bm{o}}_i=\sum_jP_{ij}{\bm{R}}(\Delta_{ij}){\bm{c}}_j$ with $\Delta_{ij}=\theta_j-\theta_i$, and its first coordinate is $$\begin{equation}
  o_{i,1}=\sum_j P_{ij}\,\big(a_j\cos\Delta_{ij}-b_j\sin\Delta_{ij}\big).
\end{equation}$$

#### Round trip.

The simplest case is a single token, $P_{ii}=1$, for which the output should equal ${\bm{c}}_i$. Storing ${\bm{x}}_i$ adds the error $\bm\delta=(\eta_1x_{i,1},\eta_2x_{i,2})$, and the inverse rotation maps it to the first coordinate as $\cos\theta_i\,\delta_1+\sin\theta_i\,\delta_2$. For $|b|\gg|a|$, $x_{i,1}\approx-b\sin\theta_i$ and $x_{i,2}\approx b\cos\theta_i$, so $$\begin{equation}
  \operatorname{rms}(\Delta a)=\kappa u\,|b|\,\frac{|\sin2\theta_i|}{\sqrt2}.
\end{equation}$$ The error has the size of the rounding error of $b$, not of $a$: the rotation is orthogonal and does not amplify the error, but it moves the error of the large coordinate into the small one. Relative to $a$, the error is $\kappa u\rho|\sin2\theta_i|/\sqrt2$ with $\rho=|b|/|a|$, i.e., about $0.12\rho\%$ in BF16. Figure 21a confirms Equation 35 over all angles. For example, with $a=0.00197$, $b=1544$, and $\theta=2.524$, the rotated coordinate $a\cos\theta-b\sin\theta=-894.011$ is stored as $-896$, since the spacing of BF16 in $[512,1024)$ is 4, and the round trip returns $3.27$ instead of $0.00197$.

![](images/614792734e6503790bd949e6d5332a359d94c6b02ba6f75716003e5bf09854d5.webp)

Figure 21: VO-RoPE numerical precision. (a) Single-pair BF16 round-trip error of the small coordinate (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>×</mi><msup><mn>10</mn><mrow><mi>−</mi><mn>3</mn></mrow></msup></mrow><annotation encoding="application/x-tex">\times 10^{-3}</annotation></semantics></math>), measured vs. analytical prediction. (b) Full attention: measured vs. predicted per-pair relative error (dotted: rotary-free value). (c) GPU kernels: last-token gradient (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>d</mi><msub><mi mathvariant="bold-italic">𝒄</mi><mi>j</mi></msub></mrow><annotation encoding="application/x-tex">d{\bm{c}}_j</annotation></semantics></math>) relative error vs. pair imbalance <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>ρ</mi><annotation encoding="application/x-tex">\rho</annotation></semantics></math> in BF16 and MXFP8.

#### Full attention.

In the VO-RoPE forward pass (Equation 33), three quantities are rounded between the two rotations: the cached pairs ${\bm{x}}_j$, the attention probabilities $P_{ij}$ fed to the $PV$ product, and the attention output ${\bm{z}}_i$. Propagating each through the inverse rotation gives the error variance of the first output coordinate, $$\begin{equation}
\begin{aligned}
  \frac{\mathrm{Var}(e_{i,1})}{\kappa^2u^2}
  ={}&\underbrace{\sum_j P_{ij}^2\left(\cos^2\theta_i\,x_{j,1}^2+\sin^2\theta_i\,x_{j,2}^2\right)}_{\text{KV cache}}
   +\underbrace{\cos^2\theta_i\,z_{i,1}^2+\sin^2\theta_i\,z_{i,2}^2}_{\text{attention output}}\\
   &+\underbrace{\sum_j P_{ij}^2\left(\cos\theta_i\,x_{j,1}+\sin\theta_i\,x_{j,2}\right)^2}_{\text{probabilities}} .
\end{aligned}
\end{equation}$$ The last term equals $\sum_jP_{ij}^2\,o_{ij,1}^2$, where $o_{ij,1}$ is the contribution of token $j$ to the exact output, so it is of the same order as the rounding error of attention without RoPE on the value. The first two terms are not: they involve the rotated coordinates, which mix $b$ into both components. To obtain a closed form, let the tokens be independent with $a_j\sim\mathcal N(0,\sigma^2)$ and $b_j\sim\mathcal N(0,\rho^2\sigma^2)$, and let the attention be local enough that $\theta_j\approx\theta_i$ inside the window that holds most of $P_{i\cdot}^2$. Then both the KV-cache term and the attention-output term are approximately $\rho^2\sigma^2\sin^2(2\theta_i)\sum_jP_{ij}^2/2$, while the exact output (Equation 34) has variance $\sigma^2\sum_jP_{ij}^2\,(\cos^2\Delta_{ij}+\rho^2\sin^2\Delta_{ij})$. Defining the attention-weighted spread of relative angles $$\begin{equation*}
  \bar s_i^{\,2}=\frac{\sum_j P_{ij}^2\sin^2\Delta_{ij}}{\sum_j P_{ij}^2},
\end{equation*}$$ the relative error of the small coordinate is $$\begin{equation}
  \varepsilon_i=\frac{\operatorname{rms}(e_{i,1})}{\operatorname{rms}(o_{i,1})}
  \approx\kappa u\,\frac{\rho\,|\sin2\theta_i|}{\sqrt{1+\rho^2\bar s_i^{\,2}}} .
\end{equation}$$ This error has two regimes. If the attended tokens are rotated by sufficiently different angles relative to the query ($\rho\bar s_i\gg1$), the reference output of the small coordinate already contains a large share of $b$, and $\varepsilon_i\approx\kappa u|\sin2\theta_i|/\bar s_i$ stays close to the BF16 roundoff for any $\rho$. If they are not ($\rho\bar s_i\lesssim1$), the error approaches $\kappa u\rho|\sin2\theta_i|$—larger than the single-store round-trip error (Equation 35) by $\sqrt2$ because two stores contribute equally. The first regime explains why averaging over many attended tokens appeared to remove the problem in our earlier simulations with random queries and keys and short contexts. The second regime is entered by

- *the token at the query position*, for which $\Delta_{ii}=0$; its contribution is exact only if it receives most of the attention, as for the first token of a sequence ($\theta=0$);

- *low-frequency pairs*, for which $\omega\ell\ll1$ over the attended token distance $\ell$, so that $\bar s_i\approx\omega\ell$; and

- *late positions*, for which $\theta_i=\omega i$ is large, so that $|\sin2\theta_i|$ is not small even for low-frequency pairs.

Long-context training combines all three: over the local context window near the query, most rotary pairs of base 500,000 rotate by less than a radian, while the same pairs have rotated many times at positions beyond 32K.

#### Validation.

We simulate the VO-RoPE pipeline (Equation 33) with 4096 queries and keys, one head of dimension 128 with 64 rotary dimensions and base 500,000, pair imbalance $\rho\in\{10,100,1000\}$, positions at the start and at the end of a 32K sequence, and five attention patterns (self only, exponentially decaying local attention with $\tau=4$ and $\tau=64$, uniform causal attention, and attention from random queries and keys), i.e., 960 combinations of pattern, $\rho$, position range, and rotary pair. The ratio of the measured relative error to the prediction from Equation 36, $\sqrt{\mathrm{Var}(e_{i,1})}/\operatorname{rms}(o_{i,1})$, has a median of 1.03 and a 5–95% range of 0.77 to 1.31 over all combinations, and a median of 1.00 and a range of 0.79 to 1.12 over the 390 combinations with an error above 1% (Figure 21b). For the latter, the measurement lies between 0.95 and 1.14 times the closed-form approximation (Equation 37) for half of the combinations. The KV-cache term and the attention-output term each contribute about half of the variance, so removing either alone reduces the error by only $1-1/\sqrt2\approx30\%$. This matches a direct ablation: with $\rho=1000$, $\tau=4$, and late positions, the worst-pair error is 182% with all stores in BF16, 129% with an FP32 KV cache, 123% with an FP32 attention output, and 0.29% only when both are FP32. Fusing the inverse rotation into the attention epilogue, which removes the store of ${\bm{z}}_i$, is therefore not sufficient on its own.

#### GPU kernels.

We further validate these effects using actual GPU training kernels—a fused RoPE kernel and FlashAttention \[8, 9\] in BF16 and MXFP8 (E4M3 elements)—on 8192 tokens at positions 24K to 32K with 16 query heads sharing one key-value head, head dimension 128, and 64 rotary dimensions, scaling the queries so that the logits have unit variance for every $\rho$. In the forward pass (BF16), VO-RoPE and rotary-free values yield comparable worst-pair output errors under full causal attention (6.2% vs. 5.8% at $\rho=1000$), whereas restricting attention to a 16-token local window causes VO-RoPE error to grow linearly in $\rho$, reaching 14% at $\rho=100$ and 113% at $\rho=1000$ against 1.2% and 3.9% without value rotation. The backward pass exhibits the mirrored structure on value-path shared-vector gradients, $d{\bm{c}}_j = {\bm{R}}(\theta_j)^\top \sum_{i \ge j} P_{ij}\, d{\bm{z}}_i$: each key aggregates rotated output gradients from attending queries before applying the inverse rotation at position $j$. At the last token of a sequence ($j = N$), causal masking restricts the sum to $i = N$ alone ($\Delta_{NN} = 0$), deterministically triggering the worst-case round-trip amplification across all rotary frequencies (Figure 21c). For this last token, rotary-free values keep the relative error of $d{\bm{c}}_j$ flat across $\rho$ (below $1\%$ in BF16 and $10\%$ in MXFP8), whereas VO-RoPE error grows linearly with $\rho$, exceeding $10^3\%$ in BF16 and $10^4\%$ in MXFP8 at $\rho=10^4$.

## B.3 Cross-Layer KV Sharing

| Category | Benchmark | Separate KV | Shared KV | Layer Share | \+ 1-SWA |
|:---|:---|:--:|:--:|:--:|:--:|
| General | MMLU | 48.8 | **50.3** | 46.2 | 47.3 |
|  | BBH | 42.5 | **43.0** | 39.0 | 40.6 |
|  | GSM8K | 34.3 | **34.8** | 31.6 | 32.4 |
|  | BigCodeBench | 19.7 | **20.6** | 18.2 | 19.3 |
| Long-Context Retrieval | RULER-32K MK | 79.0 | **80.5** | 73.2 | 78.0 |
|  | RULER-32K QA1 | 44.1 | **45.3** | 36.6 | 35.8 |
|  | RULER-32K QA2 | 38.0 | **39.5** | 31.8 | 31.0 |
|  | RULER-32K FWE | 85.4 | **93.4** | 78.3 | 85.1 |
| Long-Context PPL ($\downarrow$) | 32K AgentCompany | 1.239 | **1.238** | 1.240 | 1.240 |
|  | 32K SWE | 1.156 | **1.155** | 1.156 | **1.155** |

Table 8: Intra-layer vs. cross-layer KV sharing on a small-scale model ($d_h = 256$, $H_q = 32$, 512 KV elements per token and layer, matched compute and activated parameters). Separate KV ($H_{kv} = 1$) and Shared KV ($H_{kv} = 2$) from Table 1 are compared against 2-layer Layer Share (2 separate KV heads per group), with and without 1-SWA. The best value in each row is in bold.

We compare intra-layer KV sharing against cross-layer KV sharing (Layer Share), which splits consecutive layers into groups where subsequent layers reuse the KV cache computed by the first layer. We also evaluate augmenting Layer Share with a one-token sliding window (1-SWA), where each layer retains only its own current-token key and value to introduce cross-layer diversity without incurring the KV-cache storage and window-attention overhead of standard SWA. On a small-scale ablation model at $d_h = 256$ under a matched KV-cache size (Table 8), plain 2-layer Layer Share stays close to separate-KV MQA in LM loss ($+1.9 \times 10^{-3}$ at 15K steps) and 32K perplexities, yet substantially degrades downstream accuracy across all general benchmarks and RULER-32K retrieval tasks. Adding 1-SWA closes the LM-loss gap with separate-KV MQA ($+3 \times 10^{-4}$ at 15K steps), largely narrows the drop on RULER-32K MK and FWE as well as general benchmarks, yet fails to recover multi-hop retrieval on QA1 and QA2. Overall, even with 1-SWA, cross-layer sharing consistently underperforms both reducing KV heads (separate-KV MQA) and intra-layer KV sharing across every general and retrieval benchmark.

# C Alternative Exp-Free Indexer Design: Learned LSE Estimator

Before adopting the shared-LSE training objective (Section 3.2.2) and raw-logit Max-Max scoring (Section 3.2.1), we explored an alternative exp-free design in early experiments: retaining the standard per-head KL objective (Equation 10) while explicitly predicting the per-head normalizer $\mathrm{LSE}_{h,i}$ via a lightweight closed-form estimator. This appendix details the formulation of the learned LSE estimator, its estimation accuracy, and its empirical comparison against both exact LSE normalization and raw-logit Max-Max scoring.

## C.1 Formulation and Estimation Accuracy

Because the per-head LSE values are relatively concentrated across queries, a naive baseline is to track a single scalar per head via an exponential moving average (EMA) during training. However, a static scalar ignores the fact that $\mathrm{LSE}_{h,i} = \log \sum_{u \le i} \exp(s_{h,i,u})$ naturally grows with the number of causally visible keys $n = i$. Specifically, at initialization, RMSNorm and the $1/\sqrt{d_I}$ scaling yield approximately standard normal index logits $z_u = s_{h,i,u} \sim \mathcal{N}(0, 1)$, so that $\mathbb{E}[e^{z_u}] = e^{1/2}$ and $\sum_{u=1}^{n} e^{z_u} \approx n e^{1/2}$. Taking the logarithm gives the analytical scaling relation: $$\begin{equation*}
\mathrm{LSE}_{h,i} = \log \sum_{u=1}^{n} e^{z_u} \approx \log\!\big(n e^{1/2}\big) = \log n + 0.5.
\end{equation*}$$ Motivated by this derivation, we parameterize the normalizer of each index head $h$ as a lightweight log-linear function of the causal context length $n = i$ with only two learnable scalars $(\alpha_h, \beta_h)$ per head, initialized directly to $\alpha_h = 0.5$ and $\beta_h = 1$: $$\begin{equation}

\widehat{\mathrm{LSE}}_{h}(n) = \alpha_h + \beta_h \log n,
\qquad
s^{\mathrm{est}}_{i,b} = \max_{h \le H_I}\ \max_{j \in {\mathcal{B}}_b} \Big( s_{h,i,j} - \widehat{\mathrm{LSE}}_{h}(i) \Big).
\end{equation}$$ During training, $(\alpha_h, \beta_h)$ are fitted to the exact full-context $\mathrm{LSE}_{h,i}$ via an auxiliary L2 regression loss, while the KL distillation loss continues to use the exact per-head normalizers over the selected tokens. Here, $\widehat{\mathrm{LSE}}_{h}(i)$ serves solely to calibrate relative scores across heads before the outer maximum: when $\widehat{\mathrm{LSE}}_{h}(i)$ is identical across heads (or set to zero), $s^{\mathrm{est}}_{i,b}$ reduces to raw-logit Max-Max scoring (Equation 8); when $H_I = 1$, subtracting $\widehat{\mathrm{LSE}}_{1}(i)$ does not affect the Top-$k$ block ranking at all.

On a 68-layer checkpoint trained with this LSE estimator at a 128K context length, the closed-form approximation is nearly unbiased when the logit distribution is stationary: across all layers, heads, and query positions, the estimation error ($\widehat{\mathrm{LSE}} - \mathrm{LSE}$) has a mean of $+0.17$ nats and an RMSE of $0.64$ nats, with per-layer biases remaining within $\pm 0.56$ nats (Figure 22).

![](images/0a33e381f38d71a925eb555c9c94912907f88257312038719779520a7164e4b8.webp)

Figure 22: Accuracy of the closed-form LSE estimator in nats on a 68-layer checkpoint over 128K-token prompts. (a) Estimation error vs. query position across four layer groups (shaded bands: spread across heads and prompts). (b) Error distribution over all layers, heads, and positions. (c) Per-layer bias and RMSE.

## C.2 Empirical Evaluation of Estimated LSE

To verify whether the log-linear estimator (Equation 38) preserves model quality relative to exact per-head LSE normalization (Equation 7), we train a 32K-context small-scale ablation model using Estimated LSE. As shown in Table 9, Estimated LSE closely matches exact LSE across general benchmarks (including EvalPlus \[1\]), RULER-32K retrieval tasks, and 32K perplexity evaluations.

| Category                        | Benchmark        | Exact LSE | Estimated LSE |
|:--------------------------------|:-----------------|:---------:|:-------------:|
| General                         | MMLU             |   48.9    |   **50.6**    |
|                                 | BBH              | **44.9**  |   **44.9**    |
|                                 | GSM8K            | **40.4**  |     38.0      |
|                                 | EvalPlus         |   35.6    |   **39.9**    |
| Long-Context Retrieval          | RULER-32K MK     |   56.0    |   **56.8**    |
|                                 | RULER-32K MQ     |   88.3    |   **93.0**    |
|                                 | RULER-32K MV     |   73.2    |   **92.4**    |
|                                 | RULER-32K FWE    | **88.5**  |     86.7      |
| Long-Context PPL ($\downarrow$) | 32K AgentCompany | **1.232** |     1.233     |
|                                 | 32K SWE          |   1.151   |   **1.150**   |

Table 9: End-to-end comparison between exact per-head LSE normalization and the learned log-linear LSE estimator on a small-scale ablation model trained at a 32K context length. The best value in each row is in bold.

On large-scale checkpoints, we further compare Estimated LSE against raw-logit Max-Max scoring (Table 10). Regardless of whether index-key compression (Section 3.4) is used, switching to Raw Max-Max improves retrieval accuracy, especially under index-key compression. Combined with its parameter-free nature and superior training stability under distribution shifts, we adopt Raw Max-Max combined with shared-LSE training in MSA2.

| Model Setting             | Estimated LSE | Raw Max-Max |
|:--------------------------|:-------------:|:-----------:|
| w/o index-key compression |     71.8      |  **74.6**   |
| w/ index-key compression  |     48.0      |  **55.0**   |

Table 10: Training-free RULER-32K multi-key retrieval accuracy (%) on large-scale checkpoints trained with Estimated LSE, comparing Estimated LSE against raw-logit Max-Max scoring ($\alpha_h = \beta_h = 0$) at inference. The best value in each row is in bold.

# D Exploring Index Reuse Across Layers and Queries

In addition to the layer lookahead mechanism in Section 3.3, we explore two direct index-reuse strategies aimed at reducing indexer computation and cache-access overhead. Motivated by the high Top-$k$ overlap observed across neighboring layers and consecutive query tokens, we evaluate a layer index cache \[4\], which reuses the Top-$k$ indices selected by a preceding layer, and a query index cache \[24\], which reuses the Top-$k$ indices selected by an earlier query token for subsequent tokens. Because both strategies substantially degrade model quality in our experiments, neither is adopted in MSA2.

#### Layer index cache.

Figure 23 shows the pairwise Top-$k$ selection overlap across all layer pairs under different query-history lengths in both prefill and decode, and Figure 24 summarizes the mean overlap $\mathrm{overlap}_{\mathrm{layer}}(n, m)$ for layer spans $m \in \{1, 2, 3, 4\}$. In both stages, neighboring layers near the diagonal select similar blocks, and adjacent layers retain over $60\%$ overlap even at a 32K history length, while the overlap decreases as either the layer span $m$ or the query-history length grows. Motivated by this correlation, we evaluate a layer index cache \[4\] that directly reuses the Top-$k$ selection from a preceding layer so that the current layer bypasses its own index computation. Despite the $>60\%$ overlap, training-free evaluation shows severe degradation across multiple RULER tasks, with RULER multi-key (MK) accuracy collapsing to nearly zero.

![](images/1be4a5238a9f5ec4a2985b1da978c205e69e3140f31b652429b9542e9f4b7fd9.webp)

Figure 23: Pairwise mean Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> overlap between layer <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>a</mi><annotation encoding="application/x-tex">a</annotation></semantics></math> and layer <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>b</mi><annotation encoding="application/x-tex">b</annotation></semantics></math> across query-history lengths in prefill (top) and decode (bottom). Darker colors indicate higher overlap.

![](images/7c19690f0da4fa0a3c05408cab441313040239a32ec50f3e75be2ffc518031e2.webp)

Figure 24: Mean cross-layer Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> overlap <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mrow><mi mathvariant="normal">o</mi><mi mathvariant="normal">v</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">l</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">p</mi></mrow><mrow><mi mathvariant="normal">l</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">y</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">r</mi></mrow></msub><mo stretchy="false" form="prefix">(</mo><mi>n</mi><mo>,</mo><mi>m</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\mathrm{overlap}_{\mathrm{layer}}(n, m)</annotation></semantics></math> as a function of query-history length for layer spans <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>m</mi><mo>∈</mo><mo stretchy="false" form="prefix">{</mo><mn>1</mn><mo>,</mo><mn>2</mn><mo>,</mo><mn>3</mn><mo>,</mo><mn>4</mn><mo stretchy="false" form="postfix">}</mo></mrow><annotation encoding="application/x-tex">m \in \{1, 2, 3, 4\}</annotation></semantics></math> in (a) prefill and (b) decode.

#### Query index cache.

We similarly examine whether Top-$k$ selections can be reused across consecutive query tokens within the same layer. Figure 25 reports the Top-$k$ overlap between an anchor query token and a subsequent token separated by a query span of $\{1, 2, 4, 8\}$ tokens across layers (Figure 25a) and query-history lengths (Figure 25b). Although the overlap decreases with larger query spans and longer histories, adjacent query tokens ($\mathrm{span} = 1$) still retain over $60\%$ overlap at a 32K history length. Based on this observation, we evaluate a query index cache \[24\], which partitions consecutive query tokens into groups of $G_q$ tokens: only the first token in each group runs the indexer and loads the selected KV blocks, while the remaining $G_q - 1$ tokens bypass the indexer and reuse the first token’s Top-$k$ indices and KV blocks. In the training-free setting, enabling the query index cache causes a sharp drop in both retrieval accuracy and downstream benchmark performance. Moreover, when training the model with the query index cache enabled, the training loss spikes sharply and fails to recover during continued training, indicating that optimization cannot compensate for the selection errors introduced by direct query-level reuse.

![](images/847e89ea6bc829763c1a4953e38bbd05f51bfe7777cce515ee580545e4e8ce77.webp)

Figure 25: Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> selection overlap across query tokens for query spans <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">{</mo><mn>1</mn><mo>,</mo><mn>2</mn><mo>,</mo><mn>4</mn><mo>,</mo><mn>8</mn><mo stretchy="false" form="postfix">}</mo></mrow><annotation encoding="application/x-tex">\{1, 2, 4, 8\}</annotation></semantics></math>: (a) layerwise mean Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> overlap; (b) mean Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> overlap as a function of anchor query-history length.

# E Analysis of Average Pool and Softmax Pool

This appendix formalizes pre- vs. post-softmax window pooling to explain the degradation of uniform pooling (Section 3.4.1), derives the per-window log-ratio, contrasts the two extreme weightings (${\bm{w}}_g = {\bm{u}}$ vs. ${\bm{w}}_g = {\bm{p}}_g$), and derives the calibration-mean initializer of Softmax Pool (Equation 17).

#### Pre- vs. post-softmax pooling and per-window log-ratio.

For an index query ${\bm{q}}^I \in \mathbb{R}^{d_I}$ and visible keys $\{{\bm{k}}^I_j\}$ partitioned into non-overlapping $C$-token windows $\{{\mathcal{W}}_g\}$, let $s_j = \langle {\bm{q}}^I, {\bm{k}}^I_j \rangle / \sqrt{d_I}$ and $p_j = \exp(s_j - L)$ with $L = \log \sum_u \exp(s_u)$. We compare two window-level distributions: (i) *pooling after softmax*, which sums the token probabilities in each window into $P_g$; and (ii) *pooling before softmax*, which compresses keys into $\bar{\bm{k}}^I_g = \sum_{j\in{\mathcal{W}}_g} w_j {\bm{k}}^I_j$ with simplex weights ${\bm{w}}_g = (w_j)_{j\in{\mathcal{W}}_g}$ ($\sum_{j\in{\mathcal{W}}_g} w_j = 1$) and applies softmax to the pooled window logits $\bar s_g = \langle {\bm{q}}^I, \bar{\bm{k}}^I_g \rangle / \sqrt{d_I} = \sum_{j\in{\mathcal{W}}_g} w_j s_j$: $$\begin{equation}

P_g = \sum_{j\in{\mathcal{W}}_g} p_j,
\qquad
\hat P_g = \mathrm{softmax}_g\!\Big(\sum_{j\in{\mathcal{W}}_g} w_j s_j\Big) = \exp(\bar s_g - \hat L),
\end{equation}$$ where $\hat L = \log \sum_{g'} \exp(\bar s_{g'})$. Let ${\bm{p}}_g = (p_{j\mid g})_{j\in{\mathcal{W}}_g}$ denote the normalized token distribution within window ${\mathcal{W}}_g$, with $p_{j\mid g} = p_j / P_g = \mathrm{softmax}_{j\in{\mathcal{W}}_g}(s_j)$, so that $s_j = \log P_g + \log p_{j\mid g} + L$ for $j \in {\mathcal{W}}_g$. Substituting $s_j$ into $\log(P_g / \hat P_g) = \log P_g - \bar s_g + \hat L$ cancels $\log P_g$ via $\sum_{j\in{\mathcal{W}}_g} w_j = 1$: $$\begin{equation}

\log \frac{P_g}{\hat P_g}
= \log P_g - \Big(\log P_g + \sum_{j\in{\mathcal{W}}_g} w_j \log p_{j\mid g} + L\Big) + \hat L
= H({\bm{w}}_g, {\bm{p}}_g) + (\hat L - L),
\end{equation}$$ where $H({\bm{w}}_g, {\bm{p}}_g) = -\sum_{j\in{\mathcal{W}}_g} w_j \log p_{j\mid g}$ is the within-window cross-entropy and $\hat L - L$ is shared across windows.

#### Two extreme cases: uniform vs. exact within-window distribution.

Because $\sum_g P_g = \sum_g \hat P_g = 1$, the shared offset in Equation 40 places $\log(P_g / \hat P_g)$ both above and below zero across windows whenever $H({\bm{w}}_g, {\bm{p}}_g)$ varies across windows. Evaluating Equation 40 at two reference choices for ${\bm{w}}_g$ therefore reveals opposite biases on windows with peaked versus flat distributions ${\bm{p}}_g$:

- *Uniform distribution (${\bm{w}}_g = {\bm{u}}= (1/C, \dots, 1/C)$).* With $H({\bm{u}}, {\bm{p}}_g) = \log C + D_{\mathrm{KL}}({\bm{u}}\,\|\, {\bm{p}}_g)$, Equation 40 gives $$\begin{equation*}
    \log \frac{P_g}{\hat P_g} = D_{\mathrm{KL}}({\bm{u}}\,\|\, {\bm{p}}_g) - c, \qquad c = L - \hat L - \log C.
  \end{equation*}$$ With the shared constant $c$, uniform pooling *underestimates windows with peaked ${\bm{p}}_g$* ($D_{\mathrm{KL}}({\bm{u}}\,\|\, {\bm{p}}_g) > c$, so $\hat P_g < P_g$) and *overestimates those with flat ${\bm{p}}_g$* ($D_{\mathrm{KL}}({\bm{u}}\,\|\, {\bm{p}}_g) < c$, so $\hat P_g > P_g$). Because regions receiving high attention scores typically exhibit sharply peaked distributions (Figure 7a), AvgPool systematically suppresses these high-attention regions relative to background windows with flat distributions, directly causing the score-recall drop observed in low-entropy layers (Figure 7b,c).

- *Exact within-window distribution (${\bm{w}}_g = {\bm{p}}_g$).* With $H({\bm{p}}_g, {\bm{p}}_g) = H({\bm{p}}_g) \in [0, \log C]$, Equation 40 gives $$\begin{equation*}
    \log \frac{P_g}{\hat P_g} = H({\bm{p}}_g) - c', \qquad c' = L - \hat L.
  \end{equation*}$$ With the shared constant $c'$, exact alignment has the opposite bias: it *overestimates low-entropy windows with peaked ${\bm{p}}_g$* ($H({\bm{p}}_g) < c'$, so $\hat P_g > P_g$) and *underestimates high-entropy windows with flat ${\bm{p}}_g$* ($H({\bm{p}}_g) > c'$, so $\hat P_g < P_g$).

#### Bridging the two extremes via Softmax Pool.

Because ${\bm{w}}_g = {\bm{u}}$ and ${\bm{w}}_g = {\bm{p}}_g$ err in opposite directions, the optimal compression weights lie between them, calling for non-uniform pooling. Since keys are compressed upon caching before runtime queries ${\bm{q}}^I$ arrive, Softmax Pool (Equation 17) computes window weights with a shared learnable probe $\hat{\bm{q}}\in \mathbb{R}^{d_I}$ per layer, $w_j = \mathrm{softmax}_{j\in{\mathcal{W}}_g}(\langle \hat{\bm{q}}, {\bm{k}}^I_j \rangle / \sqrt{d_I})$: $\|\hat{\bm{q}}\|_2 = 0$ recovers ${\bm{u}}$, while aligning $\hat{\bm{q}}$ with query directions moves ${\bm{w}}_g$ toward ${\bm{p}}_g$ with $\|\hat{\bm{q}}\|_2$ controlling the pooling temperature.

To start near ${\bm{w}}_g \approx {\bm{p}}_g$ and preserve high-attention regions with sharply peaked distributions at initialization, note that the cross-entropy in Equation 40 decomposes as $H({\bm{w}}_g, {\bm{p}}_g) = H({\bm{w}}_g) + D_{\mathrm{KL}}({\bm{w}}_g \,\|\, {\bm{p}}_g)$ with bounded entropy $H({\bm{w}}_g) \in [0, \log C]$. Rather than minimizing the linear cross-entropy directly (which would collapse to a non-differentiable one-hot $\argmax$), we seek query-independent weights minimizing the expected mismatch $\mathbb{E}_{{\bm{q}}^I}[D_{\mathrm{KL}}({\bm{w}}_g \,\|\, {\bm{p}}_g)]$ across queries ${\bm{q}}^I$ (over positions and all $H_I$ index heads). Writing $\log p_{j\mid g} = \langle {\bm{q}}^I, {\bm{k}}^I_j \rangle / \sqrt{d_I} - L_g$ with $L_g = \log \sum_{r\in{\mathcal{W}}_g} \exp(\langle {\bm{q}}^I, {\bm{k}}^I_r \rangle / \sqrt{d_I})$, and defining $w^\star_j = \mathrm{softmax}_{j\in{\mathcal{W}}_g}(\langle \mathbb{E}[{\bm{q}}^I], {\bm{k}}^I_j \rangle / \sqrt{d_I})$ with normalizer $L^\star_g$ so that $\langle \mathbb{E}[{\bm{q}}^I], {\bm{k}}^I_j \rangle / \sqrt{d_I} = \log w^\star_j + L^\star_g$, inner-product linearity and $\sum_{j\in{\mathcal{W}}_g} w_j = 1$ give $$\begin{equation}

\mathbb{E}_{{\bm{q}}^I}\!\big[D_{\mathrm{KL}}({\bm{w}}_g \,\|\, {\bm{p}}_g)\big]
= \sum_{j\in{\mathcal{W}}_g} w_j \log w_j - \sum_{j\in{\mathcal{W}}_g} w_j \frac{\big\langle \mathbb{E}[{\bm{q}}^I],\, {\bm{k}}^I_j \big\rangle}{\sqrt{d_I}} + \mathbb{E}_{{\bm{q}}^I}[L_g]
= D_{\mathrm{KL}}({\bm{w}}_g \,\|\, {\bm{w}}^\star_g) + \mathbb{E}_{{\bm{q}}^I}[L_g] - L^\star_g.
\end{equation}$$ Since $L_g$ is a log-sum-exp of functions linear in ${\bm{q}}^I$ and hence convex, Jensen’s inequality gives $\mathbb{E}_{{\bm{q}}^I}[L_g] \ge L_g(\mathbb{E}[{\bm{q}}^I]) = L^\star_g$, so the residual $\mathbb{E}_{{\bm{q}}^I}[L_g] - L^\star_g \ge 0$ is independent of ${\bm{w}}_g$; the unique minimizer is thus ${\bm{w}}_g = {\bm{w}}^\star_g$, directly yielding the calibration-mean initializer $\hat{\bm{q}}= \mathbb{E}[{\bm{q}}^I]$. Empirically, salient keys exhibit strong query-agnostic structure (e.g., content tokens versus punctuation; Appendix F), so $\mathbb{E}[{\bm{q}}^I]$ retains a non-trivial shared direction that already separates key tokens from background before training, while query-dependent variation is captured by the irreducible Jensen residual $\mathbb{E}_{{\bm{q}}^I}[L_g] - L^\star_g$. Window-level KL training (Section 3.4.2) then jointly optimizes $\hat{\bm{q}}$ and the Index Branch Q/K projections against the Main Branch attention map to learn the optimal balance between the two extremes.

# F Behaviors of the Compressed Indexer

On the long-context benchmarks in Section 3.4.3, $4\times$ index-key compression matches the original indexer because the retrieval targets span multiple tokens. Motivated by the periodic position sensitivity reported for chunked KV-cache compression \[53\], we evaluate single-token key retrieval in MSA2 and observe two effects: (i) $4\times$ compression lowers overall retrieval accuracy on single-token keys relative to uncompressed inference, and (ii) accuracy fluctuates periodically with a period equal to the four-token compression stride as the target key shifts within a compression window. This periodicity stems from fixed-window pooling (${\mathcal{W}}_g$ in Section 3.4.2): shifting the target key alters which neighboring tokens share its window, perturbing the compressed key’s score and thus whether its block is selected.

#### Phase-diagnostic benchmark.

To quantify this effect, we construct a diagnostic NIAH benchmark from 1,000 base prompts at a 128K context length (Figure 26). Each prompt embeds concatenated four-token records of the form “`key : value .`” between natural-text prefix and suffix padding, where the key, colon, value, and period each occupy a single token. Target keys are distributed uniformly across the record region, and in every base prompt the target key is aligned with the first position of a four-token compression window (numbered 1–4). From each base prompt, we generate eight phase variants (Phases 0–7, 8,000 prompts in total) by adjusting the prefix and suffix padding to shift the record region by $0, 1, \dots, 7$ tokens while keeping the records, question, and 128K total length fixed (Figure 26), sweeping the target key across all four window positions twice.

![](images/ee9eec5c20554eb09b7c6097345e9c6914496d2922fee8be90c1e7769284f602.webp)

Figure 26a: Prompt template of the source NIAH tasks.

![](images/611d403f2ee3cfbbb570de258e05f294a327e306050ec507afe58d7862205e3f.webp)

Figure 26b: Shifting the KV-record region across eight token offsets (Phases 0–7).

Figure 26: Construction of the 128K phase-diagnostic NIAH benchmark. Concatenated four-token records (“`key : value .`”) are shifted by <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0</mn><mtext mathvariant="normal">–</mtext><mn>7</mn></mrow><annotation encoding="application/x-tex">0\text{--}7</annotation></semantics></math> tokens across fixed four-token windows, sweeping the target key (`Manual`) through all four window positions twice.

Figure 27 compares compressed and uncompressed inference on the same large-scale checkpoint. Running the indexer without compression at inference time yields consistently high accuracy across all eight phases (97.2% on average). Enabling $4\times$ compression across all layers introduces a pronounced four-token periodic fluctuation (68.2% on average): accuracy peaks when the target key sits at the first position of a compression window (Phases 0 and 4) and drops sharply near the end of the window (Phases 2, 3, 6, and 7). This position sensitivity is not specific to MSA2: evaluating Qwen3.8-Flash-Next \[33\], whose indexer uses $4\times$ uniform average pooling, on a prompt set constructed under the same four-token record rules with its own tokenizer exhibits a similar four-token periodic fluctuation (Figure 27).

![](images/8a2c6804f527770aed342f52e45153a00c2e4b1501aedb8070235768db21ca52.webp)

Figure 27a: Compression vs. no compression on the same checkpoint.

![](images/554c23d1c819bf365f18899a178d1c303ec1508d69fe08094ceef9d2bb76790b.webp)

Figure 27b: Cross-model observation on Qwen3.8-Flash-Next.

Figure 27: Phase-diagnostic retrieval accuracy at 128K context. Both MSA2 (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>4</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">4\times</annotation></semantics></math> Softmax Pool) and Qwen3.8-Flash-Next (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>4</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">4\times</annotation></semantics></math> AvgPool, under its own tokenizer) exhibit four-token periodic fluctuations under fixed-window compression.

#### Effect of window boundaries.

Figure 28 illustrates how window boundaries affect pooled scores on a single prompt (Layer 12, Head 1) with frozen pre-compression keys. Because keys are pooled after RoPE, the compressed-key logit is the weighted average of the constituent token logits within each four-token window. Here, the query-independent probe assigns high pooling weights to content tokens (both keys and values) and low weights to punctuation (`:` and `.`), while punctuation tokens carry negative logits across all four window positions. When the target key lies at window positions 1 or 2, the other high-weight content slot in the window is occupied by the target record’s own value token, which carries a positive logit; when shifted to positions 3 or 4, that slot is instead taken by the preceding record’s value token, which carries a negative logit and receives slightly higher pooling weight than the target key itself ($38.4\%\text{--}39.6\%$ vs. $37.2\%\text{--}38.4\%$). Replacing a positive-logit neighbor with a high-weight, negative-logit neighbor substantially lowers the pooled window score ($0.249\text{--}0.310$ vs. $0.603\text{--}0.660$), demonstrating why learned Softmax Pool remains sensitive to fixed window boundaries.

![](images/717434f775bf588cd08d2643b70f10ec35d84fa286d0c2042356882ee1bb5a4d.webp)

Figure 28: Window-boundary analysis for Softmax Pool on a single prompt (L12/H1) with frozen pre-compression keys. Left: raw index logits and Phase-0 pooling weights (target key in red). Right: shifting the four-token window moves the target key across positions 1–4, altering neighboring tokens and the pooled logit.

#### A simple mitigation.

This degradation on single-token keys can be mitigated at inference time without retraining by leaving a small number of critical indexer layers uncompressed. To identify the most critical layers, we evaluate single-layer interventions on a 200-prompt calibration subset drawn from an 800-prompt single-token-key NIAH benchmark at 128K context. Let $A_{\mathrm{comp}}$ and $A_{\mathrm{raw}}$ denote subset accuracy when all indexer layers are compressed and uncompressed, respectively. For each layer $n$, we measure its recovery gain $\Delta^+_n = A(\text{only } n \text{ uncompressed}) - A_{\mathrm{comp}}$ and its compression loss $\Delta^-_n = A_{\mathrm{raw}} - A(\text{only } n \text{ compressed})$, and rank layers by their sum $S_n = \Delta^+_n + \Delta^-_n$.

| Configuration                    | Uncompressed layers | Accuracy             |
|:---------------------------------|:--------------------|:---------------------|
| All layers compressed            | —                   | 596/800 = 74.50%     |
| Recovery gain + compression loss | 32, 21, 15, 28, 26  | **747/800 = 93.38%** |
| No compression                   | 0–67                | 756/800 = 94.50%     |

Table 11: Single-token-key NIAH accuracy with selected indexer layers left uncompressed (800 prompts, 128K context). The top five layers ranked by $S_n = \Delta^+_n + \Delta^-_n$ are left uncompressed at inference time.

As shown in Table 11, leaving only the top five layers (L32, L21, L15, L28, and L26) uncompressed raises accuracy on the 800-prompt benchmark from 74.50% to 93.38%, recovering nearly the entire gap to the fully uncompressed baseline (94.50%) at the cost of modestly higher key-cache storage and indexer compute in those five layers. Because we observe no compression-induced regressions outside synthetic single-token-key NIAH tests (Section 3.4.3), MSA2 retains $4\times$ compression across all layers by default.

# G Alternative Compression Design: Intra-Block K-Means Clustering

Before adopting the fixed-window Softmax Pool design in Section 3.4.2, we systematically explored intra-block K-means clustering as a training-free, non-uniform compression mechanism. This section documents the formulation of K-means index-key compression, the key design choices uncovered through ablations, its selection mechanism, and the training and system limitations that ultimately motivated our transition to Softmax Pool.

#### Formulation and worst-case score bound.

The Index Branch scores each block by its maximum token logit $s_b = \max_{h \le H_I} \max_{j \in {\mathcal{B}}_b} s_{h,j}$ (Equation 8), which geometrically corresponds to taking the maximum of the support functions of the block’s key set along the query directions ${\bm{q}}^I_h$. Preserving Top-$k$ block rankings requires preserving the extreme keys within each block rather than the block mean. Consider partitioning the $B = 16$ post-RoPE index keys of block ${\mathcal{B}}_b$ into $R = 4$ disjoint clusters ${\mathcal{C}}_1, \dots, {\mathcal{C}}_R$ ($4\times$ compression) and representing each cluster by its centroid $\bar{\bm{k}}^I_r = \frac{1}{|{\mathcal{C}}_r|}\sum_{j \in {\mathcal{C}}_r} {\bm{k}}^I_j$. For a fixed partition, the mean $\bar{\bm{k}}^I_r$ uniquely minimizes the within-cluster squared Euclidean reconstruction error $\sum_{j \in {\mathcal{C}}_r} \|{\bm{k}}^I_j - {\bm{z}}\|_2^2$ and lies inside the convex hull of ${\mathcal{C}}_r$, ensuring that the compressed block score never overestimates the original maximum. By Cauchy–Schwarz, letting $j^\star \in \argmax_{j \in {\mathcal{B}}_b} s_{h,j}$ denote a block-winning key for query ${\bm{q}}^I_h$ and $a(j) \in \{1, \dots, R\}$ the cluster assigned to key $j$, the underestimation of the per-head block maximum satisfies $$\begin{equation}

0 \;\le\; \max_{j \in {\mathcal{B}}_b} s_{h,j} - \max_{r \le R} \frac{\langle {\bm{q}}^I_h, \bar{\bm{k}}^I_r \rangle}{\sqrt{d_I}}
\;\le\; \frac{\|{\bm{q}}^I_h\|_2}{\sqrt{d_I}} \big\| {\bm{k}}^I_{j^\star} - \bar{\bm{k}}^I_{a(j^\star)} \big\|_2
\;\le\; \frac{\|{\bm{q}}^I_h\|_2}{\sqrt{d_I}} \max_{j \in {\mathcal{B}}_b} \big\| {\bm{k}}^I_j - \bar{\bm{k}}^I_{a(j)} \big\|_2.
\end{equation}$$ The middle bound shows that whenever a winning outlier key $j^\star$ is isolated into a singleton cluster ($|{\mathcal{C}}_{a(j^\star)}| = 1$, so $\bar{\bm{k}}^I_{a(j^\star)} = {\bm{k}}^I_{j^\star}$), its block-score error vanishes even when background keys in ${\mathcal{B}}_b$ are coarsely merged; the outer bound motivates minimizing the worst-case within-cluster radius to protect arbitrary query directions.

#### Algorithm and key design choices.

To suppress this worst-case radius, each block is clustered independently using Farthest-Point Sampling (FPS) initialization followed by at most eight Lloyd iterations under squared Euclidean (L2) distance, with early stopping once assignments stabilize. Specifically, the first seed is chosen as the key farthest from the block mean, and each subsequent seed maximizes the minimum Euclidean distance to the already selected seeds, ensuring that distinct outlier directions receive dedicated initial centroids rather than being merged as under fixed-position seeding. Clustering is performed in L2 rather than cosine distance because weighted RMSNorm produces index keys with varying vector norms that directly scale dot-product logits; normalizing keys to unit length discards norm information and degrades retrieval at high compression ratios. Most importantly, cluster sizes within a block are left unconstrained: enforcing equal cluster sizes of $B / R = 4$ tokens (balanced K-means) forces isolated salient keys to merge with background tokens just like fixed-window AvgPool, collapsing RULER-32K Multi-Key (MK) accuracy on our ablation subset from 69.2% to 13.8%, whereas unbalanced clustering allows a block to merge redundant background keys into a large cluster while isolating salient outlier keys into small or singleton clusters.

#### Mechanism: two-stage amplification of small clusters.

Analyzing the cluster-size distribution across all 68 layers on RULER retrieval tasks reveals how unbalanced K-means preserves block selection (Figure 29). Across all output centroids produced by $4\times$ K-means, most clusters contain 3–5 tokens (the mean cluster size is identically $4$), whereas small clusters of size 1–2 account for only ${\sim}23\%$ of all centroids and singleton clusters ($|{\mathcal{C}}_r| = 1$) account for only $6.8\%\text{--}7.8\%$ (Figure 29a). Along the selection path, however, small clusters undergo a two-stage amplification: first at the intra-block $\max$ reduction that determines each block’s winning representative, and second at the inter-block Top-$k$ reduction over non-forced candidate blocks. Among the competitive Top-$k$ blocks ultimately selected by the indexer, nearly $60\%$ of the winning representatives come from small clusters of size 1–2, and ${\sim}40\%$ come from singleton clusters alone, reducing the mean winning cluster size to ${\sim}2.6$. Moreover, adaptive clustering allows different layers to adopt distinct cluster-size profiles without per-layer hyperparameter tuning (Figure 29b); in specialized retrieval layers such as Layers 11 and 12, singleton clusters account for over $99\%$ of competitive Top-$k$ winners on MK. Consequently, across compression ratios from $2\times$ to $8\times$, FPS L2 K-means recovers the vast majority of the retrieval accuracy lost by uniform AvgPool (Figure 29c).

![](images/55a0c27df3a8f528e3510f330472017deead9272bc6b83f10159b9bd275a63ab.webp)

Figure 29: Mechanism and compression-ratio scaling of intra-block K-means clustering on RULER Multi-Key (MK): (a) cluster-size distribution across all clusters, visible block winners, and competitive Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> winners (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>4</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">4\times</annotation></semantics></math> compression); (b) layerwise share of small clusters (size 1–2) along the selection path; (c) training-free RULER-32K MK accuracy across <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2</mn><mi>×</mi><mo>,</mo><mn>4</mn><mi>×</mi><mo>,</mo><mn>8</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">2\times, 4\times, 8\times</annotation></semantics></math> compression for AvgPool and FPS L2 K-means.

#### Training-free comparison.

Table 12 reports the full training-free breakdown across $2\times$, $4\times$, and $8\times$ compression on a 32K holdout suite spanning five RULER tasks and two 32K-truncated HELMET \[46\] QA tasks (same pretrained checkpoint as Figure 29c). Uniform AvgPool degrades sharply as the compression ratio grows—at $4\times$, Multi-Key (MK) drops from $79.0\%$ to $17.0\%$ and the seven-task macro average drops from $62.9\%$ to $46.4\%$—whereas FPS L2 K-means recovers over $80\%$ of both losses ($68.0\%$ on MK and $59.9\%$ macro average at $4\times$). On a separate RULER-24K benchmark (Table 13), we further compare the uncompressed indexer, $4\times$ K-means clustered pooling (FPS initialization, L2 distance, at most eight iterations), and $4\times$ Softmax Pool (initialized with the calibration query mean as in Section 3.4.2, without compression training). Both non-uniform compression schemes closely match the uncompressed baseline across all eight tasks, remaining within $1.35$ percentage points on every task.

| Ratio | Method | MK | MQ | CWE | QA1 | QA2 | NQ | HotpotQA | Macro |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| $1\times$ | Uncompressed | 79.0 | 99.0 | 62.7 | 69.0 | 51.0 | 35.3 | 44.0 | 62.9 |
| $2\times$ | AvgPool | 37.0 | 97.0 | 62.0 | 60.0 | 45.0 | 42.4 | **43.0** | 55.2 |
|  | K-means | **80.0** | **97.8** | **70.2** | **63.0** | **54.0** | **43.5** | 41.0 | **64.2** |
| $4\times$ | AvgPool | 17.0 | 96.5 | 41.6 | 49.0 | 45.0 | **44.7** | 31.0 | 46.4 |
|  | K-means | **68.0** | **98.0** | **54.1** | **63.0** | **50.0** | 42.4 | **44.0** | **59.9** |
| $8\times$ | AvgPool | 5.0 | 90.3 | 22.1 | 45.0 | 42.0 | 40.0 | 29.0 | 39.1 |
|  | K-means | **53.0** | **97.5** | **33.9** | **61.0** | **48.0** | **48.2** | **36.0** | **53.9** |

Table 12: Training-free compression across $2\times$, $4\times$, and $8\times$ ratios on a 32K holdout suite (685 prompts: 100 each on RULER-32K MK, MQ, CWE, QA1, QA2, and 32K-truncated HELMET HotpotQA; 85 on NQ; equal-weight macro average; same pretrained checkpoint as Figure 29c). Bold marks the higher score within each compression ratio.

| Method | CWE | FWE | MK | MQ | MV | QA1 | QA2 | VT |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Uncompressed indexer | 99.72 | 99.47 | 98.60 | 99.90 | 97.65 | 72.00 | 58.60 | 100.00 |
| K-means clustered pooling | 99.84 | 99.47 | 99.00 | 99.95 | 96.30 | 72.00 | 58.60 | 100.00 |
| Softmax Pool (calibration init) | 99.96 | 98.73 | 99.20 | 100.00 | 96.50 | 73.40 | 59.60 | 100.00 |

Table 13: Training-free $4\times$ compression comparison on RULER-24K (exact match; 500 examples per task).

#### Limitations and transition to Softmax Pool.

Despite its strong training-free accuracy, K-means clustering faces both training and system limitations. On the training side, discrete cluster assignments are non-differentiable, preventing end-to-end optimization of the grouping boundaries. On the system side, running per-block FPS seeding, iterative assignment-update loops, and variable-size cluster reductions introduces sequential, data-dependent overhead on the key-caching path. We therefore adopt Softmax Pool (Section 3.4.2), which matches K-means in the training-free regime (Table 13) while enabling both end-to-end differentiable training and fused single-pass execution over regular four-token windows.
