---
id: deepseek:conditional-memory-via-scalable-lookup--arxiv-v2--source-8eab2dd3
title: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models
source_url: https://arxiv.org/abs/2601.07372v2
source_sha256: 8eab2dd35e4557d4142e5959697836f6cf926d0fbc29016257f1eea5be73df5d
arxiv_id: 2601.07372
arxiv_version: v2
arxiv_eprint_sha256: 236bae5bc2751849113bb1b4e44dd303bb02d589b9f54ebf2577e4a5f87bb889
arxiv_main_tex: main.tex
---
# Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models

Xin Cheng$^{1,2*}$, Rui Tian$^{2*}$, Wangding Zeng$^{2}$, Damai Dai$^{2}$, Qinyu Chen$^{2}$,\
Bingxuan Wang$^{2}$, Zhenda Xie$^{2}$, Kezhao Huang$^{2}$, Xingkai Yu$^{2}$\
Chengqi Deng$^{2}$, Shangyan Zhou$^{2}$, Chenggang Zhao$^{2}$, Zhewen Hao$^{2}$\
Yukun Li$^{2}$, Han Zhang$^{2}$, Zhengyan Zhang$^{2}$, Yixuan Wei$^{2}$, M.Y Xu$^{2}$\
Huishuai Zhang$^{1}$, Dongyan Zhao$^{1}$, Wenfeng Liang$^{2}$\
$^1$Peking University $^2$DeepSeek-AI\
{zhanghuishuai, zhaody}@pku.edu.cn\
{chengxin, tianr22, zengwangding, damai.dai}@deepseek.com

# 1 Introduction

Sparsity is a recurring design principle for intelligent systems, spanning from biological neural circuits \[95, 78\] to modern Large Language Models (LLMs). Currently, this principle is primarily realized through Mixture-of-Experts (MoE) \[109, 27\], which scales capacity via conditional computation. Owing to its ability to drastically increase model size without proportional increases in compute, MoE has become the de facto standard for frontier models \[49, 23, 66\].

Despite the success of this conditional computation paradigm, the intrinsic heterogeneity of linguistic signals suggests significant room for *structural optimization*. Specifically, language modeling entails two qualitatively different sub-tasks: compositional reasoning and knowledge retrieval. While the former demands deep, dynamic computation, a substantial portion of text—such as named entities and formulaic patterns—is local, static, and highly stereotyped \[35, 24\]. The effectiveness of classical $N$-gram models \[87, 93, 15\] in capturing such local dependencies implies that these regularities are naturally represented as computationally inexpensive lookups. Since standard Transformers \[121\] lack a native knowledge lookup primitive, current LLMs are forced to **simulate retrieval through computation**. For instance, resolving a common multi-token entity requires consuming multiple early layers of attention and feed-forward networks \[44, 2\] (see Table 3). This process essentially amounts to an expensive runtime reconstruction of a static lookup table, wasting valuable sequential depth on trivial operations that could otherwise be allocated to higher-level reasoning.

To align model architecture with this linguistic duality, we advocate for a complementary axis of sparsity: conditional memory. Whereas conditional computation sparsely activates parameters to process dynamic logic \[109, 9\], conditional memory relies on sparse lookup operations to retrieve static embeddings for fixed knowledge. As a preliminary exploration of this paradigm, we revisit $N$-gram embeddings \[13\] as a canonical instantiation: local context serves as a key to index a massive embedding table via constant-time $\mathcal{O}(1)$ lookups \[118, 59, 96, 129\]. Our investigation reveals that, perhaps surprisingly, this static retrieval mechanism can serve as an ideal complement to modern MoE architecture—but only if it is properly designed. In this paper, we propose **Engram**, a conditional memory module grounded in the classic $N$-gram structure but equipped with modern adaptations such as tokenizer compression, multi-head hashing, contextualized gating, and multi-branch integration (detailed in Section 2).

To quantify the synergy between these two primitives, we formulate the *Sparsity Allocation* problem: given a fixed total parameter budget, how should capacity be distributed between MoE experts and Engram memory? Our experiments uncover a distinct U-shaped scaling law, revealing that even simple lookup mechanisms, when treated as a first-class modeling primitive, act as essential complements to neural computation. Guided by this allocation law, we scale Engram to a 27B-parameter model. Compared to a strictly iso-parameter and iso-FLOPs MoE-27B baseline, Engram-27B achieves superior efficiency across diverse domains. Crucially, the gains are not limited to knowledge-intensive tasks (e.g., MMLU: $+3.4$; CMMLU: $+4.0$; MMLU-Pro: $+1.8$), where memory capacity is intuitively beneficial; we observe even more significant improvements in general reasoning (e.g., BBH: $+5.0$; ARC-Challenge: $+3.7$; DROP: $+3.3$) and code/math domains (e.g., HumanEval: $+3.0$; MATH: $+2.4$; GSM8K: $+2.2$).

Mechanistic analysis via LogitLens \[94\] and CKA \[54\] reveals the source of these gains: Engram relieves the backbone from reconstructing static knowledge in early layers, thereby increasing effective depth available for complex reasoning. Furthermore, by delegating local dependencies to lookups, Engram frees up attention capacity to focus on global context, enabling exceptional performance in long-context scenarios—substantially outperforming baselines on LongPPL \[36\] and RULER \[56\] (e.g., Multi-Query NIAH: $97.0$ vs. $84.2$; Variable Tracking: $89.0$ vs. $77.0$).

Finally, we establish infrastructure-aware efficiency as a first-class principle. Unlike MoE’s dynamic routing, Engram employs deterministic IDs to enable runtime prefetching, overlapping communication with computation. Empirical results show that offloading a 100B-parameter table to host memory incurs negligible overhead ($<3\%$). This demonstrates that Engram effectively bypasses GPU memory constraints, facilitating aggressive parameter expansion.

![](images/c3670417e213e0c29bfd10f14473cb44ca192640a183e046663245c1a5c7b9eb.webp)

Figure 1: **The Engram Architecture.** The module augments the backbone by retrieving static <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math>-gram memory and fusing it with dynamic hidden states via context-aware gating. This module is applied only to specific layers to decouple memory from compute, leaving the standard input embedding and un-embedding module intact.

# 2 Architecture

## 2.1 Overview

As shown in Figure 1, Engram is a conditional memory module designed to augment the Transformer backbone by structurally separating static pattern storage from dynamic computation. Formally, given an input sequence $X = (x_1, \dots, x_T)$ and hidden states $\mathbf{H}^{(\ell)} \in \mathbb{R}^{T \times d}$ at layer $\ell$, the module processes each position $t$ in two functional phases: **retrieval and fusion**. First, as detailed in Section 2.2, we extract and compress suffix $N$-grams to deterministically retrieve static embedding vectors via hashing. Subsequently, in Section 2.3, these retrieved embeddings are dynamically modulated by the current hidden state and refined via a lightweight convolution. Finally, we discuss the integration with multi-branch architectures in Section 2.4 and the system-level design in Section 2.5.

## 2.2 Sparse Retrieval via Hashed $N$-grams

The first phase maps local contexts to static memory entries, involving tokenizer compression and retrieving embeddings via deterministic hashing.

#### Tokenizer Compression

While $N$-gram models typically operate directly on tokenizer outputs, standard subword tokenizers prioritize *lossless reconstruction*, often assigning disjoint IDs to semantically equivalent terms (e.g., `Apple` vs. `apple`) \[71, 81\]. To maximize semantic density, we implement a vocabulary projection layer. Specifically, we pre-compute a surjective function $\mathcal{P}: V \to V'$ that collapses raw token IDs into canonical identifiers based on normalized textual equivalence (using NFKC \[4\], lowercasing, etc.). In practice, this process achieves a 23% reduction in the effective vocabulary size for a 128k tokenizer (see  Section C). Formally, for a token at position $t$, we map its raw ID $x_t$ to a canonical ID $x'_t = \mathcal{P}(x_t)$ to form the suffix $N$-gram $g_{t,n} = (x'_{t-n+1}, \dots, x'_t)$.

#### Multi-Head Hashing.

Directly parameterizing the combinatorial space of all possible $N$-grams is intractable. Following \[118\], we adopt a hashing-based approach. To mitigate collisions, we employ $K$ distinct hash heads for each $N$-gram order $n$. Each head $k$ maps the compressed context to an index within an embedding table $\mathbf{E}_{n,k}$ (of prime size $M_{n,k}$) via a deterministic function $\varphi_{n,k}$: $$\begin{equation}
    z_{t,n,k} \triangleq \varphi_{n,k}(g_{t,n}), \quad
    \mathbf{e}_{t,n,k} = \mathbf{E}_{n,k}[z_{t,n,k}].
\end{equation}$$ In practice, $\varphi_{n,k}$ is implemented as a lightweight multiplicative-XOR hash. We construct the final memory vector $\mathbf{e}_t \in \mathbb{R}^{d_{\text{mem}}}$ by concatenating all retrieved embeddings: $$\begin{equation}
    \mathbf{e}_t \triangleq \mathop{\Vert}_{n=2}^{N} \mathop{\Vert}_{k=1}^{K} \mathbf{e}_{t,n,k}.
\end{equation}$$

## 2.3 Context-aware Gating

The retrieved embeddings $\mathbf{e}_t$ serve as context-independent priors. Being static, however, they inherently lack contextual adaptability and may suffer from noise due to hash collisions or polysemy \[51\]. To enhance expressivity and resolve this ambiguity, we employ a context-aware gating mechanism inspired by Attention \[121, 6\]. Specifically, we utilize the current hidden state $\mathbf{h}_t$—which has aggregated global context via preceding attention layers—as a dynamic Query, while the retrieved memory $\mathbf{e}_t$ serves as the source for both Key and Value projections: $$\begin{equation}
    \mathbf{k}_t = \mathbf{W}_K \mathbf{e}_t, \quad \mathbf{v}_t = \mathbf{W}_V \mathbf{e}_t
\end{equation}$$ where $\mathbf{W}_K, \mathbf{W}_V$ are learnable projection matrices. To ensure gradient stability \[101\], we apply RMSNorm \[131\] to the Query and Key before computing the scalar gate $\alpha_t \in (0, 1)$: $$\begin{equation}
    \alpha_t = \sigma\left( \frac{\text{RMSNorm}(\mathbf{h}_t)^\top  \text{RMSNorm}(\mathbf{k}_t)}{\sqrt{d}} \right).
\end{equation}$$ The gated output is defined as $\tilde{\mathbf{v}}_t = \alpha_t \cdot \mathbf{v}_t$. This design enforces semantic alignment: if the retrieved memory $\mathbf{e}_t$ contradicts the current context $\mathbf{h}_t$, the gate $\alpha_t$ tends toward zero, effectively suppressing the noise.

Finally, to expand the receptive field and enhance the model’s non-linearity, we introduce a short, depthwise causal convolution \[47, 97\]. Let $\tilde{\mathbf{V}} \in \mathbb{R}^{T \times d}$ denote the sequence of gated values. Using a kernel size $w$ (set to 4), dilation $\delta$ (set to the max $N$-gram order) and SiLU activation \[34\], the final output $\mathbf{Y}$ is computed as: $$\begin{equation}
    \mathbf{Y} = \text{SiLU}\left( \text{Conv1D}( \text{RMSNorm}(\tilde{\mathbf{V}}) ) \right) + \tilde{\mathbf{V}},
\end{equation}$$ The Engram module is integrated into the backbone via a residual connection: $\mathbf{H}^{(\ell)} \leftarrow \mathbf{H}^{(\ell)} + \mathbf{Y}$, followed by the standard Attention and MoE. Crucially, Engram is not applied to every layer; its specific placement is optimized to balance modeling effectiveness against the system-level latency constraints detailed in Section 2.5.

![](images/84983d1c2e8bfdce8a512c303bfa7ad84064d4b5e91c1f7d0dfda6d7713869cc.webp)

Figure 2: **System implementation of Engram.** (a) Training Phase: The massive embedding tables are sharded across available GPUs. An All-to-All communication primitive is employed to retrieve active embedding rows across devices. (b) Inference Phase: Engram tables are offloaded to host memory. By exploiting the deterministic retrieval logic, the host asynchronously prefetches and transfers embeddings, overlapping communication with the on-device computation of preceding Transformer blocks.

## 2.4 Integration with Multi-branch Architecture

In this work, rather than standard single-stream connections \[52\], we adopt the advanced multi-branch architecture as our default backbone, chosen for its superior modeling capabilities \[77, 135, 126, 116\]. A defining characteristic of this architecture is the expansion of the residual stream into $M$ parallel branches, where information flow is modulated by learnable connection weights.

Although the Engram module is inherently topology-agnostic, adapting it to this multi-branch framework necessitates structural optimization to balance efficiency and expressivity. Specifically, we implement a parameter-sharing strategy: a single sparse embedding table and a Value projection matrix $\mathbf{W}_V$ are shared across all $M$ branches, whereas $M$ distinct Key projection matrices $\{\mathbf{W}_K^{(m)}\}_{m=1}^M$ are employed to enable branch-specific gating behaviors. For the $m$-th branch with hidden state $\mathbf{h}_t^{(m)}$, the branch-specific gating signal is computed as: $$\begin{equation}
    \alpha_t^{(m)} = \sigma\left( \frac{\text{RMSNorm}(\mathbf{h}_t^{(m)})^\top \text{RMSNorm}(\mathbf{W}_K^{(m)} \mathbf{e}_t)}{\sqrt{d}} \right).
\end{equation}$$ The retrieved memory is then modulated by these independent gates applied to the shared value vector: $\mathbf{u}_t^{(m)} = \alpha_t^{(m)} \cdot (\mathbf{W}_V \mathbf{e}_t)$. This design allows the linear projections (one $\mathbf{W}_V$ and $M$ distinct $\mathbf{W}_K^{(m)}$) to be fused into a single dense FP8 matrix multiplication, maximizing the compute utilization of modern GPUs. Unless otherwise stated, all experiments utilize this integration with Manifold-Constrained Hyper-Connections ($M=4$) \[126\].

## 2.5 System Efficiency: Decoupling Compute and Memory

Scaling model parameters is often constrained by the limited capacity of GPU high-bandwidth memory (HBM). However, unlike MoE which relies on runtime hidden states for dynamic routing, Engram employs a deterministic retrieval mechanism based solely on input token IDs, naturally decoupling parameter storage from computation. This predictability facilitates specialized optimization strategies for both training and inference, as illustrated in Figure 2.

During training, to accommodate large-scale embedding tables, we employ standard model parallelism by sharding the tables across available GPUs. An All-to-All communication primitive is used to gather active rows in the forward pass and dispatch gradients in the backward pass, enabling the total memory capacity to scale linearly with the number of accelerators.

During inference, this deterministic nature enables a prefetch-and-overlap strategy. Since memory indices are known prior to the forward pass, the system can asynchronously retrieve embeddings from abundant host memory via PCIe. To effectively mask communication latency, the Engram module is placed at specific layers within the backbone, leveraging the computation of preceding layers as a buffer to prevent GPU stalls. This necessitates a hardware-algorithm co-design strategy: while placing Engram deeper extends the compute window available for hiding latency, our ablation in Section 6.2 shows that modeling performance favors early intervention to offload local pattern reconstruction. Therefore, the optimal placement must simultaneously satisfy both modeling and system latency constraints.

Furthermore, natural language $N$-grams inherently follow a Zipfian distribution \[99, 1\], where a small fraction of patterns accounts for the vast majority of memory accesses. This statistical property motivates a Multi-Level Cache Hierarchy: frequently accessed embeddings can be cached in faster storage tiers (e.g., GPU HBM or Host DRAM), while the long tail of rare patterns resides in slower, high-capacity media (e.g., NVMe SSD). This stratification allows Engram to scale to massive memory capacities with minimal impact on effective latency.

![](images/56b62274513b51f98e7e4d80e11a5f4811479cee5e10f88120caa827019454ae.webp)

Figure 3: **Sparsity allocation and Engram scaling.** Left: Validation loss across allocation ratios <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>ρ</mi><annotation encoding="application/x-tex">\rho</annotation></semantics></math>. Two compute budgets are shown (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2</mn><mtext mathvariant="normal">e</mtext><mn>20</mn></mrow><annotation encoding="application/x-tex">2\text{e}20</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>6</mn><mtext mathvariant="normal">e</mtext><mn>20</mn></mrow><annotation encoding="application/x-tex">6\text{e}20</annotation></semantics></math> FLOPs). Both regimes exhibit a U-shape, with hybrid allocation surpassing Pure MoE. Right: Scaling behavior in the infinite-memory regime. Validation loss exhibits a log-linear trend with respect to the number of embeddings.

# 3 Scaling Laws and Sparsity Allocation

Engram, as an instantiation of conditional memory, is structurally complementary to the conditional computation provided by MoE experts. This section investigates the scaling properties of this duality and how to optimally allocate sparse capacity. Specifically, two key questions drive our research:

1.  **Allocation under Finite Constraints.** When total parameters and training compute are fixed (Iso-parameter and Iso-FLOPs), how should we split the sparse capacity between MoE experts and Engram embeddings?

2.  **Infinite Memory Regime.** Considering the non-scaling $\mathcal{O}(1)$ overhead of Engram, if the memory budget is relaxed or scaled aggressively, what scaling behavior does Engram exhibit by itself?

## 3.1 Optimal Allocation Ratio Between MoE and Engram

#### Compute-matched formulation.

We analyze the trade-off using three parameter metrics:

- $P_{\mathrm{tot}}$: total trainable parameters, excluding vocabulary embedding and LM head.

- $P_{\mathrm{act}}$: activated parameters per token. This quantity determines the training cost (FLOPs).

- $P_{\mathrm{sparse}} \triangleq P_{\mathrm{tot}} - P_{\mathrm{act}}$: the *inactive* parameters, which represents the “free” parameter budget available for scaling model size without incurring computational cost (e.g., unselected experts or unretrieved embeddings).

We keep $P_{\mathrm{tot}}$ and $P_{\mathrm{act}}$ fixed within each FLOPs budget, so that models have the same number of parameters and the same per-token FLOPs. For MoE, $P_{\mathrm{act}}$ is determined by the top-$k$ selected experts, while the parameters of non-selected experts contribute to $P_{\mathrm{sparse}}$. For Engram, only a constant number of slots are retrieved per token, so scaling the number of embedding slots increases $P_{\mathrm{tot}}$ without increasing per-token FLOPs.

#### Allocation ratio.

We define the allocation ratio $\rho\in[0,1]$ as the fraction of the inactive-parameter budget assigned to MoE expert capacity: $$\begin{equation}
P_{\mathrm{MoE}}^{(\mathrm{sparse
})} = \rho\, P_{\mathrm{sparse}}, 
\qquad
P_{\mathrm{Engram}} = (1-\rho)\, P_{\mathrm{sparse}}.
\end{equation}$$ Intuitively:

- $\rho=1$ corresponds to a pure MoE model (all inactive parameters are routed experts).

- $\rho<1$ reduces the number of routed experts and reallocates the freed parameters to Engram embedding slots.

#### Experimental protocol.

We evaluate this trade-off at two compute regimes and maintain a constant sparsity ratio $P_{\mathrm{tot}} / P_{\mathrm{act}} \approx 10$ across both settings:

- **$C=2\times 10^{20}$** FLOPs: $P_{\mathrm{tot}}\approx 5.7$B and $P_{\mathrm{act}}=568$M. The baseline ($\rho=1$) has a total of 106 experts.

- **$C=6\times 10^{20}$** FLOPs: $P_{\mathrm{tot}}\approx 9.9$B and $P_{\mathrm{act}}=993$M. The baseline ($\rho=1$) has a total of 99 experts.

For different $\rho$, we construct the corresponding model only by adjusting the number of routed experts and the number of Engram embedding slots. All runs use the identical training pipeline and optimization hyperparameters.

#### Results and Analysis.

Figure 3 (left) reveals a consistent U-shaped relationship between validation loss and the allocation ratio $\rho$. Remarkably, the Engram model achieves comparable performance to the pure MoE baseline ($\rho=100\%$) even when the MoE allocation is reduced to just $\rho \approx 40\%$ (i.e., a total of 46 experts for the 5.7B model and 43 experts for the 9.9B model). Furthermore, the pure MoE baseline proves suboptimal: reallocating roughly $20\%\text{--}25\%$ of the sparse parameter budget to Engram yields the best performance. Quantitatively, in the 10B regime ($C=6\times 10^{20}$), validation loss improves from $1.7248$ (at $\rho=100\%$) to $1.7109$ near the optimum of $\rho\approx 80\%$ ($\Delta=0.0139$). Crucially, the location of this optimum is stable across regimes ($\rho \approx 75\%\text{--}80\%$), suggesting a robust allocation preference across the examined scales (under fixed sparsity). This observed U-shape confirms the structural complementarity between the two modules:

- **MoE-dominated ($\rho \to 100\%$):** The model lacks dedicated memory for static patterns, forcing it to inefficiently reconstruct them through depth and computation.

- **Engram-dominated ($\rho \to 0\%$):** The model loses conditional computation capacity, hurting tasks that require dynamic, context-dependent reasoning; memory cannot replace computation in this regime.

## 3.2 Engram under Infinite Memory Regime

In Section 3.1, we optimized the allocation under a fixed parameter budget. We now explore the complementary setting: aggressive memory scaling. This investigation is motivated by Engram’s unique ability to decouple storage from compute detailed in Section 2.5.

#### Experimental protocol.

We utilize a fixed MoE backbone with $P_{\mathrm{tot}}\approx 3$B and $P_{\mathrm{act}}=568$M, trained for 100B tokens to ensure convergence. On top of this backbone, we attach an Engram table and sweep the number of slots $M$ from $2.58\times 10^5$ to $1.0\times 10^7$ (adding up to $\approx 13$ billion parameters). For baselines, we compare against OverEncoding \[59\], which integrates $N$-gram embeddings via averaging with the vocabulary embedding. We note that while other work such as SCONE \[129\] also investigates large-scale embeddings, it is primarily inference-focused and includes extra module (*f-gram model*) and additional training FLOPs, rendering it incompatible with the strict iso-compute constraints of this study.

#### Results.

Figure 3 (right) demonstrates that scaling the number of memory slots yields a clear and consistent improvement in validation loss. Across the explored range, the curve follows a strict power law (linear in log-space), indicating that Engram provides a predictable scaling knob: larger memory continues to pay off without requiring additional computation. Crucially, regarding scaling efficiency: while the direct averaging approach of OverEncoding benefits from larger memory tables, Engram unlocks much larger scaling potential from the same memory budget. Together with the allocation law in Section 3.1, these results validate that conditional memory serves as a distinct, scalable axis of sparse capacity that complements the conditional computation of MoE.

# 4 Large Scale Pre-training

@c l c \| c \| c c ! \>c@ & **Benchmark (Metric)** & **\# Shots** & **Dense-4B** & **MoE-27B** & **Engram-27B** & **Engram-40B**\
& \# Total Params & & 4.1B & 26.7B & 26.7B & 39.5B\
& \# Activated (w/o token embed) & & 3.8B & 3.8B & 3.8B & 3.8B\
& \# Trained Tokens & & 262B & 262B & 262B & 262B\
& \# Experts (shared + routed, top-$k$) & & - & $2+72$ (top-6) & $2+55$ (top-6) & $2+55$ (top-6)\
& \# Engram Params & & - & - & 5.7B & 18.5B\
& Pile (loss) & - & 2.091 & 1.960 & **1.950** & 1.942\
& Validation Set (loss) & - & 1.768 & 1.634 & **1.622** & 1.610\
& MMLU (Acc.) & 5-shot & 48.6 & 57.4 & **60.4** & 60.6\
& MMLU-Redux (Acc.) & 5-shot & 50.7 & 60.6 & **64.0** & 64.5\
& MMLU-Pro (Acc.) & 5-shot & 21.1 & 28.3 & **30.1** & 31.3\
& CMMLU (Acc.) & 5-shot & 47.9 & 57.9 & **61.9** & 63.4\
& C-Eval (Acc.) & 5-shot & 46.9 & 58.0 & **62.7** & 63.3\
& AGIEval (Acc.) & 0-shot & 29.1 & 38.6 & **41.8** & 45.9\
& ARC-Easy (Acc.) & 25-shot & 76.8 & 86.5 & **89.0** & 90.1\
& ARC-Challenge (Acc.) & 25-shot & 59.3 & 70.1 & **73.8** & 76.4\
& TriviaQA (EM) & 5-shot & 33.0 & 48.8 & **50.7** & 51.8\
& TriviaQA-ZH (EM) & 5-shot & 62.8 & 74.8 & **76.3** & 77.9\
& PopQA (EM) & 15-shot & 15.1 & 19.2 & **19.4** & 21.2\
& CCPM (Acc.) & 0-shot & 72.2 & 79.6 & **87.1** & 87.7\
& BBH (EM) & 3-shot & 42.8 & 50.9 & **55.9** & 57.5\
& HellaSwag (Acc.) & 0-shot & 64.3 & 71.8 & **72.7** & 73.1\
& PIQA (Acc.) & 0-shot & 63.8 & 71.9 & **73.5** & 76.5\
& WinoGrande (Acc.) & 5-shot & 64.0 & 67.6 & **67.8** & 68.1\
& DROP (F1) & 1-shot & 41.6 & 55.7 & **59.0** & 60.7\
& RACE-Middle (Acc.) & 5-shot & 72.4 & 80.9 & **82.8** & 83.3\
& RACE-High (Acc.) & 5-shot & 66.0 & 75.4 & **78.2** & 79.2\
& C3 (Acc.) & 0-shot & 57.7 & 60.1 & **63.6** & 61.8\
& HumanEval (Pass@1) & 0-shot & 26.8 & 37.8 & **40.8** & 38.4\
& MBPP (Pass@1) & 3-shot & 35.4 & 46.6 & **48.2** & 46.2\
& CruxEval-i (EM) & 0-shot &27.6&30.7 & **32.2** & 36.2\
& CruxEval-o (EM) & 0-shot &28.7&34.1 & **35.0** & 35.3\
& GSM8K (EM) & 8-shot & 35.5 & 58.4 & **60.6** & 62.6\
& MGSM (EM) & 8-shot & 27.0 & 46.8 & **49.4** & 52.4\
& MATH (EM) & 4-shot & 15.2 & 28.3 & **30.7** & 30.6\

With the proposed Engram architecture and the empirically derived allocation law, we scale Engram to the multi-billion parameter to validate its efficacy in real-world language model pre-training. Specifically, we train four models: (1) **Dense-4B** (4.1B total parameters), (2) **MoE-27B** (26.7B total parameters), (3) **Engram-27B** (26.7B total parameters), and (4) **Engram-40B** (39.5B total parameters). All models are trained using an identical data curriculum (same token budget and order) and are strictly matched in the number of activated parameters.

## 4.1 Experimental Setup

#### Training Data and Model Configurations

All models are pre-trained on a corpus of 262 billion tokens and we utilize the tokenizer from DeepSeek-v3 \[86\] with a vocabulary size of 128k. For modeling, to ensure a controlled comparison, we adhere to a consistent default setting across all models unless explicitly stated otherwise. We utilize a 30-block Transformer with a hidden size of 2560. Each block integrates a Multi-head Latent Attention (MLA) \[29\] with 32 heads, connected to FFNs via mHC \[126\] with an expansion rate of 4. All models are optimized using Muon \[62, 88\]; detailed hyperparameters are listed in the Section A. We instantiate four distinct models:

- **Dense-4B** serves as the baseline model. It utilizes the backbone architecture described above, incorporating a standard dense FFN into every block.

- **MoE-27B** replaces the standard dense FFN with a DeepSeekMoE module \[27\]. Configured with 72 routed experts and 2 shared experts (activating the top-$k=6$ routed experts per token), this model scales to 26.7B total parameters while maintaining the same activated parameters as Dense-4B.

- **Engram-27B** is strictly derived from the **MoE-27B** architecture to ensure fair comparison. We reduce the number of routed experts from 72 to 55 and reallocate the freed parameters to a 5.7B-parameter embedding module ($\rho=74.3\%$), keeping the total model size constant at 26.7B. Regarding the Engram configuration, we instantiate the module at layers 2 and 15 and set the maximum $N$-gram size to 3, the number of heads to 8, and the dimension to 1280. For optimization, the embedding parameters are updated using Adam \[67\] with a learning rate scaled by $5\times$ and no weight decay, while the convolution parameters are initialized to zero to strictly preserve the identity mapping at the start of training.

- **Engram-40B** retains the same backbone and computation budget as Engram-27B but scales the sparse embedding module to 18.5B parameters (totaling 39.5B parameters). This model is designed to investigate the scaling properties of Engram.

#### Evaluation Protocol

We evaluate models on a diverse suite of benchmarks spanning language modeling, knowledge, reasoning, reading comprehension, and code/math. For each benchmark, we follow standard prompting protocols and evaluation metrics.

- **Language Modeling:** We report loss on the test set of The Pile \[39\] and an validation set drawn from the same distribution as the training data.

- **Knowledge & Reasoning:** MMLU \[54\], MMLU-Redux \[41\], MMLU-Pro \[124\], CMMLU \[82\], C-Eval \[57\], AGIEval \[134\], ARC-Easy/Challenge \[20\], TriviaQA \[63\], TriviaQA-ZH (internal), PopQA \[90\], CCPM \[80\], BBH \[115\], HellaSwag \[130\], PIQA \[12\], and WinoGrande \[107\].

- **Reading Comprehension:** DROP \[33\], RACE (Middle/High) \[74\], and C3 \[114\].

- **Code & Math:** HumanEval \[17\], MBPP \[5\], CruxEval \[48\], GSM8K \[21\], MGSM \[111\], and MATH \[55\].

## 4.2 Experimental Results

Table 1 summarizes the main results. First, consistent with prior literature \[109, 53, 14\], sparse architectures demonstrate superior scaling laws compared to dense models. Under the same training compute budget, all three sparse variants (MoE-27B, Engram-27B/40B) significantly outperform the iso-FLOPs Dense-4B baseline across all benchmarks.

More importantly, Engram-27B consistently improves over the iso-parameter and iso-FLOPs MoE-27B baseline. Interestingly, these gains are not limited to knowledge-intensive tasks (e.g., MMLU: +3.0, MMLU-Pro: +1.8, CMMLU: +4.0), where memory capacity is intuitively beneficial. We observe even more significant improvements in general-reasoning domains (e.g., BBH: +5.0, ARC-Challenge: +3.7, DROP: +3.3), as well as code and mathematical reasoning (e.g., HumanEval: +3.0, MBPP: +1.6, GSM8K: +2.2, MATH: +2.4). To reduce the impact of benchmark noise and to visualize training dynamics, we provide full benchmark trajectories during pre-training in Section B. These results support our hypothesis that introducing a dedicated knowledge lookup primitive improves representation efficiency beyond what can be achieved by allocating the entire sparse budget to conditional computation.

Finally, scaling to Engram-40B further reduces pre-training loss and improves performance across most benchmarks. Although it does not yet strictly dominate Engram-27B on every task, this is likely an artifact of under-training. We observe that the training loss gap between Engram-40B and the baselines continues to widen towards the end of training, suggesting that the expanded memory capacity has not yet fully saturated within the current token budget.

| **Model** | **LongPPL (32k)** | **RULER (32k)** |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-5 (l)6-13 | Perplexity ($\downarrow$) | NIAH Accuracy ($\uparrow$) | Other Tasks ($\uparrow$) |  |  |  |  |  |  |  |  |  |
| 2-5 (lr)6-9 (l)10-13 | Book | Paper | Code | L-CoT | S | MK | MV | MQ | VT | CWE | FWE | QA |
| MoE-27B *(50k, 1.63)* | 4.38 | 2.91 | 2.49 | 14.16 | **100.0** | 88.0 | 92.7 | 84.2 | 77.0 | <u>4.5</u> | 73.0 | 34.5 |
| Engram-27B *(41k, 1.66)* | 4.37 | 2.92 | 2.50 | 14.26 | <u>99.6</u> | 88.3 | 93.0 | 89.5 | 83.2 | 3.8 | 99.6 | **44.0** |
| Engram-27B *(46k, 1.63)* | <u>4.19</u> | <u>2.84</u> | <u>2.45</u> | <u>13.59</u> | 97.6 | <u>89.0</u> | <u>95.5</u> | **97.0** | <u>87.2</u> | 4.3 | <u>98.6</u> | 37.5 |
| Engram-27B *(50k, 1.62)* | **4.14** | **2.82** | **2.44** | **13.41** | 99.3 | **89.3** | **96.5** | **97.0** | **89.0** | **5.9** | **99.3** | <u>40.5</u> |

Table 2: **Long-context performance comparison.** Parenthetical values (e.g. *(50k, 1.62)*) denote the pre-training steps and the corresponding loss prior to the long-context extension. Two key findings: (1) With only 82% of the pre-training FLOPs (41k vs. 50k), Engram-27B matches the baseline’s LongPPL \[36\] performance while achieving significantly higher accuracy on RULER \[56\]; (2) Under both iso-pretraining-loss (46k) and iso-pretraining-FLOPs (50k) settings, Engram-27B substantially outperforms the baseline across all metrics. **Bold** indicates the best and <u>underline</u> the second.

# 5 Long Context Training

By offloading local dependency modeling to static lookups, the Engram architecture preserves valuable attention capacity for managing global context. In this section, we empirically verify this structural advantage by conducting long-context extension training \[40, 98\]. Through a rigorous evaluation protocol that isolates architectural contributions from base model capabilities, we demonstrate that Engram yields significant gains in long-range retrieval and reasoning tasks.

## 5.1 Experimental Setup

#### Training Details.

To enable long-context capabilities, we adopt the context expansion strategy introduced in DeepSeek-V3 \[86\]. Following the pre-training stage, we apply YaRN \[98\] for context window extension in a 32768-token context training stage for 5,000 steps (30B tokens of high-quality, long-context data). The hyper-parameters are scale $s=10, \alpha=1,\beta=32$ and the scaling factor $f=0.707$.

#### Model Configurations.

We compare context extensions across four distinct model configurations. We utilize the final pre-training checkpoints (50k steps) for both MoE-27B and Engram-27B. Additionally, to rigorously benchmark architectural efficiency, we select two intermediate checkpoints for Engram-27B at 41k and 46k steps. Despite differing initialization stages, all variants undergo *the exact same* context extension training protocol. Crucially, Engram-27B (46k) is selected because it exhibits the same pre-training loss as the fully trained MoE-27B (50k). This creates a controlled "Iso-Loss" setting, ensuring that any performance divergence during context extension is attributable to the architecture rather than the starting quality of the model.

#### Evaluation Benchmarks.

We assess long-context performance using LongPPL \[36\] and RULER \[56\]. For LongPPL, we construct evaluation sets spanning four categories: long books, research papers, code repositories, and long chain-of-thought (CoT) trajectories. For RULER, we evaluate on 14 subsets aggregated into 8 categories: Single (S), Multi-keys (MK), Multi-values (MV) and Multi-queries (MQ) Needle-in-a-Haystack; Multi-hop Variable Tracking (VT), Common Words Extraction (CWE), Frequent Words Extraction (FWE), and Question Answering (QA).

## 5.2 Experimental Results

The evaluation results are summarized in Table 2. To accurately assess the contribution of the Engram architecture, our analysis proceeds in two steps: first, decoupling the impact of base model capability from architectural design, and second, conducting a controlled analysis.

**1. Long-Context Capability Beyond Attention Mechanics.** While attention mechanisms and positional encoding provide the structural basis for context processing \[113, 102, 127, 125\], our results indicate that long-context performance is not solely determined by architectural priors. Observing the trajectory of Engram (41k $\rightarrow$ 50k), we find that long-context performance improves monotonically with pre-training progression, even when controlling for identical model architecture and a fixed computational budget during the context extension stage. This suggests that long-context performance is intrinsically coupled with the general modeling ability of the base model. Consequently, a rigorous architectural comparison must control for this confounding variable by aligning base model loss, rather than merely aligning training steps.

**2. Architectural Superiority under Controlled Settings.** Guided by the principle above, we benchmark Engram against the MoE baseline. When controlling for base capability, the efficiency gains of the Engram module become evident:

- **Iso-Loss Setting (46k vs. Baseline):** This setting strictly isolates architectural efficiency. When comparing Engram-27B (46k) against the fully trained MoE-27B (50k)—models aligned on pre-training loss—Engram demonstrates significant gains. Specifically, it outperforms the baseline on complex retrieval tasks (e.g., Multi-Query NIAH: $97.0$ vs. $84.2$; VT: $87.2$ vs. $77.0$).

- **Iso-FLOPs Setting (50k vs. Baseline):** Under the standard iso-compute budget, Engram-27B (50k) further widens this gap, establishing the highest performance across the board.

- **Extreme Setting ($\approx82\%$ Compute):** Even the early-stopped Engram-27B (41k) remains highly competitive against the fully trained MoE-27B (50k). It matches the baseline on LongPPL and surpasses it on RULER, underscoring the intrinsic superiority of the Engram architecture.

![](images/d8496c7bf8cdca0e96457d2efdb5ed11b9c28cbaf6c50283152efe02ec2e39fd.webp)

Figure 4: **Analysis of representational alignment and convergence speed.** (a) Layer-wise KL Divergence via LogitLens [94]. The consistently lower divergence in early layers indicates that Engram accelerates prediction convergence. (b-c) Similarity heatmap computed by CKA [69]. The distinct upward shift of the high-similarity diagonal demonstrates that =Engram’s shallow layers are functionally equivalent to deeper layers of the MoE model, effectively increasing the model’s depth.

| **Layer** | **Latent State Translation** | **Explanation** |
|:--:|:---|:---|
| 1-2 | : Country in the United Kingdom | **Wales** |
| 3 | : Country in Europe | **Wales** |
| 4 | : Title held by female sovereigns in their own right or by queens consort | **Princess of Wales** (unspecific) |
| 5 | : Title given to the wife of the Prince of Wales (and later King) | **Princess of Wales** (unspecific) |
| 6 | : Diana, Princess of Wales (1961-1997), the first wife of Prince Charles, Prince of Wales, who was famous for her beauty and humanitarian work | **Diana, Princess of Wales** |

Table 3: **Entity resolution example reproduced from** \[44\]. This table illustrates how LLMs gradually integrate context tokens through layers of attention and FFNs to construct the internal representation of the entity: `‘‘Diana, Princess of Wales’’`. The “Latent State Translation” column displays the automatically generated text for the last token: `‘‘Wales’’` by PatchScope \[44\], while the “Explanation” column presents the manual interpretation provided by the original authors.

# 6 Analysis

In this section, we investigate the internal mechanisms of Engram, including its effective depth (Section 6.1), core module design (Section 6.2), and parametric sensitivity (Section 6.3). Additionally, we evaluate the inference throughput with offloading (Section 6.4) and conclude with a case study (Section 6.5).

## 6.1 Is Engram functionally equivalent to increasing the model’s depth?

Current LLMs lack a dedicated knowledge lookup primitive and they rely on computation to simulate memory recall. As shown in Table 3, to recognize the entity $\texttt{"Diana,\,Princess\;of\;Wales"}$, an LLM must consume multiple layers of Attention and FFNs to progressively compose features \[84, 44, 2\], a process that could theoretically be identified via a knowledge lookup operation.

Given this, we posit that by equipping the model with an explicit knowledge lookup capability, Engram effectively mimics an increase in model depth by relieving the model of the early stages of feature composition. To validate this hypothesis, we employ two mechanistic interpretability tools: LogitLens \[94, 7\] and Centered Kernel Alignment analysis (CKA) \[69, 28\].

### 6.1.1 Accelerated Prediction Convergence

We first analyze the evolution of predictions across layers using LogitLens \[94\]. By projecting each intermediate layer’s hidden state with the final LM Head, we compute the Kullback–Leibler divergence \[72\] between the intermediate output distribution and the model’s final output distribution. This metric quantifies how close a latent representation is to being “prediction-ready” \[25, 7\].

Figure 4 (a) reports the layer-wise KL divergence. Compared to the MoE baseline, both Engram variants exhibit systematically smaller KL divergence, with the most pronounced gap appearing in the early blocks. The steeper descent in the Engram curves indicates that the model finishes feature composition much faster. This observation aligns with our hypothesis: by accessing external knowledge explicitly, Engram reduces the computational steps required, thereby reaching high-confidence, valid predictions earlier in the network hierarchy.

### 6.1.2 Representational Alignment and Effective Depth

To further investigate whether Engram layers semantically correspond to deeper layers of the baseline, we employ Centered Kernel Alignment (CKA), a widely established metric for comparing representational structures \[69, 70\]. Given two sets of representations $X$ and $Y$ (e.g., activations from different models or layers), CKA is defined as: $$\begin{equation}
    \text{CKA}(K, L) = \frac{\text{HSIC}(K, L)}{\sqrt{\text{HSIC}(K, K)\text{HSIC}(L, L)}}
\end{equation}$$ where $K = XX^\top$ and $L = YY^\top$ denote the Gram matrices (using a linear kernel) and HSIC is Hilbert-Schmidt Independence Criterion \[46\]. We employ a minibatch implementation with an unbiased estimator of HSIC \[28\] and evaluate on the Few-NERD dataset \[31\], extracting hidden states corresponding to the final token of named entities.

To rigorously quantify the layer-wise correspondence, we first compute the pairwise CKA similarity matrix $S \in [0, 1]^{L \times L}$, where $L$ is the number of layers. We then introduce a soft alignment index $a_j$, defined as the weighted centroid of the top-$k$ most similar MoE layers for each Engram layer $j$: $$\begin{equation}
    a_j = \frac{\sum_{i \in \mathcal{I}_j} S_{i,j} \cdot i}{\sum_{i \in \mathcal{I}_j} S_{i,j}}, \quad \text{where } \mathcal{I}_j = \mathop{\text{argtop}k}_{i} (S_{i,j}).
\end{equation}$$ Here, $S_{i,j}$ denotes the similarity score between MoE layer $i$ and Engram layer $j$. The index $a_j$ serves as a robust proxy for the “effective MoE depth” corresponding to Engram layer $j$, utilizing top-$k$ filtering (with $k=5$) to mitigate low-similarity noise.

Figure 4 (b)–(c) visualize the similarity heatmaps overlayed with the soft alignment curve (dashed white line). We observe a distinct upward shift from the diagonal, meaning that $a_j > j$ for a wide range of layers. For instance, the representations formed at layer 5 of Engram-27B align most closely with those at approximately layer 12 of the MoE baseline.

The consistent off-diagonal shift, which aligns with the LogitLens results (Section 6.1.1), confirms that Engram achieves deeper representations at earlier layers. This validates our central hypothesis: by bypassing early-stage feature composition via explicit lookups, Engram is functionally equivalent to increasing the model’s effective depth.

![](images/04b38742900d9f7420f31835594ae8706df1a8e65c9136b33dd3333e8003b05e.webp)

Figure 5: **Architecture ablation results.** We compare the 3B MoE baseline against Engram variations in two settings: (1) Layer Sensitivity (dark blue curve): Sweeping the insertion depth of a single Engram module confirms that early injection (Layer 2) is optimal, whereas efficacy degrades in deeper layers. (2) Component Ablation (Right Markers): Removing sub-modules from the reference configuration demonstrates the importance of multi-branch integration, tokenizer compression, and context-aware gating.

## 6.2 Structural Ablation and Layer Sensitivity

In this section, we ablate Engram under a controlled setting to investigate the effectiveness of each key module design. Unless otherwise specified, the backbone is a 12-layer 3B MoE model (0.56B activated parameters) trained for 100B tokens. Figure 5 reports validation loss. The dashed orange line denotes the 3B MoE baseline (Val Loss $=1.808$).

#### Reference configuration.

We augment the backbone with a fixed 1.6B-parameter Engram memory. Our reference model uses $\{2,3\}$-grams and inserts Engram at Layers 2 and 6, achieving Val Loss $=1.768$, a substantial improvement over the MoE baseline ($\Delta=0.04$). All structural ablations below are defined relative to this reference.

#### Where should memory be injected?

To study depth sensitivity, we keep the Engram budget fixed (1.6B) but consolidate it into a single Engram module, and sweep its insertion layer from 1 to 12 (dark blue “Layer Sweep” curve in Figure 5). This experiment exposes an inherent trade-off in Engram placement.

**A placement trade-off.** Injecting Engram early allows it to offload local pattern reconstruction before the backbone expends computational depth, aligning with the backbone’s natural hierarchical processing \[117, 44, 84, 2\]. However, this incurs a cost in gating precision: early hidden states have not yet aggregated sufficient global context via attention, and the parallel branches lack the representational divergence required for fine-grained modulation \[126, 135\]. Consequently, optimal placement requires balancing (i) offloading static local patterns early and (ii) utilizing stronger contextual queries for gating later.

The sweep shows that Layer 2 achieves the best single-layer performance (Val Loss $= 1.770$), outperforming Layer 1 and degrading as the insertion point moves deeper. This indicates that one round of attention is already sufficient to provide a meaningfully contextualized $\mathbf{h}_t$ for gating, while still being early enough to replace the backbone’s bottom-layer local aggregation.

While Layer 2 is optimal under a single injection constraint, we find that dividing the same 1.6B memory into two smaller modules (achieved by reducing the embedding dimension $d_{\text{mem}}$) and placing them at Layers 2 and 6 performs even better (Val Loss $=1.768$). This layered design reconciles the trade-off by combining early intervention with rich, late-stage contextual gating. More importantly, layered insertion also provides a practical system advantage, enabling better utilization of the memory hierarchy as discussed in Section 2.5.

#### Which components matter?

Starting from the reference configuration, we ablate individual design choices while keeping the Engram parameter budget fixed. Results are denoted by markers in Figure 5. We find that three components yield the most significant gains: (i) branch-specific fusion within the multi-branch backbone, (ii) context-aware gating, and (iii) tokenizer compression. Removing any of these causes the largest regressions in validation loss. Specifically, for the “w/o multi branch” ablation, we retain the mHC backbone structure but replace the branch-specific gating with a single Engram fusion applied to the hidden states after the pre-mapping $\mathcal{H}^{pre}$ \[126\].

Other changes have smaller effects: removing the lightweight depthwise convolution only marginally degrades performance. Allocating capacity to 4-grams is slightly suboptimal under a fixed 1.6B budget—likely because it dilutes capacity from the more frequent 2/3-gram patterns—though we do not rule out that higher-order $N$-grams become beneficial at larger memory scales.

## 6.3 Sensitivity Analysis

![](images/c325eed287e8a5130c64cf4723a3419f63d40253f2e14fdffdf9dc4ac3ff1ea4.webp)

Figure 6: **Retained performance under Engram ablation.** Factual knowledge relies heavily on the Engram module, whereas reading comprehension is largely preserved by the backbone.

To characterize the functional contribution of the Engram module, we evaluate the model by completely suppressing the sparse embedding output during inference while keeping the backbone unchanged. Crucially, this post-hoc ablation induces a **training–inference inconsistency**, potentially introducing noise in complex, mixed-capability tasks. Consequently, we prioritize the analysis of *Factual Knowledge* and *Reading Comprehension*—the two extremes of the sensitivity spectrum—which exhibit the highest signal-to-noise ratio under this stress test.

As shown in Figure 6, the results reveal a sharp functional dichotomy. Factual knowledge benchmarks suffer a catastrophic collapse, retaining only 29–44% of the original performance (e.g., TriviaQA at 29%), confirming that the Engram module acts as the primary repository for parametric knowledge. Conversely, reading comprehension tasks are remarkably resilient, retaining 81–93% (e.g., C3 at 93%), suggesting that context-grounded tasks rely primarily on the backbone’s attention mechanism rather than Engram.

## 6.4 System Efficiency

A pivotal system advantage of Engram over routing-based MoE is that its sparse activations are addressed by explicit, static hash IDs. This yields a strictly deterministic memory access pattern: indices for the next Engram lookup are fixed once the token sequence is known and can be computed before the corresponding layer executes.

#### Experimental Setup.

We implemented an inference harness based on nano-vLLM[^1]—a streamlined prototype of the industry-standard vLLM engine \[73\]. To obtain a clean latency baseline without the confounding communication patterns of Expert Parallel in MoE, we benchmark on two dense backbones (Dense-4B and Dense-8B). We insert a massive 100B-parameter Engram layer into the second Transformer block, with the entire embedding table resident in host DRAM. During inference, the system prefetches embeddings for the Engram layer asynchronously, overlapping the PCIe transfer with the computation of the first block.

| **Experimental Setup** |                              |                        |
|:-----------------------|:-----------------------------|:----------------------:|
| *Hardware*             | NVIDIA H800                  |                        |
| *Workload*             | 512 Sequences                |                        |
| *Sequence Length*      | Uniform$(100, 1024)$         |                        |
| **Throughput Results** |                              |                        |
| **Base Model**         | **Configuration**            | **Throughput (tok/s)** |
| 4B-Dense               | Baseline                     |        9,031.62        |
|                        | \+ 100B Engram (CPU Offload) |        8,858.28        |
| 8B-Dense               | Baseline                     |        6,315.52        |
|                        | \+ 100B Engram (CPU Offload) |        6,140.02        |

Table 4: **End-to-end Inference Throughput**. We measure infernece throughput with a 100B-parameter Engram layer entirely offloaded to host memory.

#### Results.

As detailed in Table 4, offloading a 100B-parameter embedding table incurs a negligible throughput penalty, peaking at only $2.8\%$ on the 8B backbone. This confirms that the compute intensity of early dense blocks provides a sufficient temporal window to mask the retrieval latency. Crucially, the effective communication volume per step scales with the number of activated slots rather than the total embedding table size.

Crucially, this experiment serves as a conservative baseline. While the hierarchical design in Section 2.5 exploits Zipfian locality to cache frequent items in HBM, our experimental setup forces *all* retrievals to traverse the PCIe bus from host memory. The fact that this baseline retrieval strategy yields minimal overhead strongly suggests that a fully optimized, locality-aware implementation would incur negligible throughput penalty.

## 6.5 Case Study: Gating Visualization

In Section 2.3, we introduced the context-aware gating mechanism, designed to dynamically modulate the integration of retrieved static memory into the backbone. To empirically validate whether Engram behaves as intended, we visualize the gating scalar $\alpha_t$ of Engram-27B[^2] across various samples in Figure 7.

The results demonstrate a distinct pattern of selectivity. The gating mechanism consistently activates (shown in red) upon completing local, static patterns. In English, we observe strong activations on multi-token named entities (e.g., “Alexander the Great”, “the Milky Way”) and formulaic phrases (e.g., “By the way”, “Princess of Wales”). This behavior generalizes effectively across languages. In the Chinese examples, Engram identifies and retrieves distinct idiomatic expressions and historical entities, such as “Four Great Inventions” (**四大发明**) and “Zhang Zhongjing” (**张仲景**). These qualitative results confirm that Engram successfully identifies and handles stereotyped linguistic dependencies, effectively relieving the Transformer backbone from memorizing these static associations.

![](images/73a6d1b5fd035a0928605768886d228483d495cc4f00b79d0312bdd9b5dabcee.webp)

Figure 7: **Visualization of the gating mechanism of Engram.** The heatmap intensity corresponds to the magnitude of the gating scalar <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>α</mi><mi>t</mi></msub><mo>∈</mo><mo stretchy="false" form="prefix">[</mo><mn>0</mn><mo>,</mo><mn>1</mn><mo stretchy="false" form="postfix">]</mo></mrow><annotation encoding="application/x-tex">\alpha_t \in [0, 1]</annotation></semantics></math>, where darker red indicates stronger activation. Because Engram operates on suffix <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math>-grams (here <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>N</mi><mo>=</mo><mn>3</mn></mrow><annotation encoding="application/x-tex">N=3</annotation></semantics></math>), a high activation on a specific token <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>x</mi><mi>t</mi></msub><annotation encoding="application/x-tex">x_t</annotation></semantics></math> implies that the preceding tokens culminating in that token (e.g., the phrase ending at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>t</mi><annotation encoding="application/x-tex">t</annotation></semantics></math>) are recognized as a static pattern effectively retrieved from memory.

# 7 Related Work

#### $N$-gram Modeling and Embedding Scaling.

Originating from Shannon’s framework \[108\], $N$-gram models rely on local history to predict tokens, traditionally employing smoothing techniques \[68, 3\] to mitigate data sparsity. Despite the paradigm shift toward neural architectures \[8\] for capturing long-range dependencies, the computational efficiency of $N$-gram lookups has been preserved in modern representation learning, as exemplified by seminal works like FastText \[13\].

Recently, this paradigm has resurged as *embedding scaling*. While architectures such as Per-Layer Embeddings \[42\], STEM \[106\], L3 \[120\] and DeepEmbed \[105\] expand capacity via massive tables, a distinct line of pioneering research—most relevant to our approach—integrates compositional $N$-gram structures directly into the representation space. N-Grammer \[104\] directly augments the transformer architecture with $N$-gram that are constructed from a discrete latent text representation, while \[38\] demonstrates the effectiveness of $N$-gram for speech recognition. SuperBPE \[89\] and SCONE \[129\] explicitly target high-frequency patterns: the former by merging multi-word expressions into “superword” tokens, and the latter via an auxiliary encoding model. In parallel, OverEncoding \[59\] and Byte Latent Transformer (BLT) \[96\] adopt hash $N$-gram embeddings to capture local dependencies at the token and byte levels, respectively. These studies collectively demonstrate the efficacy of scaling parameters through $N$-gram representations with minimal computational overhead. While these approaches offer significant gains in their respective settings, our work diverges fundamentally in two key dimensions.

- First, regarding modeling and evaluation protocols. Prior approaches often treat $N$-gram embeddings as external augmentations without validating their efficiency under strictly fair comparison protocols. For instance, SCONE \[129\] is inference-focused and relies on auxiliary modules that incur additional training FLOPs. Similarly, OverEncoding \[59\] fails to yield meaningful improvements on sparse MoE backbones even under a non-isoparametric setting. In contrast, we treat conditional memory as a first-class modeling primitive instantiated via the carefully designed Engram module. By rigorously evaluating this design within our *Sparsity Allocation* framework, we demonstrate its clear advantage over strictly iso-parameter and iso-FLOPs MoE baselines.

- Second, from a system perspective, we advocate for algorithm-system co-design. Existing approaches place embeddings strictly at the input layer (Layer 0), which inherently serializes memory access and computation \[129, 59\]. Engram, conversely, strategically injects memory into deeper layers to enable communication-computation overlap. Furthermore, by exploiting the inherent Zipfian distribution of $N$-grams, we could maximize the utility of the hardware memory hierarchy. This holistic design allows Engram to scale to massive parameters with negligible inference overhead.

#### High-Cardinality Categorical Embeddings.

A closely related representation problem arises in large-scale recommender systems, where models learn embeddings for hundreds of categorical features whose vocabularies may contain millions to billions of IDs \[22\]. Prior work improves the parameter–accuracy and memory-access trade-offs through multi-hash and compositional representations \[118, 110\], frequency-aware hashing and collision management  \[132, 119, 133\], frequency- or importance-adaptive capacity allocation  \[45, 61, 85\], and structured compression based on quantization, tensor decomposition, or shared memory layouts  \[64, 128, 30\]. Other approaches share representations across multiple categorical fields  \[22\], generate embeddings without explicit tables  \[65\], or replace arbitrary item IDs with learned semantic identifiers  \[103, 112\]. Engram shares with this literature the challenge of representing an extremely large discrete key space under a highly skewed access distribution, but differs in constructing keys from ordered textual $N$-grams and injecting the retrieved representations into intermediate Transformer layers through context-aware gating.

#### Mixture-of-Experts.

MoE architectures decouple model capacity from computational cost by conditionally activating a sparse subset of experts per token, a paradigm introduced by \[109\]. Subsequent innovations such as GShard \[79\], BASE \[100\], Switch Transformer \[37\] and GLaM \[32\] enabled super-linear parameter scaling while maintaining constant inference costs. More recently, DeepSeek-MoE \[27\] demonstrated superior efficiency, significantly outperforming dense models with equivalent active parameters via fine-grained expert segmentation and shared expert isolation. Adopting this architecture, state-of-the-art models such as DeepSeek-V3 \[86\] and Kimi-k2 \[66\] have further pushed total parameters to hundreds of billions scale.

#### Memory Network.

Research on memory-augmented networks aims to expand model capacity without a proportional increase in computational cost, broadly categorized into parametric and non-parametric approaches. Parametric memory methods, such as PKM \[75\], PEER \[53\], Selfmem \[19\], Memory+ \[10\] and UltraMem \[58, 60\], integrate large-scale, sparse key-value stores directly into the model layers, thereby significantly increasing capacity with negligible impact on FLOPs. Conversely, non-parametric memory approaches like REALM \[50\], RETRO \[14, 122\], CoG \[76, 16\] and PlugLM \[18\] decouple knowledge storage from model processing, treating the external memory as an editable and scalable key-value store that allows the model to adapt to evolving information without expensive retraining.

#### Mechanisms of Knowledge Storage.

Parallel to capacity scaling, substantial research has scrutinized the internal mechanisms governing how Transformers encode and retrieve factual knowledge. The Feed-Forward Networks (FFNs) are widely hypothesized to function as Key-Value memories \[43\]. Under this framework, the first layer acts as a pattern detector ("keys") while the second layer projects specific information into the residual stream ("values"). This modularity is evidenced by the identification of specific “knowledge neurons” responsible for storing distinct facts \[26\]. Further validation is provided by causal tracing methodologies, which map the information flow of factual recall to specific FFN layers \[91\]. These insights have enabled precise model editing algorithms such as ROME \[91\] and MEMIT \[92\], which allow for the direct update of factual associations without retraining. Moreover, investigations into internal representations, such as those in Othello-GPT \[83\], suggest that these storage mechanisms may facilitate the emergence of structured “world models” rather than mere statistical memorization.

# 8 Conclusion

In this work, we introduce **conditional memory** as a complementary sparsity axis to the prevailing conditional computation paradigm (MoE), aiming to resolve the inefficiency of simulating knowledge retrieval through dynamic computation. We instantiate this concept via Engram, a module that modernizes classic $N$-gram embeddings to enable scalable, constant-time $O(1)$ lookups for static patterns.

By formulating the *Sparsity Allocation* problem, we uncover a U-shaped scaling law, demonstrating that a hybrid allocation of sparse capacity between MoE experts and Engram memory strictly outperforms pure MoE baselines. Guided by this law, we scale Engram to 27B parameters, achieving superior performance across diverse domains. Notably, while the memory module intuitively aids knowledge retrieval, we observe even larger gains in general reasoning, code, and mathematics.

Our mechanistic analysis reveals that Engram effectively “deepen” the network by relieving early layers from static reconstruction tasks, thereby freeing up attention capacity to focus on global context and complex reasoning. This architectural shift translates into substantial improvements in long-context capabilities, as evidenced by performance gains in LongPPL and RULER. Finally, Engram advocates for infrastructure-aware efficiency as a first-class design principle. Its deterministic addressing allows for the decoupling of storage and compute, enabling the offloading of massive parameter tables to host memory with negligible inference overhead. We envision conditional memory functions as an indispensable modeling primitive for next-generation sparse models.

## References

[1] Yuen Ren Chao and George Kingsley Zipf. Human behavior and the principle of least effort: An introduction to human ecology. , 26:394, 1950.

[2] Mingyu Jin, Qinkai Yu, Jingyuan Huang, Qingcheng Zeng, Zhenting Wang, Wenyue Hua, Haiyan Zhao, Kai Mei, Yanda Meng, Kaize Ding, Fan Yang, Mengnan Du, and Yongfeng Zhang. Exploring concept depth: How large language models acquire knowledge and concept at different layers? In Owen Rambow, Leo Wanner, Marianna Apidianaki, Hend Al-Khalifa, Barbara Di Eugenio, and Steven Schockaert, editors, *Proceedings of the 31st International Conference on Computational Linguistics, COLING 2025, Abu Dhabi, UAE, January 19-24, 2025*, pages 558–573. Association for Computational Linguistics, 2025.

[3] Slava M. Katz. Estimation of probabilities from sparse data for the language model component of a speech recognizer. , 35(3):400–401, 1987.

[4] Ken Whistler. Unicode standard annex \#15: Unicode normalization forms. Unicode Standard Annex 15, The Unicode Consortium, July 2025. Version Unicode 17.0.0, Revision 57. Accessed 2026-01-04.

[5] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, et al. Program synthesis with large language models. , 2021.

[6] Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. Neural machine translation by jointly learning to align and translate. In Yoshua Bengio and Yann LeCun, editors, *3rd International Conference on Learning Representations, ICLR 2015, San Diego, CA, USA, May 7-9, 2015, Conference Track Proceedings*, 2015.

[7] Nora Belrose, Zach Furman, Logan Smith, Danny Halawi, Igor Ostrovsky, Lev McKinney, Stella Biderman, and Jacob Steinhardt. Eliciting latent predictions from transformers with the tuned lens. , 2023.

[8] Yoshua Bengio, Réjean Ducharme, Pascal Vincent, and Christian Janvin. A neural probabilistic language model. , 3:1137–1155, 2003.

[9] Yoshua Bengio, Nicholas Léonard, and Aaron Courville. Estimating or propagating gradients through stochastic neurons for conditional computation, 2013.

[10] Vincent-Pierre Berges, Barlas Oguz, Daniel Haziza, Wen-tau Yih, Luke Zettlemoyer, and Gargi Ghosh. Memory layers at scale. In *Forty-second International Conference on Machine Learning, ICML 2025, Vancouver, BC, Canada, July 13-19, 2025*. OpenReview.net, 2025.

[11] Xiao Bi, Deli Chen, Guanting Chen, Shanhuang Chen, Damai Dai, Chengqi Deng, Honghui Ding, Kai Dong, Qiushi Du, Zhe Fu, et al. Deepseek llm: Scaling open-source language models with longtermism. , 2024.

[12] Yonatan Bisk, Rowan Zellers, Jianfeng Gao, Yejin Choi, et al. Piqa: Reasoning about physical commonsense in natural language. In *Proceedings of the AAAI conference on artificial intelligence*, volume 34, pages 7432–7439, 2020.

[13] Piotr Bojanowski, Edouard Grave, Armand Joulin, and Tomas Mikolov. Enriching word vectors with subword information. , 5:135–146, 2017.

[14] Sebastian Borgeaud, Arthur Mensch, Jordan Hoffmann, Trevor Cai, Eliza Rutherford, Katie Millican, George Bm Van Den Driessche, Jean-Baptiste Lespiau, Bogdan Damoc, Aidan Clark, et al. Improving language models by retrieving from trillions of tokens. In *International conference on machine learning*, pages 2206–2240. PMLR, 2022.

[15] Thorsten Brants, Ashok C. Popat, Peng Xu, Franz J. Och, and Jeffrey Dean. Large language models in machine translation. In Jason Eisner, editor, *Proceedings of the 2007 Joint Conference on Empirical Methods in Natural Language Processing and Computational Natural Language Learning (EMNLP-CoNLL)*, pages 858–867, Prague, Czech Republic, June 2007. Association for Computational Linguistics.

[16] Bowen Cao, Deng Cai, Leyang Cui, Xuxin Cheng, Wei Bi, Yuexian Zou, and Shuming Shi. Retrieval is accurate generation. In *The Twelfth International Conference on Learning Representations*.

[17] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. Evaluating large language models trained on code, 2021.

[18] Xin Cheng, Yankai Lin, Xiuying Chen, Dongyan Zhao, and Rui Yan. Decouple knowledge from paramters for plug-and-play language modeling. In Anna Rogers, Jordan Boyd-Graber, and Naoaki Okazaki, editors, *Findings of the Association for Computational Linguistics: ACL 2023*, pages 14288–14308, Toronto, Canada, July 2023. Association for Computational Linguistics.

[19] Xin Cheng, Di Luo, Xiuying Chen, Lemao Liu, Dongyan Zhao, and Rui Yan. Lift yourself up: Retrieval-augmented text generation with self-memory. , 36:43780–43799, 2023.

[20] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the ai2 reasoning challenge. , 2018.

[21] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. , 2021.

[22] Benjamin Coleman, Wang-Cheng Kang, Matthew Fahrbach, Ruoxi Wang, Lichan Hong, Ed Chi, and Derek Cheng. Unified embedding: Battle-tested feature representations for web-scale ml systems. , 36:56234–56255, 2023.

[23] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. , 2025.

[24] Matthieu Constant, Gülşen Eryiğit, Johanna Monti, Lonneke Van Der Plas, Carlos Ramisch, Michael Rosner, and Amalia Todirascu. Survey: multiword expression processing: a survey. , 43(4):837–892, 2017.

[25] Róbert Csordás, Christopher D Manning, and Christopher Potts. Do language models use their depth efficiently? , 2025.

[26] Damai Dai, Li Dong, Yaru Hao, Zhifang Sui, Baobao Chang, and Furu Wei. Knowledge neurons in pretrained transformers. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 8493–8502, 2022.

[27] Damai Dai, Chengqi Deng, Chenggang Zhao, RX Xu, Huazuo Gao, Deli Chen, Jiashi Li, Wangding Zeng, Xingkai Yu, Yu Wu, et al. Deepseekmoe: Towards ultimate expert specialization in mixture-of-experts language models. , 2024.

[28] MohammadReza Davari, Stefan Horoi, Amine Natik, Guillaume Lajoie, Guy Wolf, and Eugene Belilovsky. Reliability of CKA as a similarity measure in deep learning. In *The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023*. OpenReview.net, 2023.

[29] DeepSeek-AI. Deepseek-v2: A strong, economical, and efficient mixture-of-experts language model, 2024.

[30] Aditya Desai, Li Chou, and Anshumali Shrivastava. Random offset block embedding array (robe) for criteotb benchmark mlperf dlrm model : 1000$\times$ compression and 3.1$\times$ faster inference, 2022.

[31] Ning Ding, Guangwei Xu, Yulin Chen, Xiaobin Wang, Xu Han, Pengjun Xie, Haitao Zheng, and Zhiyuan Liu. Few-nerd: A few-shot named entity recognition dataset. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pages 3198–3213, 2021.

[32] Nan Du, Yanping Huang, Andrew M Dai, Simon Tong, Dmitry Lepikhin, Yuanzhong Xu, Maxim Krikun, Yanqi Zhou, Adams Wei Yu, Orhan Firat, et al. Glam: Efficient scaling of language models with mixture-of-experts. In *International conference on machine learning*, pages 5547–5569. PMLR, 2022.

[33] Dheeru Dua, Yizhong Wang, Pradeep Dasigi, Gabriel Stanovsky, Sameer Singh, and Matt Gardner. A reading comprehension benchmark requiring discrete reasoning over paragraphs. In Jill Burstein, Christy Doran, and Thamar Solorio, editors, *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, NAACL-HLT 2019, Minneapolis, MN, USA, June 2-7, 2019, Volume 1 (Long and Short Papers)*, pages 2368–2378. Association for Computational Linguistics, 2019.

[34] Stefan Elfwing, Eiji Uchibe, and Kenji Doya. Sigmoid-weighted linear units for neural network function approximation in reinforcement learning. , 107:3–11, 2018.

[35] Britt Erman. The idiom principle and the open choice principle. , 2000.

[36] Lizhe Fang, Yifei Wang, Zhaoyang Liu, Chenheng Zhang, Stefanie Jegelka, Jinyang Gao, Bolin Ding, and Yisen Wang. What is wrong with perplexity for long-context language modeling? In *The Thirteenth International Conference on Learning Representations*.

[37] William Fedus, Barret Zoph, and Noam Shazeer. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. , 23(120):1–39, 2022.

[38] Yukun Feng, Ming Tu, Rui Xia, Chuanzeng Huang, and Yuxuan Wang. Memory augmented lookup dictionary based language modeling for automatic speech recognition. In *Proc. Interspeech 2023*, pages 481–485, 2023.

[39] Leo Gao, Stella Biderman, Sid Black, Laurence Golding, Travis Hoppe, Charles Foster, Jason Phang, Horace He, Anish Thite, Noa Nabeshima, et al. The pile: An 800gb dataset of diverse text for language modeling. , 2020.

[40] Tianyu Gao, Alexander Wettig, Howard Yen, and Danqi Chen. How to train long-context language models (effectively). In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 7376–7399, 2025.

[41] Aryo Pradipta Gema, Joshua Ong Jun Leang, Giwon Hong, Alessio Devoto, Alberto Carlo Maria Mancino, Rohit Saxena, Xuanli He, Yu Zhao, Xiaotang Du, Mohammad Reza Ghasemi Madani, et al. Are we done with mmlu? In *Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pages 5069–5096, 2025.

[42] Gemma Team. Gemma 3n. .

[43] Mor Geva, Roei Schuster, Jonathan Berant, and Omer Levy. Transformer feed-forward layers are key-value memories. In *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing*, pages 5484–5495, 2021.

[44] Asma Ghandeharioun, Avi Caciularu, Adam Pearce, Lucas Dixon, and Mor Geva. Patchscopes: A unifying framework for inspecting hidden representations of language models. In *International Conference on Machine Learning*, pages 15466–15490. PMLR, 2024.

[45] Antonio A Ginart, Maxim Naumov, Dheevatsa Mudigere, Jiyan Yang, and James Zou. Mixed dimension embeddings with application to memory-efficient recommendation systems. In *2021 IEEE International symposium on information theory (ISIT)*, pages 2786–2791. IEEE, 2021.

[46] Arthur Gretton, Olivier Bousquet, Alex Smola, and Bernhard Schölkopf. Measuring statistical dependence with hilbert-schmidt norms. In *International conference on algorithmic learning theory*, pages 63–77. Springer, 2005.

[47] Albert Gu, Karan Goel, and Christopher Ré. Efficiently modeling long sequences with structured state spaces. In *The Tenth International Conference on Learning Representations, ICLR 2022, Virtual Event, April 25-29, 2022*. OpenReview.net, 2022.

[48] Alex Gu, Baptiste Rozière, Hugh James Leather, Armando Solar-Lezama, Gabriel Synnaeve, and Sida Wang. Cruxeval: A benchmark for code reasoning, understanding and execution. In *Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024*. OpenReview.net, 2024.

[49] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. , 2025.

[50] Kelvin Guu, Kenton Lee, Zora Tung, Panupong Pasupat, and Mingwei Chang. Retrieval augmented language model pre-training. In *International conference on machine learning*, pages 3929–3938. PMLR, 2020.

[51] Janosch Haber and Massimo Poesio. olysemy—Evidence from linguistics, behavioral science, and contextualized language models. , 50(1):351–417, March 2024.

[52] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 770–778, 2016.

[53] Xu Owen He. Mixture of a million experts. , 2024.

[54] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *9th International Conference on Learning Representations, ICLR 2021, Virtual Event, Austria, May 3-7, 2021*. OpenReview.net, 2021.

[55] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the MATH dataset. In Joaquin Vanschoren and Sai-Kit Yeung, editors, *Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks 1, NeurIPS Datasets and Benchmarks 2021, December 2021, virtual*, 2021.

[56] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, and Boris Ginsburg. Ruler: What’s the real context size of your long-context language models? In *First Conference on Language Modeling*.

[57] Yuzhen Huang, Yuzhuo Bai, Zhihao Zhu, Junlei Zhang, Jinghan Zhang, Tangjun Su, Junteng Liu, Chuancheng Lv, Yikai Zhang, Yao Fu, et al. C-eval: A multi-level multi-discipline chinese evaluation suite for foundation models. , 36:62991–63010, 2023.

[58] Zihao Huang, Qiyang Min, Hongzhi Huang, Yutao Zeng, Defa Zhu, Ran Guo, and Xun Zhou. Ultra-sparse memory network. In *The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025*. OpenReview.net, 2025.

[59] Hongzhi Huang, Defa Zhu, Banggu Wu, Yutao Zeng, Ya Wang, Qiyang Min, and Xun Zhou. Over-tokenized transformer: Vocabulary is generally worth scaling. In *Forty-second International Conference on Machine Learning, ICML 2025, Vancouver, BC, Canada, July 13-19, 2025*. OpenReview.net, 2025.

[60] Zihao Huang, Yu Bao, Qiyang Min, Siyan Chen, Ran Guo, Hongzhi Huang, Defa Zhu, Yutao Zeng, Banggu Wu, Xun Zhou, et al. Ultramemv2: Memory networks scaling to 120b parameters with superior long-context learning. , 2025.

[61] Manas R Joglekar, Cong Li, Mei Chen, Taibai Xu, Xiaoming Wang, Jay K Adams, Pranav Khaitan, Jiahui Liu, and Quoc V Le. Neural input search for large scale recommendation models. In *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, pages 2387–2397, 2020.

[62] Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, and Jeremy Bernstein. Muon: An optimizer for hidden layers in neural networks, 2024.

[63] Mandar Joshi, Eunsol Choi, Daniel S. Weld, and Luke Zettlemoyer. Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension. In Regina Barzilay and Min-Yen Kan, editors, *Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics, ACL 2017, Vancouver, Canada, July 30 - August 4, Volume 1: Long Papers*, pages 1601–1611. Association for Computational Linguistics, 2017.

[64] Wang-Cheng Kang, Derek Zhiyuan Cheng, Ting Chen, Xinyang Yi, Dong Lin, Lichan Hong, and Ed H Chi. Learning multi-granular quantized embeddings for large-vocab categorical features in recommender systems. In *Companion Proceedings of the Web Conference 2020*, pages 562–566, 2020.

[65] Wang-Cheng Kang, Derek Zhiyuan Cheng, Tiansheng Yao, Xinyang Yi, Ting Chen, Lichan Hong, and Ed H Chi. Learning to embed categorical features without embedding tables for recommendation. In *Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery & Data Mining*, pages 840–850, 2021.

[66] Kimi. Kimi K2: open agentic intelligence. , abs/2507.20534, 2025.

[67] Diederik P Kingma. Adam: A method for stochastic optimization. , 2014.

[68] Reinhard Kneser and Hermann Ney. Improved backing-off for m-gram language modeling. In *1995 international conference on acoustics, speech, and signal processing*, volume 1, pages 181–184. IEEE, 1995.

[69] Simon Kornblith, Mohammad Norouzi, Honglak Lee, and Geoffrey Hinton. Similarity of neural network representations revisited. In *International conference on machine learning*, pages 3519–3529. PMlR, 2019.

[70] Nikolaus Kriegeskorte, Marieke Mur, and Peter A Bandettini. Representational similarity analysis-connecting the branches of systems neuroscience. , 2:249, 2008.

[71] Taku Kudo and John Richardson. Sentencepiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. In Eduardo Blanco and Wei Lu, editors, *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, EMNLP 2018: System Demonstrations, Brussels, Belgium, October 31 - November 4, 2018*, pages 66–71. Association for Computational Linguistics, 2018.

[72] Solomon Kullback and Richard A Leibler. On information and sufficiency. , 22(1):79–86, 1951.

[73] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In *Proceedings of the 29th symposium on operating systems principles*, pages 611–626, 2023.

[74] Guokun Lai, Qizhe Xie, Hanxiao Liu, Yiming Yang, and Eduard H. Hovy. large-scale reading comprehension dataset from examinations. In Martha Palmer, Rebecca Hwa, and Sebastian Riedel, editors, *Proceedings of the 2017 Conference on Empirical Methods in Natural Language Processing, EMNLP 2017, Copenhagen, Denmark, September 9-11, 2017*, pages 785–794. Association for Computational Linguistics, 2017.

[75] Guillaume Lample, Alexandre Sablayrolles, Marc’Aurelio Ranzato, Ludovic Denoyer, and Hervé Jégou. Large memory layers with product keys. , 32, 2019.

[76] Tian Lan, Deng Cai, Yan Wang, Heyan Huang, and Xian-Ling Mao. Copy is all you need. , 2023.

[77] Gustav Larsson, Michael Maire, and Gregory Shakhnarovich. Fractalnet: Ultra-deep neural networks without residuals. In *5th International Conference on Learning Representations, ICLR 2017, Toulon, France, April 24-26, 2017, Conference Track Proceedings*. OpenReview.net, 2017.

[78] Peter Lennie. The cost of cortical computation. , 13(6):493–497, 2003.

[79] Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. Gshard: Scaling giant models with conditional computation and automatic sharding. , 2020.

[80] Wenhao Li, Fanchao Qi, Maosong Sun, Xiaoyuan Yi, and Jiarui Zhang. Ccpm: A chinese classical poetry matching dataset. , 2021.

[81] Raymond Li, Loubna Ben Allal, Yangtian Zi, Niklas Muennighoff, Denis Kocetkov, Chenghao Mou, Marc Marone, Christopher Akiki, Jia Li, Jenny Chim, Qian Liu, Evgenii Zheltonozhskii, Terry Yue Zhuo, Thomas Wang, Olivier Dehaene, Mishig Davaadorj, Joel Lamy-Poirier, João Monteiro, Oleh Shliazhko, Nicolas Gontier, Nicholas Meade, Armel Zebaze, Ming-Ho Yee, Logesh Kumar Umapathi, Jian Zhu, Benjamin Lipkin, Muhtasham Oblokulov, Zhiruo Wang, Rudra Murthy V, Jason T. Stillerman, Siva Sankalp Patel, Dmitry Abulkhanov, Marco Zocca, Manan Dey, Zhihan Zhang, Nour Fahmy, Urvashi Bhattacharyya, Wenhao Yu, Swayam Singh, Sasha Luccioni, Paulo Villegas, Maxim Kunakov, Fedor Zhdanov, Manuel Romero, Tony Lee, Nadav Timor, Jennifer Ding, Claire Schlesinger, Hailey Schoelkopf, Jan Ebert, Tri Dao, Mayank Mishra, Alex Gu, Jennifer Robinson, Carolyn Jane Anderson, Brendan Dolan-Gavitt, Danish Contractor, Siva Reddy, Daniel Fried, Dzmitry Bahdanau, Yacine Jernite, Carlos Muñoz Ferrandis, Sean Hughes, Thomas Wolf, Arjun Guha, Leandro von Werra, and Harm de Vries. Starcoder: may the source be with you! , 2023, 2023.

[82] Haonan Li, Yixuan Zhang, Fajri Koto, Yifei Yang, Hai Zhao, Yeyun Gong, Nan Duan, and Timothy Baldwin. Cmmlu: Measuring massive multitask language understanding in chinese. In *Findings of the Association for Computational Linguistics: ACL 2024*, pages 11260–11285, 2024.

[83] Kenneth Li, Aspen K. Hopkins, David Bau, Fernanda B. Viégas, Hanspeter Pfister, and Martin Wattenberg. Emergent world representations: Exploring a sequence model trained on a synthetic task. In *The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023*. OpenReview.net, 2023.

[84] Michael Li and Nishant Subramani. Echoes of bert: Do modern language models rediscover the classical nlp pipeline?, 2025.

[85] Siyi Liu, Chen Gao, Yihong Chen, Depeng Jin, and Yong Li. Learnable embedding sizes for recommender systems. , 2021.

[86] Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. , 2024.

[87] Jiacheng Liu, Sewon Min, Luke Zettlemoyer, Yejin Choi, and Hannaneh Hajishirzi. Infini-gram: Scaling unbounded n-gram language models to a trillion tokens. In *First Conference on Language Modeling*, 2024.

[88] Jingyuan Liu, Jianlin Su, Xingcheng Yao, Zhejun Jiang, Guokun Lai, Yulun Du, Yidao Qin, Weixin Xu, Enzhe Lu, Junjie Yan, et al. Muon is scalable for llm training. , 2025.

[89] Alisa Liu, Jonathan Hayase, Valentin Hofmann, Sewoong Oh, Noah A. Smith, and Yejin Choi. SuperBPE: Space travel for language models. In *Second Conference on Language Modeling*, 2025.

[90] Alex Mallen, Akari Asai, Victor Zhong, Rajarshi Das, Daniel Khashabi, and Hannaneh Hajishirzi. When not to trust language models: Investigating effectiveness of parametric and non-parametric memories. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 9802–9822, 2023.

[91] Kevin Meng, David Bau, Alex Andonian, and Yonatan Belinkov. Locating and editing factual associations in gpt. , 35:17359–17372, 2022.

[92] Kevin Meng, Arnab Sen Sharma, Alex J. Andonian, Yonatan Belinkov, and David Bau. Mass-editing memory in a transformer. In *The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023*. OpenReview.net, 2023.

[93] Timothy Nguyen. Understanding transformers via n-gram statistics. , 37:98049–98082, 2024.

[94] nostalgebraist. interpreting gpt: the logit lens. , 2020.

[95] Bruno A Olshausen and David J Field. Sparse coding with an overcomplete basis set: A strategy employed by v1? , 37(23):3311–3325, 1997.

[96] Artidoro Pagnoni, Ramakanth Pasunuru, Pedro Rodriguez, John Nguyen, Benjamin Muller, Margaret Li, Chunting Zhou, Lili Yu, Jason E Weston, Luke Zettlemoyer, et al. Byte latent transformer: Patches scale better than tokens. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 9238–9258, 2025.

[97] Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, Stella Biderman, Huanqi Cao, Xin Cheng, Michael Chung, Leon Derczynski, Xingjian Du, Matteo Grella, Kranthi Kiran GV, Xuzheng He, Haowen Hou, Przemyslaw Kazienko, Jan Kocon, Jiaming Kong, Bartlomiej Koptyra, Hayden Lau, Jiaju Lin, Krishna Sri Ipsit Mantri, Ferdinand Mom, Atsushi Saito, Guangyu Song, Xiangru Tang, Johan S. Wind, Stanislaw Wozniak, Zhenyuan Zhang, Qinghua Zhou, Jian Zhu, and Rui-Jie Zhu. reinventing rnns for the transformer era. In Houda Bouamor, Juan Pino, and Kalika Bali, editors, *Findings of the Association for Computational Linguistics: EMNLP 2023, Singapore, December 6-10, 2023*, pages 14048–14077. Association for Computational Linguistics, 2023.

[98] Bowen Peng, Jeffrey Quesnelle, Honglu Fan, and Enrico Shippole. Yarn: Efficient context window extension of large language models. In *The Twelfth International Conference on Learning Representations, ICLR 2024, Vienna, Austria, May 7-11, 2024*. OpenReview.net, 2024.

[99] Steven T Piantadosi. Zipf’s word frequency law in natural language: A critical review and future directions. , 21(5):1112–1130, 2014.

[100] Mike Lewis, Shruti Bhosale, Tim Dettmers, Naman Goyal, and Luke Zettlemoyer. Base layers: Simplifying training of large, sparse models. In Marina Meila and Tong Zhang, editors, *Proceedings of the 38th International Conference on Machine Learning*, volume 139 of *Proceedings of Machine Learning Research*, pages 6265–6274. PMLR, 18–24 Jul 2021.

[101] Mostafa Dehghani, Josip Djolonga, Basil Mustafa, Piotr Padlewski, Jonathan Heek, Justin Gilmer, Andreas Peter Steiner, Mathilde Caron, Robert Geirhos, Ibrahim Alabdulmohsin, Rodolphe Jenatton, Lucas Beyer, Michael Tschannen, Anurag Arnab, Xiao Wang, Carlos Riquelme Ruiz, Matthias Minderer, Joan Puigcerver, Utku Evci, Manoj Kumar, Sjoerd Van Steenkiste, Gamaleldin Fathy Elsayed, Aravindh Mahendran, Fisher Yu, Avital Oliver, Fantine Huot, Jasmijn Bastings, Mark Collier, Alexey A. Gritsenko, Vighnesh Birodkar, Cristina Nader Vasconcelos, Yi Tay, Thomas Mensink, Alexander Kolesnikov, Filip Pavetic, Dustin Tran, Thomas Kipf, Mario Lucic, Xiaohua Zhai, Daniel Keysers, Jeremiah J. Harmsen, and Neil Houlsby. Scaling vision transformers to 22 billion parameters. In Andreas Krause, Emma Brunskill, Kyunghyun Cho, Barbara Engelhardt, Sivan Sabato, and Jonathan Scarlett, editors, *Proceedings of the 40th International Conference on Machine Learning*, volume 202 of *Proceedings of Machine Learning Research*, pages 7480–7512. PMLR, 23–29 Jul 2023.

[102] Ofir Press, Noah A. Smith, and Mike Lewis. Train short, test long: Attention with linear biases enables input length extrapolation. In *The Tenth International Conference on Learning Representations, ICLR 2022, Virtual Event, April 25-29, 2022*. OpenReview.net, 2022.

[103] Shashank Rajput, Nikhil Mehta, Anima Singh, Raghunandan Hulikal Keshavan, Trung Vu, Lukasz Heldt, Lichan Hong, Yi Tay, Vinh Tran, Jonah Samost, et al. Recommender systems with generative retrieval. , 36:10299–10315, 2023.

[104] Aurko Roy, Rohan Anil, Guangda Lai, Benjamin Lee, Jeffrey Zhao, Shuyuan Zhang, Shibo Wang, Ye Zhang, Shen Wu, Rigel Swavely, et al. N-grammer: Augmenting transformers with latent n-grams. , 2022.

[105] RWKV Team. Rwkv architecture history. <https://wiki.rwkv.com/basic/architecture.html>, 2025. Section “RWKV-V8’s DeepEmbed”, accessed 2025-12-09.

[106] Ranajoy Sadhukhan, Sheng Cao, Harry Dong, Changsheng Zhao, Attiano Purpura-Pontoniere, Yuandong Tian, Zechun Liu, and Beidi Chen. Stem: Scaling transformers with embedding modules. , 2026.

[107] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. Winogrande: An adversarial winograd schema challenge at scale. , 64(9):99–106, 2021.

[108] Claude E Shannon. A mathematical theory of communication. , 27(3):379–423, 1948.

[109] Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. , 2017.

[110] Hao-Jun Michael Shi, Dheevatsa Mudigere, Maxim Naumov, and Jiyan Yang. Compositional embeddings using complementary partitions for memory-efficient recommendation systems. In *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, pages 165–175, 2020.

[111] Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das, and Jason Wei. Language models are multilingual chain-of-thought reasoners. In *The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023*. OpenReview.net, 2023.

[112] Anima Singh, Trung Vu, Nikhil Mehta, Raghunandan Keshavan, Maheswaran Sathiamoorthy, Yilin Zheng, Lichan Hong, Lukasz Heldt, Li Wei, Devansh Tandon, et al. Better generalization with semantic ids: A case study in ranking for recommendations. In *Proceedings of the 18th ACM Conference on Recommender Systems*, pages 1039–1044, 2024.

[113] Jianlin Su, Murtadha H. M. Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. , 568:127063, 2024.

[114] Kai Sun, Dian Yu, Dong Yu, and Claire Cardie. Investigating prior knowledge for challenging chinese machine reading comprehension. , 8:141–155, 2020.

[115] Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc Le, Ed Chi, Denny Zhou, et al. Challenging big-bench tasks and whether chain-of-thought can solve them. In *Findings of the Association for Computational Linguistics: ACL 2023*, pages 13003–13051, 2023.

[116] Christian Szegedy, Wei Liu, Yangqing Jia, Pierre Sermanet, Scott Reed, Dragomir Anguelov, Dumitru Erhan, Vincent Vanhoucke, and Andrew Rabinovich. Going deeper with convolutions. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 1–9, 2015.

[117] Ian Tenney, Dipanjan Das, and Ellie Pavlick. Bert rediscovers the classical nlp pipeline. In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*. Association for Computational Linguistics, 2019.

[118] Dan Tito Svenstrup, Jonas Hansen, and Ole Winther. Hash embeddings for efficient word representations. , 30, 2017.

[119] Henry Ling-Hei Tsang and Thomas Dybdahl Ahle. Clustering the sketch: A novel approach to embedding table compression. , 2022.

[120] Albert Tseng and Christopher De Sa. L$^3$: Large lookup layers, 2026.

[121] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. , 30, 2017.

[122] Boxin Wang, Wei Ping, Peng Xu, Lawrence McAfee, Zihan Liu, Mohammad Shoeybi, Yi Dong, Oleksii Kuchaiev, Bo Li, Chaowei Xiao, et al. Shall we pretrain autoregressive language models with retrieval? a comprehensive study. In *Proceedings of the 2023 conference on empirical methods in natural language processing*, pages 7763–7786, 2023.

[123] Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, and Damai Dai. Auxiliary-loss-free load balancing strategy for mixture-of-experts, 2024.

[124] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, et al. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. , 37:95266–95290, 2024.

[125] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. Efficient streaming language models with attention sinks. In *The Twelfth International Conference on Learning Representations, ICLR 2024, Vienna, Austria, May 7-11, 2024*. OpenReview.net, 2024.

[126] Zhenda Xie, Yixuan Wei, Huanqi Cao, Chenggang Zhao, Chengqi Deng, Jiashi Li, Damai Dai, Huazuo Gao, Jiang Chang, Liang Zhao, Shangyan Zhou, Zhean Xu, Zhengyan Zhang, Wangding Zeng, Shengding Hu, Yuqing Wang, Jingyang Yuan, Lean Wang, and Wenfeng Liang. mhc: Manifold-constrained hyper-connections, 2025.

[127] Songlin Yang, Yikang Shen, Kaiyue Wen, Shawn Tan, Mayank Mishra, Liliang Ren, Rameswar Panda, and Yoon Kim. Path attention: Position encoding via accumulating householder transformations. , 2025.

[128] Chunxing Yin, Bilge Acun, Carole-Jean Wu, and Xing Liu. Tt-rec: Tensor train compression for deep learning recommendation models. , 3:448–462, 2021.

[129] Da Yu, Edith Cohen, Badih Ghazi, Yangsibo Huang, Pritish Kamath, Ravi Kumar, Daogao Liu, and Chiyuan Zhang. Scaling embedding layers in language models. , 2025.

[130] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. Hellaswag: Can a machine really finish your sentence? In Anna Korhonen, David R. Traum, and Lluı́s Màrquez, editors, *Proceedings of the 57th Conference of the Association for Computational Linguistics, ACL 2019, Florence, Italy, July 28- August 2, 2019, Volume 1: Long Papers*, pages 4791–4800. Association for Computational Linguistics, 2019.

[131] Biao Zhang and Rico Sennrich. Root mean square layer normalization. , 32, 2019.

[132] Caojin Zhang, Yicun Liu, Yuanpu Xie, Sofia Ira Ktena, Alykhan Tejani, Akshay Gupta, Pranay Kumar Myana, Deepak Dilipkumar, Suvadip Paul, Ikuhiro Ihara, et al. Model size reduction using frequency based double hashing for recommender systems. In *Proceedings of the 14th ACM Conference on Recommender Systems*, pages 521–526, 2020.

[133] Hailin Zhang, Zirui Liu, Boxuan Chen, Yikai Zhao, Tong Zhao, Tong Yang, and Bin Cui. Cafe: Towards compact, adaptive, and fast embedding for large-scale recommendation models. , 2(1):1–28, 2024.

[134] Wanjun Zhong, Ruixiang Cui, Yiduo Guo, Yaobo Liang, Shuai Lu, Yanlin Wang, Amin Saied, Weizhu Chen, and Nan Duan. Agieval: A human-centric benchmark for evaluating foundation models. In *Findings of the Association for Computational Linguistics: NAACL 2024*, pages 2299–2314, 2024.

[135] Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, and Xun Zhou. Hyper-connections. In *The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025*. OpenReview.net, 2025.

# Appendices

# A Detailed Model Architecture and Hyper Parameters

|  | **Dense-4B** | **MoE-27B** | **Engram-27B** | **Engram-40B** |
|:---|:--:|:--:|:--:|:--:|
| Total Params | 4.1B | 26.7B | 26.7B | 39.5B |
| Active Params | 3.8B |  |  |  |
| Total Tokens | 262B |  |  |  |
| Layers | 30 |  |  |  |
| Dimension | 2560 |  |  |  |
| Leading Dense Layers | \- | 1 | 1 | 1 |
| Routed Experts | \- | 72 | 55 | 55 |
| Active Experts | \- | 6 | 6 | 6 |
| Shared Experts | \- | 2 | 2 | 2 |
| Load Balancing Method | \- | Loss Free \[123\] |  |  |
| Attention module | MLA \[29\] |  |  |  |
| RoPE $\theta$ | 10000 |  |  |  |
| mHC Expansion Rate | 4 |  |  |  |
| Sequence Length | 4096 |  |  |  |
| Vocab Size | 129280 |  |  |  |
| Batch Size | 1280 |  |  |  |
| Training Steps | 50000 |  |  |  |
| Backbone Optimizer | Muon \[62\] |  |  |  |
| Embedding Optimizer | Adam \[67\] |  |  |  |
| Base Learning Rate | 4e-4 |  |  |  |
| Lr Scheduler | Step Decay \[11\] |  |  |  |
| Weight Decay | 0.1 |  |  |  |
| Engram Dim $d_{\text{mem}}$ | \- | \- | 1280 | 1280 |
| Engram Vocab Size | \- | \- | 2262400 | 7239680 |
| Engram Num Head | \- | \- | 8 | 8 |
| Engram Layer | \- | \- | \[2,15\] | \[2,15\] |
| Engram $N$-gram | \- | \- | \[2,3\] | \[2,3\] |
| Engram combine mHC | \- | \- | True | True |
| Engram tokenizer compression | \- | \- | True | True |
| Engram Conv Zero Init | \- | \- | True | True |
| Engram Lr Multipler | \- | \- | x5 | x5 |
| Engram Weight Decay | \- | \- | 0.0 | 0.0 |
| Engram Optimizer (Embed. only) | \- | \- | Adam \[67\] |  |

Table 5: Detailed model architecture information and training hyper parameters.

# B Full Benchmark Curves

![](images/f821aa95358e0e497e02bbd01042fada327ec4a754ef39d7f863fcdc1ab6c7fd.webp)

Figure 8: Last 10k pre-training benchmark curve.

# C Case Study of Tokenizer Compression

| **Rank** | **Merge, Count** | **Normalized, Token** | **Original Tokens** |
|:--:|:--:|:--:|:---|
| 1 | 163 | `’’` | `’\t’`, `’\n’`, `’\r’`, `’’`, `’’`, `’\n\n’`, `’’`, `’\n’`, ... |
| 2 | 54 | `’a’` | `’A’`, `’a’`, `’a’`, `’A’`, `’á’`, `’ä’`, `’ã’`, `’ą’`, `’à’`, `’å’`, `’â’`, ... |
| 3 | 40 | `’o’` | `’O’`, `’o’`, `’o’`, `’O’`, `’ó’`, `’ö’`, `’ô’`, `’õ’`, `’ő’`, `’ò’`, ... |
| 4 | 35 | `’e’` | `’E’`, `’e’`, `’e’`, `’E’`, `’é’`, `’è’`, `’é’`, `’ę’`, `’ě’`, `’ê’`, ... |
| 5 | 30 | `’i’` | `’I’`, `’i’`, `’I’`, `’i’`, `’í’`, `’ì’`, `’î’`, `’ī’`, `’ï’`, ... |
|  |  |  |  |

Table 6: The table illustrates Top-5 merged tokens by *Tokenizer Compression* and the overall compression ratio is 23.43% for our 128k tokenizer.

[^1]: <https://github.com/GeeeekExplorer/nano-vllm>

[^2]: As detailed in our architecture setup, this model utilizes a mHC ($M=4$) with Engram modules inserted at layers 2 and 15. Consequently, for any given token, the model computes a total of 8 distinct gating scalars. We observe that not every branch encodes interpretable activation patterns. For the clarity of this visualization, we select and display the gating values most strongly correlated with semantic pattern matching.
