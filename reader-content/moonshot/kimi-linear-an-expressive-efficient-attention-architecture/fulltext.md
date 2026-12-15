---
id: moonshot:kimi-linear-an-expressive-efficient-attention-architecture
title: Kimi Linear: An Expressive, Efficient Attention Architecture
source_url: https://arxiv.org/abs/2510.26692v2
source_sha256: e2e23a449fc9bb27e34e783d20b2e6cd0f1ac67d58efdc0479c03c54db956a17
arxiv_id: 2510.26692
arxiv_version: v2
arxiv_eprint_sha256: fb6553a3c8afc61fbfdcb3e9ebd784197db5b51c670ba7c47a86724dad976095
arxiv_main_tex: main.tex
---
# Kimi Linear: An Expressive, Efficient Attention Architecture

Kimi Team\
  <https://github.com/MoonshotAI/Kimi-Linear>\

**Abstract**

We introduce Kimi Linear, a hybrid linear attention architecture that, for the first time, outperforms full attention under fair comparisons across various scenarios—including short-context, long-context, and reinforcement learning (RL) scaling regimes. At its core lies Kimi Delta Attention (KDA), an expressive linear attention module that extends Gated DeltaNet with a finer-grained gating mechanism, enabling more effective use of limited finite-state RNN memory. Our bespoke chunkwise algorithm achieves high hardware efficiency through a specialized variant of the *Diagonal-Plus-Low-Rank* (DPLR) transition matrices, which substantially reduces computation compared to the general DPLR formulation while remaining more consistent with the classical delta rule.

We pretrain a Kimi Linear model with 3B activated parameters and 48B total parameters, based on a layerwise hybrid of KDA and Multi-Head Latent Attention (MLA). Our experiments show that with an identical training recipe, Kimi Linear outperforms full MLA with a sizeable margin across all evaluated tasks, while reducing KV cache usage by up to 75% and achieving up to $6\times$ decoding throughput for a 1M context. These results demonstrate that Kimi Linear can be a drop-in replacement for full attention architectures with superior performance and efficiency, including tasks with longer input and output lengths.

To support further research, we open-source the KDA kernel and vLLM implementations [^1], and release the pre-trained and instruction-tuned model checkpoints. [^2]

(a)

(b)

Figure 1: (a) Performance vs. acceleration. With strict fair comparisons with 1.4T training tokens, on MMLU-Pro (4k context length, red stars), Kimi Linear leads performance (51.0) at similar speed. On RULER (128k context length, blue circles), it is Pareto-optimal, achieving top performance (84.3) and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>3.98</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">3.98\times</annotation></semantics></math> acceleration. (b) Time per output token (TPOT) vs. decoding length. Kimi Linear (blue line) maintains a low TPOT, matching GDN-H and outperforming MLA at long sequences. This enables larger batches, yielding a <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>6.3</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">6.3\times</annotation></semantics></math> faster TPOT (1.84ms vs. 11.48ms) than MLA at 1M tokens.

# 1 Introduction

As large language models (LLMs) evolve into increasingly capable agents , the computational demands of inference—particularly in long-horizon and reinforcement learning (RL) settings—are becoming a central bottleneck. This shift toward *RL test-time scaling* , where models must process extended trajectories, tool-use interactions, and complex decision spaces at inference time, exposes fundamental inefficiencies in standard attention mechanisms. In particular, the quadratic time complexity and the linearly growing key–value (KV) cache of softmax attention introduce substantial computational and memory overheads, hindering throughput, context-length scaling, and real-time interactivity.

Linear attention  offers a principled approach to reducing computational complexity but has historically underperformed softmax attention in language modeling—even for short sequences—due to limited expressivity. Recent advances have significantly narrowed this gap, primarily through two innovations: gating or decay mechanisms  and the delta rule . Together, these developments have pushed linear attention closer to softmax-level quality on moderate-length sequences. Nevertheless, purely linear structure remain fundamentally constrained by the finite-state capacity, making long-sequence modeling and in-context retrieval theoretically challenging .

Hybrid architectures that combine softmax and linear attention—using a few global-attention layers alongside predominantly faster linear layers—have thus emerged as a practical compromise between quality and efficiency . However, previous hybrid models often operated at limited scale or lacked comprehensive evaluation across diverse benchmarks. The core challenge remains: to develop an attention architecture that matches or surpasses full attention in quality while achieving substantial efficiency gains in both speed and memory—an essential step toward enabling the next generation of agentic, decoding-heavy LLMs.

In this work, we present **Kimi Linear**, a hybrid linear attention architecture designed to meet the efficiency demands of agentic intelligence and test-time scaling without compromising quality. At its core lies **Kimi Delta Attention (KDA)**, a hardware-efficient linear attention module that extends Gated DeltaNet  with a finer-grained gating mechanism. While GDN, similar to Mamba2 , employs a coarse head-wise forget gate, KDA introduces a channel-wise variant in which each feature dimension maintains an independent forgetting rate, akin to Gated Linear Attention (GLA) . This fine-grained design enables more precise regulation of the finite-state RNN memory, unlocking the potential of RNN-style models within hybrid architectures.

Crucially, KDA parameterizes its transition dynamics with a specialized variant of the *Diagonal-Plus-Low-Rank* (DPLR) matrices , enabling a bespoke chunkwise-parallel algorithm that substantially reduces computation relative to general DPLR formulations while remaining consistent with the classical delta rule.

Kimi Linear interleaves KDA with periodic full attention layers in a uniform 3:1 ratio. This hybrid structure reduces memory and KV-cache usage by up to 75% during long-sequence generation while preserving global information flow via the full attention layers. Through matched-scale pretraining and evaluation, we show that Kimi Linear consistently matches or outperforms strong full-attention baselines across short-context, long-context, and RL-style post-training tasks—while achieving up to 6$\times$ higher decoding throughput at 1M context length.

To facilitate further research, we release open-source KDA kernels with vLLM integration, as well as pre-trained and instruction-tuned checkpoints. These components are drop-in compatible with existing full-attention pipelines, requiring no modification to caching or scheduling interfaces, thereby facilitating research on hybrid architectures.

#### Contributions

- **Kimi Delta Attention (KDA):** a linear attention mechanism that refines the gated delta rule with improved recurrent memory management and hardware efficiency.

- **The Kimi Linear architecture:** a hybrid design adopting a 3:1 KDA-to-global attention ratio, reducing memory footprint while surpassing full-attention quality.

- **Fair empirical validation at scale:** through 1.4T token training runs, Kimi Linear outperforms full attention and other baselines in short/long context and RL-style evaluations, with full release of kernels, vLLM integration, and checkpoints.

# 2 Preliminary

In this section, we introduce the technical background related to our proposed Kimi Delta Attention.

## 2.1 Notation

In this paper, we define $\square_t \in \mathbb{R}^{d_k}$ or $\mathbb{R}^{d_v}$, $\operatorname{s.t.}, \square\in \{\bm{q,k,v,o,u,w}\}$ denotes a $t$-th corresponding column vector, and $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$ represents the matrix-form memory state. $\mathbf{M}$ and $\mathbf{M}^{-}$ denote lower-triangular masks with and without diagonal elements, respectively; for convenience, we also write them as $\operatorname{Tril}$ and $\operatorname{StrictTril}$.

#### Chunk-wise Formulation

Suppose the sequence is split into $L/C$ chunks where each chunk is of length $C$. We define $\square_{[t]} \in \mathbb{R}^{C\times d}$ for $\square \in \{\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}, \mathbf{U}, \mathbf{W} \}$ are matrices that stack the vectors within the $t$-th chunk, and $\square_{[t]}^r=\square_{tC+r}$ is the $r$-th element of the chunk. Note that $t\in [0, L/C), r \in [1, C]$. State matrices are also re-indexed such that $\bm{S}^i_{[t]} = \bm{S}_{tC+i}$. Additionally, $\bm{S}_{[t]}:=\bm{S}_{[t]}^0 = \bm{S}_{[t-1]}^C$, i.e., the initial state of a chunk is the last state of the previous chunk.

#### Decay Formulation

We define the cumulative decay $\textcolor{brickred}{\gamma_{[t]}^{i\rightarrow j}} := \prod_{k=i}^j \textcolor{brickred}{\alpha_{[t]}^k}$, and abbreviate $\textcolor{brickred}{{\gamma}_{[t]}^{1\rightarrow r}}$ as $\textcolor{brickred}{{\gamma}_{[t]}^{r}}$. Additionally, $\textcolor{brickred}{\mathcal{A}_{[t]}} :=\textcolor{brickred}{\mathcal{A}_{[t]}^{i/j}}\in\mathbb{R}^{C\times C}$ is the matrix with elements $\textcolor{brickred}{\gamma_{[t]}^i/\gamma_{[t]}^j}$. $\textcolor{brickred}{\operatorname{Diag}\left(\bm{\alpha}_t\right)}$ denotes the fine-grained decay, $\textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow j}\right)} := \prod_{k=i}^j \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\alpha}_{[t]}^k\right)}$, and $\textcolor{brickred}{\bm{\Gamma}_{[t]}^{i\rightarrow j}}\in\mathbb{R}^{C\times d_k}$ is the matrix stack from $\textcolor{brickred}{\boldsymbol{\gamma}_{[t]}^i}$ to $\textcolor{brickred}{\boldsymbol{\gamma}_{[t]}^j}$.

## 2.2 Linear Attention and the Gated Delta Rule

#### Linear Attention as Online Learning.

Linear attention  maintains a matrix-valued recurrent state that accumulates key–value associations: $$\mathbf{S}_t = \mathbf{S}_{t-1} + \bm{k}_t \bm{v}_t^\top, \qquad 
\bm{o}_t = \mathbf{S}_t^\top \bm{q}_t .$$ From the fast-weight perspective , $\mathbf{S}_t$ serves as an associative memory storing transient mappings from keys to values. This update can be viewed as performing gradient *descent* on the unbounded correlation objective $$\mathcal{L}_t(\mathbf{S}) = -\langle \mathbf{S}^\top \bm{k}_t, \bm{v}_t \rangle ,$$ which continually reinforces recent key–value pairs without any forgetting. However, such an objective provides no criterion for which memories to erase, and the accumulated state grows unbounded, leading to interference over long contexts.

#### DeltaNet: Online Gradient Descent on Reconstruction Loss.

DeltaNet  reinterprets this recurrence as online gradient *descent* on a reconstruction objective: $$\mathcal{L}_t(\mathbf{S}) = \tfrac{1}{2}\|\mathbf{S}^\top\bm{k}_t - \bm{v}_t\|^2 .$$ Taking a gradient step with learning rate $\beta_t$ gives $$\mathbf{S}_t
= \mathbf{S}_{t-1} - \beta_t \nabla_\mathbf{S}\mathcal{L}_t(\mathbf{S}_{t-1})
=(\mathbf{I}-\beta_t\bm{k}_t\bm{k}_t^\top)  \mathbf{S}_{t-1}
  + \beta_t\bm{k}_t\bm{v}_t^\top .$$ This rule—the classical *delta rule*—treats $\mathbf{S}$ as a learnable associative memory that continually corrects itself toward the mapping $\bm{k}_t \mapsto \bm{v}_t$. The rank-1 update structure, equivalent to a generalized Householder transformation, supports hardware-efficient chunkwise parallelization .

#### Gated DeltaNet as Weight Decay.

Although DeltaNet stabilizes learning, it still retains outdated associations indefinitely. Gated DeltaNet (GDN)  introduces a scalar forget gate $\textcolor{brickred}{\alpha_t} \in [0,1]$, yielding $$\mathbf{S}_t
= \textcolor{brickred}{\alpha_t} (\mathbf{I}-\beta_t\bm{k}_t\bm{k}_t^\top) \mathbf{S}_{t-1}
  + \beta_t\bm{k}_t\bm{v}_t^\top .$$ Here, $\textcolor{brickred}{\alpha_t}$ acts as a form of *weight decay* on the fast weights , implementing a forgetting mechanism analogous to data-dependent $L_2$ regularization. This simple yet effective modification provides a principled way to control memory lifespan and mitigate interference, improving both stability and long-context generalization while preserving DeltaNet’s parallelizable structure.

From this perspective, we observe that GDN can be interpreted as a form of multiplicative positional encoding where the transition matrix is data-dependent and learnable, relaxing the orthogonality constraint of RoPE .[^3]

# 3 Kimi Delta Attention: Improving Delta Rule with Fine-grained Gating

We propose Kimi Delta Attention (KDA), a new gated linear attention variant that refines GDN’s scalar decay by introducing a fine-grained diagonalized gate $\textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\alpha}_t)}$ that enables fine-grained control over memory decay and positional awareness (as discussed in §6.1). We begin by introducing the chunkwise parallelization of KDA, showing how a series of rank-1 matrix transformations can be compressed into a dense representation while maintaining stability under diagonal gating. We then highlight the efficiency gains of KDA over the standard DPLR (*Diagonal-Plus-Low-Rank*) formulation . $$\begin{equation}
    \mathbf{S}_t = \left(\mathbf{I}-\beta_t\bm{k}_{t}\bm{k}_{t}^{\top}\right)\textcolor{brickred}{\operatorname{Diag}\left(\bm{\alpha}_t \right)}\mathbf{S}_{t-1} + \beta_t\bm{k}_{t}\bm{v}_{t}^{\top}\in\mathbb{R}^{d_k\times d_v};
    \qquad \bm{o}_t = \mathbf{S}^\top_t \bm{q}_t\in\mathbb{R}^{d_v}
\end{equation}$$

## 3.1 Hardware-Efficient Chunkwise Algorithm

By partially expanding the recurrence for Eq. 1 into a chunk-wise formulation, we have: $$\begin{equation}
    \begin{aligned}
        \mathbf{S}_{[t]}^r & = \underbrace{\left(\prod_{i=1}^r \left(\mathbf{I} - \beta_{[t]}^i \boldsymbol{k}_{[t]}^i \boldsymbol{k}_{[t]}^{i\top}\right) \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\alpha}_{[t]}^i)}\right)}_{:= \mathbf{P}_{[t]}^r} \cdot\mathbf{S}_{[t]}^{0} + \underbrace{\sum_{i=1}^{r} \left(\prod_{j=i+1}^r \left(\mathbf{I} - \beta_{[t]}^j \boldsymbol{k}_{[t]}^j \boldsymbol{k}_{[t]}^{j\top}\right)\textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\alpha}_{[t]}^j)}\right)\cdot\beta_{[t]}^i \boldsymbol{k}_{[t]}^i\boldsymbol{v}_{[t]}^{i\top}}_{:=\mathbf{H}_{[t]}^r}
    \end{aligned}
\end{equation}$$

#### WY Representation

shi is typically employed to pack a series rank-1 updates into a single compact representation . We follow the formulation of $\mathbf{P}$ in Comba to reduce the need for an additional matrix inversion in subsequent computations. $$\begin{align}
        \mathbf{P}_{[t]}^r = \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)} - \sum_{i=1}^{r} \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r})} \boldsymbol{k}_{[t]}^i \boldsymbol{w}_{[t]}^{i\top} &&
        \mathbf{H}_{[t]}^r = \sum_{i=1}^{t} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^i \boldsymbol{u}_{[t]}^{i\top}
\end{align}$$ where the auxiliary vector $\boldsymbol{w}_t \in \mathbb{R}^{d_k}$ and $\boldsymbol{u}_t \in \mathbb{R}^{d_v}$ are computed via the following recurrence relation: $$\begin{align}
        \boldsymbol{w}_{[t]}^r &= \beta_{[t]}^r \left( \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)} \boldsymbol{k}_{[t]}^r - \sum_{i=1}^{r-1} \boldsymbol{w}_{[t]}^i\left( \boldsymbol{k}_{[t]}^{i\top}\textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r} \right)}\boldsymbol{k}_{[t]}^r \right)  \right) \\
        \boldsymbol{u}_{[t]}^r &= \beta_{[t]}^r \left(\boldsymbol{v}_{[t]}^r - \sum_{i=1}^{r-1}\boldsymbol{u}_{[t]}^i \left(\boldsymbol{k}_{[t]}^{i\top} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^r\right)  \right)
\end{align}$$

#### UT transform.

We apply the UT transform to reduce non-matmul FLOPs, which is crucial to enable better hardware utilization during training. $$\begin{align}

\mathbf{M}_{[t]}&=\left(\mathbf{I} +  \operatorname{StrictTril} \left(\operatorname{Diag}\left(\beta_{[t]}\right) \left(\textcolor{brickred}{{\bm{\Gamma}}_{[t]}^{1\rightarrow C}} \odot \mathbf{K}_{[t]} \right) \left(\frac{\mathbf{K}_{[t]}}{\textcolor{brickred}{\bm{\Gamma}_{[t]}^{1\rightarrow C}}} \right)^\top\right) \right)^{-1} \operatorname{Diag}\left(\beta_{[t]}\right)\\
\mathbf{W}_{[t]} &= \mathbf{M}_{[t]} \left(\textcolor{brickred}{{\bm{\Gamma}}_{[t]}^{1\rightarrow C}}\odot\mathbf{K}_{[t]}\right),  \quad\quad\quad \mathbf{U}_{[t]}=\mathbf{M}_{[t]} \mathbf{V}_{[t]}
\end{align}$$ The inverse of a lower triangular matrix can be efficiently computed through an iterative row-wise approach by forward substitution in Gaussian elimination .

Equivalently, in matrix form, we can update the state in chunk-wise: $$\begin{equation}
    \mathbf{S}_{[t+1]} = \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^C)} \mathbf{S}_{[t]} +   \left(\textcolor{brickred}{\bm{\Gamma}_{[t]}^{i\rightarrow C}} \odot \mathbf{K}_{[t]}\right)^\top \left(\mathbf{U}_{[t]} - \mathbf{W}_{[t]} \mathbf{S}_{[t]}\right) \in \mathbb{R}^{d_k\times d_v}
\end{equation}$$

During the output stage, we adopt an inter-block recurrent and intra-block parallel strategy to maximize matrix multiplication throughput, thereby fully utilizing the computational potential of Tensor Cores. $$\begin{equation}

    \mathbf{O}_{[t]} = 
    \underbrace{\left(\textcolor{brickred}{{\bm{\Gamma}}_{[t]}^{1\rightarrow C}} \odot\mathbf{Q}_{[t]}\right)
    \mathbf{S}_{[t]}}_\text{inter chunk} + \underbrace{\operatorname{Tril}\left(\left(\textcolor{brickred}{{\bm{\Gamma}}_{[t]}^{1\rightarrow C}} \odot \mathbf{Q}_{[t]} \right) \left(\frac{\mathbf{K}_{[t]}}{\textcolor{brickred}{{\bm{\Gamma}}_{[t]}^{1\rightarrow C}}} \right)^\top \right)}_\text{intra chunk} \underbrace{\left(\mathbf{U}_{[t]} - \mathbf{W}_{[t]} \mathbf{S}_{[t]}\right)}_{\text{``pseudo''-value term}} \in \mathbb{R}^{C\times d_v}
\end{equation}$$

## 3.2 Efficiency Analysis

r0.34

In terms of representational capacity, KDA aligns with the generalized DPLR formulation, i.e., $\mathbf{S}_t = (\mathbf{D} - \bm{a}_t \bm{b}_t^{\top}) \mathbf{S}_{t-1} + \bm{k}_t \bm{v}_t^{\top}$, both exhibiting fine-grained decay behavior. However, such fine-grained decay introduces numerical precision issues during division operations (e.g., the intra-chunk computation in Eq. 9). To address this, prior work such as GLA  performs computations in the logarithmic domain and introduces secondary chunking in full precision. This approach, however, prevents full utilization of half-precision matrix multiplications and significantly reduces operator speed. By binding both variables $\bm a$ and $\bm b$ to $\bm k$, KDA effectively alleviates this bottleneck—reducing the number of second-level chunk matrix computations from four to two, and further eliminating three additional matrix multiplications. As a result, the operator efficiency of KDA improves by roughly 100% compared to the DPLR formulation. A detailed analysis is provided in §6.2.

Figure 3: Illustration of our Kimi Linear model architecture, which consists of a stack of blocks containing a token mixing layer followed by a MoE channel-mixing layer. Specifically, we interleave <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math> KDA layers with one MLA layer for token mixing, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math> is set to 3 in our implementation.

# 4 The Kimi Linear Model Architecture

The main backbone of our model architecture follows Moonlight . In addition to fine-grained gating, we also leverage several components to further improve the expressiveness of Kimi Linear. The overall Kimi Linear architecture is shown in Figure 3.

#### Neural Parameterization

Let $\bm{x}_t \in \mathbb{R}^d$ be the $t$-th token input representation, the input to KDA for each head $h$ is computed as follows $$\begin{align*}
\bm{q}^h_t,\bm{k}^h_t &= \operatorname{L2Norm}(\operatorname{Swish}(\operatorname{ShortConv}(\mathbf{W}^h_{q/k}\bm{x}_t)))\in \mathbb{R}^{d_k}\\
\bm{v}^h_t &= \operatorname{Swish}(\operatorname{ShortConv}(\mathbf{W}^h_v\bm{x}_t))\in \mathbb{R}^{d_v} \\
\textcolor{brickred}{\bm{\alpha}^h_t} &= f(\mathbf{W}_{\alpha}^{\uparrow}\mathbf{W}_{\alpha}^{\downarrow}\bm{x}_t) \in [0,1]^{d_k}\\
\beta^h_t &= \operatorname{Sigmoid}(\mathbf{W}_{\beta}^h\bm{x}_t) \in [0,1]\\
\end{align*}$$ where $d_k, d_v$ represent the key and value head dimensions, which are set to 128 for all experiments. For $\bm{q},\bm{k},\bm{v}$, we apply a $\operatorname{ShortConv}$ followed by a $\operatorname{Swish}$ activation, following . The $\bm{q}$ and $\bm{k}$ representations are further normalized using $\operatorname{L2Norm}$ to ensure eigenvalues stability, as suggested by . The per-channel decay $\textcolor{brickred}{\bm{\alpha}^h_t}$ is parameterized via a low-rank projection ($\mathbf{W}_{\alpha}^{\downarrow}$ and $\mathbf{W}_{\alpha}^{\uparrow}$ with rank equal to the head dimension) and a decay function $f(\cdot)$ similar to those used in GDN and Mamba . Before the output projection through $\mathbf{W}_o \in \mathbb{R}^{d \times d}$, we use a head-wise RMSNorm and a data-dependent gating mechanism parameterized as: $$\begin{equation}
\begin{aligned}
\bm{o}_t = \mathbf{W}_o\left( \operatorname{Sigmoid}\left(\mathbf{W}_g^{\uparrow}\mathbf{W}_g^{\downarrow} \bm{x}_t\right)\odot \operatorname{RMSNorm}\left(\operatorname{KDA}\left( \bm{q}_t,\bm{k}_t,\bm{v}_t,\textcolor{brickred}{\bm{\alpha}_t},\beta_t \right) \right)\right) 
\end{aligned}
\end{equation}$$ Here, the output gate adopts a low-rank parameterization similar to the forget gate, to ensure a fair parameter comparison, while maintaining performance comparable to full-rank gating and alleviating the Attention Sink . The choice of nonlinear activation function is further discussed in §5.2.

#### Hybrid model architecture

Long‑context retrieval remains the primary bottleneck for pure linear attention, we therefore hybridize KDA with a small number of full global‑attention (Full MLA) layers . For Kimi Linear, we chose a layerwise approach (alternating entire layers) over a headwise one (mixing heads within layers) for its superior infrastructure simplicity and training stability. Empirically, a uniform 3:1 ratio, i.e., repeating 3 KDA layers to 1 full MLA layer, provided the best quality–throughput trade‑off. We discuss other hybridization strategies in § 7.2.

#### No Position Encoding (NoPE) for MLA Layers.

In Kimi Linear, we apply NoPE to all full attention (MLA) layers. This design delegates the entire responsibility for encoding positional information and recency bias (see § 6.1) to the KDA layers. KDA is thus established as the primary position-aware operator, fulfilling a role analogous to, or arguably stronger than, auxiliary components like short convolutions or SWA . Our findings align with prior results , who similarly demonstrated that complementing global NoPE attention with a dedicated position-aware mechanism yields competitive long-context performance.

We note that NoPE offers practical advantages, particularly for MLA. First, NoPE enables their conversion to the highly-efficient pure Multi-Query Attention (MQA) during inference. Second, it simplifies long-context training, as it obviates the need for RoPE parameter adjustments, such as frequency base tuning or methods like YaRN .

# 5 Experiments

## 5.1 Synthetic tests

We start by evaluating KDA against other competing linear attention methods on three synthetic tasks, serving as benchmark tests for long-context performance. Across all experiments, we adopt a consistent model configuration of 2 layers with 2 attention heads, each having a head dimension of 128. For each task, we train the model for at most 20,000 steps with a grid search over learning rates in $\{5\times 10^{-5}, 1\times 10^{-4}, 5\times 10^{-4}, 1\times 10^{-3}\}$. We then present the best-performing training accuracy curves. Specifically, we compare two scenarios: (1) the performance of different tasks as training length increases from 256 to 2,048 tokens, measuring the peak accuracy; and (2) the convergence speed of KDA, GDN, and Mamba2 with a fixed context length of 1,024 tokens.

(a) Palindrome

(b) MQAR

(c) Stack

Figure 4: Results on synthetic tasks: palindrome, multi query associative recall, and the state tracking.

#### Palindrome

Palindrome requires the model to reproduce a given sequence of random tokens in reverse order. As illustrated in Table 5.1, given an input like “”, the model must generate its exact reversal. Such copying tasks are known to be difficult for linear attention models , as they struggle to precisely retrieve the entire history from a compressed, fixed-size memory state.

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|---:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Input** | O | G | R | S | U | N | E |  | E | N | U | S | R | G | O |  |  |  |
| **Output** | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | N | U | S | R | G | O | $\phi$ |  |  |  |

#### Multi Query Associative Recall (MQAR)

MQAR assesses the model’s ability to retrieve values associated with multiple queries that appear at various positions within the context. For instance, as shown in Table 5.1, the model is asked to recall <span style="color: brickred">0</span> for the query <span style="color: brickred">B</span> and <span style="color: midnightblue">5</span> for <span style="color: midnightblue">G</span>. This task is known to be highly correlated with language modeling performance .

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|---:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Input** | A | 1 | C | 3 | <span style="color: brickred">B</span> | <span style="color: brickred">0</span> | M | 8 | <span style="color: midnightblue">G</span> | <span style="color: midnightblue">5</span> | E | 4 |  | <span style="color: brickred">B</span> | <span style="color: midnightblue">G</span> |  |  |  |
| **Output** | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | $\phi$ | <span style="color: brickred">0</span> | <span style="color: midnightblue">5</span> |  |  |  |

#### Stack

We assess the state tracking capabilities of each candidate by simulating the standard LIFO (Last In First Out) stack operations. Our setup involves 64 independent stacks, each identified by a unique ID. The model processes a sequence of two operations: 1) PUSH: an action like “ <span style="color: midnightblue">1</span> <span style="color: midnightblue">G</span>” adds the element <span style="color: midnightblue">G</span> to stack <span style="color: midnightblue">1</span>; 2) POP: an action like “ <span style="color: brickred">0</span> <span style="color: brickred">E</span>” requires the model to predict the element <span style="color: brickred">E</span> most recently pushed onto stack <span style="color: brickred">0</span>. The objective is to accurately track the states of all stacks and predict the correct element upon each pop request.

Figure 4 shows the final results. Across all tasks, KDA consistently achieves the highest accuracy as the sequence length increases from 256 to 2,048 tokens. In particular, on the Palindrome and recall-intensive MQAR tasks, KDA converges significantly faster than GDN. This confirms the benefits of our fine-grained decay, which enables the model to selectively forget irrelevant information while preserving crucial memories more precisely. We also observe that Mamba2 , a typical linear attention that uses only multiplicative decay and lacks a delta rule, fails on all tasks in our model settings.

## 5.2 Ablation on Key Components of Kimi Linear

|  |  | Training PPL ($\downarrow$) | Validation PPL ($\downarrow$) |  |
|---:|---:|:--:|:--:|:--:|
| Hybrid ratio | 3:1 | **9.23** | **5.65** |  |
|  | 0:1 | 9.45 | 5.77 |  |
|  | 1:1 | 9.29 | 5.66 |  |
|  | 7:1 | 9.23 | 5.70 |  |
|  | 15:1 | 9.34 | 5.82 |  |
| *w/o* output gate | 9.25 | 5.67 |  |  |
| *w/ $\mathrm{swish}$* output gate | 9.43 | 5.81 |  |  |
| *w/o* convolution layer | 9.29 | 5.70 |  |  |

Table 1: Ablation study on the hybrid ratio of KDA to MLA attention and other key components. We list the training and validation perplexities (lower is better) for comparison. The best-performing model, used in our final experiments, is highlighted in gray.

We conducted a series of ablation studies by directly comparing different models to the first-scale scaling law model, i.e., 16 heads, 16 layers. All models were trained with the same FLOPs budget and hyperparameters for a fair comparison. We report the training and validation perplexities (PPLs) in Table 1. The validation PPL is calculated on a high-quality dataset whose distribution differs significantly from the pre-training corpus, emphasizing generalization under distribution shift, and thus the differences in training and validation perplexities.

#### Output gate

We compare our default $\mathrm{Sigmoid}$ output gate against two variants: one with no gating and another with $\mathrm{swish}$ gating. The results show that removing the gate degrades performance. Moreover, the $\mathrm{swish}$ gate adopted by performs substantially worse than $\mathrm{Sigmoid}$. Our observation is consistent with , who also conclude that $\mathrm{Sigmoid}$ gating offers superior performance. So we adopt $\mathrm{Sigmoid}$ across all of our experiments, including GDN-H.

#### Convolution Layer

Lightweight depthwise convolutions with a small kernel size (e.g., 4) can be effective at capturing local token dependencies and are widely adopted by many recent architectures . We validate its efficacy in Table 1, demonstrating that convolutional layers continue to play a non-negligible role in hybrid models.

#### Hybrid ratio

We performed an ablation study to determine the optimal hybrid ratio of KDA linear attention layers to MLA full attention layers. Among the configurations tested, the 3:1 ratio (3 KDA layers for every 1 MLA layer) yielded the best results, achieving the lowest training and validation losses. We observed clear trade-offs with other ratios: a higher ratio (e.g., 7:1) produced a comparable training loss but led to significantly worse validation performance, while a lower ratio (e.g., 1:1) maintained a similar validation loss but at the cost of increased inference overhead. Furthermore, the pure full-attention baseline (0:1) performed poorly. Thus, the 3:1 configuration offers the most effective balance between model performance and computational efficiency.

#### NoPE vs. RoPE

As shown in Table 5, the Kimi Linear consistently excels on long‑context evaluations, whereas Kimi Linear (RoPE) attains similar scores on short‑context tasks. We posit that this divergence arises from how positional bias is distributed across depth. In Kimi Linear (RoPE), the global attention layer carries a strong, explicit relative positional signal, while the linear attention (e.g., GDN) contributes a weaker, implicit positional inductive bias. This mismatch yields an overemphasis on short‑range order in the global layer, which benefits short contexts but makes the model less flexible when adapting mid‑training to extended contexts. By contrast, Kimi Linear induces a more balanced positional bias across layers, which improves robustness and extrapolation at long ranges, leading to stronger long‑context performance. Regarding long context performance, as shown in Table 5, Kimi Linear achieves the best average score across different long context benchmarks, which verifies the benefits we claim in the last section.

## 5.3 Scaling Law of Kimi Linear

| \# Act. Params. | Head | Layer | Hidden | Tokens | lr | batch size |  |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 653M | 16 | 16 | 1216 | <span style="color: white">0</span>38.8B | $2.006\times 10^{-3}$ | 336 |  |
| 878M | 18 | 18 | 1376 | <span style="color: white">0</span>59.8B | $1.790\times 10^{-3}$ | 432 |  |
| 1.1B | 20 | 20 | 1536 | <span style="color: white">0</span>85.2B | $1.617\times 10^{-3}$ | 512 |  |
| 1.4B | 22 | 22 | 1632 | 102.5B | $1.486\times 10^{-3}$ | 576 |  |
| 1.7B | 24 | 24 | 1776 | 128.0B | $1.371\times 10^{-3}$ | 640 |  |

Table 2: Model configurations and hyperparameters for scaling law experiments.

Denotes the number of activated parameters in our MoE models, excluding embeddings.

All models were trained with a context length of 4,096.

Figure 5: The fitted scaling law curves for MLA and Kimi Linear.

We conducted scaling law experiments on a series of MoE models following the Moonlight architecture. In all experiments, we activated 8 out of 64 experts and utilized the Muon optimizer . Details and hyperparameters are listed in Table 2.

For MLA, following the Chinchilla scaling law methodology , we trained five language models of different sizes, carefully tuning their hyperparameters through grid search to ensure optimal performance for each model. For KDA, we maintained the best hybrid ratio of 3:1 as ablated in Table 1. Except for this, we adhered strictly to the MLA training configuration without any modifications. As shown in Figure 5, Kimi Linear achieves $\sim 1.16\times$ computational efficiency compared to the MLA baselines with compute optimal training. We expect that careful hyperparameter tuning will yield superior scaling curves for KDA.

## 5.4 Experimental Setup

#### Kimi Linear and baselines settings

We evaluate our Kimi Linear model against a full-attention MLA baseline and a hybrid Gated DeltaNet (GDN-H) baseline, all of which share the same architecture, parameter count, and training setup for fair comparisons. The model configuration is largely aligned with Moonlight , with the key distinction that MoE sparsity is increased to 32. Each model activates 8 out of 256 experts, including one shared expert, resulting in 48 billion total parameters and 3 billion active parameters per forward pass. The first layer is implemented as a dense layer without MoE, ensuring stable training. To evaluate the effectiveness of NoPE in Kimi Linear, we also introduce a hybrid KDA baseline using RoPE with the same model configuration, referred to as Kimi Linear (RoPE).

#### Evaluation Benchmarks

Our evaluation encompasses three primary categories of benchmarks, each designed to assess distinct capabilities of the model:

- **Language Understanding and Reasoning**: Hellaswag , ARC-Challenge , Winogrande , MMLU , TriviaQA , MMLU-Redux , MMLU-Pro , GPQA-Diamond , BBH , and .

- **Code Generation**: LiveCodeBench v6 [^4], EvalPlus .

- **Math & Reasoning**: AIME 2025, MATH 500, HMMT 2025, PolyMath-en.

- **Long-context**: MRCR [^5] , RULER , Frames , HELMET-ICL , RepoQA , Long Code Arena and LongBench v2 .

- **Chinese Language Understanding and Reasoning**: C-Eval , and CMMLU .

#### Evaluation Configurations

All models are evaluated using temperature 1.0. For benchmarks with high variance, we report the score of Avg@$k$. For base model, We employ perplexity-based evaluation for MMLU, MMLU-Redux, GPQA-Diamond, and C-Eval. Otherwise, generation-based evaluation is adopted. To mitigate the high variance inherent to GPQA-Diamond, we report the mean score across eight independent runs. All evaluations are conducted using our internal framework derived from LM-Harness-Evaluation , ensuring consistent settings across all models.

### 5.4.1 Pre-training recipe

#### Pre-training recipe

All models are pretrained using a 4,096-token context window, the MuonClip optimizer, and the WSD learning rate schedule, processing a shared total of 1.4 trillion tokens sampled from the K2 pretraining corpus . The learning rate is set to $1.1\times 10^{-3}$, and the global batch size is fixed at 32 million tokens. They also adopt the same annealing schedule and long-context activation phase established in Kimi K2 .

Our final released Kimi Linear checkpoint is pretrained using the same procedure, but with an expanded total of 5.7 trillion tokens to match the pretraining tokens of Moonlight. In addition, the final checkpoint supports a context length of up to 1 million tokens. We compare the performance of Kimi Linear@5.7T and Moonlight in Appendix D

### 5.4.2 Post-training recipe

#### SFT recipe

The SFT dataset extends the Kimi K2 SFT data by incorporating additional reasoning tasks, creating a large-scale instruction-tuning dataset that spans diverse domains with a heavy emphasis on math and coding. We employ a multi-stage SFT approach, initially training the model on a broad range of diverse SFT data for general instruction-following, followed by scheduled targeted training on reasoning-intensive data to enhance the model’s reasoning capabilities.

#### RL recipe

For the RL training prompt set, we primarily integrate three data sources: mathematics, code, and STEM. The main purpose of this enhancement is to boost the model’s reasoning ability. Before conducting RL, we pre-selected data that matches a moderate difficulty level for the starting checkpoint.

A known risk of RL training is the potential degeneration of general capabilities. To mitigate this, we incorporate the PTX loss  during RL, following the practice of K2 . This involves concurrent SFT on a high-quality, distributionally diverse dataset in the RL progress. Our PTX dataset spans both reasoning and general-purpose tasks. All data mentioned above are subsets derived from the training recipe of the K2 model .

For the RL algorithm, we use the same algorithm as in K1.5 , while introducing several advanced tricks. We noticed that the precision mismatch between training and inference engines may lead to unstable RL learning. Therefore we introduce truncated importance sampling, a method that effectively mitigates the policy mismatch between rollout and training . We also dynamically adjust the KL penalty and the mini batch size (*i.e.*, the number of updates per iteration) to make the RL training stable and avoid collapse of entropy .

## 5.5 Main results

### 5.5.1 Kimi Linear@1.4T results

#### Pretrain results

We compared our Kimi Linear model against two baselines (MLA and hybrid GDN-H) using a 1.4T pretraining corpus in Table 3. The evaluation focused on three areas: general knowledge, reasoning (math and code), and Chinese tasks. Kimi Linear consistently outperformed both baselines across almost all categories.

- General Knowledge: Kimi Linear scores highest on all of the key benchmarks like BBH, MMLU and HellaSwag.

- Reasoning: It leads in math (GSM8K) and most code tasks (CRUXEval). However, it scores slightly lower on EvalPlus compared to GDN-H.

- Chinese Tasks: Kimi Linear achieves the top scores on CEval and CMMLU.

In summary, Kimi Linear demonstrated the strongest performance, positioning it as a strong alternative to full-attention architectures at short context pretraining.

|               | Type Base      |   MLA    |  GDN-H   | Kimi Linear |     |
|--------------:|:---------------|:--------:|:--------:|:-----------:|:---:|
|               | Trained Tokens |   1.4T   |   1.4T   |    1.4T     |     |
|     *General* | HellaSwag      |   81.7   |   82.2   |  **82.9**   |     |
|               | ARC-challenge  |   64.6   |   66.5   |  **67.3**   |     |
|               | Winogrande     |   78.1   |   77.9   |  **78.6**   |     |
|               | BBH            |   71.6   |   70.6   |  **72.9**   |     |
|               | MMLU           |   71.6   |   72.2   |  **73.8**   |     |
|               | MMLU-Pro       |   47.2   |   47.9   |  **51.0**   |     |
|               | TriviaQA       |   68.9   |   70.1   |  **71.7**   |     |
| *Math & Code* | GSM8K          |   83.7   |   81.7   |  **83.9**   |     |
|               | MATH           | **54.7** |   54.1   |  **54.7**   |     |
|               | EvalPlus       |   59.5   | **63.1** |    60.2     |     |
|               | CRUXEval-I-cot |   51.6   |   56.0   |  **56.6**   |     |
|               | CRUXEval-O-cot |   61.5   |   58.1   |  **62.0**   |     |
|     *Chinese* | CEval          |   79.3   |   79.1   |  **79.5**   |     |
|               | CMMLU          |   79.5   |   80.7   |  **80.8**   |     |

Table 3: Performance comparison of Kimi Linear with the full-attention MLA baseline and the hybrid GDN baseline, all after the same pretraining recipe. Kimi Linear consistently outperforms both MLA and GDN-H on short-context pretrain evaluations. Best per-column results are **bolded**.

|               | Type Instruct             |   MLA    |  GDN-H   | Kimi Linear |
|--------------:|:--------------------------|:--------:|:--------:|:-----------:|
|               | Trained Tokens            |   1.4T   |   1.4T   |    1.4T     |
|     *General* | BBH                       |   68.2   |   68.5   |  **69.4**   |
|               | MMLU                      |   75.7   |   75.6   |  **77.0**   |
|               | MMLU-Pro                  |   65.7   |   64.8   |  **67.4**   |
|               | MMLU-Redux                |   79.2   |   78.7   |  **80.3**   |
|               | GPQA-Diamond (Avg@8)      |   57.1   |   58.6   |  **62.1**   |
|               | LiveBench (Pass@1)        |   45.7   | **46.4** |    45.2     |
| *Math & Code* | AIME 2025 (Avg@64)        |   20.6   |   21.1   |  **21.3**   |
|               | MATH500 (Acc.)            |   80.8   | **83.0** |    81.2     |
|               | HMMT 2025 (Avg@32)        |   11.3   |   11.3   |  **12.5**   |
|               | PolyMath-en (Avg@4)       |   41.3   |   41.5   |  **43.6**   |
|               | LiveCodeBench v6 (Pass@1) |   25.1   |   25.4   |  **26.0**   |
|               | EvalPlus                  | **62.6** |   62.5   |    61.0     |

Table 4: Performance comparison of Kimi Linear with the full-attention MLA baseline and the hybrid GDN baseline, all using the same SFT recipe after pretraining. Kimi Linear consistently outperforms both MLA and GDN-H on short-context instruction-tuned benchmarks. Best per-column results are **bolded**.

width=1, center

|  | RULER | MRCR | HELMET-ICL | LongBench V2 | Frames | RepoQA | Long Code Arena | Avg. |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  |  |  |  |  |  |  | Lib | Commit |  |  |  |  |  |  |  |  |
| MLA | 81.3 | 22.6 | 88.0 | **36.1** | **60.5** | 63.0 | 32.8 | **33.2** | 52.2 |  |  |  |  |  |  |  |
| GDN-H | 80.5 | 23.9 | 85.5 | 32.6 | 58.7 | 63.0 | 34.7 | 30.5 | 51.2 |  |  |  |  |  |  |  |
| Kimi Linear (RoPE) | 78.8 | 22.0 | 88.0 | 35.4 | 59.9 | 66.5 | 31.3 | 32.5 | 51.8 |  |  |  |  |  |  |  |
| Kimi Linear | **84.3** | **29.6** | **90.0** | 35.0 | 58.8 | **68.5** | **37.1** | 32.7 | **54.5** |  |  |  |  |  |  |  |

Table 5: Comparisons of Kimi Linear with MLA, GDN-H, and Kimi Linear (RoPE) across long-context benchmarks. The last column reports the overall average ($\uparrow$). All models is trained on 1.4T tokens. Best per-column results are **bolded**.

#### SFT results

Kimi Linear demonstrates strong performance across both general and math & code tasks after undergoing the same supervised fine-tuning (SFT) recipe, consistently outperforming MLA and GDN-H. In general tasks, Kimi Linear leads across the board, achieving the top scores on various MMLU benchmarks, BBH, and GPQA-Diamond. In math & code tasks, it surpasses both baselines on difficult benchmarks like AIME 2025, HMMT 2025, PolyMath-en, and LiveCodeBench. Despite some minor exceptions like MATH500 and EvalPlus, Kimi Linear shows robust superiority across the tasks, confirming its clear superiority to the other models tested (GDN-H and MLA).

#### Long Context Performance Evaluation

We evaluate the long-context performance of Kimi Linear against three baseline models—MLA, GDN-H, and Kimi Linear (RoPE)—across several benchmarks at 128k context length (see Table 5). The results highlight Kimi Linear’s clear superiority in these long-context tasks. It consistently outperformed MLA and GDN-H, achieving the highest scores on RULER (84.3) and RepoQA (68.5) by a significant margin. This pattern of outperformance held across most other tasks, except for LongBench V2 and Frames. Overall, Kimi Linear achieved the highest average score (54.5), further reinforcing its effectiveness as a leading attention architecture in long-context scenarios.

#### RL results

(a)

(b)

(c)

Figure 6: The training and test accuracy curves for Kimi Linear@1.4T and MLA@1.4T during Math RL training. Kimi Linear consistently outperforms the full attention baseline by a sizable margin during the whole RL process.

To compare the RL convergence properties of Kimi Linear and MLA, we conduct RLVR using the in-house mathematics training set from , and evaluate on mathematics test sets (e.g., AIME 2025, MATH500), while keeping the algorithm and all hyperparameters identical to ensure a fair comparison of performance.

As shown in Figure 6, Kimi Linear demonstrates better efficiency compared to MLA. On the training set, even though both models start at similar points, the growth rate of training accuracy for Kimi Linear is significantly higher than that of MLA, and the gap gradually widens. On the test set, similar phenomena are observed. For example, on MATH500 and AIME2025, Kimi Linear achieves faster and better improvement compared to MLA. Overall, in reasoning-intensive long-form generation under RL, we empirically observe that Kimi Linear performs significantly better than MLA.

**Summary of overall findings** During the pretraining and SFT stages, a clear performance hierarchy was established: Kimi Linear outperformed GDN-H, which in turn outperformed MLA. However, this hierarchy shifted in long-context evaluations. While Kimi Linear maintained its top position, GDN-H’s performance declined, placing it behind MLA. Furthermore, in the RL stage, Kimi Linear also demonstrated superior performance over MLA. Overall, Kimi Linear consistently ranked as the top performer across all stages, establishing itself as a superior alternative to full attention architectures.

## 5.6 Efficiency Comparison

(a)

(b)

Figure 7: (a) The prefilling time of MLA (full attention), hybrid GDN-H and our Kimi Linear. (b) The time per output token (TPOT) for MLA, GDN-H and Kimi Linear during decoding. (We use batch size = 1 here for tests.)

#### Prefilling & Decoding speed

We compare the training and decoding times for full attention MLA , GDN-H, and Kimi Linear in Figure 7 and Figure 7. Note that all models are based on the Kimi Linear 48B setting, with the same number of layers and attention heads. We observe that: 1) Despite incorporating a more fine-grained decay mechanism, Kimi Linear introduces negligible latency overhead compared to GDN-H during prefilling. As shown in Figure 7, their performance curves are virtually indistinguishable, confirming that our method maintains high efficiency. The hybrid Kimi Linear model demonstrates a clear efficiency advantage over the MLA baseline as sequence length increases. While its performance is comparable to MLA at shorter lengths (4k–16k), it becomes significantly faster from 128k onwards. This efficiency gap widens dramatically at scale, with Kimi Linear outperforming MLA by a factor of $2.3$ for 512k sequences and $2.9$ for 1M sequences. As shown in Figure 1, Kimi Linear fully demonstrates its advantages during the decoding phase. For decoding at 1M context length, Kimi Linear is $6\times$ faster than full attention.

# 6 Discussions

## 6.1 Kimi Delta Attention as learnable position embeddings

The standard attention in transformers is by design agnostic to the sequence order of its inputs , thus necessitating explicit positional encodings . Among various methods, RoPE has emerged as the *de facto* standard in modern LLMs due to its effectiveness . The mechanism of multiplicative positional encodings like RoPE can be analyzed through a generalized attention formulation: $$\begin{equation}
    s_{t,i} = \bm{q}_t^{\top}  \left( \prod_{j=i+1}^t \mathbf{R}_j\right) \bm{k}_i
\end{equation}$$

where the position relationship between the $t$-th query $\bm{q}_t$ and the $i$-th key $\bm{k}_i$ is reflected by the cumulative matrix products. RoPE defines the transformation matrix $\mathbf{R}_j$ as a block diagonal matrix composed of $d_k/2$ 2D rotation matrices $\mathbf{R}_j^{k} = \begin{psmallmatrix} \cos(j\theta_k) & -\sin (j\theta_k) \\ \sin(j\theta_k) & \cos(j\theta_k) \end{psmallmatrix}$ with **per-2-dimensional** angular frequency $\theta_k$. Due to the properties of rotation matrices, i.e., $\mathbf{R}_{t-i}=\mathbf{R}_t^\top\mathbf{R}_i$, absolute positional information $\mathbf{R}_t$ and $\mathbf{R}_i$ can be applied separately to $\bm{q}_t$ and $\bm{k}_i$, which are then transformed into relative positional information $t-i$ encoded as $\prod_{j=i+1}^t \mathbf{R}_j=\begin{psmallmatrix} \cos((t-i)\theta_k) & -\sin ((t-i)\theta_k) \\ \sin((t-i)\theta_k) & \cos((t-i)\theta_k) \end{psmallmatrix}$.

Consequently, we show that linear attentions with the gated delta rule can be expressed in a comparable formulation in Eq. 16. Similar forms for other attention variants are summarized in Table 6. $$\begin{align}
    \bm{o}_t = \sum_{i=1}^t \left( \bm{q}_t^{\top} \left(\prod_{j=i+1}^t\textcolor{brickred}{\mathbf{A}_j}\left(\mathbf{I}-\beta_j\bm{k}_j\bm{k}_j^\top\right) \right)\bm{k}_j\right) \bm{v}_j
\end{align}$$

width=1

|  | Recurrent form | Parallel form |  |
|---:|:---|:---|:---|
| SA | $\sum\limits_{j=1}^t  \exp\left( \bm{q}_t^{\top} \bm{k}_j \right)\bm{v}_j$ | $\left(\exp\left( \mathbf{QK^\top} \right)\odot \mathbf{M}\right) \mathbf{V}$ |  |
| SA + RoPE | $\sum\limits_{j=1}^t \exp\left( \bm{q}_t^{\top} {\left( \prod\limits_{s=j+1}^t \bm{R}_s\right)} \bm{k}_j \right) \bm{v}_j$ | $\left(\exp\left( \mathbf{R\left(Q\right)R\left(K\right)^\top} \right)\odot \mathbf{M}\right) \mathbf{V}$ |  |
| LA | $\sum\limits_{j=1}^t \left( \bm{q}_t^{\top} \bm{k}_j \right)\bm{v}_j$ | $\left(\mathbf{QK^\top} \odot \mathbf{M}\right) \mathbf{V}$ |  |
| Mamba2 | $\sum\limits_{j=1}^t \left( \bm{q}_t^{\top} {\left(\prod\limits_{s=j+1}^t\textcolor{brickred}{\alpha_s} \right)}\bm{k}_j \right)\bm{v}_j$ | $\left( \mathbf{QK^\top} \odot \textcolor{brickred}{\mathcal{A}}\odot \mathbf{M}\right)\mathbf{V}$ |  |
| GLA | $\sum\limits_{j=1}^t \left( \bm{q}_t^{\top} {\left(\prod\limits_{s=j+1}^t\textcolor{brickred}{\operatorname{Diag}\left(\bm{\alpha}_s\right)} \right)}\bm{k}_j \right)\bm{v}_j$ | $\left(\left( \mathbf{Q} \odot \textcolor{brickred}{\mathbf{\Gamma}}\right) \left(\frac{\mathbf{K}}{\textcolor{brickred}{\mathbf{\Gamma}}} \right)^\top\odot \mathbf{M}\right)\mathbf{V}$ |  |
| DeltaNet | $\sum\limits_{j=1}^t \left( \bm{q}_t^{\top} {\left(\prod\limits_{s=j+1}^t\left(\mathbf{I}-\bm{k}_s\bm{k}_s^\top\right) \right)}\bm{k}_j \right)\bm{v}_j$ | $\left(\mathbf{QK^\top} \odot \mathbf{M}\right)\left( \mathbf{I} + \mathbf{KK^{\top}}\odot \mathbf{M}^{-} \right)^{-1}\mathbf{V}$ |  |
| FoX | $\sum\limits_{j=1}^t \exp\left( \bm{q}_t^{\top} \bm{k}_j \right){\left(\prod\limits_{s=j+1}^t \textcolor{brickred}{\alpha_s} \right)}\bm{v}_j$ | $\left(\exp\left( \mathbf{QK^\top} \right)\odot \textcolor{brickred}{\mathcal{A}} \odot \mathbf{M} \right) \mathbf{V}$ |  |
| DeltaFormer | $\sum\limits_{j=1}^t  \left(\phi(\bm{q}_t)^{\top} {\left(\prod\limits_{s=j+1}^t\left(\mathbf{I}-\phi\left(\bm{k}_s\right)\phi\left(\bm{w}_s\right)^\top\right) \right)}\phi\left(\bm{k}_j\right)\right) \bm{v}_j$ | $\left(\exp\left( \mathbf{QK^\top} \right)\odot \mathbf{M}\right) \left( \mathbf{I} + \exp\left(\mathbf{WK^{\top}} \right)\odot \mathbf{M}^-\right)^{-1}\mathbf{V}$ |  |
| PaTH-FoX | $\sum\limits_{j=1}^t \exp\left( \bm{q}_t^{\top} {\left(\prod\limits_{s=j+1}^t\left(\mathbf{I}-\bm{w}_s\bm{w}_s^\top\right) \right)}\bm{k}_j \right)\left(\prod\limits_{s=j+1}^t\textcolor{brickred}{\alpha_s}\right) \bm{v}_j$ | $\left(\exp\left(\left(\mathbf{QK^\top} \odot \mathbf{M}\right) \left(\mathbf{I} + \mathbf{WW^{\top}} \odot \mathbf{M}^-\right)^{-1}\right)\odot \textcolor{brickred}{\mathcal{A}}\odot\mathbf{M}\right)\mathbf{V}$ |  |
| GDN | $\sum\limits_{j=1}^t \left( \bm{q}_t^{\top} {\left(\prod\limits_{s=j+1}^t\textcolor{brickred}{\alpha_s}\left(\mathbf{I}-\bm{k}_s\bm{k}_s^\top\right) \right)}\bm{k}_j \right)\bm{v}_j$ | $\left(\mathbf{QK^\top} \odot \textcolor{brickred}{\mathcal{A}}\odot \mathbf{M}\right)\left( \mathbf{I} + \mathbf{KK^{\top}}\odot \textcolor{brickred}{\mathcal{A}} \odot \mathbf{M}^{-}\right)^{-1}\mathbf{V}$ |  |
| Comba | $\sum\limits_{j=1}^t \left( \bm{q}_t^{\top} {\left(\prod\limits_{s=j+1}^t\left(\textcolor{brickred}{\alpha_s}-\bm{k}_s\bm{k}_s^\top\right) \right)}\bm{k}_j \right)\bm{v}_j$ | $\left(\mathbf{QK^\top} \odot \textcolor{brickred}{\mathcal{A}}\odot \mathbf{M}\right)\left( \mathbf{I} + \mathbf{KK^{\top}}\odot \textcolor{brickred}{\mathcal{A}^{i-1/j}} \odot \mathbf{M}^{-}\right)^{-1}\mathbf{V}$ |  |
| RWKV7 | $\sum\limits_{j=1}^t \left( \bm{q}_t^{\top} {\left(\prod\limits_{s=j+1}^t\left(\textcolor{brickred}{\operatorname{Diag}\left(\bm{\alpha}_s\right)}-\left(\bm{b}_s\odot\hat{\bm{k}}_s\right)\hat{\bm{k}}_s^\top\right) \right)}\bm{k}_j \right)\bm{v}_j$ | $\left(\left(\mathbf{Q} \odot \textcolor{brickred}{\mathbf{\Gamma}}\right)\left(\frac{{\mathbf{K}}}{\textcolor{brickred}{\mathbf{\Gamma}}} \right)^\top\odot \mathbf{M}\right)\left( \mathbf{I} + \left(\hat{\mathbf{K}} \odot \textcolor{brickred}{\overset{0 \to t-1}{\mathbf{\Gamma}}}\right)\left(\frac{\tilde{\mathbf{K}}\odot \mathbf{B}}{\textcolor{brickred}{\mathbf{\Gamma}}} \right)^\top\odot\mathbf{M}^{-1}\right)^{-1}\mathbf{V}$ |  |
| **KDA** (ours) | $\sum\limits_{j=1}^t \left( \bm{q}_t^{\top} {\left(\prod\limits_{s=j+1}^t\textcolor{brickred}{\operatorname{Diag}\left(\bm{\alpha}_s\right)}\left(\mathbf{I}-\bm{k}_s\bm{k}_s^\top\right) \right)}\bm{k}_j \right) \bm{v}_j$ | $\left(\left(\mathbf{Q} \odot \textcolor{brickred}{\mathbf{\Gamma}}\right)\left(\frac{\mathbf{K}}{\textcolor{brickred}{\mathbf{\Gamma}}} \right)^\top\odot \mathbf{M}\right)\left( \mathbf{I} + \left(\mathbf{K} \odot \textcolor{brickred}{\mathbf{\Gamma}}\right)\left(\frac{\mathbf{K}}{\textcolor{brickred}{\mathbf{\Gamma}}} \right)^\top\odot\mathbf{M}^{-1}\right)^{-1}\mathbf{V}$ |  |

Table 6: An overview of attention mechanisms in their mathematically equivalent recurrent ($\boldsymbol{o}_t$) and parallel ($\mathbf{O}$) forms. We omitted the normalization term and $\beta_t$ to achieve a more concise representation. The function $\phi$ refers to the infinite-dimensional feature space corresponding to the exponential kernel, i.e., $\phi(\bm{q})^\top \phi(\bm{k}) = \exp(\bm{q}^\top \bm{k})$.

From this perspective, GDN can be interpreted as a form of multiplicative positional encoding whose transition matrix is data-dependent, thereby relaxing the orthogonality constraint imposed by RoPE and can be potentially more powerful . [^6] This provides a potential solution to the known extrapolation issues of RoPE, whose fixed frequencies can cause overfitting to context lengths seen during training . Some recent works adopt workarounds like partial RoPE or even forgo explicit positional encodings entirely (NoPE) . Given that GDN serves as an analogue role to RoPE, we choose NoPE for global full attention layers (MLA) in our model, allowing positional information to be captured dynamically by our proposed KDA model.

Moreover, a key strength of RoPE is its fine-grained positional encoding, achieved by assigning different rotation frequencies to each pair of dimensions, which functions analogously to a Nonuniform Fourier Transform along the feature dimension. Standard GDN, however, employs a per-head scalar decay and lacks this per-dimensional diversity, which motivates us to propose KDA with a learnable channel-wise gate.

Listing 8a: PyTorch-style pseudo code for chunkwise DPLR.

Listing 8b: PyTorch-style pseudo code for chunkwise KDA.

Listing 8b: PyTorch-style pseudo code for chunkwise KDA.

## 6.2 Relation to DPLR

(Gated) DeltaNet can be generalized to a more expressive *Diagonal-Plus-Low-Rank* (DPLR) structure, defined as $\mathbf{D} - \bm{a}_t \bm{b}_t^\top$. This structure was also explored in models such as S4 , which employed a static DPLR formulation as the state transition matrix. During computation, this matrix is typically jointly diagonalized into the complex plane, thereby restricting its expressiveness to diagonal transformations .

While the DPLR structure introduces richer model interactions and can potentially enhance recall through its key–value update rule, it also suffers from a notable limitation: high computational cost and poor parallelizability. These drawbacks make DPLR inherently slower in large-scale or real-time scenarios, where maintaining parameter efficiency becomes a crucial design challenge.

To address this issue, KDA introduces a constrained variant of DPLR, where Eq. 1 can be rewritten as $\mathbf{S}_t = \left( \textcolor{brickred}{\operatorname{Diag}\!\left(\bm{\alpha}_t \right)} - \beta_t \bm{k}_t \bm{k}_t^{\top} \textcolor{brickred}{\operatorname{Diag}\!\left(\bm{\alpha}_t \right)} \right)\mathbf{S}_{t-1} + \beta_t \bm{k}_t \bm{v}_t^{\top}$ with the correspondence between the two given by: $$\mathbf{S}_t = (\mathbf{D} - \bm{a}_t \bm{b}_t^{\top}) \mathbf{S}_{t-1} + \bm{k}_t \bm{v}_t^{\top}, \mathrm{s.t.},\;\; \mathbf{D} = \textcolor{brickred}{\operatorname{Diag}\!\left(\bm{\alpha}_t \right)}, 
\bm{a}_t = \beta_t \bm{k}_t,
\bm{b}_t = \bm{k}_t \odot\textcolor{brickred}{\bm{\alpha}_t}.$$ Furthermore, by sharing $\textcolor{brickred}{\bm{\alpha}_t}$, we can factor it out as in Eq. 1, enabling a fine-grained multiplicative decay over $\mathbf{S}_t$ in a manner similar to GLA , followed by a Householder-style transformation like DeltaNet  for efficient state updating. We provide a side-by-side comparison of the chunkwise PyTorch-style pseudocode implementations for DPLR and KDA in Listing 8a and Listing 8b.The key improvements are highlighted below:

- Listing 8a <span style="background-color: red!10">Line 13-16</span> vs., Listing 8b <span style="background-color: green!10">Line 14-15</span>: the reciprocal of the cumulative decay term $1/\Gamma$ in chunkwise form (Eq. 9) can introduce numerical instability. While we can resolve this issue by secondary chunking , it incurs additional computation and I/O overhead. By fixing $\bm{a}=\bm{b} = \bm{k}$ in the DPLR formulation, KDA removes the need for two secondary chunking steps, substantially reducing redundant operations and improving overall efficiency.

- Listing 8a <span style="background-color: red!10">Line 25-27,31-32</span> vs., Listing 8b <span style="background-color: green!10">Line 26,29</span>: KDA further eliminates roughly three matrix multiplications during inter-chunk and output computation, leading to significant kernel-level acceleration.

We further benchmark the kernel speed in Fig. 2, showing that KDA achieves nearly $2\times$ the speed of DPLR for sequence lengths up to $64\text{k}$.

## 6.3 Complexity Analysis

#### Training flops

We maintain a similar number of parameters in Kimi Linear as in the full attention MLA. The linear projection calculation remains identical to that of the global attention layer. The key distinction lies in the FLOPs associated with attention computation. For simplicity, we focus on non-variable length scenarios. Based on the implementation of the gated rule kernel, the theoretical FLOPs for a single attention head with headdim $d_h$ and a fixed chunk size $C = 64$ in the gated delta rule (per sequence of length $T$) are as follows: $$\begin{align}
\mathrm{FLOPs}_{\text{KDA}}(T; C, d_h)
&= 6 T d_h^2 + 3 T C d_h + T C^2.
\end{align}$$ For full (global) attention, the dominant term per head is $$\begin{equation}
\mathrm{FLOPs}_{\text{Attn}}(T; d_h) \;=\; 2 T^2 d_h.
\end{equation}$$

##### Inference strategy and cost

The inference strategy in Kimi Linear employs a hybrid approach to optimize both computational and I/O efficiency. During the prefill phase, the model utilizes a FLOP-intensive chunk kernel (see § 3.1), while switching to the more efficient recurrent kernel (Eq. 2) for autoregressive generation. A key advantage of the Linear KDA is its ability to maintain a fixed-sized state ($d_k \times d_v$ per head, with $d_k = d_v = 128$) regardless of sequence length. For our hybrid model, as sequence length increases, the I/O-bounded decoding time approaches a maximum hybrid efficiency ratio of 3:1 compared to full attention. This trend is reflected in Fig. 7, where Kimi Linear achieves a $2.3\times$ speedup at a 1M token context. Additionally, by eliminating the need for a large, linear-scaling KV cache, Kimi Linear is able to reallocate memory resources to support larger batch sizes, enhancing overall throughput. In long-context scenarios (up to 1M tokens), this memory efficiency results in a theoretical decoding speedup of up to $6.3\times$ (see Fig. 1).

# 7 Related Works

## 7.1 Efficient Subquadratic Attention

The quadratic time complexity of the standard self-attention mechanism remains a fundamental bottleneck for processing long contexts in Transformer-based models. This limitation has become increasingly critical as large language models (LLMs) are now expected to handle million-token sequences for tasks such as agentic tool use and repository-level code analysis . To overcome this challenge, a substantial body of research has explored more efficient attention mechanisms , which can broadly be categorized into two main directions: (1) linear attention, and (2) sparse attention.

width=1, center

|  | Objective $\mathcal{L}$ | Update rule $\mathbf{S}_t = \mathbf{S}_{t-1} - \nabla_{\mathbf{S}_{t-1}}\mathcal{L}$ |
|---:|:---|:---|
| LA | $-\left\langle\mathbf{S}_{t-1}^\top \boldsymbol{k}_t, \boldsymbol{v}_t\right\rangle$ | $\mathbf{S}_t = \mathbf{S}_{t-1}+\boldsymbol{k}_t\boldsymbol{v}_t^\top$ |
| RetNet | $-{\beta_t}\left\langle\mathbf{S}_{t-1}^\top \boldsymbol{k}_t, \boldsymbol{v}_t\right\rangle+\frac{1}{2}\left\Vert\sqrt{\textcolor{brickred}{1-\mathbf{\alpha}}}~\mathbf{S}_{t-1}\right\Vert_F^2$ | $\mathbf{S}_t = \textcolor{brickred}{\alpha}\mathbf{S}_{t-1}+{\beta_t}\boldsymbol{k}_t\boldsymbol{v}_t^\top$ |
| Mamba2 | $-{\beta_t}\left\langle\mathbf{S}_{t-1}^\top \boldsymbol{k}_t, \boldsymbol{v}_t\right\rangle+\frac{1}{2}\left\Vert\sqrt{\textcolor{brickred}{1-\mathbf{\alpha}_t}}\mathbf{S}_{t-1}\right\Vert_F^2$ | $\mathbf{S}_t = \textcolor{brickred}{\alpha_t}\mathbf{S}_{t-1}+{\beta_t}\boldsymbol{k}_t\boldsymbol{v}_t^\top$ |
| GLA | $-\left\langle\mathbf{S}_{t-1}^\top \boldsymbol{k}_t, \boldsymbol{v}_t\right\rangle+\frac{1}{2}\left\Vert\sqrt{\textcolor{brickred}{\operatorname{Diag}\left(\bm{1}-\bm{\alpha}_t\right)}}\mathbf{S}_{t-1}\right\Vert_F^2$ | $\mathbf{S}_t = \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\alpha}_t)}\mathbf{S}_{t-1}+\boldsymbol{k}_t\boldsymbol{v}_t^\top$ |
| HGRN2 | $-\left\langle\mathbf{S}_{t-1}^\top \textcolor{brickred}{(\mathbf{1-\boldsymbol{\alpha}}_t)}, \boldsymbol{v}_t\right\rangle+\frac{1}{2}\left\Vert\sqrt{\textcolor{brickred}{\operatorname{Diag}\left(\bm{1}-\bm{\alpha}_t\right)}}\mathbf{S}_{t-1}\right\Vert_F^2$ | $\mathbf{S}_t = \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\alpha}_t)}\mathbf{S}_{t-1}+\textcolor{brickred}{(\mathbf{\bm{1}-\boldsymbol{\alpha}}_t)}\boldsymbol{v}_t^\top$ |
| Longhorn | $\frac{1}{2}\left\Vert\mathbf{S}_{t-1}^\top \boldsymbol{k}_t-\boldsymbol{v}_t \right\Vert^2_{\operatorname{Diag}(\bm{\beta}_t)}$ | $\mathbf{S}_t = {\left(\mathbf{I} -\frac{\bm{\beta}_t}{\bm{1}+\bm{\beta}_t\bm{k}_t^\intercal\bm{k}_t}\bm{k}_t\bm{k}_t^\intercal\right)}\mathbf{S}_{t-1}+{\beta_t}\bm{k}_t\bm{v}_t^\intercal$ |
| Comba | $\frac{{\beta_t}}{2}\left\Vert\mathbf{S}_{t-1}^\top \boldsymbol{k}_t -\boldsymbol{v}_t\right\Vert^2+\frac{1}{2}\left\Vert\sqrt{\textcolor{brickred}{1-\mathbf{\alpha}_t}}\mathbf{S}_{t-1}\right\Vert_F^2$ | $\mathbf{S}_t = \left(\textcolor{brickred}{\alpha_t} -\beta_t\boldsymbol{k}_t\hat{\boldsymbol{k}}_t^\top\right)\mathbf{S}_{t-1}+{\beta_t}\boldsymbol{k}_t\boldsymbol{v}_t^\top$ |
| RWKV7 | $\frac{1}{2}\left\Vert\mathbf{S}_{t-1} ^\top\tilde{\boldsymbol{k}}_t-\boldsymbol{v}_t\right\Vert^2+\frac{1}{2}\left\Vert\sqrt{\textcolor{brickred}{\operatorname{Diag}\left(\bm{1}-\bm{\alpha}_t\right)}}\mathbf{S}_{t-1}\right\Vert_F^2$ | $\mathbf{S}_t = \left(\textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\alpha}_t\right)}-\left(\bm{b}_s\odot\hat{\bm{k}}_s\right)\hat{\boldsymbol{k}}_t^\top\right)\mathbf{S}_{t-1}+{\boldsymbol{k}}_t\boldsymbol{v}_t^\top$ |
| GDN | $\frac{{\beta_t}}{2}\left\Vert\textcolor{brickred}{\tilde{\mathbf{S}}_{t-1}^\top} \boldsymbol{k}_t-\boldsymbol{v}_t\right\Vert^2$ | $\mathbf{S}_t = {\left(\mathbf{I}-{\beta}_t\boldsymbol{k}_t\boldsymbol{k}_t^\top\right)\textcolor{brickred}{\alpha_t}}\mathbf{S}_{t-1}+{\beta}_t\boldsymbol{k}_t\boldsymbol{v}_t^\top$ |
| **KDA** (ours) | $\frac{\beta_t}{2}\left\Vert\textcolor{brickred}{\tilde{\mathbf{S}}_{t-1}^\top} {\boldsymbol{k}_t}-\boldsymbol{v}_t\right\Vert^2$ | $\mathbf{S}_t = \left(\mathbf{I} -\beta_t\boldsymbol{k}_t\boldsymbol{k}_t^\top\right)\textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\alpha}_t\right)}\mathbf{S}_{t-1}+{\beta_t}\boldsymbol{k}_t\boldsymbol{v}_t^\top$ |

Table 7: An overview of different attention mechanisms through the lens of state updating rules and their learning objective under the TTT framework . We ignore all normalizer terms and activation/kernel functions for brevity.

For GDN and KDA, the update can be viewed as performing an Stochastic Gradient Descent(SGD) process on the decayed state $\textcolor{brickred}{\tilde{\mathbf{S}}}$, that is, $\mathbf{S}_t = \textcolor{brickred}{\tilde{\mathbf{S}}_{t-1}} - \nabla_{\textcolor{brickred}{\tilde{\mathbf{S}}_{t-1}}}\mathcal{L}$, where $\textcolor{brickred}{\tilde{\mathbf{S}}_{t-1}}$ is decayed by scalar or fine-grained gate.

#### Linear Attention

reformulates the quadratic attention map into kernelized feature interactions, replacing the softmax with a positive feature map so that attention can be computed through two associative matrix products . This eliminates the explicit $\mathcal{O}(T^2)$ similarity matrix and enables linear-time computation with respect to sequence length. Subsequent work strengthens the vanilla linear attention significantly through more refined memory control, shifting from data-independent “decay” to more adaptive, data-dependent mechanisms , and refining the decay granularity from coarse headwise to precise, channel-wise decay. GLA generalizes these approaches with diagonal, channel-wise gates that balance expressiveness and efficiency while retaining chunk-wise parallelism . Table 7 summarizes the corresponding update rules. Collectively, these methods cast attention as a compact recurrent memory updated with parallel prefix-scan operators and fused matrix multiplies, aligning well with modern accelerators .

A complementary view connects linear attention to *fast-weight* memory : the state is a low-capacity associative table updated online by Hebbian-like rules , while slow weights amortize when to store, update, or forget .

In Table 7, we provide a summary of the existing efficient token mixing methods, comparing them from the perspectives of state update mechanisms and optimization objectives.

From this perspective, gating and decay serve as learnable criteria that mitigate interference and stabilize optimization . Despite these advances, linear attention still lags full attention on exact copying and fine-grained selection in extreme long-context retrieval. This motivates hybrid designs (interleaving linear and full attention) and more structured updates. In particular, the gated delta rule used by GDN/KDA introduces rank-1 corrective updates to the fast-weight state, improving targeted retention while remaining parallelizable at the operator level .

#### Linear Attention with Gating Mechanism

The vanilla Linear Attention is known to lack the selection mechanism inherent in softmax attention , falling short in expressiveness. To address this, Gated Linear Attention models have emerged as memory-efficient and parallelizable alternatives . Instead of storing an ever-expanding KV cache, these models employ a fixed-size matrix-valued state and learnable gates to selectively retain and forget information. This design achieves expressive power comparable to softmax attention while maintaining constant time and memory complexity during inference time. The general recurrent formulation of such models for memory update $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$ can be expressed as: $$\begin{equation}
    \mathbf{S}_{t}=\textcolor{brickred}{\mathbf{A}_t}\mathbf{S}_{t-1} +  \bm{k}_t\bm{v}_t^\top,\quad\bm{o}_{t}=\mathbf{S}_t^\top\bm{q}_t.
\end{equation}$$ The primary distinction among various gated linear attention mechanisms lies in the parameterization of the forget gate $\textcolor{brickred}{\mathbf{A}_t}$, as summarized in Table 7. For instance, RetNet uses a data-independent scalar decay $\textcolor{brickred}{\alpha}$, and Mamba2 employs a data-dependent scalar $\textcolor{brickred}{\alpha_t}$. Specifically, GLA utilized a diagonalized fine-grained matrix $\textcolor{brickred}{\operatorname{Diag}(\bm{\alpha}_t)}\in \mathbb{R}^{d_k\times d_k}$, offering an effective trade-off between efficiency and performance. Other variants are displayed in Table 7.

#### Sparse Attention

A separate body of work reduces the quadratic complexity of standard attention by exploiting its inherent sparsity, approximating the full attention score by performing the computation on a strategically selected subset of tokens. The central challenge lies in identifying this subset effectively without degrading model performance. Early methods often utilized efficient, training-free static patterns, such as sliding and dilated windows , or fixed patterns , but their rigid structure often compromises model accuracy. More advanced methods determine the important positions based on the context, such as clustering and lightweight routing mechanisms , but this dynamic selection process introduces a computational overhead that can prevent them from achieving their full theoretical speedup without dedicated kernel acceleration . Some models further introduce training-free sparsification during the inference stage .

Recent approaches to sparse attention have begun to prioritize hardware co-design, as exemplified by NSA and MoBA , which both move from token-level to chunk-level selection. In NSA, each query dynamically selects chunks based on scores produced by an MLP. The method’s efficiency relies on its use of Grouped-Query Attention (GQA) with a large head count (typically a multiple of 16), a configuration specifically designed to accelerate computation through highly parallelized tensor–matrix multiplications. Similarly, MoBA performs top-$k$ chunk selection, but leverages log-sum-exp (LSE) scores computed efficiently via flash-attention kernels . In contrast to NSA and MoBA, the recently proposed DeepSeek-V3.2-Exp Attention (DSA) revives token-level sparsity, maintaining efficiency through a learnable full-attention indexer implemented with low-precision fp8 and a small head dimension for token selection.

#### Discussion

Linear attention and sparse attention represent two distinct pathways toward efficient long-context modeling. Sparse attention tends to retrieve fine-grained historical information more effectively, but this advantage comes at the cost of storing the entire KV cache for token selection, making it less efficient than linear attention models that maintain a constant state. Moreover, sparse attention performs only information selection, and its theoretical expressive upper bound remains that of full attention. In contrast, linear attention, grounded in the principle of “compression as intelligence”, enables generalization with a fixed-size state and, when combined with the Delta learning rule, can achieve theoretically stronger expressive capacity. Although linear attentions have traditionally been criticized for weak retrieval ability, this limitation can be mitigated through state expansion or related techniques. Nevertheless, despite these advantages, linear attention remains limited by current hardware implementations and the absence of optimized inference infrastructure. Our work overcomes these limitations with Kimi Linear, a powerful model integrated with vLLM for efficient inference. Our proposed KDA delivers competitive performance compared to the full-attention baseline (Table 3) and achieves over a $2\times$ decoding speedup at the one-million-token context (Figure 7). Despite their distinct approaches to efficient long-context modeling, linear attention and sparse attention are not mutually exclusive. Future work could explore hybrid models that integrate the strengths of both, leveraging the compression and generalization capabilities of linear attention with the fine-grained retrieval advantages of sparse attention to further enhance model performance and efficiency.

## 7.2 Hybrid Model

Despite efficiency, pure Linear Attention still struggle with precise memory retrieval and exact copying This deficiency hinders their adoption in industrial-scale LLMs where robust long-context recall (e.g., beyond 1M tokens) and reliable tool-use over extensive code repositories are critical . Recent work shows that Linear Attention and full attention can effectively complement each other, leading to various hybrid designs.

#### Intra-layer hybrid

One category of hybrid architectures is the intra-layer hybrid, which adaptively fuses the outputs of different mechanisms within each layer. A common implementation fuses outputs from heterogeneous heads within each layer, such as combining standard attention with state space models (SSMs) . In contrast, sequence-level approaches apply distinct mechanisms to different parts of the input. For example, some use linear attention for past context and SWA for recent tokens , while NHA compresses the history with GSA and combines it with local sliding window context to emulate a standard attention operation.

#### Inter-layer Hybrid

A key drawback of the intra-layer hybrid is the increased system complexity and inference overhead. The heterogeneous mechanisms require separate computational paths, complicating optimizations like distributed parallelism. To mitigate this challenge, inter-layer hybrids have become a more widely adopted and practical strategy in LLMs . This approach involves stacking distinct layer types, such as full attention and a linear alternative, in a predefined ratio. Building on this paradigm, we implement a simple yet effective strategy: interleaving linear and full attention layers at a fixed 3:1 ratio (see § 5.2 for ablations). This regular, repeating structure simplifies KV cache management and integrates seamlessly with standard optimizations. For the linear component of our hybrid, we deviate from the common practice of using Mamba2 . Instead, we employ KDA, as we found it yields superior overall performance, particularly in retrieval and copying abilities.

#### Discussion

Recent work indicates that hybrid models can be sensitive to adjustments in the RoPE base frequency, a vulnerability that complicates context window extension . This sensitivity can hinder the model’s ability to extrapolate to longer sequences. To address this challenge, recent models have trended towards solutions that incorporate No Position Embeddings (NoPE). Falcon-H , for example, uses an unconventionally high base frequency (e.g., $b \approx 10^{11}$) to push its positional encoding to a near-NoPE state. Architecturally, SwanGPT interleaves RoPE-based layers with NoPE-based full attention layers. Aligning with this direction, we found that hybridizing our KDA layers with NoPE full attention is also a highly effective strategy, facilitating straightforward context window extension.

# Conclusion

We introduce Kimi Linear, a hybrid linear attention architecture designed to meet the efficiency demands of agentic intelligence and test-time scaling without sacrificing quality. Central to Kimi Linear is Kimi Delta Attention (KDA), an advanced linear attention module with a channel-wise gating mechanism that enhances memory control and enables RNN-style models in hybrid architectures. By interleaving KDA with global attention in a 3:1 ratio, Kimi Linear reduces memory usage by up to 75%, while achieving up to 6.3$\times$ higher decoding throughput and outperforming full-attention baselines. Our approach provides a scalable, efficient solution for large language models, with open-source KDA kernels and pre-trained checkpoints facilitating further research.

# A Contributions

The authors are listed in order of the significance of their contributions, with those in project leadership roles appearing last. The project is developed at Moonshot AI, with several external collaborators that are marked with \#. Names marked with an asterisk (\*) indicate people who are no longer part of our team.

Yu Zhang$^{1}$\
Zongyu Lin$^{*}$\
Xingcheng Yao\
Jiaxi Hu$^2$\
Fanqing Meng\
Chengyin Liu\
Xin Men\
Songlin Yang$^\#$ $^3$\
Zhiyuan Li\
Wentao Li\
Enzhe Lu\
Weizhou Liu\
Yanru Chen\
Weixin Xu\
Longhui Yu\
Yejie Wang\
Yu Fan\
Longguang Zhong\
Enming Yuan\
Dehao Zhang\
Yizhi Zhang\
T.Y. Liu\
Haiming Wang\
Shengjun Fang\
Weiran He\
Shaowei Liu\
Yiwei Li\
Jianlin Su\
Jiezhong Qiu$^4$\
Bo Pang\
Junjie Yan\
Zhejun Jiang\
Weixiao Huang\
Bohong Yin\
Jiacheng You\
Chu Wei\
Zhengtao Wang\
Chao Hong\
Yutian Chen\
Guanduo Chen\
Yucheng Wang\
Huabin Zheng\
Feng Wang\
Yibo Liu\
Mengnan Dong\
Zheng Zhang\
Siyuan Pan\
Wenhao Wu\
Yuhao Wu\
Longyu Guan\
Jiawen Tao\
Guohong Fu$^\#$ $^1$\
Xinran Xu\
Yuzhi Wang\
Guokun Lai\
Yuxin Wu\
Xinyu Zhou\
Zhilin Yang\
Yulun Du\

$^1$ Soochow University, China

$^2$ The Hong Kong University of Science and Technology (Guangzhou)

$^3$ Massachusetts Institute of Technology

$^4$ Hangzhou Institute of Medicine, CAS

# B Derivations for Chunkwise Parallelism of KDA

We first recall the recurrent form of KDA: $$\begin{equation*}
    \begin{aligned}
        \mathbf{S}_{[t]}^r & = \underbrace{\left(\prod_{i=1}^r \left(\mathbf{I} - \beta_{[t]}^i \boldsymbol{k}_{[t]}^i \boldsymbol{k}_{[t]}^{i\top}\right) \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\alpha}_{[t]}^i)}\right)}_{:= \mathbf{P}_{[t]}^r} \cdot\mathbf{S}_{[t]}^{0} + \underbrace{\sum_{i=1}^{r} \left(\prod_{j=i+1}^r \left(\mathbf{I} - \beta_{[t]}^j \boldsymbol{k}_{[t]}^j \boldsymbol{k}_{[t]}^{j\top}\right)\textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\alpha}_{[t]}^j)}\right)\cdot\beta_{[t]}^i \boldsymbol{k}_{[t]}^i\boldsymbol{v}_{[t]}^{i\top}}_{:=\mathbf{H}_{[t]}^r} \\
                     & = \mathbf{P}_{[t]}^r \cdot \mathbf{S}_{[t]}^0 + \mathbf{H}_{[t]}^r
    \end{aligned}
\end{equation*}$$ Our goal is to transform $\mathbf{P}_{[t]}^r$ and $\mathbf{H}_{[t]}^r$ into matrix forms suitable for parallel computation.

We show that $\mathbf{P}_{[t]}^r$, which involves the cumulative product of generalized Householder matrices, can be optimized using the classic WY representation.

The matrix $\mathbf{P}_{[t]}^r$ can be expressed as: $$\begin{equation}
        \mathbf{P}_{[t]}^r = \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)} - \sum_{i=1}^{r} \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r})} \boldsymbol{k}_{[t]}^i \boldsymbol{w}_{[t]}^{i\top}
\end{equation}$$ where the auxiliary vector $\boldsymbol{w}_{[t]}^r \in \mathbb{R}^{d_k}$ is computed via the following recurrence relation: $$\begin{equation}
        \boldsymbol{w}_{[t]}^r = \beta_{[t]}^r \left( \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)} \boldsymbol{k}_{[t]}^r - \sum_{i=1}^{r-1} \boldsymbol{w}_{[t]}^i\left( \boldsymbol{k}_{[t]}^{i\top}\textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r} \right)}\boldsymbol{k}_{[t]}^r \right)  \right)
\end{equation}$$

*Proof.* We proceed with a proof by mathematical induction.

**Inductive Step:** Assume the proposition holds for $r-1$, i.e., $\mathbf{P}_{[t]}^{r-1} = \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^{r-1})} - \sum_{i=1}^{r-1} \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r-1})} \boldsymbol{k}_{[t]}^i \boldsymbol{w}_{[t]}^{i\top}$. We now derive: $$\begin{align*}
        \mathbf{P}_{[t]}^r & = \left(\mathbf{I} - \beta_{[t]}^r \boldsymbol{k}_{[t]}^r \boldsymbol{k}_{[t]}^{r\top}\right)\textcolor{brickred}{\textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\alpha}_{[t]}^r)}}\mathbf{P}_{[t]}^{r-1}                                                            \\
                       & = \left(\mathbf{I} - \beta_{[t]}^r \boldsymbol{k}_{[t]}^r \boldsymbol{k}_{[t]}^{r\top}\right)\textcolor{brickred}{\textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\alpha}_{[t]}^r)}}\left(\textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^{r-1})} - \sum_{i=1}^{r-1} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r-1}\right)} \boldsymbol{k}_{[t]}^i \boldsymbol{w}_{[t]}^{i\top}\right)                                                                                                                                         \\
                       & = \left(\mathbf{I} - \beta_{[t]}^r \boldsymbol{k}_{[t]}^r \boldsymbol{k}_{[t]}^{r\top}\right)\left(\textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)} - \sum_{i=1}^{r-1} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^i \boldsymbol{w}_{[t]}^{i\top}\right)                                                                                                                                         \\
                       & = \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)} -\sum_{i=1}^{r-1} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^i \boldsymbol{w}_{[t]}^{i\top} - \beta_{[t]}^r \boldsymbol{k}_{[t]}^r  \boldsymbol{k}_{[t]}^{r\top} \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)} + \beta_{[t]}^r \boldsymbol{k}_{[t]}^r  \boldsymbol{k}_{[t]}^{r\top} \sum_{i=1}^{r-1} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^i \boldsymbol{w}_{[t]}^{i\top}                                                                                                                                    \\
                       & = \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)} - \sum_{i=1}^{r-1} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^i \boldsymbol{w}_{[t]}^{i\top} - \boldsymbol{k}_{[t]}^r  \left(\beta_{[t]}^r \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)}\boldsymbol{k}_{[t]}^r  \right)^\top + \boldsymbol{k}_{[t]}^r  \left(\beta_{[t]}^r \sum_{i=1}^{r-1} \bm{w}^i_{[t]}  \left( \boldsymbol{k}_{[t]}^{i\top} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^r  \right)  \right)^\top                                                                                                          \\
                       & = \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)} - \sum_{i=1}^{r-1} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^i \boldsymbol{w}_{[t]}^{i\top} - \boldsymbol{k}_{[t]}^r   \underbrace{\left(\beta_{[t]}^r \left( \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)}\boldsymbol{k}_{[t]}^r  - \sum_{i=1}^{r-1} \boldsymbol{w}_{[t]}^{i} \left( \boldsymbol{k}_{[t]}^{i\top} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^r  \right)  \right)\right)^\top}_{\boldsymbol{w}_{[t]}^r}  \\
                       & = \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)} - \sum_{i=1}^{r-1} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^i \boldsymbol{w}_{[t]}^{i\top} - \boldsymbol{k}_{[t]}^r  \boldsymbol{w}_{[t]}^{r\top}                                                                                                                                                             \\
                       & = \textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\gamma}_{[t]}^r)} - \sum_{i=1}^{r} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^i \boldsymbol{w}_{[t]}^{i\top}
\end{align*}$$ The inductive step holds. ◻

Similar to $\mathbf{P}_{[t]}^r$, $\mathbf{H}_{[t]}^r$ can also be expressed in a parallelizable form.

The matrix $\mathbf{H}_{[t]}^r$ can be expressed as: $$\begin{equation}
        \mathbf{H}_{[t]}^r = \sum_{i=1}^{r} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^i \boldsymbol{u}_{[t]}^{i\top}
\end{equation}$$ where the auxiliary vector $\boldsymbol{u}_{[t]}^r \in \mathbb{R}^{d_v}$ is computed via the following recurrence relation: $$\begin{equation}
        \boldsymbol{u}_{[t]}^r = \beta_{[t]}^r \left(\boldsymbol{v}_{[t]}^r - \sum_{i=1}^{r-1}\boldsymbol{u}_{[t]}^i \left(\boldsymbol{k}_{[t]}^{i\top} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^r\right)  \right)
\end{equation}$$

*Proof.* We again use mathematical induction.

**Inductive Step:** Assume the proposition holds for $r-1$. $$\begin{align*}
        \mathbf{H}_{[t]}^r & = \left(\mathbf{I} - \beta_{[t]}^r \boldsymbol{k}_{[t]}^r  \boldsymbol{k}_{[t]}^{r\top}\right) \textcolor{brickred}{\textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\alpha}_{[t]}^r)}}\mathbf{H}_{[t]}^{r-1} +  \beta_{[t]}^r \boldsymbol{k}_{[t]}^r  \boldsymbol{v}_{[t]}^{r\top}                                                                                                                                                                                             \\
                       & = \left(\mathbf{I} - \beta_{[t]}^r \boldsymbol{k}_{[t]}^r  \boldsymbol{k}_{[t]}^{r\top}\right) \textcolor{brickred}{\textcolor{brickred}{\operatorname{Diag}(\boldsymbol{\alpha}_{[t]}^r)}} \left(\sum_{i=1}^{r-1} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r-1}\right)} \boldsymbol{k}_{[t]}^i \boldsymbol{u}_{[t]}^{i\top}\right) +  \beta_{[t]}^r \boldsymbol{k}_{[t]}^r  \boldsymbol{v}_{[t]}^{r\top}                                                                                \\
                       & = \left(\mathbf{I} - \beta_{[t]}^r \boldsymbol{k}_{[t]}^r  \boldsymbol{k}_{[t]}^{r\top}\right) \left(\sum_{i=1}^{r-1} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^i \boldsymbol{u}_{[t]}^{i\top}\right) +  \beta_{[t]}^r \boldsymbol{k}_{[t]}^r  \boldsymbol{v}_{[t]}^{r\top}                                                                                \\
                       & = \sum_{i=1}^{r-1}\textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)}{\boldsymbol{k}}_{[t]}^i \boldsymbol{u}_{[t]}^{i\top} - \beta_{[t]}^r \boldsymbol{k}_{[t]}^r  \boldsymbol{k}_{[t]}^{r\top} \sum_{i=1}^{r-1}\textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)}\boldsymbol{k}_{[t]}^i \boldsymbol{u}_{[t]}^{i\top} +\beta_{[t]}^r \boldsymbol{k}_{[t]}^r  \boldsymbol{v}_{[t]}^{r\top}                       \\
                       & = \sum_{i=1}^{r-1}\textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)}\boldsymbol{k}_{[t]}^i \boldsymbol{u}_{[t]}^{i\top} - \boldsymbol{k}_{[t]}^r  \left( \beta_{[t]}^r \sum_{i=1}^{r-1} \left( \boldsymbol{k}_{[t]}^{r\top} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)} \boldsymbol{k}_{[t]}^i \right) \boldsymbol{u}_{[t]}^i \right)^\top +  \boldsymbol{k}_{[t]}^r \beta_{[t]}^r \boldsymbol{v}_{[t]}^{r\top} \\
                       & = \sum_{i=1}^{r-1}\textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)}\boldsymbol{k}_{[t]}^i \boldsymbol{u}_{[t]}^{i\top} + \boldsymbol{k}_{[t]}^r  \left( \underbrace{\beta_{[t]}^r \left(\boldsymbol{v}_{[t]}^r - \sum_{i=1}^{r-1}\boldsymbol{u}_{[t]}^i\left(\boldsymbol{k}_{[t]}^{i\top}\textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)}\boldsymbol{k}_{[t]}^r\right) \right)}_{\boldsymbol{u}_{[t]}^r} \right)^\top                 \\
                       & = \sum_{i=1}^{r-1}\textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)}\boldsymbol{k}_{[t]}^i \boldsymbol{u}_{[t]}^{i\top} + \boldsymbol{k}_{[t]}^r  \boldsymbol{u}_{[t]}^{r\top}                                                                                                                                                   \\
                       & = \sum_{i=1}^{r} \textcolor{brickred}{\operatorname{Diag}\left(\boldsymbol{\gamma}_{[t]}^{i\rightarrow r}\right)}\boldsymbol{k}_{[t]}^i \boldsymbol{u}_{[t]}^{i\top}
\end{align*}$$ The inductive step holds. ◻

# C Pseudo Code for chunkwise KDA

python def chunk_kda( q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, initial_state: Optional\[torch.Tensor\] = None, chunk_size: int = 64 ): dtype = v.dtype B, T, H, K, V, C = \*q.shape, v.shape\[-1\], chunk_size N = T // C

q, k, v, g, beta = map( lambda x: rearrange(x, ’b (n c) h ... -\> b h n c ...’, c=C).to(torch.float), \[q, k, v, g, beta\] ) q = q \* K\*\*-0.5 g = g.cumsum(-2) mask = torch.triu(torch.ones(C, C, dtype=torch.bool, device=q.device), diagonal=0)

A = torch.zeros(B, H, N, C, C, dtype=torch.float, device=q.device) for i in range(C): k_i = k\[..., i, :\] g_i = g\[..., i:i+1, :\] A\[..., i\] = torch.einsum(’... c d, ... d -\> ... c’, k \* (g - g_i).exp(), k_i) A = A \* beta\[..., None\] \# matrix inverse by forward substitution A = -A.masked_fill(mask, 0) for i in range(1, C): A\[..., i, :i\] = A\[..., i, :i\].clone() + (A\[..., i, :, None\].clone() \* A\[..., :, :i\].clone()).sum(-2) A = (A + torch.eye(C, dtype=torch.float, device=q.device)) \* beta\[..., None, :\]

w = A @ (g.exp() \* k) u = A @ v

S = k.new_zeros(B, H, K, V) if initial_state is not None: S += initial_state o = torch.zeros_like(v) \# strictly lower triangular mask = torch.triu(torch.ones(C, C, dtype=torch.bool, device=q.device), diagonal=1) for i in range(0, N): \# \[B, H, C, ...\] q_i, k_i, u_i, g_i, w_i = q\[:, :, i\], k\[:, :, i\], u\[:, :, i\], g\[:, :, i\], w\[:, :, i\] A = torch.zeros(B, H, C, C, dtype=torch.float, device=q.device) \# secondary chunking for numerical stability for j in range(C): k_j = k\[:, :, i, j\] g_j = g\[:, :, i, j:j+1, :\] A\[..., j\] = torch.einsum(’... c d, ... d -\> ... c’, q_i \* (g_i - g_j).exp(), k_j) A = A.masked_fill(mask, 0) v_i = u_i - w_i @ S o\[:, :, i\] = (q_i \* g_i.exp()) @ S + A @ v_i S = S \* rearrange(g_i\[:, :, -1\].exp(), ’b h k -\> b h k 1’) S += rearrange((g_i\[:, :, -1:\] - g_i).exp() \* k_i, ’b h c k -\> b h k c’) @ v_i return rearrange(o, ’b h n c d -\> b (n c) h d’).to(dtype)

Listing 1: Pseudo PyTorch-style code snippet for KDA chunked form.

# D Kimi Linear@5.7T results

Following Moonlight, we also trained Kimi Linear with an extended 5.7T token dataset to demonstrate its effectiveness. With $3\times$ sparsity and a new attention architecture design, Kimi Linear consistently outperforms Moonlight across nearly all benchmarks, underscoring the efficacy of the new architecture. The results are shown in Table 8 for base model and Table 9 for instruction tuned model. Moonlight-Instruct was not evaluated (“-”) on tasks exceeding its 8K context limit.

Kimi Linear@5.7T obtains a score of 94.8 on RULER at 1M context length. This long context performance reinforces that Kimi Linear is a promising alternative to full-attention architectures, delivering comparable or superior results while potentially offering more efficient resource utilization.

|  | **Benchmark** | **\#Shots** | **Kimi-Linear-Base** | **Moonlight-Base** |
|---:|:---|:--:|:--:|:--:|
|  | Architecture | \- | MoE | MoE |
|  | \# Activated Params | \- | 3B | 3B |
|  | \# Total Params | \- | 48B | 16B |
|  | Trained Tokens | \- | 5.7T | 5.7T |
| *General* | TriviaQA | 5-shots | 75.2 | 66.2 |
|  | SimpleQA | 5-shots | 10.1 | <span style="color: white">0</span>5.6 |
|  | MMLU-Pro | 5-shots | 54.8 | 42.4 |
|  | MMLU-redux | 5-shots | 79.7 | 73.8 |
|  | WinoGrande | 5-shots | 81.5 | 74.6 |
|  | GPQA-Diamond (avg@8) | 5-shots | 40.4 | 35.2 |
| *Math* | MATH | 4-shots | 58.5 | 45.3 |
|  | GSM8k | 8-shots | 86.3 | 77.2 |
|  | GSM8k-platinum | 8-shots | 89.6 | 79.4 |
|  | CMATH | 6-shots | 85.5 | 79.6 |
| *Code* | CRUXEval-I-cot | 0-shots | 61.0 | 45.9 |
|  | CRUXEval-O-cot | 0-shots | 67.0 | 46.6 |
|  | LiveCodeBench (v6) | 1-shots | 20.0 | 14.3 |
|  | EvalPlus | \- | 64.9 | 50.3 |
| *Chinese* | C-Eval | 5-shots | 83.3 | 77.6 |
|  | CSimpleQA | 5-shots | 53.5 | 34.7 |

Table 8: Performance of Kimi-Linear-Base and Moonlight-Base across diverse tasks.

|  | **Benchmark** | **Kimi-Linear-Instruct** | **Moonlight-Instruct** |
|---:|:---|:--:|:--:|
|  | Architecture | MoE | MoE |
|  | \# Activated Params | 3B | 3B |
|  | \# Total Params | 48B | 16B |
|  | Trained Tokens | 5.7T | 5.7T |
| *General* | RULER@128k | 95.4 | \- |
|  | RULER@1M | 94.8 | \- |
|  | GPQA-Diamond (Avg@8) | 71.7 | 24.7 |
|  | MMLU-Redux (EM) | 86.9 | 66.9 |
|  | MMLU-Pro (EM) | 72.7 | 43.8 |
|  | FaithJudge (1-Hallu.) | 64.2 | 56.0 |
| *Math* | AIME 2025 (Avg@64) | 58.6 | \- |
|  | MATH500 (Acc.) | 94.6 | 58.0 |
|  | HMMT 2025 (Avg@32) | 44.5 | \- |
| *Code* | LiveCodeBench v6 (Pass@1) | 45.7 | 11.9 |
|  | OJBench (Pass@1) | 14.2 | \- |
|  | Humaneval$^+$ | 70.9 | 46.3 |
|  | MBPP$^+$ | 72.4 | 56.3 |

Table 9: Performance of Kimi-Linear-Instruct and Moonlight-Instruct across diverse tasks.

## References

Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, Andy Applebaum, Edwin Arbus, Rahul K Arora, Yu Bai et al. gpt-oss-120b & gpt-oss-20b model card. *arXiv preprint arXiv:2508.10925*, 2025.

Joshua Ainslie, Tao Lei, Michiel Jong, Santiago Ontañón, Siddhartha Brahma, Yury Zemlyanskiy, David Uthus, Mandy Guo et al. Colt5: Faster long-range transformers with conditional computation. *arXiv preprint arXiv:2303.09752*, 2023.

Zeyuan Allen-Zhu. Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers. *SSRN Electronic Journal*, 2025.

Simran Arora, Sabri Eyuboglu, Michael Zhang, Aman Timalsina, Silas Alberti, James Zou, Atri Rudra, Christopher Re et al. Simple linear attention language models balance the recall-throughput tradeoff. *Forty-first International Conference on Machine Learning*, 2024.

Simran Arora, Sabri Eyuboglu, Aman Timalsina, Isys Johnson, Michael Poli, James Zou, Atri Rudra, Christopher Ré et al. Zoology: Measuring and Improving Recall in Efficient Language Models. 2023.

Yushi Bai, Shangqing Tu, Jiajie Zhang, Hao Peng, Xiaozhi Wang, Xin Lv, Shulin Cao, Jiazheng Xu et al. Longbench v2: Towards deeper understanding and reasoning on realistic long-context multitasks. *arXiv preprint arXiv:2412.15204*, 2024.

Federico Barbero, Alex Vitvitskyi, Christos Perivolaropoulos, Razvan Pascanu, Petar Veličković. Round and Round We Go! What makes Rotary Positional Encodings useful?. *Proceedings of ICLR*, 2025.

Ali Behrouz, Zeman Li, Praneeth Kacham, Majid Daliri, Yuan Deng, Peilin Zhong, Meisam Razaviyayn, Vahab Mirrokni et al. Atlas: Learning to optimally memorize the context at test time. *arXiv preprint arXiv:2505.23735*, 2025.

Amanda Bertsch, Uri Alon, Graham Neubig, Matthew Gormley. Unlimiformer: Long-range transformers with unlimited length input. *Advances in NeurIPS*, 2023.

Stella Biderman, Hailey Schoelkopf, Lintang Sutawika, Leo Gao, Jonathan Tow, Baber Abbasi, Alham Fikri Aji, Pawan Sasanka Ammanamanchi et al. Lessons from the trenches on reproducible evaluation of language models. *arXiv preprint arXiv:2405.14782*, 2024.

Christian Bischof, Charles Van Loan. The WY Representation for Products of Householder Matrices. *SIAM Journal on Scientific and Statistical Computing*, 1987.

Aaron Blakeman, Aarti Basant, Abhinav Khattar, Adithya Renduchintala, Akhiad Bercovich, Aleksander Ficek, Alexis Bjorlin, Ali Taghibakhshi et al. Nemotron-h: A family of accurate and efficient hybrid mamba-transformer models. *arXiv preprint arXiv:2504.03624*, 2025.

Egor Bogomolov, Aleksandra Eliseeva, Timur Galimzyanov, Evgeniy Glukhov, Anton Shapkin, Maria Tigina, Yaroslav Golubev, Alexander Kovrigin et al. Long code arena: a set of benchmarks for long-context code models. *arXiv preprint arXiv:2406.11612*, 2024.

Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, Oyvind Tafjord. Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. *arXiv:1803.05457v1*, 2018.

Ganqu Cui, Yuchen Zhang, Jiacheng Chen, Lifan Yuan, Zhi Wang, Yuxin Zuo, Haozhan Li, Yuchen Fan et al. The entropy mechanism of reinforcement learning for reasoning language models. *arXiv preprint arXiv:2505.22617*, 2025.

Tri Dao, Albert Gu. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. *CoRR*, 2024.

Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, Christopher Ré. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. *Advances in NeurIPS*, 2022.

DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention. 2025.

Aixin DeepSeek-AI, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng et al. DeepSeek-V3 Technical Report. 2025.

Jiayu Ding, Shuming Ma, Li Dong, Xingxing Zhang, Shaohan Huang, Wenhui Wang, Nanning Zheng, Furu Wei et al. LongNet: Scaling Transformers to 1,000,000,000 Tokens. 2023.

Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, Horace He. Flex Attention: A Programming Model for Generating Optimized Attention Kernels. 2024.

Xin Dong, Yonggan Fu, Shizhe Diao, Wonmin Byeon, Zijia Chen, Ameya Sunil Mahabaleshwarkar, Shih-Yang Liu, Matthijs Van Keirsbilck et al. Hymba: A Hybrid-head Architecture for Small Language Models. 2024.

Jusen Du, Weigao Sun, Disen Lan, Jiaxi Hu, Yu Cheng. Mom: Linear sequence modeling with mixture-of-memories. *arXiv preprint arXiv:2502.13685*, 2025.

Jusen Du, Jiaxi Hu, Tao Zhang, Weigao Sun, Yu Cheng. Native Hybrid Attention for Efficient Sequence Modeling. *arXiv preprint arXiv:2510.07019*, 2025.

Tianyu Fu, Haofeng Huang, Xuefei Ning, Genghan Zhang, Boju Chen, Tianqi Wu, Hongyi Wang, Zixiao Huang et al. Moa: Mixture of sparse attention for automatic large language model compression. *arXiv preprint arXiv:2406.14909*, 2024.

Aryo Pradipta Gema, Joshua Ong Jun Leang, Giwon Hong, Alessio Devoto, Alberto Carlo Maria Mancino, Rohit Saxena, Xuanli He, Yu Zhao et al. Are we done with mmlu?. *arXiv preprint arXiv:2406.04127*, 2024.

Riccardo Grazzi, Julien Siems, Jörg K.H. Franke, Arber Zela, Frank Hutter, Massimiliano Pontil. Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues. *Proceedings of ICLR*, 2025.

Joseph F. Grcar. How ordinary elimination became Gaussian elimination. *Historia Mathematica*, 2011.

Albert Gu, Tri Dao. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. 2023.

Albert Gu, Karan Goel, Christopher Ré. Efficiently Modeling Long Sequences with Structured State Spaces. 2022.

Xiangming Gu, Tianyu Pang, Chao Du, Qian Liu, Fengzhuo Zhang, Cunxiao Du, Ye Wang, Min Lin et al. When Attention Sink Emerges in Language Models: An Empirical View. 2025.

Yuxian Gu, Qinghao Hu, Shang Yang, Haocheng Xi, Junyu Chen, Song Han, Han Cai. Jet-Nemotron: Efficient Language Model with Post Neural Architecture Search. 2025.

Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang, Qihao Zhu, Runxin Xu, Ruoyu Zhang et al. DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. *Nature*, 2025.

Han Guo, Songlin Yang, Tarushii Goel, Eric P Xing, Tri Dao, Yoon Kim. Log-linear attention. *arXiv preprint arXiv:2506.04761*, 2025.

Qipeng Guo, Xipeng Qiu, Pengfei Liu, Yunfan Shao, Xiangyang Xue, Zheng Zhang. Star-transformer. *arXiv preprint arXiv:1902.09113*, 2019.

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, Jacob Steinhardt. Measuring Massive Multitask Language Understanding. 2021.

Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego Las Casas, Lisa Anne Hendricks et al. Training Compute-Optimal Large Language Models. 2022.

Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, Boris Ginsburg et al. RULER: What’s the Real Context Size of Your Long-Context Language Models?. *arXiv preprint arXiv:2404.06654*, 2024.

Jiaxi Hu, Yuehong Hu, Wei Chen, Ming Jin, Shirui Pan, Qingsong Wen, Yuxuan Liang. Attractor memory for long-term time series forecasting: A chaos perspective. *Advances in NeurIPS*, 2024.

Jiaxi Hu, Yongqi Pan, Jusen Du, Disen Lan, Xiaqiang Tang, Qingsong Wen, Yuxuan Liang, Weigao Sun et al. Comba: Improving Nonlinear RNNs with Closed-loop Control. *arXiv preprint arXiv:2506.02475*, 2025.

Ermo Hua, Che Jiang, Xingtai Lv, Kaiyan Zhang, Youbang Sun, Yuchen Fan, Xuekai Zhu, Biqing Qi et al. Fourier Position Embedding: Enhancing Attention’s Periodic Extension for Length Generalization. *arXiv preprint arXiv:2412.17739*, 2024.

Weizhe Hua, Zihang Dai, Hanxiao Liu, Quoc Le. Transformer Quality in Linear Time. *Proceedings of ICML*, 2022.

Yuzhen Huang, Yuzhuo Bai, Zhihao Zhu, Junlei Zhang, Jinghan Zhang, Tangjun Su, Junteng Liu, Chuancheng Lv et al. C-eval: A multi-level multi-discipline chinese evaluation suite for foundation models. *Advances in NeurIPS*, 2023.

Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama et al. Livecodebench: Holistic and contamination free evaluation of large language models for code. *arXiv preprint arXiv:2403.07974*, 2024.

Samy Jelassi, David Brandfonbrener, Sham M. Kakade, Eran Malach. Repeat After Me: Transformers are Better than State Space Models at Copying. 2024.

Thierry Joffrain, Tze Meng Low, Enrique S. Quintana-Ortí, Robert van de Geijn, Field G. Van Zee. Accumulating Householder transformations, revisited. 2006.

Mandar Joshi, Eunsol Choi, Daniel S Weld, Luke Zettlemoyer. Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension. *arXiv preprint arXiv:1705.03551*, 2017.

Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret. Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. *Proceedings of ICML*, 2020.

Amirhossein Kazemnejad, Inkit Padhi, Karthikeyan Natesan Ramamurthy, Payel Das, Siva Reddy. The impact of positional encoding on length generalization in transformers. *Advances in NeurIPS*, 2023.

Team Kimi, Yifan Bai, Yiping Bao, Guanduo Chen, Jiahao Chen, Ningxin Chen, Ruijue Chen, Yanru Chen et al. Kimi k2: Open agentic intelligence. *arXiv preprint arXiv:2507.20534*, 2025.

Nikita Kitaev, Łukasz Kaiser, Anselm Levskaya. Reformer: The efficient transformer. *arXiv preprint arXiv:2001.04451*, 2020.

Satyapriya Krishna, Kalpesh Krishna, Anhad Mohananey, Steven Schwarcz, Adam Stambler, Shyam Upadhyay, Manaal Faruqui. Fact, fetch, and reason: A unified evaluation of retrieval-augmented generation. *arXiv preprint arXiv:2409.12941*, 2024.

Hanyu Lai, Xiao Liu, Junjie Gao, Jiale Cheng, Zehan Qi, Yifan Xu, Shuntian Yao, Dan Zhang et al. A Survey of Post-Training Scaling in Large Language Models. *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 2025.

Disen Lan, Weigao Sun, Jiaxi Hu, Jusen Du, Yu Cheng. Liger: Linearizing Large Language Models to Gated Recurrent Structures. *arXiv preprint arXiv:2503.01496*, 2025.

Haonan Li, Yixuan Zhang, Fajri Koto, Yifei Yang, Hai Zhao, Yeyun Gong, Nan Duan, Timothy Baldwin et al. CMMLU: Measuring massive multitask language understanding in Chinese. *Findings of the Association for Computational Linguistics: ACL 2024*, 2024.

Yixing Li, Ruobing Xie, Zhen Yang, Xingwu Sun, Shuaipeng Li, Weidong Han, Zhanhui Kang, Yu Cheng et al. Transmamba: Flexibly switching between transformer and mamba. *arXiv preprint arXiv:2503.24067*, 2025.

Opher Lieber, Barak Lenz, Hofit Bata, Gal Cohen, Jhonathan Osin, Itay Dalmedigos, Erez Safahi, Shaked Meirom et al. Jamba: A Hybrid Transformer-Mamba Language Model. 2024.

Zhixuan Lin, Evgenii Nikishin, Xu Owen He, Aaron Courville. Forgetting transformer: Softmax attention with a forget gate. *arXiv preprint arXiv:2503.02130*, 2025.

Bo Liu, Rui Wang, Lemeng Wu, Yihao Feng, Peter Stone, Qian Liu. Longhorn: State Space Models are Amortized Online Learners. *ArXiv*, 2024.

Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, Lingming Zhang. Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation. *Thirty-seventh Conference on NeurIPS*, 2023.

Jiawei Liu, Jia Le Tian, Vijay Daita, Yuxiang Wei, Yifeng Ding, Yuhan Katherine Wang, Jun Yang, Lingming Zhang et al. Repoqa: Evaluating long context code understanding. *arXiv preprint arXiv:2406.06025*, 2024.

Jingyuan Liu, Jianlin Su, Xingcheng Yao, Zhejun Jiang, Guokun Lai, Yulun Du, Yidao Qin, Weixin Xu et al. Muon is Scalable for LLM Training. 2025.

Enzhe Lu, Zhejun Jiang, Jingyuan Liu, Yulun Du, Tao Jiang, Chao Hong, Shaowei Liu, Weiran He et al. MoBA: Mixture of Block Attention for Long-Context LLMs. 2025.

William Merrill, Jackson Petty, Ashish Sabharwal. The illusion of state in state-space models. *arXiv preprint arXiv:2404.08819*, 2024.

William Merrill, Ashish Sabharwal. The Parallelism Tradeoff: Limitations of Log-Precision Transformers. *Transactions of the Association for Computational Linguistics*, 2023.

Aonian MiniMax, Bangwei Gong, Bo Yang, Boji Shan, Chang Liu, Cheng Zhu, Chunhao Zhang, Congchao Guo et al. MiniMax-01: Scaling Foundation Models with Lightning Attention. 2025.

Tsendsuren Munkhdalai, Manaal Faruqui, Siddharth Gopal. Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention. 2024.

Tsendsuren Munkhdalai, Adam Trischler. Metalearning with Hebbian Fast Weights. 2018.

Tsendsuren Munkhdalai, Alessandro Sordoni, Tong Wang, Adam Trischler. Metalearned Neural Memory. *ArXiv*, 2019.

Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal et al. Training language models to follow instructions with human feedback. *Advances in NeurIPS*, 2022.

Bo Peng, Ruichong Zhang, Daniel Goldstein, Eric Alcaide, Xingjian Du, Haowen Hou, Jiaju Lin, Jiaxing Liu et al. RWKV-7 "Goose" with Expressive Dynamic State Evolution. 2025.

Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. Yarn: Efficient context window extension of large language models. *arXiv preprint arXiv:2309.00071*, 2023.

Piotr Piękos, Róbert Csordás, Jürgen Schmidhuber. Mixture of Sparse Attention: Content-Based Learnable Sparse Attention via Expert-Choice Routing. *arXiv preprint arXiv:2505.00315*, 2025.

Aske Plaat, Annie Wong, Suzan Verberne, Joost Broekens, Niki Stein, Thomas Bäck. Reasoning with large language models, a survey. *CoRR*, 2024.

Ofir Press, Noah Smith, Mike Lewis. Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation. *Proceedings of ICLR*, 2022.

Krishna C. Puvvada, Faisal Ladhak, Santiago Akle Serrano, Cheng-Ping Hsieh, Shantanu Acharya, Somshubra Majumdar, Fei Jia, Samuel Kriman et al. SWAN-GPT: An Efficient and Scalable Approach for Long-Context Language Modeling. 2025.

Zhen Qin, Songlin Yang, Weixuan Sun, Xuyang Shen, Dong Li, Weigao Sun, Yiran Zhong. HGRN2: Gated Linear RNNs with State Expansion. 2024.

Zhen Qin, Dong Li, Weigao Sun, Weixuan Sun, Xuyang Shen, Xiaodong Han, Yunshen Wei, Baohong Lv et al. TransNormerLLM: A Faster and Better Large Language Model with Improved TransNormer. 2024.

Zihan Qiu, Zekun Wang, Bo Zheng, Zeyu Huang, Kaiyue Wen, Songlin Yang, Rui Men, Le Yu et al. Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free. 2025.

Xiaoye Qu, Yafu Li, Zhaochen Su, Weigao Sun, Jianhao Yan, Dongrui Liu, Ganqu Cui, Daizong Liu et al. A survey of efficient reasoning for large reasoning models: Language, multimodality, and beyond. *arXiv preprint arXiv:2503.21614*, 2025.

Qwen3-Next: Towards Ultimate Training & Inference Efficiency. 2025.

David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, Samuel R Bowman et al. Gpqa: A graduate-level google-proof q&a benchmark. *First Conference on Language Modeling*, 2024.

Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, Yejin Choi. WinoGrande: An Adversarial Winograd Schema Challenge at Scale. 2019.

Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber. Linear Transformers Are Secretly Fast Weight Programmers. *Proceedings of ICML*, 2021.

Imanol Schlag, Tsendsuren Munkhdalai, Jürgen Schmidhuber. Learning Associative Inference Using Fast Weight Memory. 2021.

Peter Shaw, Jakob Uszkoreit, Ashish Vaswani. Self-Attention with Relative Position Representations. 2018.

Jianlin Su. Linear Attention: A Brief History of Imitation, Innovation, and Feedback. 2025.

Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. *Neurocomputing*, 2024.

Weigao Sun, Jiaxi Hu, Yucheng Zhou, Jusen Du, Disen Lan, Kexin Wang, Tong Zhu, Xiaoye Qu et al. Speed Always Wins: A Survey on Efficient Architectures for Large Language Models. 2025.

Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen et al. Learning to (Learn at Test Time): RNNs with Expressive Hidden States. *ArXiv*, 2024.

Yutao Sun, Zhenyu Li, Yike Zhang, Tengyu Pan, Bowen Dong, Yuyi Guo, Jianyong Wang. Efficient attention mechanisms for large language models: A survey. *arXiv preprint arXiv:2507.19595*, 2025.

Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, Furu Wei et al. Retentive Network: A Successor to Transformer for Large Language Models. 2023.

Yutao Sun, Li Dong, Yi Zhu, Shaohan Huang, Wenhui Wang, Shuming Ma, Quanlu Zhang, Jianyong Wang et al. You Only Cache Once: Decoder-Decoder Architectures for Language Models. 2024.

Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V Le et al. Challenging big-bench tasks and whether chain-of-thought can solve them. *arXiv preprint arXiv:2210.09261*, 2022.

Kimi Team, Angang Du, Bofei Gao, Bowei Xing, Changjiu Jiang, Cheng Chen, Cheng Li, Chenjun Xiao et al. Kimi k1.5: Scaling Reinforcement Learning with LLMs. 2025.

MiniCPM Team, Chaojun Xiao, Yuxuan Li, Xu Han, Yuzhuo Bai, Jie Cai, Haotian Chen, Wentong Chen et al. MiniCPM4: Ultra-Efficient LLMs on End Devices. 2025.

Tencent Hunyuan Team, Ao Liu, Botong Zhou, Can Xu, Chayse Zhou, ChenChen Zhang, Chengcheng Xu, Chenhao Wang et al. Hunyuan-turbos: Advancing large language models through mamba-transformer synergy and adaptive chain-of-thought. *arXiv preprint arXiv:2505.15431*, 2025.

Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal et al. LLaMA: Open and Efficient Foundation Language Models. 2023.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, Illia Polosukhin et al. Attention is All you Need. *Advances in NeurIPS*, 2017.

Roger Waleffe, Wonmin Byeon, Duncan Riach, Brandon Norick, Vijay Korthikanti, Tri Dao, Albert Gu, Ali Hatamizadeh et al. An Empirical Study of Mamba-based Language Models. 2024.

Sinong Wang, Belinda Z. Li, Madian Khabsa, Han Fang, Hao Ma. Linformer: Self-Attention with Linear Complexity. 2020.

Yaoyu Wang. Understanding DeltaNet from the Perspective of Inference Frameworks. 2025.

Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj et al. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. *Advances in NeurIPS*, 2024.

Kaiyue Wen, Xingyu Dang, Kaifeng Lyu. Rnns are not transformers (yet): The key bottleneck on in-context retrieval. *arXiv preprint arXiv:2402.18510*, 2024.

Colin White, Samuel Dooley, Manley Roberts, Arka Pal, Ben Feuer, Siddhartha Jain, Ravid Shwartz-Ziv, Neel Jain et al. Livebench: A challenging, contamination-free llm benchmark. *arXiv preprint arXiv:2406.19314*, 2024.

Yuhuai Wu, Markus N Rabe, DeLesley Hutchins, Christian Szegedy. Memorizing transformers. *arXiv preprint arXiv:2203.08913*, 2022.

Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. Efficient streaming language models with attention sinks. *arXiv preprint arXiv:2309.17453*, 2023.

Wenhan Xiong, Jingyu Liu, Igor Molybog, Hejia Zhang, Prajjwal Bhargava, Rui Hou, Louis Martin, Rashi Rungta et al. Effective Long-Context Scaling of Foundation Models. 2023.

Ruyi Xu, Guangxuan Xiao, Haofeng Huang, Junxian Guo, Song Han. Xattention: Block sparse attention with antidiagonal scoring. *arXiv preprint arXiv:2503.16428*, 2025.

Bowen Yang, Bharat Venkitesh, Dwarak Talupuru, Hangyu Lin, David Cairuz, Phil Blunsom, Acyr Locatelli. Rope to Nope and Back Again: A New Hybrid Attention Strategy. 2025.

Songlin Yang, Jan Kautz, Ali Hatamizadeh. Gated Delta Networks: Improving Mamba2 with Delta Rule. *Proceedings of ICLR*, 2025.

Songlin Yang, Bailin Wang. Parallelizing Linear Transformers with the Delta Rule over Sequence Length. *ArXiv*, 2024.

Songlin Yang, Yu Zhang. FLA: A Triton-Based Library for Hardware-Efficient Implementations of Linear Attention Mechanism. 2024.

Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim. Gated Linear Attention Transformers with Hardware-Efficient Training. *Proceedings of ICML*, 2024.

Songlin Yang, Yikang Shen, Kaiyue Wen, Shawn Tan, Mayank Mishra, Liliang Ren, Rameswar Panda, Yoon Kim et al. PaTH Attention: Position Encoding via Accumulating Householder Transformations. *arXiv preprint arXiv:2505.16381*, 2025.

Feng Yao, Liyuan Liu, Dinghuai Zhang, Chengyu Dong, Jingbo Shang, Jianfeng Gao. Your Efficient RL Framework Secretly Brings You Off-Policy RL Training. *Feng Yao’s Notion*, 2025.

Morris Yau, Sharut Gupta, Valerie Engelmayer, Kazuki Irie, Stefanie Jegelka, Jacob Andreas. Sequential-Parallel Duality in Prefix Scannable Models. *arXiv preprint arXiv:2506.10918*, 2025.

Howard Yen, Tianyu Gao, Minmin Hou, Ke Ding, Daniel Fleischer, Peter Izsak, Moshe Wasserblat, Danqi Chen et al. HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly. *International Conference on Learning Representations (ICLR)*, 2025.

Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, Zhenda Xie, Y. X. Wei et al. Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention. 2025.

Manzil Zaheer, Guru Guruganesh, Kumar Avinava Dubey, Joshua Ainslie, Chris Alberti, Santiago Ontanon, Philip Pham, Anirudh Ravula et al. Big bird: Transformers for longer sequences. *Advances in NeurIPS*, 2020.

Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, Yejin Choi. HellaSwag: Can a Machine Really Finish Your Sentence?. *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 2019.

Biao Zhang, Rico Sennrich. Root mean square layer normalization. *Advances in NeurIPS*, 2019.

Michael Zhang, Simran Arora, Rahul Chalamala, Alan Wu, Benjamin Spector, Aaryan Singhal, Krithik Ramesh, Christopher Ré et al. Lolcats: On low-rank linearizing of large language models. *arXiv preprint arXiv:2410.10254*, 2024.

Yu Zhang, Songlin Yang, Ruijie Zhu, Yue Zhang, Leyang Cui, Yiqiao Wang, Bolun Wang, Freda Shi et al. Gated Slot Attention for Efficient Linear-Time Sequence Modeling. 2024.

Shu Zhong, Mingyu Xu, Tenglong Ao, Guang Shi. Understanding Transformer from the Perspective of Associative Memory. *arXiv preprint arXiv:2505.19488*, 2025.

Jingwei Zuo, Maksim Velikanov, Ilyas Chahed, Younes Belkada, Dhia Eddine Rhayem, Guillaume Kunsch, Hakim Hacid, Hamza Yous et al. Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance. 2025.

[^1]:   <https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda>

[^2]:   <https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct>

[^3]: When the state transformation matrix preserves its orthogonality, absolute positional encodings can also be applied independently to $\bm{q}$ and $\bm{k}$ to be converted into relative positional encodings during the attention computation .

[^4]: Questions from 2024.8 to 2025.5

[^5]: <https://huggingface.co/datasets/openai/mrcr>

[^6]: When preserving orthogonality, absolute positional encodings can be applied independently to $\bm{q}$ and $\bm{k}$, which are then automatically transformed into relative positional encodings during the attention computation .
