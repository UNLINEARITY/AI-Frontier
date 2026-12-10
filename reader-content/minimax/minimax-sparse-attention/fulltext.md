---
id: minimax:minimax-sparse-attention
title: MiniMax Sparse Attention
source_url: https://github.com/MiniMax-AI/MiniMax-M3
source_sha256: 595d4411649dc9cd6b4eac16585cfe57bd456f6d4b1cd8e02cd33e96ef7c2fe5
ocr_sha256: eb7f55f6dcc59a7da074e9f5a2d2c450c0354d2b129fa775386546052e870e9d
---

# MiniMax Sparse Attention

Xunhao Lai $^{1,2}$, Weiqi Xu $^{1}$, Yufeng Yang $^{1}$, Qiaorui Chen $^{3}$, Yang Xu $^{1,4}$, Lunbin Zeng $^{1,5}$, Xiaolong Li $^{1,4}$, Haohai Sun $^{1}$, Haichao Zhu $^{1}$, Vito Zhang $^{1,2}$, Jinkai Hu $^{1}$, Jiayao Li $^{1}$, Rui Gao $^{1,6}$, Zekun Li $^{1}$, Songquan Zhu $^{1}$, Jingkai Zhou $^{1,7}$ and Pengyu Zhao $^{1}$

$^{1}$ MiniMax, $^{2}$ Peking University, $^{3}$ NVIDIA, $^{4}$ Zhejiang University, $^{5}$ Huazhong University of Science and Technology, $^{6}$ Nanjing University, $^{7}$ Hangzhou Dianzi University

Ultra-long-context capability is becoming indispensable for frontier LLMs: agentic workflows, repository-scale code reasoning, and persistent memory all require the model to jointly attend over hundreds of thousands to millions of tokens—yet the quadratic cost of softmax attention makes this untenable at deployment scale. We introduce MiniMax Sparse Attention (MSA), a blockwise sparse attention built upon Grouped Query Attention (GQA). A lightweight Index Branch scores key-value blocks and independently selects a Top-k subset for each GQA group, enabling group-specific sparse retrieval while maintaining efficient block-level execution; the Main Branch then performs exact block-sparse attention over only the selected blocks. Designed around a principle of simplicity and scalability, MSA is deliberately streamlined, making it straightforward to deploy efficiently across a broad range of GPUs. To translate sparsity into practical speedups, we co-design MSA with a GPU execution path that uses exp-free Top-k selection and KV-outer sparse attention to improve tensor-core utilization under block-granular access. On a 109B-parameter model with native multimodal training, MSA performs on par with GQA while reducing per-token attention compute by 28.4× at 1M context. Paired with our co-designed kernel, MSA achieves 14.2× prefill and 7.6× decoding wall-clock speedups on H800. Our inference kernel is available at: https://github.com/MiniMax-AI/MSA. A production-grade natively multimodal model powered by MSA has been publicly released at: https://huggingface.co/MiniMaxAI/MiniMax-M3.

![](images/512ed95ec09fa10249c9cc7e08bfa3dce139d969e0fed9f527c5519319ed0049.webp)  
Figure 1 | Overview of MSA. The Index Branch (left) scores the full causal context with a single lightweight head and selects, for each query and GQA group, a set I of k key blocks; the local block is always included regardless of its score. The Main Branch (right) attends only to the selected blocks and produces the layer output. During training, a KL loss aligns the index distribution with the group-averaged Main Branch distribution on the selected blocks, and the Index Branch gradient is detached from the Main Branch.

## 1 Introduction

Large language models (LLMs) are rapidly shifting from short, single-turn interactions to long-horizon agentic workflows that span hundreds of interleaved reasoning and action steps—writing and deploying production code, navigating the open web, orchestrating diverse tools, and producing structured documents (Anthropic, 2025; DeepSeek-AI, 2026; Google DeepMind, 2025; Moonshot AI, 2026; OpenAI, 2025; Zhipu AI, 2026). However, the ultra-long contexts these tasks demand impose severe compute and memory bottlenecks on both training and inference, with quadratic-cost softmax attention being the primary culprit, further amplified by the latency and throughput constraints of production-scale deployment.

Context length is a critical scaling dimension for LLMs, where trading off model quality against efficiency remains a formidable challenge. The community is actively pushing the Pareto frontier on this front. Hybrid architectures (MiniMax, 2025b; Qwen, 2026) replace a subset of softmax attention layers with efficient alternatives such as linear attention (Gu and Dao, 2023; Team et al., 2025a; Yang et al., 2025) or sliding window attention (MiMo et al., 2026; OpenAI et al., 2025). Alternatively, another line of work attempts to sparsify softmax attention (DeepSeek-AI, 2026; DeepSeek-AI et al., 2025; Lu et al., 2025; Team et al., 2025b) itself to break the computational bottleneck.

We introduce MiniMax Sparse Attention (MSA), designed following Occam's razor: after extensive ablation, we retain only the essential components. MSA follows the sparse softmax attention paradigm to maximally reuse existing software and hardware infrastructure. We adopt blockwise token selection with a smaller top-k, enabling efficient execution across a wider range of GPU architectures while relaxing the head-dimension constraints imposed by prior designs. Concretely, an ultra-lightweight Index Branch selects, for each attention group, the top-k blocks via max-pooling scoring, while always retaining the most recent block to ensure training stability.

Turning MSA's theoretical sparsity into practical end-to-end speedups requires co-designing the algorithm with its GPU execution path. To this end, we design an exp-free TopK kernel specialized for the small-k regime, leveraging the blockwise indexer to bypass unnecessary softmax computation before selection. For the main attention branch, we organize sparse attention in a KV-outer order: selected KV blocks gather their associated queries and concatenate them to fill tensor-core MMAs, using pre-scheduled chunking with a two-phase combine to handle highly skewed block popularity without atomic updates. For training, we further fuse the auxiliary LSE computation required by the sparse KL loss into the forward pass and employ persistent load balancing in the backward pass.

To validate that MSA preserves both textual and multimodal capabilities, we compare it against Grouped Query Attention on a 109B-parameter Mixture of Experts (MoE) model trained from scratch with a 3T-token budget. MSA matches GQA on downstream benchmarks while delivering 14.2× prefill and 7.6× decoding speedups at 1M context length.

Main contributions.

\- We propose MSA, a minimal, scalable, and accelerated blockwise sparse attention mechanism that supports both training from scratch and near-lossless conversion from pretrained GQA checkpoints.

\- We co-design efficient training and inference kernels that turn MSA's theoretical compute savings into real wall-clock speedups at scale.

\- We perform extensive ablations scaling up to a 109B-parameter MoE model with native multimodal training, dissecting MSA's behavior across scales and modalities.

## 2 Preliminary

### 2.1 Causal Attention and GQA

We write N for the sequence length, $d_{model}$ for the hidden dimension, and $d_{h}$ for the head dimension. For each query position t and head h, causal Softmax Attention computes

$$
\boldsymbol {o} _ {t} ^ {(h)} = \sum_ {i \leq t} \alpha_ {t, i} ^ {(h)} \boldsymbol {v} _ {i} ^ {(h)}, \quad \alpha_ {t, i} ^ {(h)} = \frac {\exp \left(\langle \boldsymbol {q} _ {t} ^ {(h)} , \boldsymbol {k} _ {i} ^ {(h)} \rangle / \sqrt {d _ {h}}\right)}{\sum_ {j \leq t} \exp \left(\langle \boldsymbol {q} _ {t} ^ {(h)} , \boldsymbol {k} _ {j} ^ {(h)} \rangle / \sqrt {d _ {h}}\right)}.\tag{1}
$$

The cost of eq. (1) is $\Theta(2H_{q}N^{2}d_{h})$ FLOPs, which grows quadratically with the sequence length N. Grouped-Query Attention (Ainslie et al., 2023) uses $H_{q}$ query heads and reduces the number of key-value heads to $H_{kv}$, tying $G = H_{q}/H_{kv}$ adjacent query heads to a single shared key-value head. Thus, each key-value head defines one GQA group.

### 2.2 Sparse Attention as a Two-Stage Process

A sparse attention layer factors causal attention into an indexer that selects which keys to attend to and a sparse attention computation over the selected keys. For each query position i,

$$
\mathcal {I} _ {i} = \operatorname{Index} _ {\phi} \left(\boldsymbol {q} _ {i}, \boldsymbol {K} _ {\leq i}\right), \quad \boldsymbol {o} _ {i} = \operatorname{Attn} \left(\boldsymbol {q} _ {i}, \boldsymbol {K} [ \mathcal {I} _ {i} ], \boldsymbol {V} [ \mathcal {I} _ {i} ]\right),\tag{2}
$$

where $Index_{\phi}$ is parameterized by $\phi$ (empty for fixed-rule indexers; learned for trainable ones), $I_{i} \subseteq \{1, \ldots, i\}$ denotes the selected index set, and Attn denotes standard scaled dot-product softmax attention restricted to this index set. We call the first stage the Index Branch and the second the Main Branch. In multi-head attention, each query, specified by a position i and a query head h, can select a different key/value index set, written as $\mathcal{I}_{i}^{(h)}$; eq. (2) omits the head index only for notational simplicity.

### 2.3 GQA-Based Block Sparse Attention

Per-head token-level selection offers the finest granularity, but such fine-grained computation is difficult to map efficiently to GPU matrix operations. For efficiency, sparse attention built on GQA can share the index result within each GQA group. Let $H_{r}$ denote the G query heads served by the r-th key-value head. The group-shared index set can be written as

$$
\mathcal {I} _ {i} ^ {(r)} = \mathcal {I} _ {i} ^ {(h)} = \mathcal {I} _ {i} ^ {(h ^ {\prime})}, \qquad h, h ^ {\prime} \in \mathcal {H} _ {r}.\tag{3}
$$

Selecting key/value blocks rather than individual tokens reduces routing overhead and makes sparse attention more regular. For block size $B_{k}$, define

$$
\mathcal {B} _ {b} = \{(b - 1) B _ {k} + 1, \dots , \min (b B _ {k}, N) \}, \qquad b = 1, \dots , B, \quad B = \lceil N / B _ {k} \rceil .\tag{4}
$$

For query position i and GQA group r, the set $\mathcal{I}_{i}^{(r)} \subseteq \{1, \ldots, B\}$ denotes the selected block index set. The sparse attention output for any query head in group r is then computed over the causally visible tokens in the selected blocks, using the key-value head of the same group. MSA follows this GQA-based block sparse formulation, with the concrete indexer architecture and training objective described in the next section.

## 3 MSA

We introduce MiniMax Sparse Attention (MSA), a GQA-based sparse attention mechanism with two branches, as illustrated in Figure 1. For each query token, a lightweight Index Branch selects a small set of key blocks from the causal context, and the Main Branch computes softmax attention over the tokens in those blocks. The Index Branch adds only two projection matrices to standard GQA, operates at block granularity, and makes selections independently for each GQA group. We describe the architecture in Section 3.1 and the training procedure in Section 3.2.

### 3.1 Architecture

MSA instantiates the two-stage sparse-attention formulation in Section 2.2 at GQA-group and block granularity (Figure 1). For each query token, the Index Branch selects k key blocks of size $B_{k}$ for each GQA group, and the Main Branch attends only to tokens in the selected blocks, whose budget is at most $kB_{k}$. Let $X \in R^{N \times d_{model}}$ be the input hidden states. Following Section 2.1, we write $H_{q}$ and $H_{kv}$ for the number of query heads and key-value heads, respectively, so each key-value head serves $G = H_{q}/H_{kv}$ query heads.

Index Branch. The Index Branch introduces one index query head for each GQA group and a single index key head shared across groups:

$$
\boldsymbol {Q} ^ {\mathrm{idx}} = \boldsymbol {X W} _ {q} ^ {\mathrm{idx}} \in \mathbb {R} ^ {N \times H _ {k v} \times d _ {\mathrm{idx}}}, \quad \boldsymbol {K} ^ {\mathrm{idx}} = \boldsymbol {X W} _ {k} ^ {\mathrm{idx}} \in \mathbb {R} ^ {N \times 1 \times d _ {\mathrm{idx}}}.\tag{5}
$$

For query token i and group r, the Index Branch first scores visible key tokens, then aggregates these scores to the block level. Using the block partition $B_{1}, \ldots, B_{B}$ defined in Section 2.3,

$$
\boldsymbol{S}_{i,j}^{\mathrm{idx},(\mathrm{r})} = \frac{\left(\boldsymbol{Q}^{\mathrm{idx}}\right)_{i}^{(r)}\left(\boldsymbol{K}^{\mathrm{idx}}\right)_{j}^{\top}}{\sqrt{d_{\mathrm{idx}}}},\qquad M_{i,b}^{\mathrm{idx},(\mathrm{r})} = \max_{\substack{j\in \mathcal{B}_{b}\\ j\leq i}}\boldsymbol{S}_{i,j}^{\mathrm{idx},(\mathrm{r})}.\tag{6}
$$

Here r indexes the GQA group, $j \leq i$ enforces causality, and blocks with no visible token are assigned score $-\infty$. The Index Branch then selects the top-k block indices:

$$
\mathcal {I} _ {i} ^ {(r)} = \operatorname{TopK} _ {b \in \{1, \dots , B \}} \left(M _ {i, \cdot} ^ {\mathrm{idx}, (\mathrm{r})}, k\right).\tag{7}
$$

Here $\operatorname{TopK}(\cdot,k)$ returns the indices of the k largest blocks under $M_{i,\cdot}^{\mathrm{idx},(\mathrm{r})}$. We always include the local block containing position i, and $\mathcal{I}_{i}^{(r)}$ is shared by all G query heads in group r.

Main Branch. Given the block index set $\mathcal{I}_{i}^{(r)}$ selected by the Index Branch, the Main Branch attends only to the causally visible tokens in the selected blocks. For any query head $h \in H_{r}$, it applies standard scaled dot-product attention restricted to these tokens, using the key-value head associated with GQA group r:

$$
\boldsymbol {O} _ {i} ^ {(h)} = \operatorname{softmax} \left(\frac {\boldsymbol {Q} _ {i} ^ {(h)} \left(\boldsymbol {K} ^ {(r)} \left[ \mathcal {I} _ {i} ^ {(r)} \right]\right) ^ {\top}}{\sqrt {d _ {h}}}\right) \boldsymbol {V} ^ {(r)} \left[ \mathcal {I} _ {i} ^ {(r)} \right],\tag{8}
$$

where $\boldsymbol{Q}_{i}^{(h)}$ denotes the query vector at position i and query head h, while $\boldsymbol{K}^{(r)}$ and $\boldsymbol{V}^{(r)}$ denote the key and value matrices of the r-th GQA group. The notation $\boldsymbol{K}^{(r)}[\mathcal{I}_{i}^{(r)}]$ and $\boldsymbol{V}^{(r)}[\mathcal{I}_{i}^{(r)}]$ denotes gathering the causally visible tokens from the selected blocks. The block index set $\mathcal{I}_{i}^{(r)}$ is shared by all query heads in $H_{r}$, while each head keeps its own query projection. Since the selected blocks contain at most $kB_{k}$ causally visible tokens, the per-query attention cost is reduced from $O(N)$ to $O(kB_{k})$, which is fixed as the sequence length increases.

### 3.2 Training

The top-k selection in Equation 7 is non-differentiable, so the language-modeling loss cannot train the index Q/K projections $W_{q}^{idx}$, $W_{k}^{idx}$ directly. We therefore train the Index Branch with a KL alignment loss and use three mechanisms to stabilise sparse training: Gradient Detach, Indexer Warmup, and a forced Local Block. We describe each component below.

KL Loss. The KL loss gives the Index Branch a direct learning signal by matching its scores to the Main Branch on the selected tokens. Writing $\mathcal{I}_{i,\mathrm{tok}}^{(r)} = (\bigcup_{b \in \mathcal{I}_{i}^{(r)}} \mathcal{B}_{b}) \cap \{1, \ldots, i\}$ for the causally visible tokens induced by the selected block indices, for each query position i and GQA group r, we define the Index Branch distribution $P^{idx}$ and the Main Branch teacher P over this token index set:

$$
P _ {i, j} ^ {\mathrm{idx}, (r)} = \frac {\exp (S _ {i , j} ^ {\mathrm{idx} , (r)})}{\sum_ {u \in \mathcal {I} _ {i , \mathrm{tok}} ^ {(r)}} \exp (S _ {i , u} ^ {\mathrm{idx} , (r)})}, \qquad P _ {i, j} ^ {(r)} = \frac {1}{G} \sum_ {\ell \in \mathcal {H} _ {r}} \frac {\exp (S _ {i , j} ^ {(\ell)})}{\sum_ {u \in \mathcal {I} _ {i , \mathrm{tok}} ^ {(r)}} \exp (S _ {i , u} ^ {(\ell)})}, \qquad j \in \mathcal {I} _ {i, \mathrm{tok}} ^ {(r)},\tag{9}
$$

where $S_{i,j}^{\mathrm{idx},(r)} = (Q^{\mathrm{idx}})_{i}^{(r)}(K^{\mathrm{idx}})_{j}^{\top}/\sqrt{d_{\mathrm{idx}}}$ is the token-level index score, and $S_{i,j}^{(\ell)} = Q_{i}^{(\ell)}(K_{j}^{(r)})^{\top}/\sqrt{d_{h}}$ is the Main Branch score for query head $\ell \in H_{r}$. The teacher P averages the per-head Main Branch distributions at the probability level. The indexer is then trained to match P, averaged over all query positions and GQA groups:

$$
\mathcal {L} _ {\mathrm{KL}} = \frac {1}{N H _ {k \nu}} \sum_ {i = 1} ^ {N} \sum_ {r = 1} ^ {H _ {k \nu}} D _ {\mathrm{KL}} \big (\text {stopgrad} (P _ {i, \cdot} ^ {(r)}) \| P _ {i, \cdot} ^ {\mathrm{idx}, (r)} \big),\tag{10}
$$

where N is the sequence length, and the teacher distribution $P_{i,r}^{(r)}$ is detached from gradient computation. This auxiliary loss aligns the index distribution with the Main Branch attention pattern, making the subsequent block selection semantically meaningful.

Gradient Detach. To isolate the auxiliary objective from the backbone, we apply stop-gradient to the Index Branch input:

$$
Q ^ {\mathrm{idx}} = \operatorname{stopgrad} (X) W _ {q} ^ {\mathrm{idx}}, \quad K ^ {\mathrm{idx}} = \operatorname{stopgrad} (X) W _ {k} ^ {\mathrm{idx}}.\tag{11}
$$

The teacher P in Equation 9 is detached, so $L_{KL}$ leaves the Main Branch projections untouched; Equation 11 further prevents it from reaching the backbone through X. Under this rule, $L_{KL}$ updates only $W_{q}^{idx}$ and $W_{k}^{idx}$, making the KL a clean alignment signal for the indexer.

Indexer Warmup. We use a two-stage training schedule to initialise the Index Branch and avoid early random selections. During the first few iterations, the model runs full attention in both branches and trains the newly added index projections with $L_{KL}$. After warmup, the model switches to sparse attention, and $L_{KL}$ is computed over the top-k selected positions. The same schedule is used when sparsifying a pretrained full-attention checkpoint, which helps align the newly added index projections before they control Main Branch routing.

Local Block. For each query position i and GQA group r, the local block containing i is always selected as part of $\mathcal{I}_{i}^{(r)}$ during both training and inference. This fixed allocation reserves one block slot and leaves the remaining slots to be chosen by the Index Branch, preventing degenerate selections that omit the query's immediate neighbourhood.

The complete layer-level training procedure is summarised in Algorithm 1.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 One MSA layer: training forward and the auxiliary KL loss. The layer returns its output and per-layer $\mathcal{L}_{\mathrm{KL}}$; the model loss $\mathcal{L} = \mathcal{L}_{\mathrm{LM}} + \lambda \sum_{\text{layers}} \mathcal{L}_{\mathrm{KL}}$ is assembled by the training loop.

Require: hidden states $X \in \mathbb{R}^{N \times d_{\text{model}}}$; block size $B_k$, number of selected blocks $k$.

1: $Q, K, V \leftarrow XW_q, XW_k, XW_\nu$ // $(N, H_q, d_h), (N, H_{k\nu}, d_h), (N, H_{k\nu}, d_h)$
2: $Q^{\text{idx}}, K^{\text{idx}} \leftarrow \text{stopgrad}(X)W_q^{\text{idx}}, \text{stopgrad}(X)W_k^{\text{idx}}$ // $(N, H_{k\nu}, d_{\text{idx}}), (N, 1, d_{\text{idx}})$; detached
3: $M^{\text{idx}} \leftarrow \text{BlockMaxPool}(Q^{\text{idx}}, K^{\text{idx}}, B_k)$ // $(N, H_{k\nu}, B)$; per-group, causal
4: $\mathcal{I} \leftarrow \text{TopK}(M^{\text{idx}}, k)$ // selected block indices; local block included
5: $O \leftarrow \text{TopKAttn}(Q, K, V, \mathcal{I})$ // $(N, H_q, d_h)$; attends to selected blocks
6: output $\leftarrow OW_o$ // $(N, d_{\text{model}})$
7: $\mathcal{L}_{\mathrm{KL}} \leftarrow \mathrm{KLdiv}(Q^{\text{idx}}, K^{\text{idx}}, \text{stopgrad}(Q), \text{stopgrad}(K), \mathcal{I})$ // over tokens induced by $\mathcal{I}$
8: return output, $\mathcal{L}_{\mathrm{KL}}$
</div>

### 3.3 Computational Complexity

Under the same $H_{q}$, $H_{kv}$, $d_{h}$, and sequence length N, the causal attention FLOPs of GQA and MSA are

$$
F _ {\mathrm{GQA}} (N) = 2 H _ {q} d _ {h} N ^ {2}, \qquad F _ {\mathrm{MSA}} (N) = \underbrace {H _ {k \nu} d _ {\mathrm{idx}} N ^ {2}} _ {\mathrm{IndexBranch}} + \underbrace {4 H _ {q} d _ {h} N k B _ {k}} _ {\mathrm{MainBranch}}.\tag{12}
$$

GQA scales its main attention path with the full context length, whereas MSA uses a fixed selection budget $kB_{k}$ plus a lightweight index computation; the FLOPs gap therefore grows with N when $kB_{k} \ll N$ and $H_{kv}d_{idx} \ll H_{q}d_{h}$.

## 4 Kernel Design

This section describes the GPU kernels used in our sparse prefill implementation, including the index TopK kernel, the KV-outer sparse attention forward, and the sparse KL loss backward.

### 4.1 Index & TopK

Exp-free selection. To efficiently select the top-k KV blocks, the index module ranks the index scores s directly. Since softmax is order-preserving, the relative ordering of scores is preserved $(s_{i} \leq s_{j} \Longleftrightarrow \text{softmax}(s)_{i} \leq \text{softmax}(s)_{j})$, leaving the top-k indices unchanged. The forward pass, therefore, bypasses the max/exp/sum steps of softmax and passes raw scores directly to selection.

Per-thread register top-k. The block size $B_{k}$ and selection size k are co-designed with the top-k kernel: a large $B_{k}$ increases attention arithmetic intensity (Section 4.2), and a small k at this $B_{k}$ keeps both the per-row candidate block count B and k below the sweet spot of general-purpose top-k kernels, which amortize multi-pass bucketing over large B (radix selection) or scale as $O(B \log^{2} B)$ (bitonic sort). We adopt $B_{k} = 128$, k = 16. Each of the warp's 32 lanes streams a 1/32 stride of the input row and maintains a k-element min-heap in shared memory. The heap root is cached in a register, and insertions are performed with deferred writes. Finally, a k-round shuffle merge combines the 32 local TopK results. The shared-memory layout maps each lane to a fixed bank, avoiding conflicts.

Benchmark. We compare against torch.topk and the TileLang (Wang et al., 2025) radix-select top-k on an H800 GPU with fp32 inputs and unsorted outputs; latencies are the median of 50 post-warmup iterations. Table 1 shows that our specialized kernel is fastest in all tested settings, with the largest gains at the deployed setting k = 16.

<table><tr><td>Seq. Len. N</td><td>Blocks B</td><td>k</td><td>torch</td><td>TileLang</td><td>Ours</td><td>vs. torch</td><td>vs. TileLang</td></tr><tr><td>128K</td><td>1024</td><td>16</td><td>3970</td><td>2864</td><td>779</td><td>5.1×</td><td>3.7×</td></tr><tr><td>128K</td><td>2048</td><td>32</td><td>5378</td><td>3630</td><td>1991</td><td>2.7×</td><td>1.8×</td></tr><tr><td>512K</td><td>4096</td><td>16</td><td>33810</td><td>17779</td><td>7880</td><td>4.3×</td><td>2.3×</td></tr><tr><td>512K</td><td>8192</td><td>32</td><td>57659</td><td>26100</td><td>21326</td><td>2.7×</td><td>1.2×</td></tr></table>

Table 1 | Top-k latency ( $\mu$ s) for fp32 inputs of shape (N, B), with rows processed independently. The deployed setting uses $B_{k} = 128$, k = 16, while for reference we also report k = 32 with $B_{k} = 64$. All implementations produce identical index sets.

### 4.2 Sparse Attention

We revisit the choice of iteration order under sparse prefill with equal query and key/value lengths. Let $H_{q}$, $H_{kv}$, $G = H_{q}/H_{kv}$, $d_{h}$, N, $B_{k}$, and k denote the number of query heads, key-value heads, GQA ratio, head dimension, sequence length, KV block size, and number of blocks selected per query. For simplicity, the IO estimates below assume 2-byte elements (bfloat16-sized traffic). Our kernels also support fp8; using fp8 rescales the absolute IO volume but leaves the comparison between Q-outer and KV-outer iteration unchanged.

Iterating queries on the outer loop gives

$$
\mathrm{FLOPs} = 4 H _ {q} N d _ {h} k B _ {k},\tag{13}
$$

$$
\mathrm{IO} = 2 \cdot 2 \cdot H _ {q} N d _ {h} + 2 \cdot 2 \cdot H _ {k \nu} N k B _ {k} d _ {h},\tag{14}
$$

$$
\operatorname{read} (\boldsymbol {Q}) + \operatorname{write} (\boldsymbol {O}) \quad \text {   read   } (K + V)
$$

hence FLOPs/IO ≈ G.

Iterating KV blocks on the outer loop and gathering the queries that selected each block requires an intermediate output buffer:

$$
\begin{array}{c} \text {FLOPs} = 4 H _ {q} N d _ {h} k B _ {k}, \\ \text {IO} = \underbrace {2 \cdot 2 \cdot H _ {k v} N d _ {h}} _ {\text {read} (K + V)} + \underbrace {2 \cdot 2 \cdot H _ {q} N k d _ {h}} _ {\text {read} (Q) + \text {write} (O _ {\text {buf}})} + \underbrace {2 \cdot H _ {q} N (k + 1) d _ {h}} _ {\text {read} (O _ {\text {buf}}) + \text {write} (O)}, \end{array}\tag{15}
$$

(16)

hence FLOPs/IO $\approx \frac{2}{3} B_k$.

Since $\frac{2}{3}B_{k} \gg G$ in practice, we choose KV-outer iteration with Q gather to maximize arithmetic intensity. The kernel executes as a persistent grid over (kv\_block, kv\_head) tiles. For each tile, a reverse sparse index from the TopK selection identifies the relevant query positions. These queries are loaded into shared memory via TMA copies, one per query token, dispatched in parallel by the 32 lanes of a warp.

Pre-scheduled tile chunking. A direct one-CTA-per-tile mapping is dominated by sink rows—a single early KV block selected by nearly every query—and the same hotspot pattern can arise on any popular KV block. A GPU scheduler kernel therefore splits each KV tile along its query dimension into chunks of at most $\sim2kB_{k}$ queries each, fanning hot tiles across many CTAs that share the same K/V load. Because each query's k partials are now produced by k CTAs, the scheduler also preassigns each (query, chunk) pair a slot $s\in[0,k)$ in $O_{buf}$ —packed with the query index i into a 32-bit handle—so the attention kernel writes its partial to the preassigned offset without atomics. The combine kernel reads a per-query slot count to know how many partials to merge.

Two-phase forward. The KV-outer split forbids inline softmax normalization since each query's k partials are produced by k different CTAs. The forward is therefore split into two kernels separated by HBM buffers $O_{buf} \in R^{k \times n \times H_q \times d}$ (locally normalized partial outputs) and $LSE_{buf} \in R^{k \times n \times H_q}$ (per-partial logsumexps). The attention kernel runs the worklist above and writes each partial to its preassigned slot. The combine kernel reads the valid slots of each query, computes $a = \max_s LSE_s$ and $LSE[i, h] = a + \log \sum_s \exp(LSE_s - a)$, then forms normalized split-K weights $w_s = \exp(LSE_s - LSE[i, h])$. It outputs $O[i, h] = \sum_s w_s O_{buf}[s, i, h]$ together with the final LSE[i, h]. The two kernels use Programmatic Dependent Launch to hide the inter-kernel launch latency.

Query concatenation. KV-outer iteration often associates each KV tile with only a few to a few tens of query positions. Processing these positions one at a time would under-fill the score MMA: with G = 16, a single query position contributes only G query heads, yielding an MMA M dimension of only 16. Under Q-outer iteration, query positions cannot be concatenated along the sequence dimension because they generally select different KV subsets. Under KV-outer iteration, however, all gathered positions for a given tile share the same KV operands. The kernel, therefore, packs $\lceil 128/G \rceil$ query positions together with their G associated query heads, all under the same KV head, into a $128 \times 128$ score MMA.

### 4.3 Sparse KL Loss

LSE fusion. In our initial implementation, we utilized a dedicated kernel to compute the KL divergence forward pass, storing $LSE_{main}$ and $LSE_{idx}$ to facilitate backpropagation. However, since the KL loss only affects the backward gradient, we optimize this by emitting these LSE values directly to global memory during the main pass, allowing us to skip the KL loss forward pass entirely. Additionally, during the index branch computation, we save the per-block LSEs and perform a reduction over the top-k blocks to obtain $LSE_{idx}$. The backward kernel then loads these scalars directly into the softmax, eliminating the redundant forward computation.

Dynamic load balancing. Per-tile work varies by orders of magnitude under variable-length sequences and data-dependent sparsity. The kernel runs as a persistent grid in which CTAs claim work through a global atomic counter; each tile is partitioned along its gathered-query dimension into sub-tiles whose count scales with the per-tile query count, subject to a minimum sub-tile granularity that amortizes per-sub-tile overhead.

## 5 Experiment

This section reports two 109B-scale experiments used to validate the final MSA design on a native multimodal model trained on a mixture of text and image/video data. The first trains a native MSA model from scratch, which we denote as MSA-PT. The second starts from a Full-Attention checkpoint and continues pretraining after replacing dense attention with MSA, which we denote as MSA-CPT. Both models use the same architecture family as the Full-Attention baseline, but replace dense attention with the MSA layer.

### 5.1 Setup

Model Structure. All models use the same 41-layer MoE backbone, with approximately 109B total parameters and 6B activated parameters per token. The first three layers are dense layers, and the remaining 38 layers are MoE layers. The model uses a 200K-token vocabulary and hidden size $d_{model} = 3072$. Each attention module uses MSA with 64 query heads, 4 KV heads, head dimension 128, and RoPE dimension 64. Each MoE layer uses 128 routed experts, 1 shared expert, and top-4 routed expert selection. During sparse training and evaluation, both MSA models use block size $B_{k} = 128$ and keep k = 16 key-value blocks per query and GQA group.

Training Budget. All models are trained under a total budget of 3T tokens. MSA-PT is trained from scratch: after a 40B-token indexer warmup, it remains in sparse training for the rest of pretraining. MSA-CPT starts from a GQA Full-Attention checkpoint trained on 2.6T tokens. We then replace dense attention with MSA and continue training for 400B tokens: the first 40B tokens are used for indexer warmup, followed by sparse continued pretraining.

Evaluations. We evaluate Full, MSA-PT, and MSA-CPT on the same pretraining evaluation suite using matched checkpoints under the same training budget. For general reasoning and question answering, we use MMLU (Hendrycks et al., 2021), MMLU-Pro (Wang et al., 2024a), BBH (Suzgun et al., 2022), GPQA Hard (Rein et al., 2023), ARC Challenge (Clark et al., 2018), TriviaQA (Joshi et al., 2017), and WinoGrande (Sakaguchi et al., 2020). For math and code, we use GSM8K (Cobbe et al., 2021), MGSM (Shi et al., 2022), MathVista (Lu et al., 2024), OlymMATH (Sun et al., 2025), HumanEval (Chen et al., 2021), EvalPlus (Liu et al., 2023), BigCodeBench (Zhuo et al., 2025), and MultiPL-E MBPP (Cassano et al., 2023). We also evaluate multimodal capability: image benchmarks include AI2D (Kembhavi et al., 2016), ChartQA (Masry et al., 2022), MMMU (Yue et al., 2024), OCRBench v2 (Fu et al., 2025), CharXiv (Wang et al., 2024b), VisualWebBench (Liu et al., 2024), and CVBench (Tong et al., 2024), while video benchmarks include EgoSchema (Mangalam et al., 2023), LongVideoBench (Wu et al., 2024), MLVU (Zhou et al., 2025), MMVU (Zhao et al., 2025b), VideoMME (Fu et al., 2024), and TemporalBench (Cai et al., 2024). For long-context evaluation, we use RULER (Hsieh et al., 2024) and HELMET (Yen et al., 2025). We additionally report perplexity on downstream agent tasks, including $\tau^2$-bench (Barres et al., 2025), TheAgentCompany (Xu et al., 2024), Humanity's Last Exam (Phan et al., 2025), and SWE-bench (Jimenez et al., 2024).

### 5.2 Training Dynamics

Figure 2 compares native sparse pretraining with the matched full-attention run. Over the 3T-token training process, the two LM-loss curves are nearly indistinguishable, showing that MSA does not introduce noticeable optimization degradation relative to full attention. The gradient-norm curves also remain within the same range throughout training, suggesting that MSA does not lead to abnormal gradient fluctuations or training instability. These results indicate that training a sparse attention model is as stable as training the full-attention baseline at a large scale.

Figure 3 illustrates the transition from a trained full-attention checkpoint to sparse continued pretraining. The indexer-warmup stage rapidly reduces the KL loss before sparse attention is enabled. After switching to sparse CPT, the KL loss remains low. For each query and GQA head, let $\mathcal{I}^{\star}$ be the corresponding Top- $k$ block set induced by the Main Branch scores and let $\widehat{\mathcal{I}}$ be the Index Branch selection. Block recall is $|\mathcal{I}^{\star} \cap \widehat{\mathcal{I}}| / |\mathcal{I}^{\star}|$, while score recall is $\sum_{b \in \mathcal{I}^{\star} \cap \widehat{\mathcal{I}}} P_b / \sum_{b \in \mathcal{I}^{\star}} P_b$, where $P_b$ is the Main Branch attention probability summed over tokens in block $b$. The block recall stays favorable, indicating reliable recovery of important blocks. The higher score recall further shows that the retrieved blocks account for most of the Main Branch attention mass. Together, these dynamics show that warmup provides a clean conversion phase and that the CPT indexer remains well aligned during sparse continued pretraining.

![](images/df99b9cf2b81a9b24fc36a8d2b924c954036d278610660bfc5346b8cf312de13.webp)  
(a) LM loss.

![](images/69f624ab2bc5936ab04a3a05804f0bdef3458fe4f2e84234e70fc9962af5f00b.webp)  
(b) Gradient norm.

Figure 2 | Pretraining dynamics for the experiment model. LM loss and gradient norm are shown for Full Attention and MSA-PT over 3T training tokens. The inset in (a) zooms in on the final 50B-token window, where the two LM-loss curves remain nearly overlapping.  
![](images/a8060b2d78f008452e025ff4421efac59fd87eb331e617c66db383373dc03cc6.webp)  
(a) KL loss.

![](images/2efccf34a27d86f235cb202357a166ee179d7756e85ca47f0978eae6e624e85c.webp)  
(b) Selection recall.  
Figure 3 | Sparse continued-pretraining dynamics. (a) Average KL loss during MSA-CPT. The solid segment denotes indexer warmup, and the dashed segment denotes sparse continued pretraining; the vertical dashed line marks the switch between the two stages. (b) Average block recall and score recall of the MSA-CPT indexer during sparse continued pretraining.

### 5.3 Main Results

Table 2 compares Full, MSA-PT, and MSA-CPT on a representative set of pretraining evaluations. Both sparse models remain broadly competitive with the Full-Attention baseline, indicating that replacing dense attention with MSA does not substantially degrade the model's general language, reasoning, multimodal, or agent-oriented perplexity profile. The two training routes show different strengths. MSA-PT, which learns the sparse pattern throughout pretraining, obtains the strongest results on many math, image, video, and long-context retrieval benchmarks, suggesting that native sparse pretraining can adapt the model representations to the sparse attention pattern. MSA-CPT is more conservative: it preserves much of the Full-Attention checkpoint behavior and remains close on most text, code, and PPL evaluations, making it a practical conversion route when a trained dense checkpoint is already available. The remaining gaps are benchmark-dependent rather than concentrated in a single capability area.

Table 2 | Representative evaluation results under the 3T-token training budget. Full denotes the Full-Attention baseline, MSA-PT denotes from-scratch sparse pretraining, and MSA-CPT denotes sparse continued pretraining. Best per-row results are bolded; lower is better for PPL and higher is better otherwise.

<table><tr><td>Group</td><td>Benchmark</td><td>Full</td><td>MSA-PT</td><td>MSA-CPT</td></tr><tr><td rowspan="7">General</td><td>MMLU</td><td>67.0</td><td>67.2</td><td>66.8</td></tr><tr><td>MMLU-Pro</td><td>38.5</td><td>38.8</td><td>39.1</td></tr><tr><td>BBH</td><td>67.7</td><td>66.6</td><td>66.1</td></tr><tr><td>GPQA Hard</td><td>25.9</td><td>26.3</td><td>26.3</td></tr><tr><td>ARC Challenge</td><td>82.7</td><td>82.5</td><td>82.9</td></tr><tr><td>TriviaQA</td><td>66.0</td><td>65.5</td><td>67.7</td></tr><tr><td>WinoGrande</td><td>58.3</td><td>60.9</td><td>62.0</td></tr><tr><td rowspan="4">Math</td><td>GSM8K</td><td>76.2</td><td>77.7</td><td>73.7</td></tr><tr><td>MGSM</td><td>44.1</td><td>46.0</td><td>44.2</td></tr><tr><td>MathVista</td><td>43.8</td><td>46.8</td><td>44.5</td></tr><tr><td>OlymMATH Easy P@100</td><td>23.0</td><td>26.0</td><td>22.0</td></tr><tr><td rowspan="4">Code</td><td>HumanEval</td><td>61.0</td><td>64.0</td><td>57.9</td></tr><tr><td>EvalPlus</td><td>59.4</td><td>61.8</td><td>60.0</td></tr><tr><td>BigCodeBench</td><td>44.8</td><td>44.0</td><td>45.7</td></tr><tr><td>MultiPL-E MBPP P@10</td><td>82.1</td><td>81.6</td><td>81.1</td></tr><tr><td rowspan="2">Retrieval</td><td>RULER-8K</td><td>79.8</td><td>84.2</td><td>77.2</td></tr><tr><td>RULER-32K</td><td>75.0</td><td>77.5</td><td>75.7</td></tr><tr><td rowspan="7">Image</td><td>AI2D</td><td>68.3</td><td>70.6</td><td>67.3</td></tr><tr><td>ChartQA</td><td>75.0</td><td>75.4</td><td>71.4</td></tr><tr><td>MMMU</td><td>46.8</td><td>45.9</td><td>44.5</td></tr><tr><td>OCRBench v2</td><td>55.0</td><td>55.7</td><td>54.3</td></tr><tr><td>CharXiv</td><td>37.55</td><td>41.55</td><td>37.15</td></tr><tr><td>VisualWebBench</td><td>55.6</td><td>68.4</td><td>59.4</td></tr><tr><td>CVBench</td><td>57.0</td><td>59.7</td><td>58.8</td></tr><tr><td rowspan="6">Video</td><td>EgoSchema</td><td>29.6</td><td>37.6</td><td>25.8</td></tr><tr><td>LongVideoBench</td><td>38.5</td><td>41.8</td><td>38.9</td></tr><tr><td>MLVU</td><td>44.14</td><td>46.94</td><td>43.68</td></tr><tr><td>MMVU</td><td>45.8</td><td>47.5</td><td>45.8</td></tr><tr><td>VideoMME</td><td>41.11</td><td>45.48</td><td>39.65</td></tr><tr><td>TemporalBench</td><td>49.4</td><td>53.4</td><td>50.6</td></tr><tr><td rowspan="4">PPL ↓</td><td>TAU2</td><td>1.155</td><td>1.148</td><td>1.150</td></tr><tr><td>AgentCompany</td><td>1.248</td><td>1.249</td><td>1.247</td></tr><tr><td>HLE</td><td>1.275</td><td>1.278</td><td>1.275</td></tr><tr><td>SWE</td><td>1.216</td><td>1.218</td><td>1.216</td></tr></table>

To evaluate whether MSA remains effective after long-context scaling, we conduct an additional extension experiment on the MSA-CPT model. Starting from the sparse continued-pretraining checkpoint, we run approximately 140B tokens of long-context training and then evaluate on HELMET and RULER. The results are reported in Table 3. After the extension stage, MSA-CPT remains close to the Full-Attention baseline. Since each query and GQA group still attends to only $kB_{k} = 16 \times 128 = 2{,}048$ key-value tokens, these results indicate that MSA can preserve long-context capability under a highly tight attention budget.

Additional ablations supporting these design choices are provided in the appendix. In particular, Section B studies the training recipe for the Index Branch, including gradient sources, KL-gradient detachment, warmup, and the comparison with a sliding-window sparse baseline. Section C further examines architectural choices such as block size, forced sink, local selection, and the Index Branch value head. These ablations provide the empirical basis for the final MSA design used in the main experiments.

Table 3 | Long-context extension results for MSA-CPT on HELMET and RULER. $\Delta$ reports the difference between MSA-CPT and the Full-Attention baseline. The "Overall" score is averaged across the fine-grained subtasks. Higher is better for all metrics.

<table><tr><td>Benchmark</td><td>Subset</td><td>Full</td><td>MSA-CPT</td><td> $\Delta$ </td></tr><tr><td rowspan="3">HELMET-128K</td><td>Overall</td><td>46.53</td><td>45.93</td><td>-0.60</td></tr><tr><td>ICL</td><td>70.40</td><td>72.80</td><td>+2.40</td></tr><tr><td>Rerank/RAG</td><td>34.60</td><td>32.50</td><td>-2.10</td></tr><tr><td rowspan="5">RULER-128K</td><td>Overall</td><td>72.00</td><td>72.12</td><td>+0.12</td></tr><tr><td>CWE/FWE</td><td>46.35</td><td>45.00</td><td>-1.35</td></tr><tr><td>MK/MQ/MV</td><td>96.63</td><td>98.87</td><td>+2.24</td></tr><tr><td>QA1/QA2</td><td>47.80</td><td>46.80</td><td>-1.00</td></tr><tr><td>VT</td><td>97.80</td><td>96.80</td><td>-1.00</td></tr></table>

### 5.4 Efficiency

We instantiate the complexity analysis in Section 3.3 on our experimental model configuration and report both theoretical attention-FLOPs reduction and measured runtime speedup. Dense GQA and MSA use the same query head count, key-value head count, head dimension, and context length; the only difference is that dense GQA attends to the full context, whereas MSA performs index selection followed by sparse attention over a fixed KV budget. In our setting, MSA uses $B_{k} = 128$ and k = 16, corresponding to a selected budget of $kB_{k} = 2{,}048$ tokens per query.

As shown in Figure 4, MSA reduces per-token attention FLOPs substantially relative to GQA in our setting, with the reduction increasing at longer contexts. At 1M tokens, the FLOPs reduction reaches 28.4× under the same head configuration. The measured runtime speedup follows the same scaling trend but is not expected to match the FLOPs reduction exactly. Sparse attention introduces index construction, top-k selection, reverse-index materialization, query gathering, and load-balancing overheads, and its memory access pattern is less regular than dense attention. Therefore, the runtime speedup is smaller than the theoretical FLOPs reduction, but it increases with context length as the dense baseline continues to scale with the full sequence while MSA keeps the main attention budget fixed.

![](images/7023ed297bc8f84e66c171abe41e389d0c23ad9eec838f325891211766d3a9a6.webp)

![](images/73c703c6f254bcc8809f002daaa51ab95cdd810723b47bbd45c720ba6a71b819.webp)

![](images/89d2b3367dbd715843e96c1dfec552036f09953efec7b676cc38709aa9021234.webp)  
Figure 4 | Efficiency comparison between GQA and MSA under the shared experimental model configuration. The left subfigure reports the theoretical per-token attention-FLOPs. The middle and right subfigures report the measured implementation speedups for prefill and decode, respectively. All tests are conducted with 64 query heads, 4 key-value heads, and a head dimension of 128. MSA uses $B_{k} = 128$ and k = 16, corresponding to a selected budget of 2,048 tokens per query.

## 6 Related Works

Long-context efficiency has motivated a large body of work on efficient attention, which can be broadly grouped into two directions: replacing dense softmax attention with cheaper linear or recurrent alternatives, and retaining softmax attention while restricting its receptive field. Linear attention (Choromanski et al., 2021; Katharopoulos et al., 2020) replaces the softmax kernel with a linear-complexity surrogate, while state-space models such as Mamba (Gu and Dao, 2023) replace attention with a selective recurrence over hidden states. Hybrid stacks (MiniMax, 2025a,b) interleave linear blocks with full-attention blocks, reducing the number of quadratic layers while preserving part of the exact-softmax capacity. Fixed-pattern attention keeps softmax attention but imposes a predefined support, including local windows, global tokens (Beltagy et al., 2020; Zaheer et al., 2020), and attention sinks with a sliding window (Xiao et al., 2024b). These approaches reduce long-context cost either by replacing dense attention in part or in full, or by using a content-agnostic attention pattern.

Beyond fixed sparse patterns, adaptive sparse attention makes the attended support depend on the input. Existing methods differ mainly in when this support is constructed and whether the selector is trained as part of the model. Inference-time sparsification operates on a pretrained Full-Attention backbone and constructs sparse supports only during serving. H2O (Zhang et al., 2023) and SnapKV (Li et al., 2024) prune the KV cache during decoding using accumulated attention statistics, Quest (Tang et al., 2024) performs page-level importance estimation per query, MInference (Jiang et al., 2024) and FlexPrefill (Lai et al., 2025) dispatch per-head sparse kernels at prefill, and InfLLM (Xiao et al., 2024a) maintains attention sinks, a local context window, and retrievable chunks. These methods inherit the training cost of Full Attention and leave at least one inference phase near Full-Attention speed. Natively trained sparse-attention designs train the indexer during pretraining and form the closest prior work to MSA. NSA (Yuan et al., 2025) targets MQA/MHA backbones with three parallel branches: compressed attention for coarse global context, selected attention over fine-grained blocks, and a sliding window for local context. InfLLM-V2 (Zhao et al., 2025a) achieves zero-shot dense-to-sparse switching by unifying parameter-free block selection with a local sliding window. MoBA (Lu et al., 2025) also operates on GQA but uses very large KV blocks scored by block-averaged keys, and trains its indexer only through the language-modeling gradient. DSA (DeepSeek-AI et al., 2025) sits on top of MLA in its MQA mode: a multi-head ReLU-based lightning indexer scores tokens individually, all query heads share a single Top-k index, and selection is token-level. MSA differs from this neighborhood along two axes that are taken up together: per-GQA-group Top-k sharing combined with block-level selection, which gives multi-group block-granular retrieval while keeping KV reads contiguous.

Efficient kernels are essential for sparse attention to translate theoretical FLOP reduction into wall-clock speedups. FlashAttention (Dao et al., 2022) and FlashAttention-2 (Dao, 2024) introduced IO-aware tiled softmax attention, and FlashDecoding (Dao et al., 2023) extended this to memory-bound decoding. Open-source block-sparse kernels such as Flash-Sparse-Attention (Yan et al., 2025) and FlashMoBA (Xiao et al., 2025) have made block-sparse variants of this recurrence available. MSA's kernel, described in section 4, reuses the FlashAttention algorithmic skeleton with a loop ordering tuned to the GQA-native, block-granular access pattern MSA produces.

## 7 Conclusion

We introduced MSA, a sparse-attention mechanism co-designed with Grouped-Query Attention. The architecture attaches a lightweight Index Branch to a standard GQA layer: each GQA group independently selects a small set of key-value blocks through a block-level dot-product indexer, and the Main Branch performs softmax attention restricted to the selected blocks. The Index Branch is a pure selector and is trained by a KL alignment loss against the Main Branch under a two-stage warmup schedule and a stop-gradient on the index input that confines the auxiliary loss to the index projections. At the 109B-MoE scale, MSA preserves the capability of a GQA Full-Attention baseline across most pretraining and agentic benchmarks while reducing per-token attention compute by 28.4× at 1M context, the regime in which long-context inference becomes the binding deployment constraint.

Outlook. MSA's core decisions—per-GQA-group independent selection, block-level granularity, and an indexer trained with a KL alignment objective—compose with the GQA backbone shared by most current open-source frontier models, so the recipe should transfer with little modification. Two directions are natural next steps: closing the residual long-context retrieval gap, either through longer sparse training, a larger selection budget at inference time, or a richer indexer scoring function; and extending the same selector-only design to settings beyond pretraining, including reinforcement-learning post-training and agentic deployment, where long-context cost is the dominant operational constraint.

## References

Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. GQA: Training generalized multi-query transformer models from multi-head checkpoints. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2023.

Anthropic. Claude Opus 4.6 and Sonnet 4.6 model card. https://www.anthropic.com/news/claude-4-6, 2025.

Victor Barres, Honghua Dong, Soham Ray, Xujie Si, and Karthik Narasimhan. $\tau^{2}$-bench: Evaluating conversational agents in a dual-control environment. arXiv preprint arXiv:2506.07982, 2025.

Iz Beltagy, Matthew E. Peters, and Arman Cohan. Longformer: The long-document transformer. arXiv preprint arXiv:2004.05150, 2020.

Mu Cai, Reuben Tan, Jianrui Zhang, Bocheng Zou, Kai Zhang, Feng Yao, Fangrui Zhu, Jing Gu, Yiwu Zhong, Yuzhang Shang, Yao Dou, Jaden Park, Jianfeng Gao, Yong Jae Lee, and Jianwei Yang. Temporalbench: Benchmarking fine-grained temporal understanding for multimodal video models, 2024. URL https://arxiv.org/abs/2410.10818.

Federico Cassano, John Gouwar, Daniel Nguyen, Sydney Nguyen, Luna Phipps-Costin, Donald Pinckney, Ming-Ho Yee, Yangtian Zi, Carolyn Jane Anderson, Molly Q. Feldman, Arjun Guha, Michael Greenberg, and Abhinav Jangda. MultiPL-E: A scalable and polyglot approach to benchmarking neural code generation. IEEE Transactions on Software Engineering, 49(7):3675–3691, 2023.

Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish,

Ilya Sutskever, and Wojciech Zaremba. Evaluating large language models trained on code, 2021. URL https://arxiv.org/abs/2107.03374.

Krzysztof Choromanski, Valerii Likhosherstov, David Dohan, Xingyou Song, Andreea Gane, Tamás Sarlós, Peter Hawkins, Jared Davis, Afroz Mohiuddin, Lukasz Kaiser, David Belanger, Lucy Colwell, and Adrian Weller. Rethinking attention with performers. In International Conference on Learning Representations (ICLR), 2021.

Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the ai2 reasoning challenge, 2018. URL https://arxiv.org/abs/1803.05457.

Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems, 2021. URL https://arxiv.org/abs/2110.14168.

Tri Dao. FlashAttention-2: Faster attention with better parallelism and work partitioning. In International Conference on Learning Representations (ICLR), 2024.

Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. In Advances in Neural Information Processing Systems, 2022.

Tri Dao, Daniel Haziza, Francisco Massa, and Grigory Sizov. Flash-decoding for long-context inference, 2023. https://crfm.stanford.edu/2023/10/12/flashdecoding.html.

DeepSeek-AI. DeepSeek-V4: Towards highly efficient million-token context intelligence, 2026. Technical report (preview).

DeepSeek-AI, Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue, Bingxuan Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, Chen Dong, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenhao Xu, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Erhang Li, Fangqi Zhou, Fangyun Lin, Fucong Dai, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Hanwei Xu, Hao Li, Haofen Liang, Haoran Wei, Haowei Zhang, Haowen Luo, Haozhe Ji, Honghui Ding, Hongxuan Tang, Huanqi Cao, Huazuo Gao, Hui Qu, Hui Zeng, Jialiang Huang, Jiashi Li, Jiaxin Xu, Jiewen Hu, Jingchang Chen, Jingting Xiang, Jingyang Yuan, Jingyuan Cheng, Jinhua Zhu, Jun Ran, Junguang Jiang, Junjie Qiu, Junlong Li, Junxiao Song, Kai Dong, Kaige Gao, Kang Guan, Kexin Huang, Kexing Zhou, Kezhao Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Wang, Liang Zhao, Liangsheng Yin, Lihua Guo, Lingxiao Luo, Linwang Ma, Litong Wang, Liyue Zhang, M. S. Di, M. Y Xu, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingxu Zhou, Panpan Huang, Peixin Cong, Peiyi Wang, Qiancheng Wang, Qihao Zhu, Qingyang Li, Qinyu Chen, Qiushi Du, Ruiling Xu, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runqiu Yin, Runxin Xu, Ruomeng Shen, Ruoyu Zhang, S. H. Liu, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaofei Cai, Shaoyuan Chen, Shengding Hu, Shengyu Liu, Shiqiang Hu, Shirong Ma, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, Songyang Zhou, Tao Ni, Tao Yun, Tian Pei, Tian Ye, Tianyuan Yue, Wangding Zeng, Wen Liu, Wenfeng Liang, Wenjie Pang, Wenjing Luo, Wenjun Gao, Wentao Zhang, Xi Gao, Xiangwen Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaokang Zhang, Xiaotao Nie, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingkai Yu, Xingyou Li, Xinyu Yang, Xinyuan Li, Xu Chen, Xuecheng Su, Xuehai Pan, Xuheng Lin, Xuwei Fu, Y. Q. Wang, Yang Zhang, Yanhong Xu, Yanru Ma, Yao Li, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Qian, Yi Yu, Yichao Zhang, Yifan Ding, Yifan Shi, Yiliang Xiong, Ying He, Ying Zhou, Yinmin Zhong, Yishi Piao, Yisong Wang, Yixiao Chen, Yixuan

Tan, Yixuan Wei, Yiyang Ma, Yiyuan Liu, Yonglun Yang, Yongqiang Guo, Yongtong Wu, Yu Wu, Yuan Cheng, Yuan Ou, Yuanfan Xu, Yuduan Wang, Yue Gong, Yuhan Wu, Yuheng Zou, Yukun Li, Yunfan Xiong, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Z. F. Wu, Z. Z. Ren, Zehua Zhao, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhixian Huang, Zhiyu Wu, Zhuoshu Li, Zhuping Zhang, Zian Xu, Zihao Wang, Zihui Gu, Zijia Zhu, Zilin Li, Zipeng Zhang, Ziwei Xie, Ziyi Gao, Zizheng Pan, Zongqing Yao, Bei Feng, Hui Li, J. L. Cai, Jiaqi Ni, Lei Xu, Meng Li, Ning Tian, R. J. Chen, R. L. Jin, S. S. Li, Shuang Zhou, Tianyu Sun, X. Q. Li, Xiangyue Jin, Xiaojin Shen, Xiaosha Chen, Xinnan Song, Xinyi Zhou, Y. X. Zhu, Yanping Huang, Yaohui Li, Yi Zheng, Yuchen Zhu, Yunxian Ma, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, Dongjie Ji, Jian Liang, Jianzhong Guo, Jin Chen, Leyi Xia, Miaojun Wang, Mingming Li, Peng Zhang, Ruyi Chen, Shangmian Sun, Shaoqing Wu, Shengfeng Ye, T. Wang, W. L. Xiao, Wei An, Xianzu Wang, Xiaowen Sun, Xiaoxiang Wang, Ying Tang, Yukun Zha, Zekai Zhang, Zhe Ju, Zhen Zhang, and Zihua Qu. Deepseek-v3.2: Pushing the frontier of open large language models, 2025. URL https://arxiv.org/abs/2512.02556.

Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-MME: The first-ever comprehensive evaluation benchmark of multi-modal LLMs in video analysis. arXiv preprint arXiv:2405.21075, 2024.

Ling Fu, Zhebin Kuang, Jiajun Song, Mingxin Huang, Biao Yang, Yuzhe Li, Linghao Zhu, Qidi Luo, Xinyu Wang, Hao Lu, Zhang Li, Guozhi Tang, Bin Shan, Chunhui Lin, Qi Liu, Binghong Wu, Hao Feng, Hao Liu, Can Huang, Jingqun Tang, Wei Chen, Lianwen Jin, Yuliang Liu, and Xiang Bai. Ocrbench v2: An improved benchmark for evaluating large multimodal models on visual text localization and reasoning, 2025. URL https://arxiv.org/abs/2501.00321.

Google DeepMind. Gemini 3.1 pro. https://deepmind.google/technologies/gemini/, 2025.

Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. arXiv preprint arXiv:2312.00752, 2023.

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In International Conference on Learning Representations, 2021. URL https://openreview.net/forum?id=d7KBjmI3GmQ.

Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, and Boris Ginsburg. RULER: What's the real context size of your long-context language models? In First Conference on Language Modeling, 2024. URL https://openreview.net/forum?id=kIoBbc76Sy.

Huiqiang Jiang, Yucheng Li, Chengruidong Zhang, Qianhui Wu, Xufang Luo, Surin Ahn, Zhenhua Han, Amir H. Abdi, Dongsheng Li, Chin-Yew Lin, Yuqing Yang, and Lili Qiu. MInference 1.0: Accelerating pre-filling for long-context LLMs via dynamic sparse attention. In Advances in Neural Information Processing Systems, 2024.

Carlos E. Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik R. Narasimhan. SWE-bench: Can language models resolve real-world GitHub issues? In International Conference on Learning Representations (ICLR), 2024.

Mandar Joshi, Eunsol Choi, Daniel Weld, and Luke Zettlemoyer. TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension. In Regina Barzilay and Min-Yen Kan, editors, Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume

1: Long Papers), pages 1601–1611, Vancouver, Canada, July 2017. Association for Computational Linguistics. doi: 10.18653/v1/P17-1147. URL https://aclanthology.org/P17-1147/.

Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. Transformers are RNNs: Fast autoregressive transformers with linear attention. In International Conference on Machine Learning (ICML), 2020.

Aniruddha Kembhavi, Michael Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images. In European Conference on Computer Vision (ECCV), 2016.

Xunhao Lai, Jianqiao Lu, Yao Luo, Yiyuan Ma, and Xun Zhou. Flexprefill: A context-aware sparse attention mechanism for efficient long-sequence inference. In The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025. OpenReview.net, 2025. URL https://openreview.net/forum?id=OfjIlbelrT.

Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, and Deming Chen. SnapKV: LLM knows what you are looking for before generation. In Advances in Neural Information Processing Systems, 2024.

Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and LINGMING ZHANG. Is your code generated by chatgpt really correct? rigorous evaluation of large language models for code generation. In A. Oh, T. Naumann, A. Globerson, K. Saenko, M. Hardt, and S. Levine, editors, Advances in Neural Information Processing Systems, volume 36, pages 21558–21572. Curran Associates, Inc., 2023. URL https://proceedings.neurips.cc/paper\_files/paper/2023/file/43e9d647ccd3e4b7b5baab53f0368686-Paper-Conference.pdf.

Junpeng Liu, Yifan Song, Bill Yuchen Lin, Wai Lam, Graham Neubig, Yuanzhi Li, and Xiang Yue. Visualwebbench: How far have multimodal LLMs evolved in web page understanding and grounding? In First Conference on Language Modeling, 2024. URL https://openreview.net/forum?id=egVSgtJJAx.

Enzhe Lu, Zhejun Jiang, Jingyuan Liu, Yulun Du, Tao Jiang, Chao Hong, Shaowei Liu, Weiran He, Enming Yuan, Yuzhi Wang, Zhiqi Huang, Huan Yuan, Suting Xu, Xinran Xu, Guokun Lai, Yanru Chen, Huabin Zheng, Junjie Yan, Jianlin Su, Yuxin Wu, Neo Y. Zhang, Zhilin Yang, Xinyu Zhou, Mingxing Zhang, and Jiezhong Qiu. Moba: Mixture of block attention for long-context llms, 2025. URL https://arxiv.org/abs/2502.13189.

Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. In The Twelfth International Conference on Learning Representations, 2024. URL https://openreview.net/forum?id=KUNzEQMWU7.

Karttikeya Mangalam, Raiymbek Akshulakov, and Jitendra Malik. EgoSchema: A diagnostic benchmark for very long-form video language understanding. In Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track, 2023.

Ahmed Masry, Do Xuan Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. ChartQA: A benchmark for question answering about charts with visual and logical reasoning. In Smaranda Muresan, Preslav Nakov, and Aline Villavicencio, editors, Findings of the Association for Computational Linguistics: ACL 2022, pages 2263–2279, Dublin, Ireland, May 2022. Association for Computational Linguistics. doi: 10.18653/v1/2022.findings-acl.177. URL https://aclanthology.org/2022.findings-acl.177/.

MiMo, Bangjun Xiao, Bingquan Xia, Bo Yang, Bofei Gao, Bowen Shen, Chen Zhang, Chenhong He, Chiheng Lou, Fuli Luo, Gang Wang, Gang Xie, Hailin Zhang, Hanglong Lv, Hanyu Li, Heyu Chen, Hongshen Xu, Houbin Zhang, Huaqiu Liu, Jiangshan Duo, Jianyu Wei, Jiebao Xiao, Jinhao Dong, Jun Shi, Junhao Hu, Kainan Bao, Kang Zhou, Lei Li, Liang Zhao, Linghao Zhang, Peidian Li, Qianli Chen, Shaohui Liu, Shihua Yu, Shijie Cao, Shimao Chen, Shouqiu Yu, Shuo Liu, Tianling Zhou, Weijiang Su, Weikun Wang, Wenhan Ma, Xiangwei Deng, Bohan Mao, Bowen Ye, Can Cai, Chenghua Wang, Chengxuan Zhu, Chong Ma, Chun Chen, Chunan Li, Dawei Zhu, Deshan Xiao, Dong Zhang, Duo Zhang, Fangyue Liu, Feiyu Yang, Fengyuan Shi, Guoan Wang, Hao Tian, Hao Wu, Heng Qu, Hongfei Yi, Hongxu An, Hongyi Guan, Xing Zhang, Yifan Song, Yihan Yan, Yihao Zhao, Yingchun Lai, Yizhao Gao, Yu Cheng, Yuanyuan Tian, Yudong Wang, Zhen Tang, Zhengju Tang, Zhengtao Wen, Zhichao Song, Zhixian Zheng, Zihan Jiang, Jian Wen, Jiarui Sun, Jiawei Li, Jinlong Xue, Jun Xia, Kai Fang, Menghang Zhu, Nuo Chen, Qian Tu, Qihao Zhang, Qiying Wang, Rang Li, Rui Ma, Shaolei Zhang, Shengfan Wang, Shicheng Li, Shuhao Gu, Shuhuai Ren, Sirui Deng, Tao Guo, Tianyang Lu, Weiji Zhuang, Weikang Zhang, Weimin Xiong, Wenshan Huang, Wenyu Yang, Xin Zhang, Xing Yong, Xu Wang, Xueyang Xie, Yilin Jiang, Yixin Yang, Yongzhe He, Yu Tu, Yuanliang Dong, Yuchen Liu, Yue Ma, Yue Yu, Yuxing Xiang, Zhaojun Huang, Zhenru Lin, Zhipeng Xu, Zhiyang Chen, Zhonghua Deng, Zihan Zhang, and Zihao Yue. Mimo-v2-flash technical report, 2026. URL https://arxiv.org/abs/2601.02780.

MiniMax. MiniMax-01: Scaling foundation models with lightning attention. arXiv preprint arXiv:2501.08313, 2025a.

MiniMax. MiniMax-M1: Scaling test-time compute efficiently with lightning attention. arXiv preprint arXiv:2506.13585, 2025b.

Moonshot AI. Kimi K2.6: Open agentic foundation model. https://moonshotai.github.io/Kimi-K2/, 2026.

OpenAI. Introducing GPT-5. https://openai.com/gpt-5/, 2025.

OpenAI, :, Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, Andy Applebaum, Edwin Arbus, Rahul K. Arora, Yu Bai, Bowen Baker, Haiming Bao, Boaz Barak, Ally Bennett, Tyler Bertao, Nivedita Brett, Eugene Brevdo, Greg Brockman, Sebastien Bubeck, Che Chang, Kai Chen, Mark Chen, Enoch Cheung, Aidan Clark, Dan Cook, Marat Dukhan, Casey Dvorak, Kevin Fives, Vlad Fomenko, Timur Garipov, Kristian Georgiev, Mia Glaese, Tarun Gogineni, Adam Goucher, Lukas Gross, Katia Gil Guzman, John Hallman, Jackie Hehir, Johannes Heidecke, Alec Helyar, Haitang Hu, Romain Huet, Jacob Huh, Saachi Jain, Zach Johnson, Chris Koch, Irina Kofman, Dominik Kundel, Jason Kwon, Volodymyr Kyrylov, Elaine Ya Le, Guillaume Leclerc, James Park Lennon, Scott Lessans, Mario Lezcano-Casado, Yuanzhi Li, Zhuohan Li, Ji Lin, Jordan Liss, Lily, Liu, Jiancheng Liu, Kevin Lu, Chris Lu, Zoran Martinovic, Lindsay McCallum, Josh McGrath, Scott McKinney, Aidan McLaughlin, Song Mei, Steve Mostovoy, Tong Mu, Gideon Myles, Alexander Neitz, Alex Nichol, Jakub Pachocki, Alex Paino, Dana Palmie, Ashley Pantuliano, Giambattista Parascandolo, Jongsoo Park, Leher Pathak, Carolina Paz, Ludovic Peran, Dmitry Pimenov, Michelle Pokrass, Elizabeth Proehl, Huida Qiu, Gaby Raila, Filippo Raso, Hongyu Ren, Kimmy Richardson, David Robinson, Bob Rotsted, Hadi Salman, Suvansh Sanjeev, Max Schwarzer, D. Sculley, Harshit Sikchi, Kendal Simon, Karan Singhal, Yang Song, Dane Stuckey, Zhiqing Sun, Philippe Tillet, Sam Toizer, Foivos Tsimpourlas, Nikhil Vyas, Eric Wallace, Xin Wang, Miles Wang, Olivia Watkins, Kevin Weil, Amy Wendling, Kevin Whinnery, Cedric Whitney, Hannah Wong, Lin Yang, Yu Yang, Michihiro Yasunaga, Kristen Ying, Wojciech Zaremba, Wenting Zhan, Cyril Zhang, Brian Zhang, Eddie Zhang, and Shengjia Zhao. gpt-oss-120b & gpt-oss-20b model card, 2025. URL https://arxiv.org/abs/2508.10925.

Long Phan, Alice Gatti, Ziwen Han, Nathaniel Li, Josephina Hu, Hugh Zhang, et al. Humanity's last exam. arXiv preprint arXiv:2501.14249, 2025.

Qwen. Qwen3.5: Accelerating productivity with native multimodal agents, February 2026. URL https://qwen.ai/blog?id=qwen3.5.

David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. GPQA: A graduate-level google-proof Q&A benchmark. arXiv preprint arXiv:2311.12022, 2023.

Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. Winogrande: An adversarial winograd schema challenge at scale. Proceedings of the AAAI Conference on Artificial Intelligence, 34(05):8732–8740, April 2020. ISSN 2159-5399. doi: 10.1609/aaai.v34i05.6399. URL http://dx.doi.org/10.1609/aaai.v34i05.6399.

Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das, and Jason Wei. Language models are multilingual chain-of-thought reasoners, 2022. URL https://arxiv.org/abs/2210.03057.

Haoxiang Sun, Yingqian Chen, Xueyang Wen, Bingchen Hu, Tianyi Shi, Tianyi Wang, Junyi Wu, Wayne Xin Zhou, and Ji-Rong Wen. Challenging the boundaries of reasoning: An olympiad-level math benchmark for large language models. arXiv preprint arXiv:2503.21380, 2025.

Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V. Le, Ed H. Chi, Denny Zhou, and Jason Wei. Challenging big-bench tasks and whether chain-of-thought can solve them, 2022. URL https://arxiv.org/abs/2210.09261.

Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, and Song Han. Quest: Query-aware sparsity for efficient long-context LLM inference. In International Conference on Machine Learning (ICML), 2024.

Kimi Team, Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, Songlin Yang, Zhiyuan Li, Wentao Li, Enzhe Lu, Weizhou Liu, Yanru Chen, Weixin Xu, Longhui Yu, Yejie Wang, Yu Fan, Longguang Zhong, Enming Yuan, Dehao Zhang, Yizhi Zhang, T. Y. Liu, Haiming Wang, Shengjun Fang, Weiran He, Shaowei Liu, Yiwei Li, Jianlin Su, Jiezhong Qiu, Bo Pang, Junjie Yan, Zhejun Jiang, Weixiao Huang, Bohong Yin, Jiacheng You, Chu Wei, Zhengtao Wang, Chao Hong, Yutian Chen, Guanduo Chen, Yucheng Wang, Huabin Zheng, Feng Wang, Yibo Liu, Mengnan Dong, Zheng Zhang, Siyuan Pan, Wenhao Wu, Yuhao Wu, Longyu Guan, Jiawen Tao, Guohong Fu, Xinran Xu, Yuzhi Wang, Guokun Lai, Yuxin Wu, Xinyu Zhou, Zhilin Yang, and Yulun Du. Kimi linear: An expressive, efficient attention architecture, 2025a. URL https://arxiv.org/abs/2510.26692.

MiniCPM Team, Chaojun Xiao, Yuxuan Li, Xu Han, Yuzhuo Bai, Jie Cai, Haotian Chen, Wentong Chen, Xin Cong, Ganqu Cui, Ning Ding, Shengda Fan, Yewei Fang, Zixuan Fu, Wenyu Guan, Yitong Guan, Junshao Guo, Yufeng Han, Bingxiang He, Yuxiang Huang, Baoxi Ji, Cunliang Kong, Qiuzuo Li, Siyuan Li, Wenhao Li, Xin Li, Yanghao Li, Yishan Li, Zhen Li, Dan Liu, Biyuan Lin, Yankai Lin, Xiang Long, Quanyu Lu, Yaxi Lu, Peiyan Luo, Hongya Lyu, Litu Ou, Yinxu Pan, Lushi Pu, Zekai Qu, Qundong Shi, Zijun Song, Jiayuan Su, Zhou Su, Ao Sun, Xianghui Sun, Peijun Tang, Fangzheng Wang, Feng Wang, Shuo Wang, Yudong Wang, Zheng Wang, Yesai Wu, Zhenyu Xiao, Jie Xie, Zihao Xie, Xiaoyue Xu, Yukun Yan, Jiarui Yuan, Jinqian Zhang, Kaihuo Zhang, Lei Zhang, Linyue Zhang, Xueren Zhang, Yudi Zhang, Hengyu Zhao, Weilin Zhao, Weilun Zhao, Yuanqian Zhao, Zhi Zheng, Chuyue Zhou, Ge Zhou, Jie Zhou, Wei Zhou, Yanghao Zhou, Zihan Zhou, Zixuan Zhou, Zhiyuan

Liu, Guoyang Zeng, Chao Jia, Dahai Li, and Maosong Sun. Minicpm4: Ultra-efficient llms on end devices, 2025b. URL https://arxiv.org/abs/2506.07900.

Shengbang Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Manoj Middepogu, Sai Charitha Akula, Jihan Yang, Shusheng Yang, Adithya Iyer, Xichen Pan, Austin Wang, Rob Fergus, Yann LeCun, and Saining Xie. Cambrian-1: A fully open, vision-centric exploration of multimodal llms. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, editors, Advances in Neural Information Processing Systems, volume 37, pages 87310–87356. Curran Associates, Inc., 2024. doi:10.52202/079017-2771. URL https://proceedings.neurips.cc/paper\_files/paper/2024/file/9ee3a664ccfeabc0da16ac6f1f1cfe59-Paper-Conference.pdf.

Lei Wang, Yu Cheng, Yining Shi, Zhengju Tang, Zhiwen Mo, Wenhao Xie, Lingxiao Ma, Yuqing Xia, Jilong Xue, Fan Yang, and Zhi Yang. Tilelang: A composable tiled programming model for ai systems, 2025. URL https://arxiv.org/abs/2504.17577.

Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, editors, Advances in Neural Information Processing Systems, volume 37, pages 95266–95290. Curran Associates, Inc., 2024a. doi: 10.52202/079017-3018. URL https://proceedings.neurips.cc/paper\_files/paper/2024/file/ad236edc564f3e3156e1b2feafb99a24-Paper-Datasets\_and\_Benchmarks\_Track.pdf.

Zirui Wang, Mengzhou Xia, Luxi He, Howard Chen, Yitao Liu, Richard Zhu, Kaiqu Liang, Xindi Wu, Haotian Liu, Sadhika Malladi, Alexis Chevalier, Sanjeev Arora, and Danqi Chen. CharXiv: Charting gaps in realistic chart understanding in multimodal LLMs. In Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track, 2024b.

Haoning Wu, Dongxu Li, Bei Chen, and Junnan Li. Longvideobench: A benchmark for long-context interleaved video-language understanding. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, editors, Advances in Neural Information Processing Systems, volume 37, pages 28828–28857. Curran Associates, Inc., 2024. doi: 10.52202/079017-0907. URL https://proceedings.neurips.cc/paper\_files/paper/2024/file/329ad516cf7a6ac306f29882e9c77558-Paper-Datasets\_and\_Benchmarks\_Track.pdf.

Chaojun Xiao, Pengle Zhang, Xu Han, Guangxuan Xiao, Yankai Lin, Zhengyan Zhang, Zhiyuan Liu, Song Han, and Maosong Sun. InfLLM: Training-free long-context extrapolation for LLMs with an efficient context memory. arXiv preprint arXiv:2402.04617, 2024a.

Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. Efficient streaming language models with attention sinks. In International Conference on Learning Representations (ICLR), 2024b.

Guangxuan Xiao, Junxian Guo, Kasra Mazaheri, and Song Han. Optimizing mixture of block attention. arXiv preprint arXiv:2511.11571, 2025.

Frank F. Xu, Yufan Song, Boxuan Li, Yuxuan Tang, Kritanjali Jain, Mengxue Bao, Zora Z. Wang, Xuhui Zhou, Zhitong Guo, Murong Cao, et al. TheAgentCompany: Benchmarking LLM agents on consequential real world tasks. arXiv preprint arXiv:2412.14161, 2024.

Ran Yan, Youhe Jiang, and Binhang Yuan. Flash sparse attention: More efficient natively trainable sparse attention. arXiv preprint arXiv:2508.18224, 2025.

Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving mamba2 with delta rule, 2025. URL https://arxiv.org/abs/2412.06464.

Howard Yen, Tianyu Gao, Minmin Hou, Ke Ding, Daniel Fleischer, Peter Izsak, Moshe Wasserblat, and Danqi Chen. HELMET: How to evaluate long-context models effectively and thoroughly. In The Thirteenth International Conference on Learning Representations, 2025. URL https://openreview.net/forum?id=293V3bJbmE.

Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, Zhenda Xie, Y. X. Wei, Lean Wang, Zhiping Xiao, Yuqing Wang, Chong Ruan, Ming Zhang, Wenfeng Liang, and Wangding Zeng. Native sparse attention: Hardware-aligned and natively trainable sparse attention. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL), 2025. arXiv:2502.11089.

Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, Cong Wei, Botao Yu, Ruibin Yuan, Renliang Sun, Ming Yin, Boyuan Zheng, Zhenzhu Yang, Yibo Liu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen. MMMU: A massive multi-discipline multimodal understanding and reasoning benchmark for expert AGI. In IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024.

Manzil Zaheer, Guru Guruganesh, Avinava Dubey, Joshua Ainslie, Chris Alberti, Santiago Ontañón, Philip Pham, Anirudh Ravula, Qifan Wang, Li Yang, and Amr Ahmed. Big bird: Transformers for longer sequences. In Advances in Neural Information Processing Systems, 2020.

Zhenyu Zhang, Ying Sheng, Tianyi Zhou, Tianlong Chen, Lianmin Zheng, Ruisi Cai, Zhao Song, Yuandong Tian, Christopher Ré, Clark Barrett, Zhangyang Wang, and Beidi Chen. H2O: Heavy-hitter oracle for efficient generative inference of large language models. In Advances in Neural Information Processing Systems, 2023.

Weilin Zhao, Zihan Zhou, Zhou Su, Chaojun Xiao, Yuxuan Li, Yanghao Li, Yudi Zhang, Weilun Zhao, Zhen Li, Yuxiang Huang, Ao Sun, Xu Han, and Zhiyuan Liu. Infllm-v2: Dense-sparse switchable attention for seamless short-to-long adaptation. CoRR, abs/2509.24663, 2025a. doi:10.48550/ARXIV.2509.24663. URL https://doi.org/10.48550/arXiv.2509.24663.

Yilun Zhao, Lujing Xie, Haowei Zhang, Guo Gan, Yitao Long, Zhiyuan Hu, Tongyan Hu, Weiyuan Chen, Chuhan Li, Junyang Song, et al. MMVU: Measuring expert-level multi-discipline video understanding. arXiv preprint arXiv:2501.12380, 2025b.

Zhipu AI. GLM-5.1: Open foundation models from Zhipu AI. https://github.com/THUDM/GLM-5, 2026.

Junjie Zhou, Yan Shu, Bo Zhao, Boya Wu, Zhengyang Liang, Shitao Xiao, Minghao Qin, Xi Yang, Yongping Xiong, Bo Zhang, Tiejun Huang, and Zheng Liu. Mlvu: Benchmarking multi-task long video understanding. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 13691–13701, June 2025.

Terry Yue Zhuo, Vu Minh Chien, Jenny Chim, Han Hu, Wenhao Yu, Ratnadira Widyasari, Imam Nur Bani Yusuf, Haolan Zhan, Junda He, Indraneil Paul, Simon Brunner, Chen GONG, James Hoang, Armel Randy Zebaze, Xiaoheng Hong, Wen-Ding Li, Jean Kaddour, Ming Xu, Zhihan Zhang, Prateek Yadav, Naman Jain, Alex Gu, Zhoujun Cheng, Jiawei Liu, Qian Liu, Zijian Wang, David Lo, Binyuan Hui, Niklas Muennighoff, Daniel Fried, Xiaoning Du, Harm de Vries, and Leandro Von Werra. Bigcodebench: Benchmarking code generation with diverse function calls and complex instructions. In The Thirteenth International Conference on Learning Representations, 2025. URL https://openreview.net/forum?id=YrycTjllL0.

## A Visualization

To better understand what the learned indexer selects, we visualize the per-head Index Branch selection probability over all query-block and key-block pairs in Figure 5. We show four heads from an early layer (Layer 1) and a later layer (Layer 18), corresponding to four different GQA groups. Across layers, the learned sparse pattern recovers the main structures expected from dense attention: all heads place high probability on the local diagonal, consistently select the sink column, and reserve the remaining budget for a small number of long-range relative positions. At the same time, the non-local selections are not identical across GQA groups. Different groups attend to different long-range stripes while sharing the common local and sink patterns, suggesting that the learned indexer captures group-specific sparse attention patterns rather than collapsing to a single global selection pattern.

![](images/2606be72edcfbcc47e49f5d2cf96534c65315e869800783b9d126fa1e993298b.webp)

![](images/25023c9d6f85956cc74995c188705e41073e80cfccda04c3f459a7dcae2ed9ae.webp)

![](images/ad8bb646940386afe6eeff1a8f6f25788d3e18cd3d613498ec7587dc96f94eb1.webp)

![](images/1764cc3226bfd2a7a5cb6ab136ecfdd12185db009c9cd33167b7df0867a4147e.webp)

![](images/9b0df0acdbf89d9c327e6f269aa389d11abc95c0afdecd21af94878cd0fb4933.webp)

![](images/5fa736460aabe10da5fdd4917560637f0fbed0340597f7416a21aa61778c7317.webp)

![](images/97973c674ceadbc426594fb74db43a084c7b6a8a4cef945408fd081f38033ea3.webp)

![](images/15b323cf797fff85fa13a8e1511c1e5752fb19140313e5521c47e2b25d632c39.webp)  
(a) Layer 1, four GQA groups. Each group produces a different long-range selection pattern alongside the shared local diagonal and sink column.  
(b) Layer 18, four GQA groups. Long-range selection sharpens into a few stripes per group; the four groups pick visibly different stripes.

Figure 5 | Per-head Index Branch selection probability across query-key pairs. Each panel shows four heads from one layer, corresponding to four different GQA groups. All groups consistently select the local diagonal and the sink column (leftmost), while different groups trace different long-range stripes, revealing group-specific sparse selection patterns.

We further examine the attention sink phenomenon in MSA models. Even without explicitly forcing the indexer to select the first key-value block, we observe that the learned Index Branch naturally assigns high selection probability to the initial block across all layers and heads. Figure 6 shows results for two representative layers (Layer 4 and Layer 24), each with eight sampled heads. Across both layers, every head directs a substantial fraction of its attention mass to the first token. This confirms that attention focal points naturally emerge and are universally present across different heads and layers, even in our sparse attention mechanism.

## B Preliminary Experiments

This section presents small-scale ablation studies on a pilot model. Our goal is to identify the training-design choices that are essential for stable optimization and strong downstream performance. These results serve as the empirical basis for the final recipe described in Section 3.

![](images/d1a18312aefaf665c980d7532045f5372e9bb0bdfb118d32324950f25b93f700.webp)

![](images/f36c4edf3b20e9adf5c4fbd06e4b5103ba3fe4701ab041985b817109b97b3e1b.webp)  
Figure 6 | Mean attention score on the first token for each attention head in Layer 4 and Layer 24. All heads allocate a significant fraction of attention to the first token, confirming a pervasive attention sink effect across heads and layers.

### B.1 Setup

All ablations in this section use a 10B-parameter pilot Transformer with the same architecture family as the main paper MSA model but with 16 layers. The model uses a 200K-token vocabulary and hidden size $d_{model} = 2048$. Each attention module uses GQA with 32 query heads, 4 KV heads, head dimension 128, and RoPE dimension 64. The MoE contains 64 experts with top-4 expert routing and expert inner dimension 1536. The model has 10.53B total parameters and 1.47B active parameters per token. The optimizer, learning-rate schedule, and tokenizer match the full-scale configuration. Each run is trained on a subset of the same pretraining corpus used at full scale.

### B.2 Gradient Sources for the Index Branch

A central challenge in training the Index Branch is that the top-k selection in Equation 7 is non-differentiable. Under the plain sparse-attention forward pass, the selected block indices are used only as a discrete routing decision. Consequently, the index projections $W_{q}^{idx}$ and $W_{k}^{idx}$ receive no useful gradient from the language-modelling objective, and the indexer cannot learn which blocks should be selected. There are several possible ways to introduce a training signal for the indexer. We investigate two mechanisms that preserve the sparse-attention structure while providing gradients to the Index Branch.

Index Branch output. The first mechanism lets the Index Branch contribute an additional attention output. Specifically, we attach a value projection to the Index Branch and compute $O^{idx} = \operatorname{Attn}(Q^{idx}, K^{idx}, V^{idx}) \in \mathbb{R}^{N \times H_q \times d_h}$. This output is added to the layer output through a separate output projection, $O' = W_o O + W_o^{idx} O^{idx}$. This design trains the Index Branch through its contribution to next-token prediction.

KL loss. The second mechanism directly supervises the Index Branch by matching its selection distribution to the Main Branch on the selected support. We use the auxiliary loss $L_{KL}$ defined in Equation 10. This loss acts on $W_{q}^{idx}$ and $W_{k}^{idx}$, and provides an explicit training signal for the index selection.

To separate the effects of these two gradient sources, we train the model from scratch in three configurations, using sparse attention from the first step:

\- LM Loss only: the Index Branch output is added to the layer output, and the model is trained only with the language-modelling loss,

$$
\boldsymbol {O} ^ {\prime} = \boldsymbol {W} _ {o} \boldsymbol {O} + \boldsymbol {W} _ {o} ^ {\mathrm{idx}} \boldsymbol {O} _ {\mathrm{idx}}, \qquad \mathcal {L} = \mathcal {L} _ {\mathrm{LM}}.\tag{17}
$$

\- KL Loss only: the Index Branch output is discarded, and the indexer is trained only through the auxiliary KL loss,

$$
\boldsymbol {O} ^ {\prime} = \boldsymbol {W} _ {o} \boldsymbol {O}, \quad \mathcal {L} = \mathcal {L} _ {\mathrm{LM}} + \lambda \sum_ {\text {layers}} \mathcal {L} _ {\mathrm{KL}}.\tag{18}
$$

\- LM Loss + KL Loss: both mechanisms are enabled,

$$
\boldsymbol {O} ^ {\prime} = \boldsymbol {W} _ {o} \boldsymbol {O} + \boldsymbol {W} _ {o} ^ {\mathrm{idx}} \boldsymbol {O} _ {\mathrm{idx}}, \qquad \mathcal {L} = \mathcal {L} _ {\mathrm{LM}} + \lambda \sum_ {\mathrm{layers}} \mathcal {L} _ {\mathrm{KL}}.\tag{19}
$$

Figure 7 reports the per-benchmark delta of each configuration against the Full-Attention GQA baseline trained on the same data. The two single-signal configurations show complementary weaknesses. LM Loss only preserves short-context ability but performs poorly on long-context retrieval: without an objective on the top-k selection itself, the indexer receives little direct pressure to select relevant blocks. KL Loss only improves retrieval but reduces short-context ability: removing $O_{idx}$ from the layer output reduces the attention capacity available to the language model. LM Loss + KL Loss gives the best balance across the two axes and is the configuration we use for the remaining ablations in this section.

![](images/737c99b4817036fe751e7a9433aaf76ee2b782abad0788a5cf545096f46f30be.webp)  
Figure 7 | Evaluation-score deltas relative to the Full-Attention baseline for three indexer training signals in the pilot setting. Positive values indicate improvements over the baseline, and negative values indicate degradations.

Based on these results, we use the LM Loss + KL Loss configuration for the remaining ablations in this section. We later show in Section C.3 that, once the indexer warmup introduced in Section B.4 is used in the full-scale setting, the Index Branch output is no longer necessary. The final recipe, therefore, keeps the KL supervision but removes the Index Branch value head and its additive output path.

### B.3 Confining the KL Gradient to the Index Branch

The auxiliary KL loss is intended to train the Index Branch to match the Main Branch selection distribution. Under the default autograd graph, the KL gradient flows through the Index Branch query and key projections back into the hidden state, and then into the backbone through the residual stream. In this case, the KL loss becomes an additional objective on the backbone, rather than a local supervision signal for the indexer.

We observe two failure modes from this gradient routing. With larger KL coefficients, occasional KL-gradient spikes propagate into the backbone, causing gradient-norm spikes and LM-loss divergence within a few hundred steps (Figure 8). Even at stable coefficients, standard short-context benchmarks gradually regress during training (Figure 9). We attribute this regression to a self-distillation effect: the backbone can lower the KL loss by simplifying the Main Branch attention distribution, rather than by improving the Index Branch.

We address both failure modes by stopping the KL gradient at the Index Branch input (Section 3.2). Thus, each layer's KL loss becomes a local supervision signal for its own indexer. With this detach, the LM loss and gradient norm remain stable under the same KL coefficients that cause divergence without detach (Figure 8), and the short-context regression is removed (Figure 9). We use this detach in all subsequent runs.

![](images/bf24d3c55e1dc41ee2c13d3c855c6ba454bfe1188f5f626833d4b84a63c38844.webp)

![](images/bb05c50a323a9f968ea995dab3d7a20da78d4494bd9944f8103335e568b4b930.webp)  
Figure 8 | Training LM loss and gradient norm with and without detaching the KL gradient from the backbone. Detaching confines the auxiliary loss to the Index Branch and avoids the gradient spikes observed without detach.

![](images/617b7e8b4a2cb010769439eedfa6bda5231eac3a863f1abe2670827af4890d94.webp)

![](images/38503848da5770fe86b457db3fbca3a26f15fac2cd42e3f94d3657fe8328f835.webp)

![](images/888ecf2e1b36566171bfa7614d3cc0f083766a9339fcc1f3192c6893acf8d819.webp)

![](images/6bad14a8655b88beac48ab244200aa3570ce21f214278220c31c5e76494032d6.webp)  
Figure 9 | General benchmark scores with and without detaching the KL gradient from the backbone. Detaching the auxiliary loss reduces the general ability degeneration observed when the KL gradient updates the backbone.

### B.4 Indexer Warmup

We observe that the Main Branch attention distribution changes rapidly during the earliest stage of training. As shown in Figure 10, the attention entropy quickly drops from an initially smooth distribution to a much sharper one, before entering a slower phase of representation learning. This makes sparse selection fragile at initialization. If top-k selection is enabled from step zero, the Index Branch must track a rapidly moving target while its own selections are still nearly random. Poor early selections then route the Main Branch to uninformative tokens, which weakens both backbone learning and the KL supervision received by the indexer.

We address this issue with a short indexer warmup. During warmup, the Main Branch uses full attention, while the Index Branch is trained by the KL loss against the full-sequence Main Branch distribution. This allows the backbone to pass through the early sharpening phase without sparse routing errors, and gives the indexer a meaningful initialization before it controls token selection. After $T_{warm}$ steps, we enable top-k sparse selection and continue training with the KL loss restricted to the selected support.

Figure 11 compares pretraining runs with and without this warmup. The warmed-up run achieves better short-context performance and stronger long-context retrieval. These results indicate that a short full-attention warmup provides a better initialization for sparse training. We therefore also adopt this warmup when converting Full-Attention checkpoints to sparse attention through continued pretraining.

![](images/4e799f11504593c54bc3a953c8edca8c2fa05a85ccb99c1e4d6af7d421c0ffe0.webp)

![](images/854a27b4bfbd07e55fdddfb331d59fb353cda4005a126828d4ba81c207705bf7.webp)

![](images/ae9074a6207a6fc9e38fd48dcc8e6b66d57d8ddb4c3d4e0e873eb7ca55c143ed.webp)  
Figure 10 | Per-layer entropy of the Main Branch attention distribution during early sparse training. Entropy drops rapidly in the first few hundred steps before partially recovering and stabilizing, motivating a brief full-attention warmup for the indexer.

![](images/dc6912219cdef20384b72c9cd171a9e7b59874c67346fc5b90897560c02d0eb1.webp)

![](images/0d3cf16ac439c6f5550f59e4dfcfd6a96b27fdba8800c65ea47f76d24ea09450.webp)

![](images/0ab9c378f983066578a7474d144e22f2d7f862be778905402dd1a787f1e4c773.webp)

![](images/7d5df4a2bf32a4d41d79c4adc94de82c794daa1c7380df126b142087f90ac781.webp)

![](images/601be1f582d9eb946f46c71b5edc47815cf76576fcac23231f8c019035412a78.webp)  
Figure 11 | Evaluation results of MSA with and without index warmup. Within the reported training range, index warmup improved scores on general tasks and long-context retrieval.

### B.5 Learnable Attention Sink

The visualization in Figure 6 shows that the first token often acts as an attention sink: many heads assign a non-trivial amount of attention mass to the sequence prefix, even when the sparse selector is not explicitly forced to include it. This raises the question of whether this sink behavior should be represented by an explicit learnable mechanism, rather than being absorbed by the first real token in the sequence. We therefore tested a GPT-OSS-style learnable attention sink. Concretely, each attention head is given an additional learnable sink logit, which competes with normal key positions in the attention softmax.

Figure 12 visualizes the resulting attention patterns. The learnable sink absorbs substantial attention mass in some heads, but it does not completely remove the original first-token sink. In several heads, especially those where the learned sink receives little mass, the first token still receives substantial attention and continues to behave as an implicit sink.

![](images/8ff9c6ea3e9eec32cd9e359503223ef97c551bbd4e3367b2d405fe01e56e1b52.webp)  
Figure 12 | Attention received by the learnable sink and the first token after introducing a GPT-OSS-style sink parameter. In some heads, the learnable sink absorbs most of the sink-like attention; in others, the first token remains the dominant sink, indicating that the explicit sink does not fully eliminate first-token sink behavior.

We also compare downstream perplexity with and without the learnable sink in Figure 13. The learnable-sink variant does not yield a clear or consistent improvement over the default design. Given its additional parameters, implementation complexity, and the fact that it does not fully suppress first-token sink behavior, we do not include the learnable attention sink in the final recipe.

### B.6 Dynamic Sparse Selection vs. Sliding Window

To assess the value of dynamic selection, we compare MSA with a FLOP-matched sliding-window baseline. This baseline removes the Index Branch and uses a fixed sparse pattern: each query attends to the first key block and to a local window with the same token budget ending at the query. Therefore, the two methods have the same selection budget and differ only in whether the selected tokens are fixed by position or chosen dynamically.

![](images/4c13f01bb274b419a792887880fdd006632712ee353b2d5e6aef71a9b7f9fa6a.webp)  
Figure 13 | Perplexity comparison with and without the learnable attention sink on downstream agent-oriented evaluations. Lower perplexity is better. Adding the learnable sink does not provide a consistent advantage over the default MSA design.

Figure 14 reports perplexity on downstream agent tasks. Under the same sparse selection budget, the sliding-window model has higher perplexity than MSA across the training trajectory. Although both models benefit from additional training tokens, the fixed local-window pattern does not match the perplexity of dynamic sparse selection. This suggests that, for these agent tasks, a position-fixed sparse pattern is less suitable than content-dependent token selection.

![](images/d1d3728954f5c571fa3b27a968b303f4cab2557c6c2fd18ae81fd49ec43ab1ed.webp)  
Figure 14 | Perplexity comparison between MSA and a FLOP-matched sliding-window baseline on downstream agent-oriented evaluations. Lower Perplexity indicates better modeling performance under the same sparse selection budget.

## C Additional Ablation Study

### C.1 Block Size

The sparse attention calculation in MSA's Main Branch processes key-value pairs in units of consecutive $B_{k}$ token blocks, which affects both model performance and efficiency. Larger blocks can improve kernel efficiency but may reduce retrieval quality because of coarser selection granularity. By adjusting $B_{k}$ while keeping the total number of selected tokens constant, we investigate this trade-off. Compared to the main experiment, these runs use fewer training iterations and a subset of the evaluation suite.

As shown in Table 4, varying the block size has a limited impact on model quality in this setting. The PPL results are nearly unchanged across different $B_{k}$ values, and the RULER scores show no clear degradation when increasing the block size from 32 to 64 or 128. This suggests that MSA can use larger key-value blocks to improve kernel efficiency with limited quality loss in these ablations.

Table 4 | Perplexity and long-context retrieval scores for different key-value block sizes. Lower is better for perplexity, and higher is better for RULER scores.

<table><tr><td>Benchmark</td><td>Block 32</td><td>Block 64</td><td>Block 128</td></tr><tr><td>PPL ↓</td><td></td><td></td><td></td></tr><tr><td>TAU2</td><td>1.176</td><td>1.176</td><td>1.176</td></tr><tr><td>AgentCompany</td><td>1.266</td><td>1.276</td><td>1.266</td></tr><tr><td>HLE</td><td>1.299</td><td>1.299</td><td>1.300</td></tr><tr><td>SWE</td><td>1.233</td><td>1.233</td><td>1.233</td></tr><tr><td colspan="4">Long-context retrieval</td></tr><tr><td>RULER-8K</td><td>72.5</td><td>72.8</td><td>73.8</td></tr><tr><td>RULER-32K</td><td>66.1</td><td>65.3</td><td>64.6</td></tr></table>

### C.2 Forced Sink & Local Selection

In early sparse-training experiments, we explicitly forced the selector to include two types of blocks: the first block in the sequence and a fixed local window around the query position. The first block corresponds to the common attention-sink pattern, while the local window preserves nearby context that is important for short-range modeling and provides dense supervision for the indexer. This design was mainly introduced as a stabilization mechanism: before the indexer becomes reliable, forcing these blocks reduces the chance that the sparse branch misses basic context during early training.

We later found that these priors do not need to be hard-coded. When the forced selection of the first block and the fixed local window are removed, the trained model still exhibits both structures: attention concentrates on the sequence prefix when useful, and nearby tokens remain frequently selected. As shown in Table 5, removing forced sink and fixed local selection has little effect on standard model quality: reasoning, code, and PPL metrics remain nearly unchanged. Long-context retrieval is also comparable. These results indicate that the sparse model can learn sink and local-selection patterns without hard-coded selection rules. Therefore, the final recipe does not force the first block or a large local window, and only forces the special incomplete self block.

### C.3 Index Branch Value Head

Our preliminary experiments (Section B.2) show that providing an additional attention output through the Index Branch helps the model begin sparse training from step zero. However, this index value head introduces additional computation and complexity. Since the indexer warmup in Section B.4 already improves the initialization for sparse training, we further ablate whether the value head is still needed.

We compare the original with-value design against a no-value variant that trains the indexer only with the KL alignment signal. As shown in Table 6, removing the index value head does not lead to a systematic degradation across the evaluation suite. The no-value variant is slightly better on some general reasoning benchmarks, while the with-value variant retains small advantages on some math and code tasks. On multimodal benchmarks and long-context retrieval, the differences are also mixed.

Overall, the results indicate that the index value head is not critical once the Index Branch warmup is used. Its effect on downstream quality is small and benchmark-dependent, with neither variant consistently dominating the other. This suggests that the main role of $O_{idx}$ in the earlier recipe was to provide an additional early training signal, rather than to supply essential capacity at convergence. The final design, therefore, drops the index value head on efficiency grounds. At inference time, the top-k indexer only needs the block-wise maximum of $Q_{idx}K_{idx}^{\top}$, avoiding the value aggregation path and exponential calculations entirely.

Table 5 | Ablation of forced sink and local-window selection. Higher is better unless marked ↓.

<table><tr><td>Benchmark</td><td>No Forced</td><td>Forced</td></tr><tr><td colspan="3">General knowledge &amp; reasoning</td></tr><tr><td>MMLU</td><td>60.5</td><td>60.5</td></tr><tr><td>MMLU-Pro</td><td>32.5</td><td>33.4</td></tr><tr><td>BBH</td><td>58.2</td><td>58.2</td></tr><tr><td>ARC Challenge</td><td>78.1</td><td>77.9</td></tr><tr><td colspan="3">Math</td></tr><tr><td>GSM8K</td><td>66.0</td><td>66.9</td></tr><tr><td>MGSM</td><td>35.8</td><td>36.3</td></tr><tr><td colspan="3">Code</td></tr><tr><td>EvalPlus</td><td>54.0</td><td>53.6</td></tr><tr><td>BigCodeBench</td><td>35.6</td><td>35.7</td></tr><tr><td>MultiPL-E MBPP P@10</td><td>80.1</td><td>79.5</td></tr><tr><td colspan="3">Image</td></tr><tr><td>ChartQA</td><td>73.5</td><td>73.7</td></tr><tr><td>MMMU</td><td>43.6</td><td>42.9</td></tr><tr><td colspan="3">Video</td></tr><tr><td>VideoMMMU</td><td>32.1</td><td>32.0</td></tr><tr><td colspan="3">PPL ↓</td></tr><tr><td>TAU2</td><td>1.175</td><td>1.175</td></tr><tr><td>AgentCompany</td><td>1.268</td><td>1.266</td></tr><tr><td>HLE</td><td>1.301</td><td>1.300</td></tr><tr><td>SWE</td><td>1.235</td><td>1.233</td></tr><tr><td colspan="3">Long-context retrieval</td></tr><tr><td>RULER-8K</td><td>71.6</td><td>71.7</td></tr><tr><td>RULER-32K</td><td>61.5</td><td>65.8</td></tr></table>

Table 6 | Continued pre-training ablation of the Index Branch value head.

<table><tr><td>Benchmark</td><td>With-value</td><td>No-value</td></tr><tr><td colspan="3">General knowledge &amp; reasoning</td></tr><tr><td>MMLU</td><td>66.4</td><td>67.3</td></tr><tr><td>MMLU-Pro</td><td>39.0</td><td>39.1</td></tr><tr><td>BBH</td><td>65.3</td><td>65.9</td></tr><tr><td>ARC Challenge</td><td>82.2</td><td>82.4</td></tr><tr><td colspan="3">Math</td></tr><tr><td>GSM8K</td><td>77.6</td><td>76.4</td></tr><tr><td>MathVista</td><td>45.2</td><td>43.6</td></tr><tr><td>MGSM</td><td>48.4</td><td>47.6</td></tr><tr><td colspan="3">Code</td></tr><tr><td>HumanEval</td><td>60.4</td><td>59.1</td></tr><tr><td>EvalPlus</td><td>57.7</td><td>58.7</td></tr><tr><td>BigCodeBench</td><td>46.0</td><td>44.0</td></tr><tr><td colspan="3">Image</td></tr><tr><td>AI2D</td><td>69.3</td><td>70.4</td></tr><tr><td>ChartQA</td><td>75.3</td><td>74.9</td></tr><tr><td>MMMU</td><td>44.9</td><td>43.4</td></tr><tr><td>OCRBench v2</td><td>53.2</td><td>53.9</td></tr><tr><td colspan="3">Video</td></tr><tr><td>MLVU</td><td>42.4</td><td>43.9</td></tr><tr><td>MMVU</td><td>44.9</td><td>43.7</td></tr><tr><td>PerceptionTest</td><td>45.0</td><td>47.3</td></tr><tr><td colspan="3">Long-context retrieval</td></tr><tr><td>RULER-8K</td><td>84.1</td><td>83.0</td></tr><tr><td>RULER-32K</td><td>79.7</td><td>80.4</td></tr></table>
