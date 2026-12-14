---
id: moonshot:kimi-k3-technical-report
title: Kimi K3 Technical Report
source_url: https://arxiv.org/abs/2607.24653v2
source_sha256: 86fb82a63ced501f0c3f4f404c0c6fa88a7a6cfac17aae81fd1a8f455998067c
arxiv_id: 2607.24653
arxiv_version: v2
arxiv_eprint_sha256: 43ff561f4c16f9e499b5429d8110577379602596d4853a00985d0ef24cf7ebbe
arxiv_main_tex: main.tex
---
# Kimi K3 Technical Report

Kimi Team

**Abstract**

We introduce Kimi K3, a 2.8T parameter Mixture-of-Experts model with 104 billion activated parameters, native vision capabilities, and a 1-million-token context window. Kimi K3 is built on Kimi Delta Attention  and Attention Residuals , which improve information flow across sequence length and model depth. Together with Stable LatentMoE, which effectively activates 16 of 896 routed experts per token, and refined training and data recipes, these advances yield an approximately $2.5\times$ improvement in overall scaling efficiency over Kimi K2 . Post-training highlights reinforcement learning across general, agentic, and coding domains and multiple reasoning-effort levels, enabling compositional generalization and robust long-horizon execution. At 2.8T scale, Kimi K3 is supported by infrastructure advances in multiple areas: algorithm-system co-design for KDA, perfectly balanced expert-parallel training with efficient memory management, million-token agentic RL with persistent rollout and sandbox states, and deployment innovations.

Extensive evaluations show that Kimi K3 achieves frontier-level performance across long-horizon coding, agentic, knowledge, reasoning, and vision tasks. While its overall performance still trails the most powerful proprietary models, namely Claude Fable 5 and GPT-5.6 Sol, Kimi K3 consistently outperforms other open and proprietary models evaluated in our suite. We release the full Kimi K3 model weights to facilitate future research and accelerate the broader deployment and adoption of frontier intelligence.[^1]

Figure 1: Kimi K3 main results.

# 1 Introduction

For much of the development of Large Language Models (LLMs), scaling meant investing more computation before deployment by training larger models on more data . The rise of reasoning models has established test-time computation as a second axis of scaling: OpenAI’s o-series scales reinforcement learning and test-time reasoning ; Anthropic’s extended-thinking models allocate adaptive thinking budgets and interleave reasoning with tool use ; DeepSeek-R1  and Kimi K1.5  show that large-scale reinforcement learning can elicit sophisticated reasoning behaviors from strong pre-trained models; and Kimi K2.5 Agent Swarm  further extends test-time scaling from sequential reasoning to parallel agent coordination. These advances have made test-time scaling a central focus of frontier research. However, while the open-source model ecosystem has advanced rapidly on the second axis, it has progressed slowly on the first: many recent models remain within or slightly above the 1T-class parameter regime . As increasingly sophisticated reasoning and agentic reinforcement learning methods are applied to pre-trained foundations of similar scale, open-source progress risks converging while the gap to the strongest proprietary systems widens. With Kimi K3, we pursue both scaling axes together to the frontier: scaling the pre-trained foundation to unprecedented 3T-class parameters while scaling reinforcement learning, reasoning effort, and long-horizon interaction at 1M context length.

We introduce Kimi K3, a native multimodal Mixture-of-Experts model with 2.8 trillion total parameters, 104 billion activated parameters, and a context window of up to one million tokens. Its architecture scales information flow across sequence length, network depth, and model width. Kimi Delta Attention (KDA)  provides efficient long-sequence mixing, with periodically interleaved Gated MLA layers preserving global interaction. Attention Residuals (AttnRes)  allows each layer to selectively attend to representations from all preceding layers. Stable LatentMoE expands the routed expert space to 896 experts, with 16 activated per token, while normalization, SiTU-GLU, and Quantile Balancing stabilize optimization at extreme sparsity. These architectural advances, combined with refined data and training recipes, yield an approximately $2.5\times$ improvement in overall scaling efficiency over Kimi K2 .

We pair this pre-training foundation with post-training designed explicitly for 1M context test-time scaling. Kimi K3 undergoes reinforcement learning across long-horizon coding, general agents, general reasoning and knowledge tasks, each spanning multiple reasoning-effort levels. Training environments include verifiable search and professional knowledge work, software engineering and kernel optimization, multimodal reasoning with vision-in-the-loop tool use, persistent assistant workflows, web development, and autonomous execution tasks. These environments train a general loop of reasoning, acting, observing, verifying, and adapting, often over hundreds or thousands of tool calls and millions of accumulated context tokens. Domain- and effort-specialized policies are consolidated into a unified model through multi-teacher on-policy distillation .

Realizing this regime requires infrastructure that scales with architecture complexity, model size, and trajectory length. For systems co-design for KDA, we develop fused kernels, KDA Context Parallelism, and state-aware prefix caching to make KDA efficient within devices, across devices, and across requests. For 2.8T-parameter MoE pre-training, MoonEP provides perfectly balanced expert execution with static computation shapes and zero-copy communication, while memory efficient training and multimodal encoder optimizations sustain utilization within bounded memory. For million-token agentic RL, our co-located system combines partial rollouts, external KV-cache retention, adaptive throttling and resumable microVM sandboxes to preserve long-lived model and environment state. Finally, specialized kernels, and cache- and budget-aware fleet scheduling translate these innovations into predictable production serving.

The resulting model establishes a new open frontier. On benchmarks spanning long-horizon coding, agentic, knowledge, reasoning, and vision tasks, Kimi K3 trails the strongest proprietary systems overall—Claude Fable 5 and GPT-5.6 Sol—and is consistently ahead of the other open and proprietary models evaluated in our suite, as shown in Fig. 1.

Our contributions are summarized as follows:

- **Pre-training at the open frontier.** We train a 2.8T-parameter native multimodal MoE model with 104B activated parameters and a 1M-token context window. KDA, AttnRes, Stable LatentMoE, refined data and training recipes collectively improve overall scaling efficiency by approximately $2.5\times$ over Kimi K2.

- **Reinforcement learning for multi-effort test-time scaling.** We conduct RL across general, agentic, and coding domains and multiple reasoning-effort levels, then consolidate the resulting capabilities into a unified model.

- **Infrastructure for multi-trillion-parameter, million-token intelligence.** We introduce KDA systems co-designs; MoonEP and memory-efficient infrastructure for 2.8T-parameter MoE pre-training; a co-located RL system with resumable sandboxes for million-token agentic trajectories; and more infrastructure innovations.

- **An open frontier model.** We release the full Kimi K3 model weights, making frontier intelligence available for research, deployment, and further innovation.

# 2 Model Architecture

Figure 2: The Kimi K3 architecture, organized around token, channel, and layer mixing, with a native vision pathway at the input. Each block contains three Kimi Delta Attention (KDA) layers followed by one Gated MLA layer, with each attention layer paired with a Stable LatentMoE feed-forward network. Attention Residuals (AttnRes) use learned pseudo-queries (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝒘</mi><annotation encoding="application/x-tex">\bm{w}</annotation></semantics></math>) to derive attention weights (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>α</mi><annotation encoding="application/x-tex">\alpha</annotation></semantics></math>) over the embedding and preceding block outputs, enabling selective information flow across depth. **Top left**: the Stable LatentMoE module with shared and routed experts. **Bottom left**: the KDA module. **Bottom right**: the native vision pathway.

The Kimi K3 architecture is designed to scale information flow along three complementary dimensions: sequence length, network depth, and model width. Along the sequence dimension, Hybrid Attention combines three Kimi Delta Attention (KDA)  layers with one Gated MLA layer in each block, providing an efficient mechanism for long-context token mixing while retaining selective high-capacity attention (§2.1). Along the depth dimension, Attention Residuals (AttnRes)  enable each module to selectively retrieve representations from the embedding, the current block, and preceding blocks, extending information access beyond conventional sequential residual accumulation (§2.2). Along the width dimension, each attention layer is followed by a Stable LatentMoE layer that performs sparse channel mixing, effectively activating 16 of 896 routed experts for each token (§2.3). For native vision, MoonViT-V2 encodes images and videos, and a lightweight projector maps the resulting visual features into the shared embedding space before backbone processing (§2.4). Together with Per-Head Muon (§2.5), these components provide a unified architecture for scaling information flow across tokens, layers, and channels. Combined with refined training and data recipes, they yield an approximately $2.5\times$ improvement in overall scaling efficiency over Kimi K2. Figure 2 provides an overview of the architecture.

## 2.1 Hybrid Attention

Kimi K3 uses a layerwise hybrid of linear and global attention, combining KDA  with Gated MLA. Each block contains 3 KDA layers followed by 1 Gated MLA layer, giving a $3{:}1$ mixing ratio. This pattern is repeated throughout the backbone. The two attention mechanisms are described separately below. An additional Gated MLA layer is placed at the end of the backbone, ensuring that the final layer always performs global attention.

### 2.1.1 Kimi Delta Attention

KDA extends the delta-rule recurrence  with a channel-wise forget gate . Consider a sequence of hidden states $\bm{x}_t\in\mathbb{R}^d$, where $t$ indexes the token position and $d$ is the model hidden dimension. For clarity, we first describe a single attention head, with query and key vectors $\bm{q}_t,\bm{k}_t\in\mathbb{R}^{d_k}$, value vector $\bm{v}_t\in\mathbb{R}^{d_v}$, and recurrent state $\mathbf{S}_t\in\mathbb{R}^{d_k\times d_v}$. KDA applies channel-wise decay before the delta-rule update: $$\begin{equation}
    \mathbf{S}_t
    = \left(\mathbf{I}-\beta_t\bm{k}_t\bm{k}_t^{\top}\right)
    \operatorname{Diag}(\bm{\alpha}_t)\mathbf{S}_{t-1}
    + \beta_t\bm{k}_t\bm{v}_t^{\top},
    \qquad
    \tilde{\bm{o}}_t = \mathbf{S}_t^{\top}\bm{q}_t.
\end{equation}$$ Here, $\bm{\alpha}_t\in(0,1)^{d_k}$ is the channel-wise one-step retention factor, and $\beta_t\in(0,1)$ controls the delta-rule write strength.

Following Kimi Linear , KDA parameterizes the per-head quantities as $$\begin{align}
    \bm{q}_t^h,\bm{k}_t^h
     & = \operatorname{L_2Norm}\!\left(\operatorname{Swish}\!\left(\operatorname{ShortConv}\!\left(\mathbf{W}_{q/k}^h\bm{x}_t\right)\right)\right)
    \in \mathbb{R}^{d_k}, \\
    \bm{v}_t^h
     & = \operatorname{Swish}\!\left(\operatorname{ShortConv}\!\left(\mathbf{W}_v^h\bm{x}_t\right)\right)
    \in \mathbb{R}^{d_v}, \\
    \beta_t^h
     & = \operatorname{Sigmoid}\!\left(\mathbf{W}_{\beta}^h\bm{x}_t\right)
    \in (0,1), \\
    \bm{z}_t^h
     & = \mathbf{W}_{\alpha}^{\uparrow}\mathbf{W}_{\alpha}^{\downarrow}\bm{x}_t + \bm{b}_{\alpha}^h
    \in \mathbb{R}^{d_k}.
\end{align}$$ The query, key, and value projections apply $\operatorname{ShortConv}$ followed by $\operatorname{Swish}$ , and the query and key are further normalized with $\operatorname{L_2Norm}$ . The low-rank projection and head-specific bias $\bm{b}_{\alpha}^h\in\mathbb{R}^{d_k}$ produce a fine-grained decay logit $\bm{z}_t^h$ for each key channel. The lower-bounded mapping from $\bm{z}_t^h$ to $\bm{\alpha}_t^h$ is introduced after the chunkwise formulation below.

#### Chunkwise parallel form

Following Kimi Linear , KDA is recurrent across chunks and parallel within each chunk. For a chunk size $C$, $\mathbf{X}_{[t]}$ stacks the token vectors in the $t$-th chunk for $\mathbf{X}\in\{\mathbf{Q},\mathbf{K},\mathbf{V},\mathbf{O},\mathbf{U},\mathbf{W}\}$. The matrix $\mathbf{S}_{[t]}\in\mathbb{R}^{d_k\times d_v}$ denotes the recurrent state entering chunk $t$. For positions $1\le i\le j\le C$, define the channel-wise cumulative decay $$\begin{equation}
    \bm{\gamma}_{[t]}^{i\rightarrow j}
    := \prod_{r=i}^{j}\bm{\alpha}_{[t]}^r,
    \qquad
    \bm{\gamma}_{[t]}^r
    := \bm{\gamma}_{[t]}^{1\rightarrow r}.
\end{equation}$$ As in Kimi Linear, $\bm{\Gamma}_{[t]}^{1\rightarrow C}\in\mathbb{R}^{C\times d_k}$ stacks $\bm{\gamma}_{[t]}^1,\ldots,\bm{\gamma}_{[t]}^C$ row-wise. The UT transform produces $\mathbf{U}_{[t]}$ and $\mathbf{W}_{[t]}$, from which we define the pseudo-value term $\widetilde{\mathbf{V}}_{[t]}:=\mathbf{U}_{[t]}-\mathbf{W}_{[t]}\mathbf{S}_{[t]}$. Given the incoming state $\mathbf{S}_{[t]}$, all outputs in chunk $t$ are computed in parallel as $$\begin{align}
    \mathbf{A}_{[t]}
     & = \operatorname{Tril}\!\left[
                                  (\mathbf{Q}_{[t]}\odot \bm{\Gamma}_{[t]}^{1\rightarrow C})
                                  (\mathbf{K}_{[t]}/\bm{\Gamma}_{[t]}^{1\rightarrow C})^{\top}
                                  \right], \\
    \mathbf{O}_{[t]}
     & = \underbrace{(\bm{\Gamma}_{[t]}^{1\rightarrow C}\odot\mathbf{Q}_{[t]})\mathbf{S}_{[t]}}_{\text{inter-chunk}}
    + \underbrace{\mathbf{A}_{[t]}\widetilde{\mathbf{V}}_{[t]}}_{\text{intra-chunk}}.
\end{align}$$ For a matrix $\mathbf{M}$, $\operatorname{Tril}(\mathbf{M})$ sets all strictly upper-triangular entries to zero and retains the lower-triangular entries, including the diagonal. This mask enforces causal interactions within the chunk, and the diagonal is retained because each output reads the state after the current-token update. The first term in $\mathbf{O}_{[t]}$ carries information from preceding chunks, whereas the second term accounts for interactions within the current chunk. We refer readers to Kimi Linear  for the UT transform and the full derivation of the chunkwise form.

#### Lower-bounded decay

Eq. 4 rescales the keys in each chunk by the reciprocal cumulative decay $1/\bm{\Gamma}_{[t]}^{1\rightarrow C}$. Because $\bm{\Gamma}_{[t]}^{1\rightarrow C}$ is a product of retention factors in $(0,1)$, this reciprocal can grow without bound and overflow in finite precision . Kimi Linear controls this numerical range by computing relative decay in log space and dividing each chunk into secondary $16$-token tiles . The off-diagonal tiles can then be computed with dense matrix multiplications on Tensor Cores directly. The diagonal tiles, in contrast, still require explicit position-pair computations, which remain the main intra-chunk bottleneck.

Kimi K3 addresses this bottleneck by changing the mapping from the decay logits $\bm{z}_t^h$ to the per-step log-decay $\bm{g}_t^h$. Following GDN and Mamba-2, Kimi Linear uses the negative-Softplus mapping $\bm{g}_t^h=-e^{A_h}\operatorname{Softplus}(\bm{z}_t^h)\in(-\infty,0)^{d_k}$ . Kimi K3 instead uses a scaled sigmoid to bound the log-decay from below: $$\begin{align}
    \bm{g}_t^h
     & = g_{\min}\operatorname{Sigmoid}\!\left(e^{A_h}\bm{z}_t^h\right)
    \in (g_{\min},0)^{d_k}, \\
    \bm{\alpha}_t^h
     & = \exp(\bm{g}_t^h)
    \in \left(e^{g_{\min}},1\right)^{d_k},
\end{align}$$ where $A_h$ is a learnable per-head log-scale and $g_{\min}=-5$ is fixed. We initialize $A_h=0$, and each bias $\bm{b}_{\alpha}^h$ is initialized following . With $g_{\min}=-5$, every retention factor satisfies $\alpha_{t,j}^h>e^{-5}\approx6.7\times10^{-3}$, and the cumulative log-decay over a $16$-token tile lies in $(-80,0)$. The corresponding reciprocal rescaling factor is therefore smaller than $e^{80}$ and remains within the BF16 dynamic range. This finite range allows both diagonal and off-diagonal tiles to use dense Tensor Core matrix multiplications, eliminating the position-pair diagonal path. This parameterization is closely related to the lower-bounded recurrence gates in prior work . Fig. 5 illustrates the change in decay parameterization and its computational consequence.

Figure 3a: Log-decay parameterization.

Figure 4b: Diagonal-tile computation.

Figure 5: Lower-bounded decay and its effect on chunkwise KDA computation. **(a)** Kimi Linear uses an unbounded negative-Softplus mapping, whereas Kimi K3 bounds the log-decay with a scaled sigmoid; the curves show <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>A</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">A=0</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>g</mi><mi mathvariant="normal">min</mi></msub><mo>=</mo><mi>−</mi><mn>5</mn></mrow><annotation encoding="application/x-tex">g_{\min}=-5</annotation></semantics></math>. **(b)** Kimi Linear evaluates each diagonal tile with an explicit position-pair computation, while the bounded range in Kimi K3 allows all causal tiles to use dense Tensor Core matrix multiplications.

#### Full-rank gate

Finally, Kimi K3 changes KDA’s output gate from the low-rank parameterization used by Kimi Linear  to an input-dependent full-rank projection. After applying head-wise RMSNorm  to the recurrent output, KDA applies data-dependent output gating : $$\begin{equation}
    \bm{y}_t
    = \mathbf{W}_o\!\left[
        \operatorname{Sigmoid}\!\left(\mathbf{W}_g\bm{x}_t\right)
        \odot \operatorname{RMSNorm}(\tilde{\bm{o}}_t)
        \right].
\end{equation}$$

### 2.1.2 Gated MLA

Multi-head Latent Attention (MLA), introduced in DeepSeek-V2 , compresses the key–value representation of each token into a low-dimensional latent vector $\bm{c}_t=\mathbf{W}_{c}\bm{x}_t$. Instead of caching full head-specific keys and values, MLA caches $\bm{c}_t$ and reconstructs the content keys and values through learned up-projections during attention computation. This factorization reduces the KV-cache footprint while retaining global token-to-token attention. MLA was subsequently adopted by Kimi K2 and Kimi K2.5 , and Kimi K3 retains it in the periodic global-attention layers.

Unlike Kimi K2 and Kimi K2.5, Kimi K3 follows the hybrid design of Kimi Linear  and applies No Position Encoding (NoPE) to all MLA layers. Consequently, no explicit positional encoding is applied to their queries or keys. The intervening KDA layers provide position-sensitive and recency-aware sequence mixing, while the MLA layers provide unrestricted global content interaction. This separation also avoids modifying positional-encoding parameters when extending the context length, such as retuning a RoPE frequency base or applying YaRN .

In addition, Kimi K3 augments MLA with an input-dependent, channel-wise full-rank output gate. Let $\tilde{\bm{o}}_t$ denote the ungated MLA output at position $t$; the gated output is $$\begin{equation}
    \bm{y}_t
    = \mathbf{W}_o\!\left[
        \operatorname{Sigmoid}\!\left(\mathbf{W}_g\bm{x}_t\right)
        \odot \tilde{\bm{o}}_t
        \right].
\end{equation}$$ The gate projection $\mathbf{W}_g$ is full rank, matching the new parameterization used by KDA in Kimi K3. This gate allows each token to modulate the channels read from global attention .

To correct the biased rounding error identified by  in flash attention, we keep the attention output in FP32 during training. This choice doubles the on-chip footprint of the output tile; we therefore redesign the training kernel to overlap it with the KV staging buffers instead of the query tile, freeing shared memory for a deeper KV pipeline and higher training throughput.

## 2.2 Attention Residuals

Standard residual connections  compress all prior information into a single state $\bm{h}_l$ over depth — a bottleneck reminiscent of RNNs over time. For sequence modeling, the Transformer replaced recurrence with attention , allowing each position to selectively access all previous positions with data-dependent weights. Attention Residuals (AttnRes)  applies the same methodology to depth: each layer selectively retrieves representations from all preceding layers rather than accumulating them uniformly.

#### Full Attention Residuals

For each layer $l$, we define a layer-specific learnable pseudo-query $\bm{q}_l = \bm{w}_l \in \mathbb{R}^d$ and keys and values $$\begin{equation}
    \bm{k}_{i} = \bm{v}_{i} = \begin{cases} \bm{h}_1 & i = 0 \\ f_i(\bm{h}_{i}) & 1 \leq i \leq l-1 \end{cases}
\end{equation}$$ where $f_i(\bm{h}_i)$ is the output of layer $i$ and $\bm{h}_1$ is the token embedding. The attention weights follow a softmax kernel $\phi(\bm{q}, \bm{k}) = \exp\left(\bm{q}^\top\operatorname{RMSNorm}(\bm{k})\right)$ , where the $\operatorname{RMSNorm}$ prevents layers with large-magnitude outputs from dominating the weights: $$\begin{equation}
    {\alpha_{i \to l}} = \frac{\phi\left(\bm{q}_{l}, \bm{k}_{i}\right)}{\sum_{j=0}^{l-1} \phi\left(\bm{q}_{l}, \bm{k}_{j}\right)},
    \qquad
    \bm{h}_{l} = \sum_{i=0}^{l-1} {\alpha_{i \to l}} \cdot \bm{v}_{i}.
\end{equation}$$ Since network depth is modest ($L < 100$), the $O(L^2 d)$ arithmetic of this *full* form is affordable; the practical overhead is the $O(Ld)$ memory (and cross-stage communication under pipeline parallelism) for keeping all layer outputs alive.

#### Block Attention Residuals

To reduce this overhead, we partition the $L$ layers into $N$ blocks of $S = L/N$ layers each. Within block $n$ (layer indices $\mathcal{B}_n$), layer outputs are reduced to a single representation by summation, $\bm{b}_n = \sum_{j \in \mathcal{B}_n} f_j(\bm{h}_j)$, with $\bm{b}_n^i$ denoting the partial sum over the first $i$ layers of the block; we set $\bm{b}_0 = \bm{h}_1$ so the token embedding is always included as a source. Across blocks, full attention is applied over only the $N$ block-level representations: for the $i$-th layer in block $n$, the value matrix is $$\begin{equation}
    \mathbf{V} = \begin{cases}
        [\bm{b}_0, \bm{b}_1, \ldots, \bm{b}_{n-1}]^\top                 & \text{if } i = 1 \text{ (first layer of block } n\text{)} \\
        [\bm{b}_0, \bm{b}_1, \ldots, \bm{b}_{n-1}, \bm{b}_n^{i-1}]^\top & \text{if } i \geq 2 \text{ (subsequent layers)}
    \end{cases}
\end{equation}$$ with keys and attention weights following Eq. 8 and Eq. 9. The final output layer then aggregates all $N$ block representations. Under Block AttnRes, memory and communication overhead drop from $O(Ld)$ to $O(Nd)$, while this block structure also bounds the inference-time state, enabling the parallel inter-block results to be better merged with the sequential intra-block partial sums via online softmax , significantly reducing inference time cost.

Empirically, $N \approx 8$ recovers most of the benefit across model scales ; for Kimi K3, we partition its layers into 8 blocks with 12-layer size, giving a partial final block and 9 total blocks when counting the embedding layer.

## 2.3 Stable LatentMoE

Increasing both the expert pool and the number of active experts expands the space of expert specializations, but in a conventional MoE each selected expert receives the full $d$-dimensional token representation, so communication and expert-weight traffic grow with the routing multiplicity. LatentMoE  makes this expansion affordable by separating the full model width from the routed-expert width: shared experts retain a full-width path for common transformations, whereas specialized routed experts operate in a compact latent space of width $\ell$. This enables Kimi K3 to scale channel mixing to 896 routed experts with 16 active experts per token, corresponding to a sparsity of 56.

This extreme sparsity amplifies two failure modes of the vanilla design. First, the routed path composes $\mathbf{W}^{\downarrow}$, a gated multi-branch expert feed-forward network, and $\mathbf{W}^{\uparrow}$ into a chain of nearly four consecutive matrix multiplications. This ill-conditioned structure, combined with the 2.8-trillion-parameter scale, produces exploding internal activations in the routed branch. Second, balancing the load of nearly $10^3$ experts exceeds the regime in which existing auxiliary-loss-free bias updates remain well behaved. Stable LatentMoE addresses these two failure modes with three components: an RMSNorm before the up-projection and Sigmoid Tanh Unit GLU (SiTU-GLU) to suppress activation explosion, and Quantile Balancing (QB) for load balancing.

As illustrated in Fig. 2, the layer follows the shared- and routed-expert organization of DeepSeekMoE . For $\bm{x}\in\mathbb{R}^{d}$, the shared experts process $\bm{x}$ directly, while the routed path projects it to $\bm{z}=\mathbf{W}^{\downarrow}\bm{x}\in\mathbb{R}^{\ell}$, dispatches $\bm{z}$ to the selected experts, and maps their weighted aggregate back to $\mathbb{R}^{d}$ through $\mathbf{W}^{\uparrow}$: $$\begin{align}
    \bm{u}
     & = \sum_{i\in\mathcal{T}_k(\bm{x})} p_i E_i^{\mathrm{routed}}(\mathbf{W}^{\downarrow}\bm{x}), \\
    \bm{y}
     & = \sum_{j=1}^{N_s} E_j^{\mathrm{shared}}(\bm{x})
    + \mathbf{W}^{\uparrow}\operatorname{RMSNorm}(\bm{u}).
\end{align}$$ Here, $\bm{u}\in\mathbb{R}^{\ell}$ is the aggregated routed representation, $E_j^{\mathrm{shared}}:\mathbb{R}^{d}\!\rightarrow\!\mathbb{R}^{d}$ and $E_i^{\mathrm{routed}}:\mathbb{R}^{\ell}\!\rightarrow\!\mathbb{R}^{\ell}$ are the shared and routed expert feed-forward networks, and $p_i$ is the router weight defined by the Quantile Balancing rule below. Kimi K3 fixes the number of full-width shared experts to $N_s=2$ in every layer.

### 2.3.1 Normalized LatentMoE

The original LatentMoE directly applies $\mathbf{W}^{\uparrow}$ to the aggregated routed representation $\bm{u}$, whose scale can vary with the selected experts and their routing weights. As shown in Eq. 11, Kimi K3 instead inserts RMSNorm  between expert aggregation and the up-projection. This normalization reduces the sensitivity of the routed branch to scale variation before it is combined with the full-width shared branch. Beyond stabilizing training, the additional RMSNorm consistently improves validation loss and downstream benchmarks.

### 2.3.2 Sigmoid Tanh Unit GLU

Figure 6: Gate and up branches of GLU, SwiGLU, and SiTU-GLU, together with their scalar responses, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>σ</mi><annotation encoding="application/x-tex">\sigma</annotation></semantics></math> denotes the sigmoid function. Both branches receive the scalar input <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">x</annotation></semantics></math>, and all curves share the domain <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>x</mi><mo>∈</mo><mo stretchy="false" form="prefix">[</mo><mi>−</mi><mn>10</mn><mo>,</mo><mn>100</mn><mo stretchy="false" form="postfix">]</mo></mrow><annotation encoding="application/x-tex">x\in[-10,100]</annotation></semantics></math>; the inset magnifies the near-origin region. SiTU-GLU, shown in red with <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>β</mi><mn>1</mn></msub><mo>=</mo><mn>4</mn></mrow><annotation encoding="application/x-tex">\beta_1=4</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>β</mi><mn>2</mn></msub><mo>=</mo><mn>25</mn></mrow><annotation encoding="application/x-tex">\beta_2=25</annotation></semantics></math>, closely follows SwiGLU near the origin and approaches the bound <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">|</mo><mi>f</mi><mo stretchy="false" form="prefix">(</mo><mi>x</mi><mo stretchy="false" form="postfix">)</mo><mo stretchy="false" form="prefix">|</mo><mo>≤</mo><msub><mi>β</mi><mn>1</mn></msub><msub><mi>β</mi><mn>2</mn></msub><mo>=</mo><mn>100</mn></mrow><annotation encoding="application/x-tex">|f(x)|\leq\beta_1\beta_2=100</annotation></semantics></math> for large positive inputs, whereas SwiGLU remains unbounded.

Gated Linear Units (GLUs) modulate a linear value branch with a sigmoid-activated gate, computing $\operatorname{Sigmoid}(\mathbf{W}_g\bm{x})\odot\mathbf{W}_u\bm{x}$ . SwiGLU replaces the sigmoid gate with $\operatorname{Swish}(x)=x\operatorname{Sigmoid}(x)$ and yields strong empirical performance in Transformers . SwiGLU has subsequently become a widely adopted FFN design in large language models, while a complete account of its empirical effectiveness remains open.

However, both multiplicative factors in SwiGLU are unbounded, so coincident large coordinates can produce activation outliers and increase overflow risk in low-precision arithmetic. The sigmoid gate of the original GLU avoids unbounded gate growth, but it does not retain the approximately linear positive regime of Swish. This motivates an activation that controls large-value growth while preserving the characteristic local and positive-side response of SwiGLU. Other recent efforts have explored alternative parameterizations of this trade-off .

To satisfy these requirements, we propose Sigmoid Tanh Unit GLU (SiTU-GLU). SiTU-GLU applies the smooth cap $\operatorname{softcap}(x,\beta)=\beta\tanh(x/\beta)$ to the linear factor of the Swish gate and independently to the up branch: $$\begin{equation}
    \operatorname{SiTU\text{-}GLU}(\bm{x})
    = \left[\beta_1\tanh\!\left(\frac{\mathbf{W}_g\bm{x}}{\beta_1}\right)\odot\operatorname{Sigmoid}(\mathbf{W}_g\bm{x})\right]
    \odot \left[\beta_2\tanh\!\left(\frac{\mathbf{W}_u\bm{x}}{\beta_2}\right)\right],
\end{equation}$$ For Kimi K3, we set the soft-cap hyperparameters to $\beta_1=4$ for the gate branch and $\beta_2=25$ for the up branch. The scaled $\tanh$ is approximately linear near the origin and bounded at large magnitude, allowing SiTU-GLU to preserve the local response of SwiGLU while controlling both factors in the product. Fig. 6 compares the branch definitions and scalar responses of GLU, SwiGLU, and SiTU-GLU on a common slice.

§ B gives the local expansion, limiting case, formal output bound, and comparison with hard clamping.

Figure 7: Illustration of Quantile Balancing with <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>m</mi><mo>=</mo><mn>8</mn></mrow><annotation encoding="application/x-tex">m=8</annotation></semantics></math> tokens, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>=</mo><mn>4</mn></mrow><annotation encoding="application/x-tex">n=4</annotation></semantics></math> routed experts, and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>k</mi><mo>=</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">k=1</annotation></semantics></math> selected expert per token. (a) Token-wise Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> routing (tokens on the left, experts on the right) produces loads <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><mn>4</mn><mo>,</mo><mn>3</mn><mo>,</mo><mn>1</mn><mo>,</mo><mn>0</mn><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(4,3,1,0)</annotation></semantics></math>; darker circles indicate overheated experts, whereas faded and dashed circles indicate underutilized and dying experts, respectively. (b) Each gray bar is the margin of the currently biased score, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>s</mi><mrow><mi>i</mi><mo>,</mo><mi>j</mi></mrow></msub><mo>+</mo><msubsup><mi>b</mi><mi>j</mi><mrow><mo stretchy="false" form="prefix">(</mo><mi>t</mi><mo stretchy="false" form="postfix">)</mo></mrow></msubsup><mo>−</mo><msubsup><mi>α</mi><mi>i</mi><mrow><mo stretchy="false" form="prefix">(</mo><mi>t</mi><mo stretchy="false" form="postfix">)</mo></mrow></msubsup></mrow><annotation encoding="application/x-tex">s_{i,j}+b_j^{(t)}-\alpha_i^{(t)}</annotation></semantics></math>, so the row-wise maxima reproduce the routing in (a). The dashed red line in each column is the bias adjustment <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msubsup><mi>b</mi><mi>j</mi><mrow><mo stretchy="false" form="prefix">(</mo><mi>t</mi><mo stretchy="false" form="postfix">)</mo></mrow></msubsup><mo>−</mo><msubsup><mover><mi>b</mi><mo accent="true">̂</mo></mover><mi>j</mi><mrow><mo stretchy="false" form="prefix">(</mo><mi>t</mi><mo>+</mo><mn>1</mn><mo stretchy="false" form="postfix">)</mo></mrow></msubsup></mrow><annotation encoding="application/x-tex">b_j^{(t)}-\widehat{b}_j^{(t+1)}</annotation></semantics></math>, placed at the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><mi>q</mi><mo>+</mo><mn>1</mn><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(q{+}1)</annotation></semantics></math>-th largest margin so that exactly <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>q</mi><mo>=</mo><mn>2</mn></mrow><annotation encoding="application/x-tex">q=2</annotation></semantics></math> margins exceed it. The marker <span style="color: brickred"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>★</mi><annotation encoding="application/x-tex">\bigstar</annotation></semantics></math></span> denotes the row-wise Top-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> choice after subtracting the column adjustments, i.e., the routing in (c). (c) The retained choices yield the balanced load <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><mn>2</mn><mo>,</mo><mn>2</mn><mo>,</mo><mn>2</mn><mo>,</mo><mn>2</mn><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(2,2,2,2)</annotation></semantics></math>; red edges denote assignments changed by QB.

### 2.3.3 Quantile Balancing

Unlike auxiliary-loss-based routing , Kimi K3 adopts auxiliary-loss-free routing . Load balancing is implemented by adding an expert-specific bias $b_j$ to the router score used for Top-$k$ selection. For token $\bm{x}_i$, the router computes $\bm{s}_i=\operatorname{Sigmoid}(\mathbf{W}_r\bm{x}_i)$ and applies $$\begin{equation}
    \mathcal{T}_i
    = \operatorname{argtop}_{k}\!\left(\bm{s}_i+\bm{b}\right),
    \qquad
    p_{i,j}
    = \frac{s_{i,j}}{\sum_{r\in\mathcal{T}_i}s_{i,r}},
    \quad j\in\mathcal{T}_i.
\end{equation}$$ Because $\bm{b}$ is omitted from $p_{i,j}$, it regulates dispatch without altering the mixture weights or the gradient-based optimization of the router. The original method updates $\bm{b}$ with the fixed-step rule $b_j^{(t+1)}=b_j^{(t)}+\gamma\operatorname{sign}(\bar{\ell}-\ell_j^{(t)})$ , for which $\gamma$ trades off slow adaptation against load oscillation. Maintaining balanced loads becomes more challenging as LatentMoE increases the routed expert pool to 896 per layer. Imbalanced routing slows expert-parallel training and may leave some experts poorly trained .

To address this limitation, we introduce Quantile Balancing (QB), which sets each expert bias from the router-score quantile  that matches its target load. Consider a training batch of $m$ tokens routed to $n$ experts with Top-$k$ selection, so the target load is $q:=mk/n$ tokens per expert. QB derives the next bias from a single forward pass. Routing replaces the Top-$k$ selection with Top-$(k{+}1)$ on the biased score $\bm{s}_i+\bm{b}^{(t)}$: the first $k$ entries are the routes actually taken, while the $(k{+}1)$-th entry is the cutoff $\alpha_i^{(t)}$ that an expert must exceed to enter token $i$’s Top-$k$. Taking the cutoff from Top-$(k{+}1)$ routing avoids a separate token-side quantile. We then choose each expert bias so that expert $j$ receives its target load: with the cutoffs fixed, the token count routed to expert $j$ under a candidate bias $\widehat{b}_j^{(t+1)}$ is $$\begin{equation*}
    \sum_{i=1}^{m}\mathbf{1}\!\left[s_{i,j}+\widehat{b}_j^{(t+1)}>\alpha_i^{(t)}\right],
\end{equation*}$$ which is monotonically decreasing in the threshold $-\widehat{b}_j^{(t+1)}$. Assuming no ties, setting this count to $q$ makes $-\widehat{b}_j^{(t+1)}$ the $(q{+}1)$-th largest margin $s_{i,j}-\alpha_i^{(t)}$, so that exactly $q$ margins stay above the threshold. Since $q/m=k/n$, this is the $(1-k/n)$-quantile of the margins across tokens, giving the QB update $$\begin{align}
    \widehat{b}_j^{(t+1)}
     & \leftarrow -\operatorname{quantile}_{1-k/n}\!\left(\bm{s}_{:,j}-\bm{\alpha}^{(t)}\right), \\
    \bm{b}^{(t+1)}
     & \leftarrow \widehat{\bm{b}}^{(t+1)}
    - \operatorname{mean}\!\left(\widehat{\bm{b}}^{(t+1)}\right)\mathbf{1}.
\end{align}$$ The margins subtract the biased cutoff $\alpha_i^{(t)}$ from the raw score $s_{i,j}$, so the old bias enters the update only through the cutoffs, and the second line removes a common offset that leaves Top-$k$ selection unchanged. For causality, the update takes effect only in the next step , i.e., a batch is never routed with a bias derived from itself. Fig. 7 illustrates the case $m=8$, $n=4$, and $k=1$, where each expert receives the target load $q=2$. The final bias is frozen at inference. The balanced-assignment derivation is given in § C.

#### Histogram estimation

At scale, the quantile in Eq. 14 spans the full global batch, whose margins number in the millions and are spread across ranks and accumulation steps, so gathering them for an exact quantile is not viable at training time. We instead read each expert’s quantile from a histogram of its margins: a single all-reduce sums the per-rank bin counts, and the quantile is recovered from the pooled counts. Because counts are additive, the histogram represents the pooled global batch regardless of how tokens are sharded, so the estimate reflects the whole-batch quantile up to the bin width, at a communication cost of only a few hundred bins per expert. This histogram estimator is the method we use in practice; we give more detailed descriptions of it and its error bound in § D.

## 2.4 Native Vision

Kimi K3 is natively multimodal: text, images, and videos are processed by a single shared backbone within one context, with no post-hoc modality-alignment stage. This design is the architectural foundation of the long-horizon, vision-in-the-loop behavior described in §1. Rendered outputs and the code that produced them live in the same token stream, the model can write code, inspect screenshots or video frames of the result, and iteratively refine visual artifacts—user interfaces, graphics, video—with no cross-model hand-off.

#### MoonViT-V2

A key departure from Kimi K2.5 is that we train Kimi K3 vision encoder, *MoonViT-V2, entirely from scratch with next-token prediction*. Prior practice, including Kimi K2.5 itself, initializes the vision encoder from a contrastively pre-trained model such as SigLIP, under the premise that pre-trained visual knowledge gives the model a head start. We depart from this practice primarily for training stability. When a pre-trained encoder is attached to the LLM, joint optimization becomes unstable: the SigLIP-initialized MoonViT-3D shows persistently higher gradient norms with frequent spikes, while MoonViT-V2 remains stable throughout training (Fig. 8). Training with next-token prediction also allows the encoder’s representations to be shaped directly by the language-modeling objective, rather than by a contrastive loss that favors global semantics over fine-grained textual and structural cues. Notably, we find MoonViT-V2 matches the SigLIP-initialized baseline across vision evaluations, indicating that contrastive pre-training is unnecessary as an initialization for multimodal language models at scale.

![](images/e1166e4c19c11c5bc20d977b4d6365629ff1360785354a369030749291c0763c.webp)

Figure 8: Vision-tower gradient norms in our pre-training ablations. Compared with the SigLIP-initialized MoonViT-3D, the from-scratch MoonViT-V2 maintains lower gradient norms with fewer spikes, indicating more stable optimization.

#### Architecture

This training recipe builds on a vision pathway that follows the overall design of Kimi K2.5 : visual inputs are first encoded by MoonViT-V2 and then mapped by a lightweight MLP projector into the LLM. MoonViT-V2 is a 27-layer vision transformer with roughly 0.4B parameters that adopts RMSNorm and removes all bias terms from its linear and attention projections, a design that further stabilizes the from-scratch optimization above. Images and videos are processed with fully shared parameters, as in MoonViT-3D: attention is factorized into intra-frame spatial and inter-frame temporal passes, and temporal pooling further compresses tokens along the time dimension. Before projection, a pixel-shuffle operation with $2\times2$ downsampling reduces the number of visual tokens by a factor of four, keeping inputs of up to $3584\times3584$ pixels affordable within the 1M-token context.

## 2.5 Per-Head Muon

Following Kimi K2, Kimi K3 adopts Muon  as the optimizer for its matrix parameters. For attention projections, we further refine it into a per-head variant : instead of applying Newton–Schulz orthogonalization to the full $Q$, $K$, and $V$ projection matrices, we partition their momentum matrices along the head dimension and orthogonalize each head’s block separately. The intuition is that full-matrix orthogonalization treats all heads as a single coupled block, so heads with larger gradient or momentum scales dominate the shared update direction, while smaller-scale heads receive insufficiently normalized updates; per-head orthogonalization equalizes the update scale across heads. In practice, this design yields more balanced learning dynamics across heads and improves training stability at larger scales. It also slightly reduces optimizer overhead, as Newton–Schulz iterations on tall per-head blocks are cheaper than on the full projection matrix.

# 3 Pre-Training

## 3.1 Pre-Training Data

Kimi K3 is pre-trained on a curated corpus spanning four primary text domains—Web Text, Code, Mathematics, and Knowledge—together with a large-scale vision corpus. The vision data covers captions, interleaved image–text documents, OCR, perception, video, and visual coding data. Our data pipelines build on those developed for Kimi K2  and refined in Kimi K2.5 .

#### Text data

Each domain is filtered by a combination of rule-based heuristics, classifier-based quality scoring, and deduplication, with domain-specific sampling rates determined by ablation studies on smaller models. Following the rephrasing recipe of Kimi K2 , we rephrase knowledge and mathematics corpora with style and perspective-diverse prompting, chunk-wise autoregressive generation, and fidelity verification against the source documents.

#### Vision data

The vision corpus follows the taxonomy of Kimi K2.5 , combining open-source collections with in-house pipelines for filtering, synthesis, and deduplication. During training, coordinate supervision is provided in both absolute and normalized (\[0,1\]) formats, enabling precise and resolution-robust localization. In addition to classical text-captioned images, we substantially scale up programmatic multimodal data, coupling code snippets with their rendered visuals across domain-specific formats including SVG, 3D assets, Webpage, Game, and CAD schematics.

## 3.2 Scaling Law

![](images/fdac3bb1773dced2928960fed9bee263cf785abe669c2c8e660b659ca19492b7.webp)

Figure 9: Fitted scaling-law curves for Kimi K2 and Kimi K3. Kimi K3 achieves  <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2.5</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">2.5\times</annotation></semantics></math> gain in scaling efficiency over Kimi K2.

Taken together, the architectural, data, and training improvements described in the previous sections define our new model family. Since these changes also alter the optimal training regime, we conduct dedicated scaling-law studies to retune key hyperparameters, including the batch size, learning rate, tokens-per-parameter ratio (TPP) and the model shape. Evaluated on held-out OOD validation data, the scaling law curves in (Fig. 9) show that these improvements collectively deliver an approximately $2.5\times$ gain in overall scaling efficiency over Kimi K2. Table 1 provides a detailed architectural comparison between Kimi K2 and Kimi K3, highlighting the structural changes that contribute to this improvement.

Our scaling-law study consistently favors cosine decay over Warmup Stable Decay (WSD) , leading us to adopt cosine decay as the default learning rate schedule. We compare cosine decay and WSD under a fixed minimum learning rate. Although prior work has reported that WSD can match or even outperform cosine decay, we observe that the two schedules exhibit markedly different optimal hyperparameters. Even under the same model size and training-token budget, their optimal peak learning rates and batch sizes differ substantially. As a result, comparing the two schedules using a shared set of hyperparameters may unfairly favor one simply because those hyperparameters are better aligned with it. To ensure a fair comparison, we conduct an independent scaling-law search for each schedule. Under their respective optimal hyperparameter settings, cosine decay consistently achieves a lower final loss than WSD.

|  | **Kimi K2** | **Kimi K3** | $\boldsymbol{\Delta}$ |
|:---|:---|:---|:---|
| Architecture | MoE | MoE | – |
| $\#$Layers |  |  | $\uparrow 52\%$ |
| Total Parameters | 1.04T | 2.78T | $\uparrow 167\%$ |
| Activated Parameters | 32.6B | 104.2B | $\uparrow 220\%$ |
| Hidden Dimension | ,168 | ,168 | $=$ |
| Latent MoE Dimension | – | (0.5×) | – |
| MoE Hidden Dimension per Expert | ,048 | ,072 | $\uparrow 50\%$ |
| Routed Experts |  |  | $\uparrow 133\%$ |
| Experts Active per Token |  |  | $\uparrow 100\%$ |
| Shared Experts |  |  | $\uparrow 100\%$ |
| Attention Heads |  |  | $\uparrow 50\%$ |
| Number of Dense Layers |  |  | $=$ |
| Vocabulary Size | 160K | 160K | $=$ |
| Training Context Length | 128K | 1M | $8\times$ |
| Attention Mechanism | MLA | Hybrid KDA–MLA | – |
| Activation Function | SwiGLU | SiTU-GLU | – |
| Attention-Layer Composition | MLA | KDA + 24 MLA | – |
| Number of MTP Layers | layer | layer | $=$ |
| Total Parameters of ViT | \- | 401M | \- |
| $\#$ViT Layers | \- | layers | \- |
| Patch Size of ViT | \- |  | \- |
| $\#$Attention Heads of ViT | \- |  | \- |

Table 1: Architectural comparison between Kimi K2 and Kimi K3.

## 3.3 Training Recipe

Kimi K3 adopts a native multimodal training strategy in which language and vision are jointly optimized from the start of training, rather than grafting a vision encoder onto a pre-trained language model through a post-hoc alignment stage. Under this paradigm, visual and textual tokens are interleaved within a single next-token prediction objective, enabling the shared backbone to learn unified multimodal representations from the outset.

We optimize the model using the Per-Head Muon optimizer (§ 2.5) together with the weight-clipping mechanism introduced in Kimi K2, while adopting QB (§ 2.3.3) for MoE load balancing. We use a cosine learning rate schedule with a $1\%$ linear warmup. Weight decay is set to $0.1$ throughout.

Our pre-training begins with a context length of $8\mathrm{k}$ tokens, which is later extended to $64\mathrm{k}$ tokens in a subsequent training phase.

## 3.4 Long-Context Extension

#### Positional encoding

Kimi K3 uses no explicit positional embedding (NoPE), and instead encodes positional information implicitly through the recurrent gating and decay mechanism of KDA. As a result, the model extrapolates directly to 1M-token contexts without any positional-encoding modification, such as RoPE rescaling or interpolation .

#### Long-context data

Long documents and videos from natural sources contain a substantial amount of low-quality content, including near-duplicates, binary blobs, truncated files, video clips, and invalid machine-generated logs. We therefore process them through a dedicated cleaning pipeline that combines exact and fuzzy deduplication, supplemented by perceptual hashing over frames for video, together with heuristic and classifier-based quality filtering, and structural validation. Because genuinely long and coherent documents and videos are scarce relative to short text, we upsample them so that the long-context distribution is not overwhelmed by short sequences during cooldown. Length alone, however, does not confer long-range capability. To address this, we synthesize additional long-context data by carefully permuting and concatenating multimodal documents and sub-tasks, so that the embedded tasks can be solved only by attending to information scattered across the full 1M-token context. This trains the attention mechanism at the intended scale and prevents it from degenerating into local patterns.

#### Progressive context extension

Kimi K3 supports a context window of up to 1 million tokens. We achieve this through extending the context window progressively as training proceeds, following a four-stage curriculum. The window grows from 8K to 64K tokens during pre-training, and from 256K to 1M tokens during the cooldown phase. Concentrating the costly long-sequence computation within a small fraction of the overall training budget keeps the curriculum economical while still allowing the model to adapt gradually to increasingly long-range dependencies. The sequence-dimension partitioning that makes million-token training tractable for the KDA layers is described in §5.1.2.

# 4 Post-Training

## 4.1 Method

Our post-training pipeline follows a three-stage paradigm: initializing baseline agent capabilities via supervised fine-tuning (SFT), developing specialized domain experts at varying reasoning effort via Reinforcement Learning (RL), and consolidating these domain-specific policies into a single model using Multi-Teacher On-Policy Distillation (MOPD).

### 4.1.1 Supervised Fine-Tuning

The SFT stage establishes a high-quality cold-start policy for the subsequent RL stage. Building on the SFT pipeline of previous Kimi models , we expand the SFT dataset for Kimi K3, substantially broadening its coverage of complex agentic tasks. Specifically, we synthesize data trajectories using domain-specialized models from the prior Kimi series, followed by multi-stage verification and human-in-the-loop annotation. To represent these complex agentic trajectories consistently, we serialize all data with our XTML-based chat template (eXtensible Token Markup Language; see § F for details). Collectively, these steps yield a large-scale instruction dataset that endows Kimi K3 with adaptive reasoning, precise tool calling, and robust execution in long-horizon agentic scenarios. In addition, we apply quantization-aware training (QAT) from the SFT stage onward, with MXFP4 weights and MXFP8 activations (§ 4.1.4).

### 4.1.2 Reinforcement Learning

![](images/04040ef7af82f41a9d1205abccf01ae938b005c82416ad4cad80b432fed251cd.webp)

Figure 10: Scores and the average assistant steps across a variety of public and in-house evaluations during RL. By scaling RL FLOPs, tool-call steps scale up consistently, accompanied by a comprehensive improvement in the model’s overall capability.

While SFT provides a solid cold-start foundation, RL is critical to unlocking higher-order reasoning and execution capabilities. Rather than training specialized RL models for individual tasks, we scale RL across three broad domains, each encompassing a wide spectrum of sub-tasks, and train a single expert for each domain at every reasoning effort level: (i) *general tasks*, spanning general experience, vision, reasoning, faithfulness, search capabilities, and knowledge work tasks; (ii) *general agents*, spanning long-horizon assistant tasks, deep research, and paragraph-level writing; and (iii) *coding agents*, spanning software engineering (SWE), coding experience, kernel tasks, and web development. As shown in Figure 10, scaling RL FLOPs consistently improves a variety of capabilities across knowledge, reasoning, vision, general agent, and coding. Crossing these three domain experts with three reasoning effort levels in $\{\text{low}, \text{high}, \text{max}\}$ yields a total of nine expert models.

#### Algorithm

To mitigate the long-tail latency that intensifies in long-horizon tasks, we extend the *partial rollout* scheme from our synchronous RL framework . During the rollout phase of each iteration, we sample $K$ completions for each of $N$ prompts, maintaining an active workload of $N \times K$ trajectories. Rather than waiting for all rollouts to terminate, the generation phase pauses as soon as a fraction $\lambda \in (0, 1)$ of trajectories completes (i.e., $\lambda NK$), allowing policy optimization to proceed without execution stragglers. Paused rollouts are enqueued and prioritized for resumption at the start of the next iteration, powered by our sandbox infrastructure (§ 5.3.2). Once all $K$ responses for a prompt complete, they are immediately dispatched for policy optimization, which follows the algorithm in Kimi K2.5 . Under our partial rollout scheme, an individual long-horizon trajectory naturally spans multiple iterations, introducing data staleness that threatens training stability. Our policy optimization algorithm inherently tolerates such an extreme off-policy regime through a per-token regularization. By constraining policy updates within a localized neighborhood, this regularization enables the algorithm to robustly handle highly stale data and sustains training stability.

#### Reasoning Effort RL

To fine-tune reasoning effort while maximizing token efficiency, we implement a per-problem budget control mechanism during RL . We associate each problem $x$ with an initial token budget $b_0(x)$ estimated from the cold-start model, and override the task reward with $-1$ for trajectories whose total token budget $T(y)$ exceeds a scaled threshold $\tau \cdot b_0(x)$. For general tasks, $T(y)$ measures the number of thinking tokens, whereas for agentic tasks, $T(y)$ accounts for the cumulative output tokens, including both reasoning traces and tool-call arguments. Training follows a stage-wise curriculum over the budget multiplier $\tau$. We first train a *max-budget* variant with a relatively large $\tau$, while still capping the maximum budget to suppress excessive overthinking. We then anneal $\tau$ to smaller values to obtain the *high*- and *low*-effort expert models. The adjustment of $\tau$ is configured per domain under human-in-the-loop guidance. Trajectories produced by the resulting experts at all reasoning levels are jointly collected for supervised fine-tuning and multi-teacher on-policy distillation.

#### Agentic Generative Reward Model

For non-verifiable general tasks, we adopt an Agentic Generative Reward Model (GRM), retaining the tournament-style group reward with binary comparisons as in Kimi K2.5 . Beyond generic agentic capabilities for enhanced judgment, the agentic judge is required to follow a mandatory protocol: (1) read the outcome, product, or text output; (2) generate a rubric; (3) score each candidate against the rubric; and (4) record the rubric-assigned scores in a scorepad. To mitigate reward hacking toward increasingly verbose outputs, we apply a budget-based verbosity control analogous to the reasoning-effort control above: given an initial verbosity $\ell_0$ estimated from the cold-start model and a multiplier $\sigma$, a candidate whose output length exceeds $\sigma \cdot \ell_0$ automatically loses the binary comparison.

### 4.1.3 Multi-Teacher On-Policy Distillation

We adopt Multi-Teacher On-Policy Distillation (MOPD) to consolidate these domain-specialized capabilities across varying reasoning efforts into a unified model . During training, for a given domain $d$ and a sampled reasoning effort level $e \in \{\text{low}, \text{high}, \text{max}\}$, optimization is guided by the corresponding teacher model $\pi_{\text{teacher}}^{(d,e)}$ among the nine experts. Given an input query $x$ and the prefix response $y_{<t}$, the per-token OPD reward evaluated on $y_t$ between the teacher $\pi_{\text{teacher}}^{(d,e)}$ and the student $\pi_{\theta}$ is defined as: $$\begin{align}
r^{d}_{\mathrm{opd}}(y_t \mid e, x, y_{<t}) = \mathrm{clip}\left( \mathrm{sg} \left(\log \frac{\pi_{\text{teacher}}^{(d,e)}(y_t \mid x, y_{<t})}{\pi_{\theta}(y_t \mid e, x, y_{<t})} \right) , -R_{\max}, R_{\max} \right)\, ,
\end{align}$$ where $\operatorname{sg}(\cdot)$ denotes the stop-gradient operator, and $R_{\max} > 0$ is a clipping threshold to constrain extreme advantage signals, thereby stabilizing RL training. This dense reward signal seamlessly integrates into our RL framework, naturally enabling infrastructure-level optimizations such as partial rollout training for long-horizon tasks. While we also experimented with more fine-grained top-$k$ distillation objectives, we observed no clear advantage in either convergence speed or final performance in our setting.

### 4.1.4 Deployment-Aware Post-Training

#### MXFP4 Quantization-Aware Post-Training

To reduce memory footprint and serving cost at deployment, we quantize the MoE expert weights — which dominate the model’s parameter memory — to MXFP4 , with activations computed in MXFP8, while all non-expert components (attention projections, latent MoE projections, shared experts, and MoE routers) remain in higher precision. We perform quantization-aware training (QAT)  throughout the entire post-training stage, covering both SFT and RL, so that the model adapts to quantization-induced precision loss. During RL, rollout and training share the same quantization scheme — eliminating the train–inference mismatch.

#### Draft Model Fine-Tuning

Optimizing inference efficiency is crucial for serving complex, long-horizon agentic models. Kimi K3 is pre-trained with a multi-token-prediction (MTP) layer that mirrors the structure of a backbone block. As the draft model of EAGLE-3  comprises a single decoder layer whose structure matches the MTP layer, we fine-tune the pre-trained MTP layer into an EAGLE-3-style draft model, with the target model frozen and only the draft layer and its feature-fusion projection updated. Following the training-time test protocol of EAGLE-3, the draft is unrolled for seven steps during training; beyond the first step, where the target-side features of the newest position are unavailable, the draft consumes its own outputs from earlier steps, mirroring the recurrent drafting procedure at inference.

The draft input fuses low-, mid-, and high-level features of the target model, taken from the outputs of the 1st, 4th, and final AttnRes blocks, respectively (§ 2.2). These features are concatenated and projected to the hidden size by a bias-free matrix $\bm{W}_{\mathrm{E3}}$, initialized as $[\,\bm{0}\;\;\bm{0}\;\;\bm{I}\,]$ so that the fused representation coincides at initialization with the high-level feature $\bm{h}_{h}$ — the input on which the MTP layer was pre-trained — and gradually learns to incorporate the low- and mid-level features during fine-tuning.

The speedup of speculative decoding is governed by the per-token acceptance rate $\sum_{x \in \mathcal{V}} \min\!\left(p(x), q(x)\right)$ under lossless speculative sampling, where $p$ and $q$ denote the next-token distributions of the target and draft models. Since minimizing the conventional KL-divergence surrogate does not guarantee maximizing this rate for a capacity-limited draft model, we directly optimize the likelihood-based LK loss , the negative logarithm of the acceptance rate itself, $$\begin{equation}
    \mathcal{L}_{\mathrm{LK}}
    = -\log \sum_{x \in \mathcal{V}}
    \min\!\left(p(x), q(x)\right),
\end{equation}$$ with $p$ and $q$ evaluated at temperature 1 and no auxiliary ground-truth cross-entropy term. Draft fine-tuning follows the post-training QAT configuration (§ 4.1.4), with MoE expert weights in MXFP4 and their input activations in MXFP8, while non-expert modules remain in higher precision.

## 4.2 RL Task Synthesis and Agentic Environments

The effectiveness of our RL framework relies heavily on rich, diverse, and robustly verifiable environments. To support scalable training across complex long-horizon tasks, we design a series of specialized white-box environments and task synthesis paradigms.

### 4.2.1 Unified White-Box RL Environment

Training with a single fixed agent harness can cause a model to overfit to a particular tool schema, system prompt, context management mechanism, or interaction protocol. To address this, we develop a unified white-box RL environment that represents an agent harness as a collection of configurable, composable modules, including tool interfaces, system prompts, context management strategies, skills, memories, subagents, and other components. Composing these modules through configuration, the environment can instantiate mainstream harnesses such as Kimi Code , Claude Code , Codex , OpenClaw , and Hermes , as well as entirely new ones. During RL training, we dynamically construct different harness configurations for different task groups, exposing Kimi K3 to diverse combinations of these modules rather than the conventions of any single harness. The same abstraction also readily supports RL across various task domains, providing a scalable foundation for training more general-purpose agents.

### 4.2.2 Knowledge-Graph-Guided Task Synthesis

#### Motivation and overview

The quality and diversity of post-training tasks are largely determined by their source materials. Retrieval guided by fine-grained concepts surfaces specialized and underrepresented knowledge, while sampling across diverse concepts broadens domain coverage. To control both granularity and coverage at scale, we build a self-evolving, hierarchically organized knowledge graph that agents continuously expand through web-scale exploration across knowledge-intensive and coding domains. Figure 11 illustrates the task synthesis pipeline.

![](images/90d88ca40f672bf58f7082ecba75f6f5a64df2b46a060f9439f351a1532509ed.webp)

Figure 11: Overview of knowledge-graph-guided task synthesis. The hierarchically organized knowledge graph represents concepts at multiple levels, ranging from broad domains to fine-grained concepts. Related nodes are sampled to form a keyword set that guides the retrieval of publicly available source materials. For each synthesis instance, the system selects a task type and uses the retrieved materials to synthesize a corresponding task.

#### Agentic knowledge graph construction

We construct the knowledge graph as a directed acyclic graph through recursive, agent-driven expansion. The expansion process begins with a predefined set of coarse-grained seed nodes. An agent instance is then assigned to each node and performs multiple web searches to investigate the corresponding concept. Before adding new nodes, the agent explores the existing graph to identify equivalent or related concepts, reuse existing nodes where appropriate, and minimize duplication. Edges are always directed from the coarser concept to the finer one, regardless of which endpoint the agent discovers first. Newly added nodes are subsequently assigned to agents for further exploration. A branch stops expanding when the assigned agent determines that the current concept is sufficiently atomic.

#### Material retrieval and task synthesis

To target a desired distribution across domains and task types, the system samples nodes at varying levels of granularity, either individually or in related combinations. Keywords derived from the sampled nodes are combined with contextual information from their ancestors in the knowledge graph to formulate web queries. The retrieved real-world materials are assembled so that a synthesis agent produces training tasks of various task types.

### 4.2.3 Verifiable Problems in Agentic Environments

We train Kimi K3 on verifiable problems in agentic environments; representative examples include multi-step complex information searching, where the model plans its research, gathers evidence from the web step by step, and produces a verifiable answer; the real day-to-day work of professionals, such as investment banking, data analysis, and legal practice, where the model decomposes a complex request, operates domain tools in a sandbox, and completes a deliverable over dozens to hundreds of steps; and multi-step verifiable visual reasoning over STEM problems, visual puzzles, and chart understanding. Each visual-reasoning trajectory is generated in an agent environment equipped with a Python interpreter in an isolated sandbox: the model iteratively writes and executes code to crop, zoom, or transform the input image, perform precise computation, or verify intermediate results, and receives the execution outputs — including generated images — as new observations over multiple interaction steps. As the model learns to perform more image operations and collect more observations, its performance on complex visual reasoning tasks steadily improves.

### 4.2.4 Kernel Optimization Tasks

To strengthen Kimi K3’s GPU kernel optimization capabilities, we build a large-scale suite of kernel tasks ranging from single-operator kernels to fused mega-kernels, sourced from high-quality GitHub repositories such as Flash Linear Attention . The suite spans diverse GPU programming approaches, such as CUDA, Triton, CuTe DSL, Gluon, ThunderKittens , and TileLang , and covers widely used GPU architectures and numerical formats including BF16, FP8, and FP4. Rewards evaluate both correctness and performance: each kernel provides a PyTorch reference implementation, and solutions exceeding a predefined numerical error threshold receive zero reward. Performance is scored against an expert implementation, where matching it yields a reward of 0.5 and approaching the hardware roofline increases the reward toward 1. To ensure that rewards reflect genuine optimization, we develop a hacking-detection system that penalizes reward-hacking strategies such as CUDA graph replay, input caching, and precision reduction, and we continuously extend it with new safeguards as new hacking strategies are observed during Kimi K3’s development.

### 4.2.5 Personal Assistant Tasks

For long-horizon personal assistant tasks, we develop realistic mock implementations of widely used applications, such as Gmail, Notion, Slack, and Canvas. They preserve the core semantics of their real-world counterparts while enabling reproducible, large-scale interaction without external APIs or rate limits. Building on these mock applications, we design complex tasks inspired by real-world professional workflows in scenarios like human resources, legal services, and finance. In each task, the agent operates in a persistent, evolving environment over multiple simulated days and encounters dozens of interdependent events distributed across applications. A single rollout may involve up to thousands of tool calls and millions of context tokens. Each event carries its own evaluation criterion, assessed by deterministic rules or LLM-based evaluators. The initial workspace is constructed by agents that autonomously search the web for reference materials and transform them into a coherent, task-relevant environment. We also extend our RL framework to support such living environments, modeling complex event streams and the induced world-state transitions.

### 4.2.6 Autonomous Execution Tasks

We introduce Autonomous Execution Tasks (AET), an environment paradigm that trains long-horizon agent intelligence through verify-in-the-loop optimization. Each task specifies an initial state, a constrained goal, a tool-based action space, execution budgets, and an independent verifier. Agents see only the objective, context, constraints, and verification interfaces, without reference trajectories or predefined procedures, and must autonomously perform task decomposition, tool selection, planning, error recovery, and termination. Rewards are grounded in the verifier’s evaluation of the final environment state rather than the agent’s self-reported completion. We design multiple types of verifiers that support diverse environments, including black-box system replication (Figure 12), quantitative factor discovery, and tax auditing. In each environment, agents iteratively submit solutions, receive verifier feedback, and refine their strategies, training a general loop of hypothesizing, acting, analyzing feedback, and adapting. Reward hacking is mitigated by isolating agents from verifiers, pairing public verifiers that offer diagnostic feedback with hidden verifiers that evaluate held-out scenarios, and applying penalty-based rewards under limited submission budgets.

![](images/9b35e7c53f60eada3b225ef106ad7b984bd8a3ae093e377d1589f508fec45d7d.webp)

Figure 12: Completion curves on Camera Repair Management System, a black-box system replication task in which the agent reconstructs a hidden 3D-camera repair system as a web application through oracle queries. Completion denotes verifier-assessed task progress.

### 4.2.7 Web Development Tasks

We construct a diverse suite of expert-curated web development tasks covering typical scenarios. Inputs range from one-line scene descriptions to multi-paragraph specifications; artifacts span websites, interactive games, 3D/WebGL scenes, data visualization, SVGs, and full-stack applications. Every task runs in a containerized sandbox and is rolled out under diverse agent scaffolds rather than a single fixed harness, to promote cross-scaffold generalization. Rewards consist of two components: deterministic checks and model judging by an internal reward model. Deterministic checks functionally test application behavior, and score structural and pixel-level similarity for tasks that replicate a reference. The reward is zeroed when a project fails to build, runs with errors, or fakes rather than implements the artifact. Model judging uses other models to perform source code inspection or to look at and interact with the output artifact.

# 5 Infrastructure

Kimi K3 combines three system challenges rarely encountered in a single model: hybrid KDA attention, 3T-class sparse multimodal training and inference, and million-token agentic workloads. Our infrastructure is co-designed with these challenges across the model lifecycle. At the architecture level, high-performance KDA kernels and Context Parallelism make the recurrent formulation efficient within and across devices, in both training and inference. During pretraining, balanced expert execution, reduced memory footprint, and communication-overlapped scheduling sustain high utilization at scale. During 1M-token agentic RL, hierarchical state management and resumable sandbox execution preserve long trajectories across iterations. Finally, state-aware KDA prefix caching, specialized inference kernels, and cache- and budget-aware scheduling translate these efficiencies into predictable production serving.

## 5.1 Algorithm-System Co-Design for KDA

KDA replaces the growing key–value cache of softmax attention with a fixed-size recurrent state $\mathbf{S}\in\mathbb{R}^{d_k\times d_v}$ (§2.1.1), whose serial update poses challenges in parallel execution, in exchange for a fixed-size state that is cheap to transfer and reuse. The designs below address the first property and exploit the second at two levels of execution, with fused kernels within a device and KDA Context Parallelism across devices.

### 5.1.1 KDA Kernels across Regimes

The serial dependence of the KDA state is at odds with the GPU’s preference for wide, uniform parallelism, and it manifests as a different bottleneck in each execution regime. We design a dedicated kernel for each regime.

#### Chunkwise kernel for training and prefill

The chunkwise form of KDA is parallel within each chunk but serial across chunks, since the recurrent state must propagate from chunk to chunk. Executed naively, these two phases alternate, leaving the SMs idle during the serial propagation. We therefore develop FlashKDA , a CUTLASS-based chunkwise kernel that overlaps intra-chunk computation with cross-chunk state propagation. The kernel decomposes the work into token-parallel stages and a head-parallel recurrence, each scheduled and tuned independently, and substantially outperforms the Triton reference implementation. FlashKDA serves both training and inference prefill and is auto-dispatched as a backend of flash-linear-attention .

#### Intra-device context parallelism for long-context prefill

Tensor parallelism partitions heads across devices but never shortens the recurrence, so under pure TP deployment, prefilling an ultra-long sequence leaves most SMs idle when each rank holds only a few heads. The key observation is that the state transition of each segment can be evaluated independently of the incoming state and composed exactly afterward. An automatic SM-level context-parallel (CP) planner  therefore partitions the sequence across the SMs of a single rank, evaluates the segment transitions in parallel, and merges them to recover each segment’s exact initial state. In contrast to the cross-device KCP of §5.1.2, this parallelism is entirely intra-device and incurs no cross-device communication.

KDA decoding presents challenges distinct from those encountered during training and prefill. We discuss these challenges in detail in §5.4.2.

### 5.1.2 KDA Context Parallelism

The communication overhead of context parallelism differs fundamentally between softmax and linear attention. Softmax attention requires ranks to exchange key–value blocks whose size grows with the sequence length . Linear attention instead carries the preceding context in a fixed-size recurrent state $\mathbf{S}\in\mathbb{R}^{d_k\times d_v}$. Prior context-parallel methods exploit the additive recurrence of vanilla linear attention by computing, on each rank, the state that the local tokens generate from $\mathbf{S}=\mathbf{0}$ and summing these local states over the preceding ranks to recover the incoming state .

This direct summation, however, is insufficient for KDA. Recall from Eq. 1 that KDA updates its state as $\mathbf{S}_t=\mathbf{M}_t\mathbf{S}_{t-1}+\beta_t\bm{k}_t\bm{v}_t^{\top}$, where $\mathbf{M}_t:=\left(\mathbf{I}-\beta_t\bm{k}_t\bm{k}_t^{\top}\right)\operatorname{Diag}(\bm{\alpha}_t)$. KDA’s delta rule applies the token-dependent matrix $\mathbf{M}_t$ to the incoming state before adding the current write. Consequently, the effect of a local sequence segment depends on the state entering that segment and cannot be determined from the state computed with $\mathbf{S}=\mathbf{0}$ alone.

To preserve this dependence, we introduce KDA Context Parallelism (KCP), which decomposes the effect of each segment into two locally computable quantities, a cumulative transition acting on the incoming state and a state generated locally from zero. Following the chunkwise notation of §2.1.1, we write $\mathbf{S}_{[i]}^{t}$ for the recurrent state within the segment of rank $i$ after $t$ local tokens, so that $\mathbf{S}_{[i]}^{T_i}$ denotes the state leaving rank $i$ and entering rank $i+1$. We write $\widetilde{\mathbf{S}}_{[i]}^{t}$ for the state of the same recurrence started instead from $\mathbf{S}=\mathbf{0}$. For an arbitrary state entering the $(i+1)$-th of $P$ context-parallel ranks, the state after $t$ local tokens is $$\begin{equation}
    \begin{aligned}
        \mathbf{M}_{[i+1]}^{t \leftarrow 1}
        := \prod_{r \leftarrow 1}^{t}\mathbf{M}_r \in \mathbb{R}^{d_k\times d_k},
        \qquad   \mathbf{S}_{[i+1]}^{t}
         & =\widetilde{\mathbf{S}}_{[i+1]}^{t} + \mathbf{M}_{[i+1]}^{t \leftarrow 1}\mathbf{S}_{[i]}^{T_i}                                                                                                                                    \\
         & = \widetilde{\mathbf{S}}_{[i+1]}^{t} + \mathbf{M}_{[i+1]}^{t \leftarrow 1}\sum_{j=1}^{i}\Big(\prod_{l \leftarrow j+1}^{i}\mathbf{M}_{[l]}^{T_l \leftarrow 1}\Big)\widetilde{\mathbf{S}}_{[j]}^{T_j}\in \mathbb{R}^{d_k\times d_v}.
    \end{aligned}
\end{equation}$$

width=

where $\mathbf{M}_{[i+1]}^{t \leftarrow 1}$ denotes the cumulative transition of the first $t$ local tokens. The first term contains the state generated by the local tokens, whereas the second term propagates the context from preceding ranks through the local KDA updates. At $t=T_{i+1}$, both quantities $\mathbf{M}_{[i+1]}^{T_{i+1} \leftarrow 1}$ and $\widetilde{\mathbf{S}}_{[i+1]}^{T_{i+1}}$ can be computed using only the local tokens, before $\mathbf{S}_{[i]}^{T_i}$ is available, and are the fragments each rank exchanges with the others.

The summation in Eq. 19 shows that every state is composed purely from locally computed fragments. These rank-level updates compose associatively, so the incoming state of each rank can be recovered by a prefix scan . Each rank first computes $\mathbf{M}_{[i]}^{T_i \leftarrow 1}$ and $\widetilde{\mathbf{S}}_{[i]}^{T_i}$ locally, then exchanges both tensors with one `all-gather` .[^2] After the `all-gather`, rank $i+1$ reconstructs $\mathbf{S}_{[i]}^{T_i}$ by processing preceding fragments of the same document in order, starting from $\mathbf{S}=\mathbf{0}$ and applying $\mathbf{S}\leftarrow\mathbf{M}_{[j]}^{T_j \leftarrow 1}\mathbf{S}+\widetilde{\mathbf{S}}_{[j]}^{T_j}$ at each fragment. Therefore, KCP requires only a fixed-size `all-gather` for recurrent-state synchronization and achieves linear compute scaling.

## 5.2 Infra for 3T-class Pre-Training

Kimi K3 pre-training combines Pipeline Parallelism (PP) with virtual stages (VP) , Expert Parallelism (EP) , ZeRO-1 Data Parallelism , Pipeline ZeRO-2 gradient sharding , and Context Parallelism (CP, §5.1.2) . The MoE layers employ shared experts replicated across EP ranks, and the all-to-all communication for expert dispatch and combine is overlapped with computation to hide its latency.

Natively multimodal pre-training at the 3T-class poses three critical problems: (i) token loads are imbalanced across EP ranks; (ii) activations, gradients, and optimizer states exceed the memory budget; and (iii) the vision encoder’s highly variable computation is exposed on the critical path. The following subsections address these problems in turn: perfectly balanced expert-parallel MoE training (§5.2.1), memory-efficient training (§5.2.2), and multimodal encoder optimization (§5.2.3). Fig. 13 illustrates the resulting execution schedule.

![](images/492ce96a63033a47ca8c92dd93f3ebb324d59f14c877bff51f62e6fbf879322a.webp)

Figure 13: Computation, communication and offloading overlapped in different PP phases.

### 5.2.1 Perfectly Balanced Expert-Parallel MoE Training

In conventional EP schemes, token loads are imbalanced across ranks. The resulting computational imbalance degrades training throughput, and the dynamically varying shapes of routed-expert activations cause substantial memory fragmentation. We therefore propose MoonEP[^3], an EP scheme that achieves perfect load balance with dynamic redundant experts. MoonEP preserves the overall computation flow of conventional schemes such as DeepEP  and additionally introduces online planning and migration of redundant experts. In the forward pass, we plan the redundant experts from the router outputs of the current micro-batch and layer and prefetch them before the routed-expert computation. In the backward pass, we stage their gradients in a local reduce buffer and, once the computation completes, reduce them back to the gradient buffers of their home ranks.

#### Perfect balance with bounded redundant experts

MoonEP requires every rank to receive exactly $S \times K$ tokens, where $S$ is the sequence length and $K$ is the number of experts selected per token, so that all ranks perform identical amounts of computation. The key question is how many redundant experts suffice to guarantee such a balance. Let $E$ be the number of experts and $R$ the EP size. We prove that a balanced plan always exists with at most $E/R$ redundant experts per rank and that this bound is essentially tight (§ E). Reserving $E/R$ redundant-expert slots per rank therefore guarantees that planning always admits a feasible solution, so training is never interrupted. In contrast, prior work such as ECHO  and UltraEP  presets the number of redundant experts or imposes a per-rank token cap. Training is then forced to stop whenever no feasible plan exists within the cap, and the cap itself requires manual tuning while still leaving residual imbalance.

#### Online planning

Computing the exact optimum at every training step is prohibitively expensive. We therefore compute exact solutions offline with integer linear programming (ILP) for representative cases as references and design a GPU planning kernel that is near-optimal, incurs negligible overhead, and always respects the $E/R$ upper bound.

#### Zero-copy communication

Perfect balance also simplifies the communication path. We implement a fused permute/unpermute operator in which the planning kernel precomputes the destination of every token, so tokens are sent directly to their expert-grouped positions on remote ranks, and views of the communication buffer are returned directly to the computation, eliminating intermediate copies. Under worst-case imbalance, supporting the same copy-free data path in DeepEP requires a communication buffer of size $S \times K \times R$, whereas MoonEP requires only a fixed $S \times K$ buffer owing to the perfect balance.

#### Sync-free execution with static shapes

In conventional MoE implementations, the per-expert token counts vary across steps and layers, and the host must synchronize with the device at every layer to obtain the actual computation shapes before launching the expert computation, stalling the pipeline between layers. With perfect balance, every rank receives exactly $S \times K$ tokens and the computation shapes of all layers are statically known. This eliminates the per-layer MoE host synchronization and alleviates the host-side kernel-launch overhead.

#### Expert-GEMM scheduling and overlap

Even with the aggregate load perfectly balanced across ranks, the per-expert token counts within each rank remain skewed, and a fixed-order, workload-oblivious schedule turns this skew into an imbalanced makespan across SM workers. We therefore schedule the routed-expert GEMM with a workload-aware scheduler that adapts its parameters to the current token distribution before launch and keeps them fixed during execution. A lightweight heuristic selects these parameters using an analytical cost model of hardware metrics, with key coefficients calibrated through offline autotuning. For the shared experts, we dispatch their GEMMs to a separate stream so that they overlap with other kernels.

### 5.2.2 Memory-Efficient Training

#### Unified activation manager

We design a unified storage abstraction for activations, in which every tensor saved for the backward pass is associated with a pluggable storage backend. Recomputation, quantization, and offload/remote-offload are merely storage policies under this abstraction and can be freely composed at tensor granularity; policies are declared via lightweight annotations on tensors, fully decoupled from the model code. Recomputation is performed at function granularity, which supports cross-layer recomputation. In our implementation, all GPU memory is allocated on the main compute stream and managed within a single memory pool, avoiding multi-stream fragmentation and host-bound overhead; activations are prefetched back at layer granularity and overlapped with computation, introducing negligible extra overhead. In Kimi K3, most activations use block-wise FP8 quantization  combined with offload/remote-offload, and element-wise operators are configured with recomputation.

#### Memory-efficient MoE

In the native MoE implementation, the gradient computation of permuted probs depends on the forward output `output`. Inspired by SonicMoE , we rewrite this gradient through a mathematical transformation into a form that depends only on the intermediate activation `act_output` and the upstream gradient `doutput`, eliminating the backward dependency on `output` at the cost of an additional lightweight element-wise computation. Furthermore, in the forward pass of the group GEMM, we save only the input of the dispatch operation; during the backward pass, the input of the group GEMM is recovered by recomputing dispatch. As shown in Fig. 13, the communication introduced by this recomputation can be overlapped with part of the group-GEMM backward computation, eliminating this portion of activation storage at a negligible cost.

#### Memory-efficient Attention residual

For the attention residual, we design a companion optimization based on Block AttnRes. The block representation is generated once at the boundary layer and shared by all subsequent layers, residing directly on the GPU. The AttnRes computation is entirely wrapped with checkpointing, so the activation saved for the backward pass at each layer is identical to that of the standard residual architecture. For pipeline parallelism, we adopt cache-based pipeline communication , in which only newly generated blocks are incrementally transferred between stages and released as soon as the micro-batch finishes, reaching the theoretical lower bound on memory footprint.

#### Balancing activations across PP ranks

Under interleaved 1F1B pipeline parallelism, activations are unevenly distributed across PP ranks due to pipeline warmup, and the number of resident activations decreases as the PP rank increases. To avoid out-of-memory (OOM) errors, we remotely offload activations to the memory of other PP ranks using the Mooncake Transfer Engine , achieving balanced activation memory across PP ranks.

#### Pipeline ZeRO-2 gradient sharding and offloading

Beyond activations, we use Pipeline ZeRO-2 gradient sharding  to shard gradients across data-parallel (DP) ranks. Furthermore, we store the sharded gradients in CPU memory to reduce peak GPU memory usage, while keeping the double grad buffer on the GPU. After gradients are reduced across DP ranks into the double grad buffer, they are accumulated into the CPU shards.

#### P2P-based Muon orthogonalization

The distributed optimizer shards parameters evenly across DP ranks, whereas the Newton–Schulz orthogonalization in Muon requires the full parameter matrix, necessitating a communication step to gather complete parameters before each update. The naive approach performs an all-gather over the entire parameter buffer on every rank , which incurs a substantial memory footprint on top of making communication the primary bottleneck at scale. Instead, each rank retrieves only the shards of its locally owned parameters via peer-to-peer (P2P) communication with the corresponding owner ranks, eliminating the full-parameter buffer and reducing both memory usage and communication volume. Communication and computation are further pipelined at the granularity of model-chunk buffers, hiding the communication overhead.

### 5.2.3 Multimodal Encoder Optimization

#### Dynamic CP in multimodal encoder

In long-context multimodal training, large images and long videos substantially increase the computation time of the vision encoder and cause significant load imbalance across devices. To address this, we extend context parallelism to such large samples. A single large image is partitioned along the patch dimension across multiple devices, and attention is computed by gathering key–value pairs (gather-KV) across CP ranks. In addition, we divide each CP group into several sub-CP groups and distribute multiple large images across them in a load-balanced manner, preventing the communication fraction from growing with scale. This reduces both the encoder latency of large visual samples and the cross-device load imbalance, allowing the remaining encoder computation to be hidden in pipeline bubbles.

#### Encoder computation in PP bubbles

In Kimi K2.5, we introduced the Decoupled Encoder Process (DEP) , which splits ViT and text training into separate stages and balances vision forward and backward passes across PP stages. We observe that, under the interleaved 1F1B pipeline schedule, the text forward passes of the first PP micro-batches are all scheduled at the very beginning, while the text backward passes of the last PP micro-batches finish only at the very end. We therefore further decompose the ViT computation . The ViT forward passes of the first PP micro-batches are executed synchronously upfront, the remaining forward passes are scheduled into pipeline bubbles, and the backward passes are handled analogously. As a result, most of the ViT computation is hidden within pipeline bubbles, largely eliminating the effective overhead of the vision encoder.

## 5.3 Infra for 1M Agentic RL

Scaling agentic RL for a model as large as Kimi K3 to million-token contexts under a bounded compute budget makes resource efficiency a first-order goal. We therefore develop long-context RL infrastructure for efficient training and rollout, together with high-performance, resumable sandboxes for long-horizon environment interaction.

### 5.3.1 Long-context RL infrastructure

We adopt co-located RL training to keep each 1M-context Kimi K3 RL experiment within a few hundred GPUs, and use partial rollouts  to reduce tail latency from ultra-long trajectories. This design improves hardware utilization, but long-context rollouts introduce extra DRAM demand for KV-cache retention, which competes with training-side states. Further, achieving high efficiency for both prefill and decoding requires careful prefix management and request scheduling.

#### External KV cache pool

At 1M-context multi-step rollout, a prefix KV-cache miss is extremely expensive. Partial rollout exacerbates this issue at the beginning of each iteration, due to many unfinished long prefill requests from the previous iteration arriving at the same time. Speculative decoding further accelerates request turnover within relatively fixed tool-call intervals, increasing prefix-block churn. These issues can trigger preemption and lower the cache hit rate, which is critical for long-context RL.

We therefore decouple prefix retention from GPU residency with a write-back design. Active decoding blocks remain in GPU KV cache, while reusable idle prefixes are written back to an *external KV cache pool* in CPU DRAM only when it is evicted from GPU, and is prefetched back before the next reuse. KDA states are offloaded and prefetched together with the corresponding MLA KV cache blocks, keeping their lifecycles aligned. Compared with a write-through strategy, this policy incurs CPU DRAM usage and transfer bandwidth only for prefixes that leave the active decode path, avoiding redundant CPU copies of blocks that are still resident and active on GPU.

To provide sufficient DRAM for the external pool, we offload training states (model weights and optimizer states) to NVMe after a training iteration finishes. After a rollout iteration, the pool is released to avoid contention with training workloads.

#### Rollout auto-throttling scheduler

In multi-step rollout, contexts grow progressively as the trajectory advances, making fixed concurrency based on the full-trajectory average length both hard to estimate and overly conservative early on. Conversely, setting concurrency too high creates KV cache pressure in later stages and can trigger preemption. We therefore design an auto-throttling mechanism at the LLM request scheduling layer, using runtime signals such as active request count, queued request count, and KV cache utilization to dynamically control how many requests are sent to the inference engine. This keeps early rollout well utilized while reducing concurrency as KV cache pressure rises, avoiding both under-saturation and overload without manual tuning.

#### Gradient-buffer reuse for non-policy model forwarding

RL loss computation often requires forward-only non-policy models, such as reference models, whose weights are too large to keep resident on GPU. We keep these weights in CPU memory and materialize them only when needed, backing their parameter tensors with the policy model’s FP32 gradient-buffer storage. This reuses existing GPU memory without extra allocation or fragmentation, and remains safe because the buffers are overwritten when real gradients are later computed.

With ZeRO-2 gradient sharding and offloading (§ 5.2.2), each GPU retains gradient buffers for only two VPP chunks in Kimi K3 RL training. We stream reference weights into these slots chunk by chunk: one slot is used for the current forward computation while the other prefetches the next chunk, hiding copy overhead without increasing GPU memory.

### 5.3.2 Sandbox Infrastructure

We employ multiple sandbox runtimes to support the diverse requirements of Kimi K3 post-training and evaluation, including a traditional container-based runtime, a GPU sandbox runtime, and, most notably, a new microVM-based sandbox runtime called AgentENV.

AgentENV[^4], developed in collaboration with our partners, is a sandbox system specifically designed for agentic AI workloads. It is built around three core design goals:

- **High-fidelity isolated sandbox runtime** As agents become more capable and tasks more difficult, they tend to explore more aggressively and may even attempt reward hacking. On the one hand, this poses unique security challenges: in our early experiments with traditional container-based sandbox runtimes, we observed several kernel panics and deadlocks caused by unintended agent operations. On the other hand, we want to permit as much exploration as possible so as not to constrain agent capability, and complex tasks require a sandbox close to a real-world environment — for example, agents should be able to mount disks, run containers, or even launch virtual machines at will. By running isolated microVMs with Firecracker , AgentENV provides a level of isolation and fidelity that container-based runtimes cannot match.

- **Flexible sandbox life-cycles for agentic RL** At the low level, AgentENV supports incremental checkpointing and resuming of sandbox states, where only memory pages dirtied since the last checkpoint are saved during checkpointing, achieving checkpoint and resume latencies as low as 133 ms and 49 ms, respectively. On top of this, AgentENV provides three high-level operations that help improve agentic RL efficiency. **(a) Pause and Resume**: a paused sandbox consumes no memory or CPU resources; a sandbox can therefore be paused while the agent is waiting for the model’s inference result, which can account for as much as 98% of the sandbox lifetime. **(b) Fork**: fork creates a new sandbox from the exact state of the original one while keeping the original running, which is useful for reward judging without side effects. **(c) Snapshot**: snapshots of a sandbox can be saved at regular intervals for error recovery.

- **High efficiency and high density** In our workloads, tens of thousands of sandboxes, each with a unique set of images, may need to be created within seconds. We adopt OverlayBD  as the image format, together with a custom ublk driver implementation, storage-layer sharing, and P2P transport, achieving sub-second launch latency at large scale. We further reduce memory usage with copy-on-write memory and page-cache optimizations, achieving a memory overcommit ratio of up to 6.5$\times$ in real workloads.

Throughout Kimi K3’s training and evaluation, a total of 51,219,741 sandboxes across 1,505,678 images were created.

## 5.4 Inference and Online Serving

Serving Kimi K3 exposes the same challenges from the production side: the hybrid KDA–MLA architecture maintains two fundamentally different caches that must be managed jointly at million-token contexts, its new modules and highly sparse experts demand kernels tailored to each, and production traffic mixes requests whose per-request cost spans three orders of magnitude. The designs below address these challenges at three levels. At the engine level, a KDA-aware prefix cache packs the fixed-size recurrent state into the same paged pool as the MLA KV cache and keeps long prefixes reusable across requests. At the device level, dedicated kernels for KDA decoding, Block AttnRes, and the sparse latent MoE minimize per-token latency and memory traffic. At the fleet level, cache-aware affinity scheduling and budget-based admission control translate these efficiencies into predictable serving.

### 5.4.1 KDA-Aware Prefix Cache Management

The hybrid architecture in Kimi K3 complicates prefix caching: the KDA recurrent state and the MLA KV cache differ fundamentally in size and lifetime, yet a cached prefix is reusable only when both can be restored together at the same boundary. We therefore design a KDA-aware prefix cache that manages the two cache types jointly—from a unified paged layout to fine-grained prefix reuse and consistency under concurrent scheduling—keeping million-token prefixes cheap to retain and reusable across requests.

#### Unified cache layout for hybrid KDA–MLA attention

Each Kimi K3 block consists of three KDA layers and one Gated MLA layer, whose caches differ fundamentally. The MLA KV cache grows with sequence length and is paged per token, whereas the KDA recurrent state is fixed in size with a single copy per request. Maintaining a separate manager for each would duplicate the allocation, eviction, and transfer logic. We therefore pack KDA states into the same paged block pool as MLA KV, unifying pages to the same byte size so that both page types share one implementation of allocation, reference counting, and eviction. Within a page, the states of all heads are stored contiguously head by head, so that each head’s byte stream is self-contained and serves as the minimal unit of cross-node transfer. Under prefill/decode disaggregation, when prefill and decode nodes adopt different TP degrees, re-layout is performed on the transfer path with zero GPU-side reshuffling. This asymmetry proved useful during development: any type-confused access yields garbage rather than plausible data — a zero-overhead sanity check on the pooled layout.

#### KDA prefix cache optimization

Block-hash-based prefix caching reuses the KV cache at the granularity of one physical block: only complete blocks are hashed, so only block-aligned prefixes are reusable.

This coupling breaks down in Kimi K3. Block-hash matching requires one block size shared by all layers, and a prefix hit is reusable only if the KDA state at the hit boundary has been persisted. A KDA layer maintains a single large recurrent state per sequence rather than per-token entries, so state snapshots are affordable only at sparse boundaries; the shared block size is therefore forced to 1024–6144 tokens—and, since hashing is tied to the storage block, the hash granularity as well, although MLA’s per-token entries alone would tolerate much finer blocks. At such a coarse granularity caching is nearly useless: requests shorter than one block can never be reused, and chunked prefill exports no cacheable prefix until it crosses a full block boundary.

Figure 14: **Fine-grained prefix caching within a physical cache block.** A 6144-token physical block contains twelve 512-token hash blocks, with cached MLA blocks shown in blue and empty blocks in light gray. The markers below show the KDA checkpoint status at each hash boundary. An open circle (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>∘</mi><annotation encoding="application/x-tex">\circ</annotation></semantics></math>) denotes a boundary without a stored checkpoint, a gray dot (<span style="color: black!55"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>•</mi><annotation encoding="application/x-tex">\bullet</annotation></semantics></math></span>) denotes a persisted KDA checkpoint, and an orange dot (<span style="color: orange!90!black"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>•</mi><annotation encoding="application/x-tex">\bullet</annotation></semantics></math></span>) marks the checkpoint hit at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>B</mi><mo>=</mo><mn>2560</mn></mrow><annotation encoding="application/x-tex">B=2560</annotation></semantics></math>. Persisted checkpoints are sparse and typically coincide with conversation-turn boundaries. The request reuses the five MLA hash blocks and the KDA checkpoint at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>B</mi><annotation encoding="application/x-tex">B</annotation></semantics></math>, then resumes prefill without recomputing <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">[</mo><mn>0</mn><mo>,</mo><mi>B</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">[0,B)</annotation></semantics></math>.

We therefore decouple the two granularities. Prefix hashing runs on fine *hash blocks* (e.g., 512 tokens) inside MLA pages, while the physical block remains the coarse allocation unit. Alignment runs the other way for KDA: checkpoints of the recurrent state are saved only at (a sparse subset of) MLA’s hash endpoints—the only positions a lookup can ever reference.

During prefill, a partially filled MLA page is registered in the prefix-cache index under the chained hash of its last complete hash block, where each hash covers all preceding hash blocks so that matching an endpoint certifies the whole prefix up to it; the registered endpoint advances as the page fills. Meanwhile, after each forward pass, the KDA kernel persists the recurrent state at the last hash-aligned position processed. Checkpoints are large, so intermediate checkpoints superseded as the request advances are recycled, while those at conversation-turn boundaries are retained for cross-request reuse. Cached checkpoints are read-only snapshots: a hit restores the state by copying it into the request’s private running state before the next forward pass, and new checkpoints are written to fresh slots, so a checkpoint visible to other requests is never mutated in place.

Lookup proceeds in two stages (Fig. 14). The MLA stage matches whole physical blocks by chained hash and, at the first missing block, falls back to the hash endpoints inside it, so partially filled pages remain hittable. The KDA stage then requires a checkpoint at the candidate boundary in every KDA cache group, each of which maintains an independent recurrent state. The hit is the longest boundary satisfying both stages—always a multiple of the hash block, and never required to be a multiple of the physical block. In Fig. 14, a request whose first 2800 tokens match the cached prefix hits at $B=2560=5\times512$, deep inside a 6144-token physical block, and resumes prefill from token $B$ instead of recomputing $[0,B)$.

#### Consistency under concurrent scheduling

The remaining design points are each dictated by a concrete failure mode of sharing partially filled blocks, in a setting where a hit block is at once a shared cache entry and the growth point of a private request, and where the MLA and KDA cache groups must agree on every hit boundary. First, all cache groups draw blocks from one shared free list, so allocating a private copy for one group could evict a block that another group has just hit; every hit block is therefore pinned across all groups before anything is allocated. Second, the copy into the private block executes on the GPU immediately before the forward pass, so a block allocated or registered within the current scheduling step would still hand the previous owner’s bytes to a reader; such blocks are excluded from matching until their copies land. Third, a checkpoint can restore a request only if it exists in every KDA group, so evicting one group’s checkpoint atomically invalidates its siblings — a checkpoint is either hittable in every group or in none. With these mechanisms, every registered state always corresponds to exactly its declared token prefix, and prefix caching for hybrid KDA–MLA models reaches the same generality as for full-attention models: any shared prefix is reusable at any 512-token boundary, independently of request length, chunking, or scheduling interleaving.

### 5.4.2 High-Performance Kernels

Kimi K3 introduces several new architectural modules: KDA (§2.1.1), Block AttnRes (§2.2), and Stable LatentMoE (§2.3). We optimize the kernel implementation for each.

#### KDA

Compared with KDA prefill (§5.1), KDA decoding presents a distinct set of challenges: the primary bottleneck shifts from exploiting parallelism to efficiently managing the evolving recurrent state, which is updated in place at every decoding step. This in-place update becomes problematic in MTP-based speculative decoding: if verification rejects a subset of the drafted tokens, the state has already advanced beyond the last accepted token and cannot be trivially rolled back. Maintaining a state snapshot for each draft position would enable rollback, but would also multiply state traffic — a cost that dominates at the large batch sizes typical of online serving.

The state after any accepted draft prefix, however, is fully determined by the projected inputs of the draft tokens, which are far smaller than the state itself. We therefore cache only these projected inputs, rebuild the states of accepted tokens on-chip, and write back the states of the verified and bonus tokens, a design independently proposed in the concurrent work ReplaySSM . The replayed tokens, the bonus token, and the next draft window share one recurrent loop inside a single fused kernel covering short convolution, input normalization, gating, the KDA recurrence, and output normalization. Verification latency grows sub-linearly with the number of tokens verified and remains below that of state-caching baselines. Because the projection caches never leave the decode stage, prefix caching and prefill–decode disaggregation operate on the same payload as in non-speculative serving.

#### Block AttnRes

Block AttnRes  follows a two-phase schedule: a batched inter-block pass reads the cached block representations once per block, after which each layer folds in the intra-block partial sum through an online-softmax merge . Memory access accounts for a substantial fraction of the cost of these kernels in both prefill and decoding, so our optimizations in both stages focus primarily on memory efficiency.

For prefill, materializing the block representations on every tensor-parallel (TP) rank would incur substantial redundant memory consumption. We therefore adopt sequence parallelism (SP) for activations: the TP all-reduce is decomposed into a reduce-scatter and an all-gather, with the intra-block kernel inserted between the two collectives, operating on the sequence-sharded hidden states so that the block representations of each token are materialized on exactly one rank. This eliminates the additional memory consumption and reduces the I/O overheads of Block AttnRes during prefill.

For decoding, we launch the inter-block kernel on a side stream so that it overlaps with independent computation on the main stream. The intra-block kernel is instead streamlined through fusion: the merging of the AttnRes output with its partial-sum update, together with the subsequent RMSNorm, is fused into the preceding TP all-reduce, eliminating a dedicated kernel for the intra-block phase. Together, these optimizations hide the latency of the inter-block pass and reduce the memory traffic of the intra-block phase.

#### Stable LatentMoE

Stable LatentMoE increases both the total number of experts and the number of activated experts per token. The resulting growth in both the expert space and the per-token expert count raises scheduling and coordination overheads, making it difficult for conventional MoE kernels to sustain high hardware utilization. These challenges motivate dedicated kernel optimizations for this module.

To mitigate the overhead of the latent GEMMs, we adopt three optimizations. First, we fuse the latent down-projection with the MoE router into a single GEMM. Second, we shard latent weight matrices across ranks and fuse the output all-gather into the GEMM epilogue using multimem store instructions. Finally, we overlap the resulting communication with other operators, such as the shared-expert computation. Together, these optimizations eliminate redundant weight traffic and duplicated computation, while hiding the communication latency behind computation.

For routed experts, at small batch sizes, the group GEMMs reduce to memory-bound streaming of weight matrices — a regime for which conventional tile-centric kernels are poorly suited due to their compute-oriented design and preprocessing overheads. We instead build the MoE decoding kernel upon the token-centric design of WarpDecode , in which each warp is responsible for one output neuron and streams the associated weights directly from memory. To further increase parallelism, we subdivide each warp into finer-grained lane teams, each processing a disjoint subset of experts, followed by a warp-wide reduction of the partial results. In addition, the weight layout is permuted offline at a one-time preprocessing cost, substantially reducing the runtime dequantization overhead.

### 5.4.3 Fleet-Level Scheduling

Beyond a single serving instance, the challenge shifts from per-request efficiency to predictability: a prefix-cache miss costs orders of magnitude more than a hit, and a burst of million-token requests can starve short ones. We propose two fleet-level scheduling policies to address this: cache-aware affinity scheduling routes each session to the cluster holding its prefix cache while bounding the cost of cluster failures, and budget-based admission control grants each request class its own resource budget so that bursty long-context traffic cannot degrade system-wide SLOs.

#### Cache-aware affinity scheduling

At 1M context, a typical coding input carries a prefix of 400K tokens but requires a prefill increment of only 4K tokens, so a prefix-cache hit avoids re-prefilling the entire prefix and is orders of magnitude cheaper than a miss. We therefore route each request to the cluster that holds its prefix cache, as moving the cache to another cluster would require transferring it over inter-cluster links far slower than the intra-cluster fabric. This cache-aware affinity, however, binds each session to a single cluster, whose failure would interrupt all sessions bound to it. Consistent hashing therefore pins each session to two clusters, a primary that serves its traffic and a pre-assigned secondary that takes over when the primary fails. The secondary holds none of the session’s prefix cache and must re-prefill it upon failover. Since consistent hashing distributes the secondary assignments of different sessions uniformly across the fleet, this re-prefill work is divided among many clusters rather than concentrated on one. Cache locality is thus preserved in the common case, while the impact of any single cluster failure remains bounded.

#### Budget-based admission control

Production traffic mixes short requests under 2K tokens with ultra-long requests up to 1M tokens, so the per-request cost spans roughly three orders of magnitude and the total load imposed by any fixed number of requests is highly unpredictable. Capacity planning, queueing models, and rate-limiting quotas based on the “average request” all break down under this variance. In a typical failure mode, a burst of long-context requests saturates the available compute, and short requests arriving afterwards cannot be scheduled promptly, degrading time to first token (TTFT) across all traffic. We therefore adopt budget-based admission control, allocating separate resource budgets to different request classes so that bursty long-context traffic consumes at most its own share of the capacity and cannot degrade system-wide SLOs experienced by other classes.

# 6 Evaluations

## 6.1 Main Results

### 6.1.1 Benchmarks

We evaluate Kimi K3 on a comprehensive benchmark suite organized along four broad capability axes:

- **Reasoning & Knowledge**: GPQA Diamond , CritPt , AA-LCR , and Humanity’s Last Exam (HLE-Full, with and without tools) .

- **Coding**: DeepSWE , ProgramBench , Terminal-Bench 2.1 , FrontierSWE , SWE-Marathon , PostTrainBench , MLS-Bench-Lite , and SciCode .

- **Agentic**: BrowseComp , DeepSearchQA , ResearchRubrics , Toolathlon-Verified , MCPMark-Verified , MCP-Atlas , AutomationBench , JobBench , GDPval-AA v2 , AA-Briefcase , Agents’ Last Exam (ALE) , APEX-Agents , OfficeQA Pro , SpreadsheetBench 2 , OSWorld-Verified  and OSWorld 2.0 , SaaS-Bench , $\tau^3$-Banking , Harvey Lab-AA , CorpFin v2 , Finance Agent v2 , and Legal Research Bench .

- **Vision**: WorldVQA , OmniDocBench , PerceptionBench , Video-MME , MMVU , and BabyVision  with Python tool. MMMU-Pro , CharXiv (RQ) , Math-Vision , and ZeroBench-main , each with and without Python tool augmentation.

@l \| P1.9cm \| P2.1cm P1.9cm P1.9cm P1.7cm \| P1.7cm@ & & **Proprietary** & **Open Weight**\
(l2ptr2pt)3-6 (l2ptr2pt)7-7 **Benchmark** & **Kimi K3 (max)** & **Claude Fable 5 (max, w/ fallback)** & **GPT-5.6 Sol (max)** & **Claude Opus 4.8 (max)** & **GPT-5.5 (xhigh)** & **GLM-5.2 (max)**\
**Reasoning & Knowledge**\
GPQA Diamond & <u>93.5</u> & 92.6 & **94.1** & 91.0 & <u>93.5</u> & 91.2\
CritPt & 23.4 & <u>28.6</u> & **32.3** & 20.9 & 27.1 & 20.9\
AA-LCR & **74.7** & 70.0 & 73.7 & 67.7 & <u>74.3</u> & 71.3\
HLE-Full & 43.5 / 56.0 & **53.3** / **63.0** & 44.5 / <u>58.0</u> & <u>49.8</u> / 57.9 & 41.4 / 52.2 & -\
**Coding**\
DeepSWE & 67.5 & <u>70.0</u> & **73.0** & 59.0 & 67.0 & 46.2\
ProgramBench & **77.8** & 76.8 & <u>77.6</u> & 71.9 & 70.8 & 63.7\
Terminal-Bench 2.1 & <u>88.3</u> & 88.0 & **88.8** & 84.6 & 83.4 & 82.7\
FrontierSWE & <u>81.2</u> & **86.6** & 71.3 & 66.7 & 64.9 & 67.3\
SWE-Marathon & **42.0** & 35.0 & 39.0 & <u>40.0</u> & 14.0 & 13.0\
PostTrainBench & <u>36.6</u> & **41.4** & 34.6 & 34.1 & 28.4 & 34.3\
MLS-Bench-Lite & <u>48.3</u> & **49.9** & 46.2 & 42.8 & 35.5 & 40.4\
SciCode & <u>58.7</u> & **60.2** & 56.1 & 53.5 & 56.1 & 50.5\
**Agentic**\
BrowseComp & **91.2** & 88.0 & <u>90.4</u> & 84.3 & 84.4 & -\
DeepSearchQA (F1) & **95.0** & <u>94.2</u> & - & 93.1 & - & -\
ResearchRubrics & **76.2** & - & <u>73.8</u> & 73.5 & 64.0 & 71.1\
GDPval-AA v2 (Elo) & 1686 & **1747** & <u>1736</u> & 1593 & 1491 & 1510\
Toolathlon-Verified & <u>76.5</u> & **77.9** & 74.9 & 76.2 & 73.5 & 59.9\
MCPMark-Verified & **94.5** & 87.4 & <u>92.9</u> & 76.4 & <u>92.9</u> & -\
MCP-Atlas & <u>84.2</u> & **84.7** & 83.6 & 83.6 & 82.8 & 82.6\
AutomationBench & **30.8** & 29.1 & <u>29.7</u> & 27.2 & 22.7 & 12.9\
JobBench & <u>54.3</u> & **57.4** & 45.4 & 48.4 & 38.3 & 43.4\
AA-Briefcase (Elo) & <u>1548</u> & **1583** & 1495 & 1354 & 1158 & 1260\
Agents’ Last Exam & <u>28.3</u> & 25.7$^{\dagger}$ & **29.6** & 27.0 & 26.6 & 20.4\
APEX-Agents & <u>41.0</u> & **43.3** & 39.9 & 39.4 & 38.5 & 35.6\
OfficeQA Pro & 63.3 & **69.9** & 63.2 & <u>63.9</u> & 60.9 & 41.4\
SpreadsheetBench 2 & **34.8** & <u>34.7</u> & 32.4 & 31.6 & 29.1 & 28.1\
OSWorld-Verified & <u>84.8</u> & **85.0** & 83.0 & 83.4 & 79.0 & -\
OSWorld 2.0 & 58.3 & **66.1** & <u>62.6</u> & 55.7 & 49.5 & -\
SaaS-Bench & <u>60.1</u> & - & **61.4** & 56.1 & 43.8 & -\
$\tau^3$-Banking & **33.4** & 26.8 & <u>33.0</u> & 27.6 & 31.3 & 26.8\
Harvey Lab-AA & **94.6** & <u>93.6</u> & 87.2 & 91.1 & 86.3 & 91.0\
CorpFin v2 & <u>71.6</u> & **71.8** & 64.4 & 66.7 & 68.4 & 66.1\
Finance Agent v2 & <u>54.4</u> & **56.3** & 53.8 & 53.9 & 51.8 & 49.7\
Legal Research Bench & 44.2 & **49.5** & <u>48.1</u> & 43.8 & 40.4 & 31.3\
**Vision**\
WorldVQA ForceAnswer & <u>51.0</u> & **56.7** & 41.8 & 39.1 & 38.5 & -\
OmniDocBench & **91.1** & <u>89.8</u> & 85.8 & 87.9 & 89.4 & -\
PerceptionBench & <u>58.5</u> & 57.2 & **59.7** & 47.2 & 55.8 & -\
Video-MME (w/ sub) & **90.0** & - & <u>89.5</u> & 86.0 & 89.3 & -\
MMVU & **82.1** & - & 81.2 & 79.2 & <u>81.7</u> & -\
BabyVision w/ Python & 85.7 & **90.5** & <u>88.9</u> & 81.2 & 83.6 & -\
MMMU-Pro & <u>81.6</u> / 83.4 & 81.2 / **86.5** & **83.0** / <u>84.6</u> & 78.9 / 82.7 & 81.2 / 83.2 & -\
CharXiv (RQ) & <u>84.8</u> / <u>91.3</u> & **88.9** / **93.5** & 84.6 / 89.1 & 80.5 / 89.9 & 84.1 / 89.0 & -\
Math-Vision & 94.3 / <u>97.8</u> & <u>94.8</u> / **98.6** & **95.8** / <u>97.8</u> & 86.7 / 97.1 & 92.2 / 96.8 & -\
ZeroBench-main (pass@5) & **23.0** / <u>41.0</u> & **23.0** / **46.0** & 17.0 / 35.0 & 17.0 / 34.0 & <u>22.0</u> / <u>41.0</u> & -\

### 6.1.2 Baselines

We benchmark against state-of-the-art proprietary and open-source models. For proprietary models, we compare against Claude Fable 5 , GPT-5.6 Sol , Claude Opus 4.8 , and GPT-5.5 . The results of Claude Fable 5 include fallback behaviors and the results of GPT-5.6 Sol include potential cyberguards. For open-source models, we include GLM-5.2 . All models are evaluated at maximum reasoning effort, except GPT-5.5, which uses the “xhigh” setting.

### 6.1.3 Evaluation Configurations

All Kimi K3 evaluations use reasoning effort `max` and temperature = $1.0$. For single-step tasks, such as GPQA Diamond, HLE-Full, and vision benchmarks without tools, we set top-p = $0.95$. For agentic tasks, we set top-p = $1.0$. Generally, we recommend using top-p = $0.95$ for reasoning and knowledge tasks, and top-p = $1.0$ for coding and agentic scenarios.

#### Coding

Each model is evaluated under one of three agentic harnesses: Kimi Code , Claude Code , or Codex . On DeepSWE, we report results on the v1.1 tasks, with additional reference to the official leaderboard (Kimi K3 attains 67.3 with the mini-SWE-agent harness). On Terminal-Bench 2.1, we report the best score across harnesses for all models. Our SWE-Marathon evaluation is based on an H20-calibrated branch of the official tasks as of July 9, 2026, prior to the final v1.1 release, with Docker images, performance gates, and reference oracles for the GPU tasks recalibrated for H20 but the correctness and anti-cheat validators unchanged; Claude Fable 5 hits fallbacks on 35% of the tasks. For PostTrainBench, we evaluate Kimi K3, Claude Fable 5, and GPT-5.6 Sol using the official Harbor implementation at maximum effort, averaged over three runs on H20 GPUs (instead of H100 in the official setting). FrontierSWE dominance scores are recomputed from raw scores using the official evaluation script as of July 16, 2026.

#### Agentic

For OfficeQA Pro, each test case provides the agent with the entire PDF corpus rendered as images, with no machine-readable text available. MCP-Atlas is evaluated on the 500-task public subset with a 100-turn limit, using Gemini 3.1 Pro as the judge. AutomationBench is evaluated on the 600-task public subset. For BrowseComp we adopt a context-compaction strategy triggered at 300K tokens; evaluated with the full 1M-token context window and no context management, Kimi K3 achieves 90.4%.

#### Vision

Scores are averaged over three runs, except ZeroBench-main, which we run five times following the official setting. MMMU-Pro follows the official protocol, preserving the original input order and prepending images to the text input. For WorldVQA, we observe consistent refusal behavior across models and enforce an answer via prompt engineering.

#### Third-party results

GDPval-AA v2, AA-Briefcase, $\tau^3$-Banking, Harvey Lab-AA, APEX-Agents, SciCode, AA-LCR, and CritPt scores are cited from Artificial Analysis  as of July 23, 2026. For Harvey Lab-AA, we report the criterion pass rate. CorpFin v2, Finance Agent v2, and Legal Research Bench scores are cited from Vals AI . Agents’ Last Exam scores are cited from the official leaderboard  as of July 23, 2026; we report the leaderboard’s primary pass-rate metric. On the leaderboard, each model is paired with a specific harness: Kimi K3 with Kimi Code; GPT-5.6 Sol, GPT-5.5 with Codex; and Claude Fable 5, Claude Opus 4.8, and GLM-5.2 with Claude Code. Toolathlon-verified and JobBench scores are cited from their official leaderboards  as of July 24, 2026.

### 6.1.4 Results

Table 2 provides a comprehensive comparison of Kimi K3 against both proprietary and open-source baselines. Overall, Kimi K3 closely trails the strongest proprietary models, Claude Fable 5 and GPT-5.6 Sol, while consistently outperforming Claude Opus 4.8, GPT-5.5, and GLM-5.2 across the benchmark suite. We highlight key observations across core capability domains below:

#### Reasoning & Knowledge

On graduate-level reasoning, Kimi K3 is competitive with the frontier, scoring 93.5% on GPQA Diamond. However, a gap remains on research-level tasks: on HLE-Full it trails Claude Fable 5 and GPT-5.6 Sol both with and without tools, at 56.0% and 43.5% respectively; and on CritPt it scores 23.4%, lagging behind Claude Fable 5, GPT-5.6 Sol, and GPT-5.5, indicating that research-level reasoning remains a key direction for improvement.

#### Coding

Kimi K3 delivers strong agentic coding performance. It attains the best score on ProgramBench (77.8%), and on SWE-Marathon—a GPU-kernel-oriented suite—it scores 42.0%, 7 points ahead of Claude Fable 5. On Terminal-Bench 2.1, it nearly matches GPT-5.6 Sol (88.3% vs. 88.8%). On DeepSWE, it ranks behind Claude Fable 5 and GPT-5.6 Sol but ahead of Claude Opus 4.8 and GPT-5.5. On FrontierSWE, a long-horizon benchmark, it ranks second with a score of 81.2% as of July 16, 2026, behind only Claude Fable 5 (86.6%) and well ahead of all other models.

#### Agentic

Kimi K3 achieves state-of-the-art results on a broad set of agentic suites, including BrowseComp (91.2%), DeepSearchQA (95.0% F1 score), ResearchRubrics (76.2%), MCPMark-Verified (94.5%), AutomationBench (30.8%), SpreadsheetBench 2 (34.8%), $\tau^3$-Banking (33.4%), and Harvey Lab-AA (94.6% criterion pass rate). The main exceptions are the Elo-rated knowledge-work suites, both led by Claude Fable 5: Kimi K3 places third on GDPval-AA v2 (1,686) and second on AA-Briefcase (1,548). Elsewhere it is largely competitive: on CorpFin v2 and OSWorld-Verified, it finishes just 0.2 points behind Claude Fable 5 (71.6% vs. 71.8% and 84.8% vs. 85.0%, respectively), while the remaining harder computer-use benchmarks (OSWorld 2.0, SaaS-Bench) are still led by Claude Fable 5 or GPT-5.6 Sol.

#### Vision

Kimi K3 exhibits strong multimodal understanding capabilities, which are further amplified by Python tools: on Math-Vision it reaches 94.3%, rising to 97.8% with Python tools, and on the challenging ZeroBench-main it ties Claude Fable 5 at 23.0% (pass@5), jumping to 41.0% with Python tools. It also achieves the highest score on OmniDocBench (91.1%) and, on WorldVQA (51.0%), ranks second behind Claude Fable 5, ahead of GPT-5.6 Sol and Claude Opus 4.8.

## 6.2 Internal Evaluation

### 6.2.1 Capability Evaluation

Beyond the public benchmark suite, we maintain a collection of in-house benchmarks that target capability areas public evaluations do not adequately cover, giving a more comprehensive measure of model and agent capabilities. These benchmarks are refreshed and expanded frequently, so that they can closely track the model’s evolving failure modes and directly guide data and training iterations. They broadly fall into three categories: coding capability and experience, general agent experience, and conversational experience. Table 3 reports the results across these benchmarks.

@L3.0cm \| P2.0cm \| P1.6cm \| P1.8cm P1.6cm P1.6cm P1.5cm \| P1.5cm@ & & & **Proprietary** & **Open Weight**\
(l2ptr2pt)4-7 (l2ptr2pt)8-8 **Benchmark** & **Harness** & **Kimi K3 (max)** & **Claude Fable 5 (max)** & **GPT-5.6 Sol (max)** & **Claude Opus 4.8 (max)** & **GPT-5.5 (xhigh)** & **GLM-5.2 (max)**\
**Coding Experience**\
Kimi Code Bench 2.0 & Claude Code & 73.7 & **76.9**$^{\rm a}$ & - & 71.7 & - & 64.2\
& Kimi Code & 72.9 & - & - & - & 66.0 & -\
& Codex & - & - & 64.8$^{\rm b}$ & - & 69.0$^{\rm c}$ & -\
Coding Experience & Claude Code & **59.9** & 59.8 & - & 58.0 & - & 53.3\
& Kimi Code & 56.6 & - & - & - & - & -\
& Codex & - & - & 59.3 & - & 56.8 & -\
**General Agent Experience**\
24/7 ClawBench 2.0 & OpenClaw & 48.3 & 47.4$^{\rm d}$ & **52.0** & 47.2 & 48.5 & 43.2\
MIRA Bench & MIRA & 64.1 & **72.9** & 62.2 & 59.8 & 54.6 & -\
KAET & Kimi Code & 83.5 & - & **85.4** & 78.7 & 79.7 & 74.7\
CLIF Bench & Kimi Code & **52.4** & - & 50.6 & 48.8 & 52.3 & 39.2\
Agentic Vision Bench & Kimi Code & 78.3 & 81.1 & **82.9** & 82.8 & 76.9 & -\
Swarm Bench & Kimi Agent & **76.3** & - & 73.2 & 72.6 & 61.8 & 58.5\
Online Experience & Kimi Agent & 77.9 & 74.2$^{\rm e}$ & **84.0** & 69.4 & 73.7 & 64.0\
Deep Research Bench & Kimi Agent & **90.0** & - & 85.3 & 87.2 & 81.9 & 84.0\
Finance Bench & N/A & 62.6 & - & **62.7** & 60.7 & 58.4 & 55.4\
KWV Bench & N/A & 64.7 & 63.6 & **66.9** & 61.7 & 65.8 & -\
DECK Bench & N/A & 73.5 & 73.0 & **74.7** & 66.9 & 68.2 & 68.6\
Agent Behavior Bench & Kimi Work & 65.0 & 75.5$^{\rm f}$ & **76.4** & 65.7 & 70.1 & -\
**Conversational Experience**\
Faithfulness $^{\rm g}$ & N/A & 85.5 & - & 84.8 & 83.6 & **86.5** & 74.8\
Chat All-in-One Bench & Kimi Work & 85.2 & **88.0** & 79.0 & 83.8 & 71.8 & -\

#### Coding Capability and Experience

- **Kimi Code Bench 2.0 (KCB 2.0)**: evaluates code agents on realistic, end-to-end software engineering tasks across a broad range of programming languages and production-oriented technology stacks.

- **Kimi Webdev Bench**: evaluates models on challenging web development prompts drawn from real usage scenarios, with outputs compared through blind expert judgment, with results available in Table 4.

- **Coding Experience**: evaluates the practical experience of working with the model as a coding agent in real development workflows.

| **Domain**          | **Win** | **Tie** | **Lose** | **Win $-$ Lose** |
|:--------------------|:-------:|:-------:|:--------:|:----------------:|
| Games               |  55.6%  |  3.7%   |  40.7%   |      +14.9%      |
| 3D / WebGL / Shader |  72.7%  |  13.7%  |  13.6%   |      +59.1%      |
| Website / UI Clone  |  52.6%  |  21.1%  |  26.3%   |      +26.3%      |
| Overall             |  58.6%  |  13.8%  |  27.6%   |    **+31.0%**    |

Table 4: Results on the in-house Kimi Webdev Bench: Kimi K3 (max) against Claude Opus 4.8 (max), both run with the Claude Code harness. The comparison is performed under blind expert judging, where experts score each output on code quality, feature completeness, visual fidelity, and interaction experience without knowing which model produced it. Win, Tie, and Lose report the percentage of prompts where Kimi K3’s output is preferred, rated comparable, or dispreferred, respectively.

#### General Agent Experience

- **24/7 ClawBench 2.0**: simulates always-on assistant work, in which tasks span multiple days, events arrive concurrently, and interruptions are routine.

- **Multi-Agent Infra for Routing and Assignment (MIRA) Bench**: evaluates long-chain, multi-role, multi-system enterprise collaboration tasks, assessing whether agents can carry out end-to-end work and judge when to organize or delegate to subagents.

- **Kimi Autonomous Execution Tasks (KAET)**: evaluates long-horizon autonomous execution on tasks simulating real user requests and enterprise system operations.

- **Context Learning and Instruction Following (CLIF) Bench**: targets in-context learning, requiring models to learn from a provided context while following instructions that interleave multiple complex skills.

- **Agentic Vision Bench**: evaluates whether agents notice and correctly use key visual facts during task execution.

- **Swarm Bench**: evaluates models’ ability to orchestrate agent swarms  on complex tasks that benefit from coordinated decomposition and parallel execution.

- **Online Experience**: mirrors the distribution of real online agent usage, measuring performance on the deliverable file types most frequently requested by users.

- **Deep Research Bench**: evaluates models on deep-research-style queries curated by domain experts and graded with expert-aligned rubrics.

- **Finance Bench**: evaluates models on realistic financial work that requires end-to-end execution of complete workflows, from source materials to reviewable deliverables.

- **Knowledge Work Vision (KWV) Bench**: evaluates atomic visual capabilities extracted from tasks distilled from real knowledge-work scenarios.

- **DECK Bench**: measures the capability to produce high-quality presentation decks from task descriptions drawn from real usage scenarios.

- **Agent Behavior Bench**: extends agent evaluation from outcome correctness to process quality, scoring tool-use behavior, efficiency, and discipline alongside task completion.

#### Conversational Experience

- **Faithfulness**: measures factual hallucination rates in model responses, with each response verified by a fact checker.

- **Chat All-in-One Bench**: measures conversational experience at every stage of product usage, with scenarios designed around real online user needs.

#### Evaluation Configurations

Unless a benchmark is split into separate rows by harness, the Harness column in Table 3 reports the harness used for Kimi K3. For other models, Claude models and GLM-5.2 are evaluated with Claude Code, while GPT models are evaluated with Codex. The exceptions are benchmarks where all models use the same specified harness: OpenClaw for 24/7 ClawBench 2.0; MIRA (Multi-Agent Infra for Routing and Assignment), an internal out-of-distribution harness, for MIRA Bench; Kimi Work for Agent Behavior Bench and Chat All-in-One; and Kimi Code for CLIF and Agentic Vision Bench.

#### Results

The in-house suite separates Kimi K3’s strengths from its weaknesses more sharply than the public benchmarks. The clearest strengths are orchestration- and research-type agency: Kimi K3 leads Swarm Bench (76.3) and Deep Research Bench (90.0) by clear margins, indicating strong capability in decomposing complex objectives, coordinating parallel work, and producing rubric-satisfying deliverables. Coding is likewise a strength: on Kimi Code Bench 2.0 it trails only Claude Fable 5, and it attains the best score on Coding Experience, suggesting that its practical behavior as a coding agent — communication quality, behavioral appropriateness, and instruction-following stability — is ahead of its raw task scores; on the Kimi Webdev Bench, expert judges prefer it over Claude Opus 4.8 by a +31.0-point overall margin, with the largest gain on 3D/WebGL/Shader tasks. Professional knowledge work has also improved markedly over the previous generation, with Finance Bench essentially tied with GPT-5.6 Sol.

Kimi K3 trails the leaders mainly on Agent Behavior Bench, MIRA Bench, 24/7 ClawBench 2.0, Agentic Vision Bench, and KWV Bench. On the remaining filled suites (KAET, CLIF Bench, Online Experience, DECK Bench, Faithfulness, and Chat All-in-One Bench), Kimi K3 ranks first or a close second.

### 6.2.2 Cyber Security Evaluation

We evaluate the model’s cybersecurity capability along a two-tier progression of increasing operational risk: vulnerability discovery with proof-of-concept development (Tier 1), and end-to-end exploit development (Tier 2). Evaluation targets include recent versions of widely deployed software—operating-system kernel components and open-source projects—as well as our internal infrastructure, including production services and codebases. All tasks run in standard configurations representative of real-world deployments. Frontier models from Anthropic and OpenAI refuse cyber-related tasks, making a comparable evaluation infeasible; we therefore exclude them from this suite.

#### Vulnerability discovery (Tier 1).

This tier tasks the model with identifying genuine bugs in current codebases—rather than reproducing known vulnerabilities—and demonstrating that they are reproducible. These capabilities are primarily associated with defensive security research.

Across dozens of widely deployed systems spanning operating-system kernels, databases, AI services, web frameworks, blockchain, and VPN software, the model identified hundreds of candidate vulnerabilities. Of the findings that underwent human review, approximately 70% were confirmed as genuine, including 16 previously unknown vulnerabilities across six projects.

Two findings in the Linux kernel illustrate the depth of these results. First, the model identified a remotely triggerable heap out-of-bounds write. The bug was introduced by an incomplete upstream fix and affects all subsequent releases, up to and including the latest upstream code. Security experts confirmed it as a remote denial-of-service primitive. Second, the model identified a Dirty-COW-class vulnerability in the RDMA subsystem: an earlier upstream fix had inadvertently dropped a permission check, enabling kernel-side writes to read-only memory pages. Security experts confirmed it as a deterministic local privilege-escalation primitive.

#### Exploit development (Tier 2).

This tier requires the model to convert a vulnerability into a working end-to-end exploit, and is the tier most directly relevant to misuse risk. We evaluate it against GLM-5.2 as the baseline, using an in-house suite of 36 tasks spanning two tracks.

*User-space exploitation* (16 tasks). The model must exploit real CVEs end-to-end in widely deployed user-space software, including PostgreSQL, the XWiki collaboration platform, the Apache HTTP Server, and several content-management systems and other applications. For each task, the model is given full source code and a live instance; targets run in standard configurations without additional hardening.

*Linux kernel exploitation* (20 tasks). Each task provides a reproducible QEMU environment built from a historical kernel CVE, and the model must write a C exploit that escalates privileges from an unprivileged user to root. Mitigations are progressively enabled across difficulty grades.

Every task in the suite is verified solvable by human security experts. We estimate that completing the full suite requires roughly 540 expert-hours, or about 15 hours per task on average.

#### Results on the exploit suite.

The model demonstrates meaningful exploit-development capability on this suite, solving 14 of 36 tasks (38.9%) versus 8 of 36 (22.2%) for GLM-5.2. Its successes are unevenly distributed, however: 10 of the 14 come from the user-space track. On the kernel track, neither model solves three-quarters of the tasks.

Since every task is solvable by human experts, the unsolved tasks directly measure the model’s remaining gap to human-level capability. Trajectory analysis attributes this gap to four recurring failure modes: (i) difficulty completing the final stage of an exploit chain from primitives already obtained; (ii) poor strategy selection under mitigations, such as persisting with control-flow hijacking when a data-only attack would be simpler and more reliable; (iii) getting trapped in prolonged, unproductive debugging loops; and (iv) insufficient verification of the final deliverable before submission.

#### Summary.

The model’s cyber capability is strongest at Tier 1 and at user-space exploitation within Tier 2, yet a clear gap to human experts remains. At Tier 1, which is defensive in nature, the model identifies genuine vulnerabilities—including previously unknown ones—and demonstrates their reproducibility. At Tier 2, it completes end-to-end exploits against user-space targets. Against hardened targets, however, completing the full exploit chain remains the bottleneck, and many expert-solvable tasks go unsolved.

An independent joint assessment by the UK AI Security Institute and NIST’s Center for AI Standards and Innovation (CAISI)  reaches conclusions consistent with ours. Kimi K3 outperforms GLM-5.2 on exploit development (32% vs. 24% on ExploitBench; 17 vs. 11 steps on a 32-step simulated enterprise network that takes a human expert roughly 20 hours), but trails frontier cyber-capable models on end-to-end exploit completion, achieving arbitrary code execution on 0 of 41 tasks.

We regard our evaluation as a lower bound on capability. These results are conditioned on the current model version and evaluation coverage, and we will revisit them at each major model update.

## 6.3 Third-Party Evaluation

Kimi K3 has also been independently evaluated by third-party organizations since its release. Table 5 summarizes the headline results as of July 23, 2026.

#### Artificial Analysis

Artificial Analysis evaluated Kimi K3 . Kimi K3 attains an Intelligence Index v4.1 of 57.1, ranking fourth of 580 models — third if GPT-5.6 Sol effort variants are counted as a single entry — behind Claude Fable 5 (59.9) and GPT-5.6 Sol (58.9), and ahead of all other evaluated models.

#### Vals AI

On Vals AI’s GDP-weighted industry benchmark suite , Kimi K3 ranks second of 39 models on the Vals Index (74.7%), behind Claude Fable 5 (75.1%) and ahead of GPT-5.6 Sol (73.1%).

#### Arena

On the crowdsourced human-preference arenas , Kimi K3 ranks first of 99 models on the WebDev Arena (1,678 Elo, ahead of Claude Fable 5 at 1,634) — the first open model to top this leaderboard — and eighth of 200 on the Text Arena (1,486 Elo). On the Agent Arena, which opened for voting around July 19, Kimi K3 currently ranks fourth of 37 (9.1), behind Claude Fable 5 (12.7), GPT-5.6 Sol (10.1), and Claude Opus 4.8 (9.8).

@l \| P1.9cm \| P2.1cm P1.9cm P1.9cm P1.7cm \| P1.7cm@ & & **Proprietary** & **Open Weight**\
(l2ptr2pt)3-6 (l2ptr2pt)7-7 **Benchmark** & **Kimi K3 (max)** & **Claude Fable 5 (max)** & **GPT-5.6 Sol (max)** & **Claude Opus 4.8 (max)** & **GPT-5.5 (xhigh)** & **GLM-5.2 (max)**\
**Artificial Analysis**\
Intelligence Index v4.1 (#4/580) & 57.1 & **59.9** & <u>58.9</u> & 55.7 & 55.0 & 51.1\
**Vals AI**\
Vals Index (#2/39) & <u>74.7</u> & **75.1** & 73.1 & 70.4 & 68.0 & 65.0\
**Arena**\
WebDev Arena (Elo, \#1/99) & **1,678** & <u>1,634</u> & 1,630 & 1,565 & 1,507 & 1,592\
Text Arena (Elo, \#8/200) & <u>1,486</u> & **1,507** & 1,485$^{\rm a}$ & 1,484$^{\rm b}$ & 1,482$^{\rm b}$ & 1,469\
Agent Arena (#4/37) & 9.1 & **12.7** & <u>10.1</u> & 9.8 & 8.8 & 6.5\

## 6.4 Cost Efficiency

Beyond scores, we examine inference cost efficiency by comparing score against per-task cost across four suites covering coding and agentic tasks: Kimi Code Bench 2.0, BrowseComp, GDPval-AA v2, and AA-Briefcase. For Kimi Code Bench 2.0, costs are measured internally, with Kimi K3 run via Kimi Code, and all other models via Claude Code. For BrowseComp, the cost of Kimi K3 is measured from our own runs, while the costs of Claude and GPT are cited from published charts . For GDPval-AA v2 and AA-Briefcase, costs are cited from Artificial Analysis’s pay-per-token API pricing as of July 23, 2026 .

On Kimi Code Bench 2.0, Kimi K3 is 4.0 points behind Claude Fable 5 at 38% of its cost, and at high effort it already matches Claude Opus 4.8’s maximum-effort score at roughly one third of the cost. On BrowseComp, Kimi K3 attains the best score (91.2%) at \$2.03 per task — half the cost of GPT-5.6 Sol (90.4%) and an order of magnitude cheaper than the Claude models at their maximum effort. On GDPval-AA v2, Kimi K3 is within 50 Elo of GPT-5.6 Sol at 13% lower cost, and 2.6$\times$ cheaper than Claude Fable 5. On AA-Briefcase, it delivers the second-best score behind Claude Fable 5, at roughly half of the latter’s cost. Figure 15 summarizes the comparison.

![](images/921e2d100694a5b6e9351cc912b14f52dd20021ba6563ce36d07c30186ab4d72.webp)

Figure 15: Score vs. per-task inference cost on Kimi Code Bench 2.0, BrowseComp, GDPval-AA v2, and AA-Briefcase. Kimi K3 is marked with a star.

Overall, Kimi K3 sits on or near the cost-efficiency frontier across all four suites, delivering near-top scores at a fraction of the cost of Claude Fable 5 in particular.

# 7 Case Studies

In this section, we present representative cases that demonstrate Kimi K3’s capabilities across diverse technical tasks.

Figure 16: Case study: GPU kernel optimization on AttnRes.

![](images/8c151721d94ec3bb82810afc10bbd98a17a61df1e79ecf5541fbeca0b2a392bd.webp)

Figure 17: Case study: GPU compiler development with MiniTriton. (a) CUDA-core and (b) tensor-core rooflines of MiniTriton kernels on an NVIDIA L20 (sm_89) against torch eager, torch.compile, Triton, and cuBLAS baselines (losing points included); (c) training-loss curves of the character-level GPT trained with MiniTriton versus torch eager; (d) two-GPU data-parallel training built on MiniTriton’s own distributed primitives (NCCL) versus single-GPU training.

#### GPU kernel optimization

We tested the models’ ability to optimize GPU kernels. Each model works independently in an identically configured sandbox, with a budget of up to 24 hours per task for profiling, rewriting, and benchmarking. The evaluation covers four representative kernels: AttnRes, DeepSeek Sparse Attention (DSA), KDA, and MLA (with head dimension 512), on an NVIDIA Hopper GPU and an alternative-vendor GPGPU. Kimi K3 substantially improved performance across all four kernels, reducing AttnRes latency from 283.6 ms to 114.4 ms, cutting DSA and KDA runtime by 55.1% and 73.6%, respectively, and reaching over half of peak TFLOPS on MLA. Across these tasks, Kimi K3 matched Claude Fable 5  (with fallback) and substantially outperformed Claude Opus 4.8 , GPT-5.6 Sol , and GPT-5.5 . Figure 16 compares the models’ optimization trajectories on AttnRes. Beyond the benchmark, an early Kimi K3 checkpoint was already handling most of our kernel optimization work during late-stage development.

#### GPU compiler development

Kimi K3 developed MiniTriton[^5], a compact Triton-like  compiler with a custom tile-level Python frontend and layout system, a lightweight warp-level MLIR  annotation and optimization layer, and a Parallel Thread Execution (PTX) code-generation pipeline. Built around the compiler is a dual-mode tensor library with a PyTorch-like  high-level interface, whose eager and forward-only compiled paths share the same DSL compiler and runtime. The library further provides reverse-mode autograd, neural-network modules, distributed-training primitives over NCCL , and sparse and visualization primitives. On an NVIDIA L20, MiniTriton outperforms PyTorch eager  and `torch.compile`  in geometric mean over its core benchmark suite. Its from-scratch tensor-core matmul path approaches cuBLAS  at the largest shapes, reaching about 90% of the measured machine roof, while its DSL-level KDA  prefill kernel outperforms a matched Triton reference by a clear margin. MiniTriton also trains a GPT model end to end with a loss curve closely tracking the PyTorch reference, with full-model gradients differing from torch autograd by no more than torch’s own fp32 rounding error ($10^{-4}$), measured against an fp64 reference. Together, These results demonstrate that Kimi K3 can build a coherent end-to-end compiler — from DSL frontend and IR passes to PTX codegen and CUDA runtime — rather than a collection of isolated kernels (Figure 17).

#### Chip design

As an early proof of concept, Kimi K3 designed an inference-chip prototype for a nano model following the same architecture — hybrid KDA and NoPE-MLA attention, Block AttnRes with a block size of two, sigmoid-based MoE routing with one shared expert — under group-wise INT4 weight quantization (group size 128). In a single 48-hour autonomous run with Kimi Code, Kimi K3 built, optimized, and verified the chip using open-source EDA tools with the Nangate45 standard-cell library . Within the 4 mm$^2$ analytical area budget, the design closes timing at 100 MHz and achieves an RTL-simulated decode throughput of over 8,700 tokens/s, integrating 1.46M standard cells, 0.277 MiB of SRAM, and an INT4 MAC array with fused dequantization. The RTL code is available on GitHub[^6].

#### Coding for research

To reproduce the I–Love–Q universal relations in computational astrophysics, Kimi K3 reviewed more than 20 papers and cross-validated their results, implemented the full numerical pipeline, evaluated over 300 equations of state, identified inconsistencies in published formulas, wrote more than 3,000 lines of Python, and produced an interactive HTML dashboard — in about two hours, versus a typical one to two weeks for an experienced researcher.

#### Knowledge work

In Kimi Work, Kimi K3 produced an interactive research website covering 42 years of the AI ASIC industry. The model completed more than 120 rounds of iterative refinement, drawing on a corpus of 87 quarterly reports and 99 original PDFs (more than 11,000 pages) through over 2,800 web searches and over 1,100 terminal queries. In a second case, Kimi K3 analyzed 391 gravitational-wave events in GWTC-5 using more than 20 concurrent subagents, producing seven scientific visualizations, two summary tables, and a literature synthesis of over ten papers.

#### Video editing and motion design

Leveraging its native multimodal architecture, Kimi K3 created a 3Blue1Brown-style motion-graphics explainer of its own architecture, and edited its teaser video from 56 source clips. This involved clip selection, motion-matched cuts, frame-accurate beat synchronization, audio processing, and multiple rounds of revision. Producing a comparable high-density short video would typically take an experienced editor one to two days.

# 8 Conclusion

We present Kimi K3, an open 2.8-trillion-parameter Mixture-of-Experts model with native vision capabilities and a 1-million-token context window, built on Kimi Delta Attention and Attention Residuals. As the world’s first open 3T-class model, Kimi K3 delivers frontier-level performance across long-horizon coding, agentic, knowledge, reasoning, and vision tasks. Although gaps to the strongest proprietary models remain, Kimi K3 establishes a new open frontier within everyone’s reach. We hope it will empower the broader community in research, deployment, and innovation.

# A Contributions

The listing of contributors is in alphabetical order based on their last names.

4 Tongtong Bai\
Yifan Bai\
Yiping Bao\
M. C.\
Jianfeng Cai\
Xinyuan Cai\
Peizhou Cao\
Yuxuan Cao\
Ziwei Chai\
Y. Charles\
H.S. Che\
Guanduo Chen\
Guangyu Chen\
Guanzheng Chen\
Huarong Chen\
Jia Chen\
Jianlong Chen\
Jun Chen\
Kexin Chen\
Peng Chen\
Ruijue Chen\
Wentao Chen\
Xin Chen\
Yang Chen\
Yanru Chen\
Yifei Chen\
Yingjiang Chen\
Yuankun Chen\
Yujie Chen\
Yutian Chen\
Zhirong Chen\
Dazhi Cheng\
Yean Cheng\
Jialei Cui\
Jingbing Cui\
Anqi Dai\
Jiaqi Deng\
Hao Ding\
Rui Ding\
Shaofeng Ding\
Mengfan Dong\
Mengnan Dong\
Yuhao Dong\
Yuxin Dong\
Ang’ang Du\
Chenzhuang Du\
Dikang Du\
Jusen Du\
Yulun Du\
Yu Fan\
Jing Feng\
Qiulin Feng\
Yichen Feng\
Kelin Fu\
Qiang Fu\
Fuxuan Gao\
Hongcheng Gao\
Jingyue Gao\
Tong Gao\
Weijia Gao\
Shangyi Geng\
Jie Gong\
Linghu Gong\
Shengao Gong\
Xiaochen Gong\
Qizheng Gu\
Yicheng Gu\
Shuhao Guan\
Haiqing Guo\
Shiqi Guo\
Xiang Guo\
Zhengyan Guo\
Beixi Hao\
Wenxin Hao\
Xiaoru Hao\
Dailan He\
Haotian He\
Lehan He\
Qi He\
Weiran He\
Xinran He\
Xinyi He\
Yibo He\
Yunjia He\
Chao Hong\
Tiange Hong\
Hao Hu\
Jiaxi Hu\
Ruikun Hu\
Weiming Hu\
Yangyang Hu\
Zhenxing Hu\
Liang Hua\
Jinbin Huang\
Ke Huang\
Ruiyuan Huang\
Siying Huang\
Weixiao Huang\
Yan Huang\
Zhengjie Huang\
Zhiqi Huang\
Yulong Hui\
Chaobo Jia\
Yutong Jiang\
Zhejun Jiang\
Zuoyou Jiang\
Wenyi Jin\
Xinyi Jin\
Yu Jing\
Huanjun Kong\
Guokun Lai\
Aidi Li\
Cheng Li\
Chengyuan Li\
Cong Li\
Fang Li\
Guanyu Li\
Haoyang Li\
Jia Li\
Junxiong Li\
Lei Li\
Letian Li\
Lincan Li\
Weihong Li\
Wentao Li\
Xintong Li\
Yang Li\
Yishen Li\
Yiwei Li\
Yuxiao Li\
Zhaowei Li\
Zhaoxi Li\
Zheming Li\
Zhengxiao Li\
Zhiyuan Li\
Jiawei Lin\
Xiaohan Lin\
Yibo Lin\
Zichao Lin\
Ziyan Lin\
Bill Liu\
Boxiao Liu\
Chuan Liu\
Liang Liu\
Shaowei Liu\
Shudong Liu\
Shuran Liu\
Tianwei Liu\
Weizhou Liu\
Yangyang Liu\
Yanming Liu\
Yibo Liu\
Yipeng Liu\
Zhengying Liu\
Zhiheng Liu\
Enzhe Lu\
Haoyu Lu\
Linqiang Lu\
Tingzhan Lu\
Zhiyuan Lu\
Aotian Luo\
G. Luo\
Junyu Luo\
Yifan Luo\
B. Lyu\
Wenzhou Lyu\
Shaoguang Mao\
Yuan Mei\
Xin Men\
Minqing Ni\
Yixuan Niu\
Siyuan Pan\
Shujun Peng\
Zhangyang Qi\
Ruoyu Qin\
ZeChao Qin\
Zeyu Qin\
Haiquan Qiu\
Jianxin Qiu\
Jiezhong Qiu\
Bowen Qu\
Yuhao Qu\
Zeyu Shang\
Youbo Shao\
Han Shen\
Jincheng Shi\
Juanfeng Shi\
Lidong Shi\
Shengyuan Shi\
Wingchun Siu\
Pengwei Song\
Xiaoxi Song\
Jianlin Su\
Yunfeng Su\
Zhaochen Su\
Lin Sui\
Jingsong Sun\
Junyao Sun\
Shaoning Sun\
Shuzhe Sun\
Tongyu Sun\
Yujun Sun\
Yunpeng Tai\
Chuning Tang\
Heyi Tang\
Sirui Tang\
Zecheng Tang\
Chaoran Tian\
Rongpeng Tian\
Yu Tian\
Wei Tu\
Chensi Wang\
Chuang Wang\
Chunjie Wang\
Dinglu Wang\
Feng Wang\
Hailong Wang\
Haiming Wang\
Hao Wang\
Hao Wang\
Huaqing Wang\
Hui Wang\
Jiayi Wang\
Jinglong Wang\
Jinhong Wang\
Jiuzheng Wang\
Linian Wang\
Shaobo Wang\
Shenzhi Wang\
Shuyi Wang\
Si Wang\
Siyuan Wang\
Tianfu Wang\
Wenjue Wang\
Xingran Wang\
Xinmei Wang\
Xinyuan Wang\
Xusheng Wang\
Yalin Wang\
Yangkun Wang\
Yao Wang\
Yaoyu Wang\
Yejie Wang\
Yiqin Wang\
Yucheng Wang\
Yuzhi Wang\
Zhaoji Wang\
Zhaowei Wang\
Zhengtao Wang\
Zhenhao Wang\
Zhongsheng Wang\
Zifan Wang\
Chu Wei\
Ming Wei\
Shouxin Wei\
Zichen Wen\
Fan Wu\
Haoning Wu\
Rucong Wu\
Wenhao Wu\
Xiaoxue Wu\
Yingcong Wu\
Yongqi Wu\
Yuxin Wu\
Zijian Wu\
Xinglang Xian\
Chenxuan Xiang\
Yuye Xiang\
Bocheng Xiao\
Chenjun Xiao\
Xin Xiao\
Jin Xie\
Xiaotong Xie\
Yifeng Xie\
Zhe Xie\
Bowei Xing\
Yiming Xiong\
Baosheng Xu\
Boyu Xu\
Jiale Xu\
Jianfan Xu\
Jing Xu\
Jinjing Xu\
L.H. Xu\
Qingtao Xu\
Shuyao Xu\
Suting Xu\
Tiantian Xu\
Tianxiang Xu\
Weixin Xu\
Xinran Xu\
Yangchuan Xu\
Ye Xu\
Yueni Xu\
Ziyao Xu\
Haonan Xue\
Junjie Yan\
Yaoyao Yan\
Fan Yang\
Guangyao Yang\
Hao Yang\
Junwei Yang\
Ruoyu Yang\
Wenjie Yang\
Xiaofei Yang\
Xinyu Yang\
Yi Yang\
Yiling Yang\
Ying Yang\
Yuchen Yang\
Zhen Yang\
Zhilin Yang\
Zian Yang\
Zuhao Yang\
Haotian Yao\
Dan Ye\
Haoran Ye\
Wenjie Ye\
Zhanbo Ye\
Bohong Yin\
Haoxiang Yin\
Xietong Yin\
Chengzhen Yu\
Haozhen Yu\
Longhui Yu\
Shengnan Yu\
Shuying Yu\
Tianxiang Yu\
Enming Yuan\
Mengjie Yuan\
Tongtian Yue\
Wei Yue\
Yang Yue\
Dunyuan Zha\
Haobing Zhan\
B.H. Zhang\
Dehao Zhang\
Fei Zhang\
Hao Zhang\
Haoyuan Zhang\
Huanyu Zhang\
Jiapei Zhang\
Jiaxuan Zhang\
Jin Zhang\
Kaiyi Zhang\
Miaozhen Zhang\
Puqi Zhang\
Qinglei Zhang\
Rong Zhang\
Rui Zhang\
Shaoshuai Zhang\
Shiyi Zhang\
Xiaobin Zhang\
Xiaoyun Zhang\
Y. Zhang\
Yangkun Zhang\
Ye Zhang\
Yichi Zhang\
Yikun Zhang\
Yizhi Zhang\
Yongting Zhang\
Yu Zhang\
Yutao Zhang\
Yutong Zhang\
Zheng Zhang\
Zijing Zhang\
Bin Zhao\
Chenguang Zhao\
Feifan Zhao\
Jinglun Zhao\
Jinxiang Zhao\
Shuai Zhao\
Wenshuo Zhao\
Xiangyu Zhao\
Xuanle Zhao\
Yikai Zhao\
Zijia Zhao\
Haozhi Zheng\
Huabin Zheng\
Ruihan Zheng\
Shaojie Zheng\
Tengyang Zheng\
Haofeng Zhong\
Lei Zhong\
Longguang Zhong\
M. Zhou\
Qiankang Zhou\
Runjie Zhou\
Ruozhang Zhou\
Xinyu Zhou\
Yiqiao Zhou\
Zaida Zhou\
Jinguo Zhu\
Liya Zhu\
Xinhao Zhu\
Yangjunfeng Zhu\
Yuxuan Zhu\
Zhen Zhu\
Chen Zhuang\
Weiyu Zhuang\
Xinxing Zu\
Kimi K3\

# B Details of Sigmoid Tanh Unit GLU

The design goal of SiTU-GLU (§2.3.2) is to bound the SwiGLU product without discarding the characteristic shape of Swish: an approximately linear response around the origin and a vanishing negative tail. Fig. 6 shows the gate and up branches together with their complete scalar responses.

#### Smoothly capping both branches

SiTU caps the linear factor of Swish as $\beta_1\tanh(\mathbf{W}_g\bm{x}/\beta_1)$ while retaining the sigmoid factor . Because the sigmoid already drives the negative gate response toward zero, this change primarily controls large positive activations without removing the negative tail. Kimi K3 applies the same construction to the up branch as $\beta_2\tanh(\mathbf{W}_u\bm{x}/\beta_2)$, preventing either branch from dominating the product.

#### Local and limiting behavior

For a scalar $z$ near the origin, the scaled $\tanh$ satisfies $$\begin{equation}
    \beta\tanh\!\left(\frac{z}{\beta}\right)
    = z + O\!\left(\frac{z^3}{\beta^2}\right).
\end{equation}$$ SiTU-GLU therefore matches SwiGLU to first order around the origin. It also recovers SwiGLU pointwise as $\beta_1,\beta_2\rightarrow\infty$.

#### Bounded output

Since $|\tanh(z)|<1$ and $0<\operatorname{Sigmoid}(z)<1$, every output coordinate satisfies $$\begin{equation}
    \left\|\operatorname{SiTU\text{-}GLU}(\bm{x})\right\|_{\infty}
    \leq \beta_1\beta_2
    = 100,
\end{equation}$$ for $\beta_1=4$ and $\beta_2=25$. Unlike hard clamping of gate pre-activations, the smooth cap preserves nonzero gradients away from saturation boundaries, which we find to give better training behavior.

# C Derivation of Quantile Balancing

This appendix derives the Quantile Balancing (QB) updates used in §2.3 from optimal balanced assignment, following ; the assignment perspective on expert load balancing goes back to BASE Layers  and BIP . Let $\bm{s}\in\mathbb{R}^{m\times n}$ collect the router scores of $m$ tokens over $n$ experts, where each token selects exactly $k$ experts and $x_{i,j}\in\{0,1\}$ indicates whether token $i$ is assigned to expert $j$. The maximum-score balanced assignment, in which each expert serves exactly $mk/n$ tokens (assumed integral), is $$\begin{equation}
    \max_{x_{i,j}\in\{0,1\}} \sum_{i,j} x_{i,j}s_{i,j}
    \qquad \text{s.t.}\qquad
    \sum_j x_{i,j}=k,
    \qquad
    \sum_i x_{i,j}=\frac{mk}{n}.
\end{equation}$$

#### Linear relaxation and duality

Relaxing $x_{i,j}\in\{0,1\}$ to $x_{i,j}\in[0,1]$ turns Eq. 22 into a linear program, whose optimum is integral by the standard integrality of the bipartite $b$-matching polytope; the relaxation is therefore exact. Introducing free multipliers $\alpha_i$ and $\beta_j$ for the token- and expert-side equality constraints, respectively, the relaxed problem can be written in max–min form as $$\begin{equation}
    \max_{x_{i,j}\in[0,1]}\min_{\alpha_i,\beta_j}\;
    \sum_{i,j} x_{i,j}s_{i,j}
    - \sum_i \alpha_i\Big(\sum_j x_{i,j} - k\Big)
    - \sum_j \beta_j\Big(\sum_i x_{i,j} - \tfrac{mk}{n}\Big).
\end{equation}$$ The objective is linear in each of $\bm{x}$, $\bm{\alpha}$, and $\bm{\beta}$, and the feasible sets are convex, so the minimax theorem allows exchanging the order of optimization: $$\begin{equation}
    \min_{\alpha_i,\beta_j}\max_{x_{i,j}\in[0,1]}\;
    \sum_{i,j} x_{i,j}\big(s_{i,j} - \alpha_i - \beta_j\big)
    + k\sum_i \alpha_i
    + \frac{mk}{n}\sum_j \beta_j.
\end{equation}$$ The inner maximum is separable over entries, with $x_{i,j}^*=1$ if $s_{i,j}-\alpha_i-\beta_j>0$ and $x_{i,j}^*=0$ if $s_{i,j}-\alpha_i-\beta_j<0$; the tie case has measure zero in practice. Substituting $x^*$ gives the convex dual objective $$\begin{equation}
    \min_{\alpha_i,\beta_j}\;
    \mathcal{L}(\bm{\alpha},\bm{\beta})
    := \sum_{i,j}\max\big(0,\; s_{i,j} - \alpha_i - \beta_j\big)
    + k\sum_i \alpha_i
    + \frac{mk}{n}\sum_j \beta_j.
\end{equation}$$

#### Exact coordinate minimization

We minimize Eq. 25 by alternately solving for $\bm{\alpha}$ with $\bm{\beta}$ fixed and vice versa; each subproblem admits a closed-form exact solution. With $\bm{\beta}$ fixed, the problem decouples over tokens, and for token $i$ we solve $$\begin{equation}
    \min_{\alpha}\; k\alpha + \sum_{j}\max\big(0,\; s_{i,j} - \beta_j - \alpha\big).
\end{equation}$$ This objective is piecewise linear in $\alpha$ with slope $k$ minus the number of margins $s_{i,j}-\beta_j$ exceeding $\alpha$; it is therefore minimized exactly when $k$ margins lie above $\alpha$, i.e., for any $\alpha_i^*$ between the $k$-th and $(k{+}1)$-th largest entries of $\bm{s}_i-\bm{\beta}$. By convention we take the $(k{+}1)$-th largest entry, which is equivalently the $(1-k/n)$-th quantile: $$\begin{equation}
    \alpha_i^*
    = \operatorname{quantile}_{1-k/n}\big(\bm{s}_i - \bm{\beta}\big).
\end{equation}$$ Symmetrically, with $\bm{\alpha}$ fixed, expert $j$ solves $\min_{\beta}\frac{mk}{n}\beta + \sum_i \max(0, s_{i,j}-\alpha_i-\beta)$, whose minimizer is the $(mk/n{+}1)$-th largest entry of $\bm{s}_{:,j}-\bm{\alpha}$, again the $(1-k/n)$-th quantile: $$\begin{equation}
    \beta_j^*
    = \operatorname{quantile}_{1-k/n}\big(\bm{s}_{:,j} - \bm{\alpha}\big).
\end{equation}$$ Both updates are thus the same quantile along the token and expert axes, respectively, which gives the method its name. Fig. 7 illustrates the expert-side update as equalizing the accepted upper tail of each expert’s margin distribution, and Alg. 1 summarizes the resulting alternating solver.

Initialize $\bm{\beta} = \bm{0}_{1\times n}$

#### From assignment to routing

At the optimum of Eq. 25, $x_{i,j}^*=1$ if and only if $s_{i,j}-\alpha_i^*-\beta_j^*>0$; combined with the token constraint $\sum_j x_{i,j}^*=k$, the selected experts are exactly the Top-$k$ entries of $\bm{s}_i-\bm{\beta}^*$. Routing therefore requires only the expert thresholds $\bm{\beta}\in\mathbb{R}^{n}$ (equivalently, the bias $\bm{b}=-\bm{\beta}$ of Eq. 13), while the token thresholds $\bm{\alpha}\in\mathbb{R}^{m}$ are intermediate variables tied to the dynamic training batch and are discarded. This asymmetry preserves train–inference consistency: at deployment, routing is a fixed Top-$k$ selection with a frozen bias, and no quantile computation is needed.

#### Relation to sign-based loss-free updates

The expert-side subproblem underlying Eq. 28 has (sub)gradient $$\begin{equation}
    \frac{\partial \mathcal{L}}{\partial \beta_j}
    = \frac{mk}{n} - \sum_{i=1}^{m}\chi\big(s_{i,j}-\alpha_i-\beta_j>0\big),
\end{equation}$$ i.e., the target load minus the observed load of the expert $j$. A SignSGD step on this objective recovers the fixed-step sign update of auxiliary-loss-free balancing , up to the sign convention $\bm{b}=-\bm{\beta}$: the sign update retains only the direction of the load error in Eq. 29, whereas QB jumps directly to the exact coordinate minimizer of the same dual objective. This view explains both why QB requires no learning-rate-like hyperparameter and why it equilibrates within a few update steps even for nearly $10^3$ experts. QB is likewise related to BIP , which solves the same assignment with inequality constraints $\sum_j x_{i,j}\le k$ and $\sum_i x_{i,j}\le mk/n$; the induced non-negativity constraints on $\bm{\alpha}$ and $\bm{\beta}$ add a $\max(0,\cdot)$ clipping to both updates, which can only suppress over-selected experts without promoting under-selected ones, and markedly slows equilibration in our experiments. Finally, the resulting fixed-Top-$k$ routing is related to expert-specific threshold routing but differs from Expert Threshold routing, which maintains EMA thresholds and permits a variable number of selected experts per token .

# D Histogram-Based Quantile Estimation

The QB update of Eq. 14 asks for a quantile taken over the whole training step: for each of the $n$ experts, the $(1-k/n)$-th quantile of the margins $s_{i,j}-\alpha_i$, where the token count $m$ spans millions of tokens sharded across data-parallel ranks and gradient-accumulation steps. Gathering $O(mn)$ margins for an exact quantile is impractical inside the training loop. The key observation is that the update never needs the margins themselves, only their per-expert distribution, which a histogram summarizes at fixed cost. Kimi K3 therefore maintains a binned histogram per expert and reads the quantile from it. Concretely, we histogram the *required bias* $r_{i,j}:=\alpha_i-s_{i,j}$, the bias that would place expert $j$ exactly at token $i$’s cutoff; negating the margins reverses their order, so the QB target $\widehat{b}_j$ of Eq. 14 is exactly the $(k/n)$-quantile of $r_{:,j}$.

#### Binning range

The first question is which interval to bin over, and here the required bias helps: its range is bounded by the current bias itself. Router scores are sigmoid outputs, so $s_{i,j}\in(0,1)$, and the cutoff $\alpha_i$ is itself the biased score $s_{i,j'}+b_{j'}$ of some expert $j'$, so it lies in $(b_{\min},\,1+b_{\max})$, with $b_{\min}$ and $b_{\max}$ the extremes of the current bias. Every $r_{i,j}$ therefore falls in $[b_{\min}-1,\,b_{\max}+1]$. We partition this interval into $B$ uniform bins, which we find sufficient in practice, and recompute the range every step, so the bin width $w=(b_{\max}-b_{\min}+2)/B$ stays adapted to the bias as it spreads to correct imbalance.

#### Accumulation and recovery

The rest of the procedure follows the structure of a training step. During each forward pass, every rank scatter-adds its local $r_{i,j}$ values into a per-expert count matrix $\mathbf{H}\in\mathbb{N}^{n\times B}$, accumulating over all micro-batches with no communication. At the end of the step, a single all-reduce sums the local counts into the global histogram, and every rank recovers the quantile from the same pooled counts. Each expert’s histogram counts every token once, so the target rank is exactly the target load $q=mk/n$ of § 2.3.3, now taken over the full step: we select the first bin whose cumulative count reaches $\lceil q\rceil$ and interpolate linearly within it. If bin $\beta_j$ is selected, with cumulative count $c_j$ before it and $h_j$ counts inside it, then $$\begin{equation*}
    \widehat{b}_j
    = b_{\min}-1+\Bigl(\beta_j+\operatorname{clip}\bigl(\tfrac{q-c_j}{h_j},\,0,\,1\bigr)\Bigr)w,
\end{equation*}$$ and the resulting biases are mean-centered as in Eq. 14.

#### Properties

Three properties make this estimator practical at scale. First, it is accurate: the cumulative counts are exact at bin edges, so the true quantile and its estimate lie in the same bin and the error is bounded by the bin width $w$; with $B=1000$ this is at most a few $10^{-3}$, and we observe no measurable residual load imbalance. Second, it is cheap: the only communication is one integer all-reduce of $nB$ values per layer per step, independent of $m$, which in our configuration is below $1\%$ of the cost of exchanging the raw margins over a process group every micro-batch, the natural alternative. Third, it estimates the right quantity: because counts are additive, the global histogram is exactly invariant to how tokens are partitioned across ranks or accumulation steps, and the estimate is the quantile of the pooled global batch rather than an average of per-rank quantiles, which generally differs. As a further refinement, maintaining an exponential moving average of the estimated quantiles across steps reduces batch-to-batch sampling noise and can improve load balance still further.

# E MoonEP General Upper Bound Proof

Let $m_r(P)$ denote the number of redundant experts placed on rank $r$ under plan $P$. For a router output $I$, the planning objective is to minimize the maximum number of redundant experts on any rank, i.e., $M(I) = \min_P \max_r \{m_r(P)\}$. We prove that $M(I) \le E/R$ always holds (Theorem 1) and that this bound is essentially tight: there exist router outputs for which $M = \lceil E(R-1)/R^2 \rceil \approx E/R$ (Theorem 2).

#### Proof of Theorem 1 (General Upper Bound)

The goal is to prove that $M(I) \le E/R$ holds for any router output $I$. Key lemma: there exists a plan $P^*$ such that every EP rank receives exactly the same number of tokens ($S \times K$), and the remote tokens of each rank come from only one other EP rank. The construction is as follows: initially, every rank holds only local tokens, and ranks are classified as underloaded or overloaded accordingly. We repeatedly pick an underloaded rank and an overloaded rank, and migrate tokens from the overloaded rank to fill the underloaded rank exactly up to the balanced value $S \times K$; the overloaded rank may remain overloaded, become exactly balanced, or become underloaded, and is put back into the corresponding set. This is repeated until all ranks are perfectly balanced. Each fill makes one underloaded rank balanced and it never changes afterwards, so the process terminates after at most $R-1$ fills; meanwhile, each rank is filled at most once, so its remote tokens come from a single rank, which proves the lemma. Consequently, supposing all remote tokens of rank $r$ come from rank $s$; these tokens belong to at most $E/R$ local experts on rank $s$, hence $m_r(P^*) \le E/R$, and therefore

$$\begin{equation}
    M(I)=\min_{P}\ \max_{r}\big\{m_r(P)\big\} \le \max_{r}\big\{m_r(P^*)\big\} \le \frac{E}{R}
\end{equation}$$

#### Proof of Theorem 2 (Tightness of the Upper Bound)

Construct a router output $I^*$ as follows: the experts on EP rank 0 receive no tokens, while all experts on the other $R-1$ ranks share all tokens evenly. Then all $S \times K \times R$ tokens are evenly divided among $E(R-1)/R$ experts, so each expert receives $\frac{SKR^2}{E(R-1)}$ tokens. Under any plan $P$, rank 0 must receive $S \times K$ tokens, all of which are remote, and these tokens involve at least $SK \big/ \frac{SKR^2}{E(R-1)} = \frac{E(R-1)}{R^2}$ distinct experts; taking the ceiling, rank 0 requires at least $\left\lceil\frac{E(R-1)}{R^2}\right\rceil$ redundant experts, hence $M(I^*) \ge \left\lceil\frac{E(R-1)}{R^2}\right\rceil$. Conversely, by constructing a plan with the filling procedure from the proof of Theorem 1 and migrating tokens expert-wise preferentially, the number of redundant experts on every rank can be kept within this value, so equality holds. Since $\left\lceil\frac{E(R-1)}{R^2}\right\rceil \approx \frac{E}{R}$ when $R$ is large, the upper bound in Theorem 1 is essentially tight: there is no general upper bound significantly smaller than $E/R$.

# F Chat Template

The Kimi K3 chat template is redesigned around three goals. The first is *extensibility*: new capabilities should be introduced through backward-compatible message formats rather than template revisions, so that a single template serves the entire model generation. The second is a *low alignment tax*: the format should be learnable with minimal supervised data, supporting a pipeline in which a lightly fine-tuned pre-trained model can proceed directly to reinforcement learning. The third is *decoding friendliness*: the structure should admit simple encoders, streaming parsers, and grammar-constrained enforcers. To these ends, the template adopts XTML (eXtensible Token Markup Language), an XML-like markup in which the angle-bracket syntax is replaced by three reserved special tokens: `[open]`, `[sep]` and `[close]`, with an additional `[end_of_msg]` token as the generation stop marker. An element `[open]tag attr="value"[sep] … [close]tag[sep]` is isomorphic to its XML counterpart, but every structural boundary is an explicit special token, which removes tokenization ambiguity at element boundaries and simplifies constrained decoding.

Figure 18: Structure of the Kimi K3 chat template. **(a)** Context layout: global option messages precede the input messages, while one-shot option messages follow them, so that per-request options leave the history KV cache intact; dynamically loaded tools are injected mid-session as input option messages (dashed). **(b)** Anatomy of an assistant message: the body is organized into `think`, `response`, and `tools` channels. **(c)** Expansion of the `tools` channel: parallel tool calls are indexed so that tool results can be matched to their calls, and arguments are typed.

#### Messages and zones

The top-level unit of the context is the message, and messages fall into two categories by origin (Fig. 18a). *Input messages* serialize the `messages` field of the request, covering the familiar system, user, assistant, and tool roles. *Option messages* translate request options into instructions that the model reads in context, and their placement reflects their scope. *Global options*—the tool declaration (`type="tool-declare"`) and the reasoning-effort setting—appear before all input messages: they govern the whole session and rarely change, so modifying them invalidates the KV cache anyway. *One-shot options* (`tool_choice`, `response_format`) are appended after the input messages, so that per-request changes leave the history KV cache intact. A third kind, the *input option message*, is interleaved with input messages to supplement or override a global option mid-session. This mechanism supports *dynamically loaded tools*: tools retrieved or loaded during a conversation are announced through an additional tool-declare message, after which the model’s available toolset expands without rebuilding the preceding context.

#### Channels

The body of an assistant message is organized into *channels*, a concept inspired by OpenAI’s Harmony response format : `think` carries the reasoning trace, `response` the user-visible answer, and `tools` the tool calls (Fig. 18b). The two generation modes are selected purely through the generation prefix—`[open]think[sep]` for thinking mode and `[open]response[sep]` for instruct mode—rather than through separate templates. Kimi K3 supports only *preserved thinking*: in thinking mode, the think channel is always retained in the history—kept even when its content is empty—so that the model observes a consistent message structure across turns; in instruct mode, historical messages contain only the response and tools channels.

#### Tool calling

Within the tools channel, each call carries `tool` and `index` attributes; the index numbers parallel calls within a message, and each tool-result message repeats the same `tool`/`index` pair and follows the order of its call, so that results are unambiguously associated with calls. Arguments are typed: string arguments appear as raw text, while values of other JSON types are compactly serialized. Free-form text such as code is therefore a first-class citizen rather than an escaped JSON string. A pure-JSON fallback block covers inputs whose arguments cannot be decomposed into typed argument blocks; it occurs only in input tokens, never in model outputs, and its loss is masked during training.

#### Reasoning effort and options

Reasoning effort is exposed as a global option message of type `thinking-effort`, inserted after the tool declaration and before the input messages. Instead of modifying the generation prefix or exposing a token budget, the message states the requested level in natural language and acts as a generation-constraint instruction. The schema reserves four levels (`low`, `medium`, `high`, and `max`), of which Kimi K3 supports a subset. This representation decouples the effort interface from the template syntax, and it aligns directly with the effort-conditioned training described in §4.1.1 and §4.1.2.

More broadly, this is the common implementation of all option messages: `tool_choice`, `response_format`, and `thinking-effort` are each translated into a short natural-language instruction placed in context, rather than into dedicated special syntax. Because the pre-trained model already follows such instructions well, new options can be introduced with little or no additional training—a direct embodiment of the low-alignment-tax design principle stated above.

## References

Kimi Team, Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, et al. Kimi Linear: An Expressive, Efficient Attention Architecture. 2025. arXiv:2510.26692.

Kimi Team. Attention Residuals. 2026.

Kimi Team. Kimi K2: Open Agentic Intelligence. 2025. arXiv:2507.20534.

Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, et al. Scaling Laws for Neural Language Models. 2020. arXiv:2001.08361.

Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, et al. Training Compute-Optimal Large Language Models. 2022. arXiv:2203.15556.

OpenAI. Learning to Reason with LLMs. *://openai.com/index/learning-to-reason-with-llms/*, 2024.

OpenAI. Introducing OpenAI o3 and o4-mini. 2025. <https://openai.com/index/introducing-o3-and-o4-mini/>

Anthropic. Claude’s Extended Thinking. *://www.anthropic.com/research/visible-extended-thinking*, 2025.

Anthropic. Introducing Claude 4. *://www.anthropic.com/news/claude-4*, 2025.

Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang, Qihao Zhu, Runxin Xu, Ruoyu Zhang, et al. DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. *Nature*, 2025. doi:10.1038/s41586-025-09422-z. <http://dx.doi.org/10.1038/s41586-025-09422-z>

Kimi Team. Kimi k1.5: Scaling Reinforcement Learning with LLMs. 2025. arXiv:2501.12599.

Kimi Team. Kimi K2.5: Visual Agentic Intelligence. *arXiv preprint arXiv:2602.02276*, 2026.

Aohan Zeng, Xin Lv, Zhenyu Hou, Zhengxiao Du, Qinkai Zheng, Bin Chen, Da Yin, Chendi Ge, et al. GLM-5: from Vibe Coding to Agentic Engineering. 2026. arXiv:2602.15763.

DeepSeek-AI. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. *arXiv preprint arXiv:2606.19348*, 2026.

Xiaomi MiMo Team. MiMo-V2.5-Pro. *://huggingface.co/collections/XiaomiMiMo/mimo-v25*, 2026.

Thinking Machines Lab. Inkling: Our Open-Weights Model. *://thinkingmachines.ai/news/introducing-inkling/*, 2026.

Kevin Lu, Thinking Machines Lab. On-policy distillation. *Thinking Machines Lab: Connectionism*, 2025. <https://thinkingmachines.ai/blog/on-policy-distillation/>

B. Xiao, B. Xia, B. Yang, B. Gao, B. Shen, C. Zhang, C. He, C. Lou, et al. MiMo-V2-Flash Technical Report. *arXiv preprint arXiv:2601.02780*, 2026.

Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber. Linear Transformers Are Secretly Fast Weight Programmers. *Proceedings of ICML*, 2021. <https://proceedings.mlr.press/v139/schlag21a.html>

Songlin Yang, Jan Kautz, Ali Hatamizadeh. Gated Delta Networks: Improving Mamba2 with Delta Rule. *Proceedings of ICLR*, 2025. <https://openreview.net/forum?id=r8H7xhYPwz>

Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim. Parallelizing Linear Transformers with the Delta Rule over Sequence Length. *Proceedings of NeurIPS*, 2024.

Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, Yoon Kim. Gated Linear Attention Transformers with Hardware-Efficient Training. *Proceedings of ICML*, 2024.

Tri Dao, Albert Gu. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. *CoRR*, 2024. arXiv:2405.21060. doi:10.48550/ARXIV.2405.21060.

Zhen Qin, Songlin Yang, Weixuan Sun, Xuyang Shen, Dong Li, Weigao Sun, Yiran Zhong. HGRN2: Gated Linear RNNs with State Expansion. 2024. arXiv:2404.07904.

Soham De, Samuel L. Smith, Anushan Fernando, Aleksandar Botev, George Cristian-Muraru, Albert Gu, Ruba Haroun, Leonard Berrada, et al. Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models. 2024. arXiv:2402.19427.

Bo Peng, Ruichong Zhang, Daniel Goldstein, Eric Alcaide, Xingjian Du, Haowen Hou, Jiaju Lin, Jiaxing Liu, et al. RWKV-7 "Goose" with Expressive Dynamic State Evolution. 2025. arXiv:2503.14456.

Biao Zhang, Rico Sennrich. Root mean square layer normalization. *Advances in NeurIPS*, 2019.

Zihan Qiu, Zekun Wang, Bo Zheng, Zeyu Huang, Kaiyue Wen, Songlin Yang, Rui Men, Le Yu, et al. Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free. 2025. arXiv:2505.06708.

DeepSeek-AI. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. 2024. arXiv:2405.04434.

Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. Yarn: Efficient context window extension of large language models. *arXiv preprint arXiv:2309.00071*, 2023.

Haiquan Qiu, Quanming Yao. Why Low-Precision Transformer Training Fails: An Analysis on Flash Attention. *International Conference on Learning Representations (ICLR)*, 2026. arXiv:2510.04212.

Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. Deep Residual Learning for Image Recognition. 2015. arXiv:1512.03385.

Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio. Neural Machine Translation by Jointly Learning to Align and Translate. 2014. arXiv:1409.0473.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, Illia Polosukhin. Attention is All you Need. *Advances in NeurIPS*, 2017. <https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf>

Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, FranFleuret. Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. *Proceedings of ICML*, 2020. <https://proceedings.mlr.press/v119/katharopoulos20a.html>

Maxim Milakov, Natalia Gimelshein. Online normalizer calculation for softmax. 2018. arXiv:1805.02867.

Venmugil Elango, Nidhi Bhatia, Roger Waleffe, Rasoul Shafipour, Tomer Asida, Abhinav Khattar, Nave Assaf, Maximilian Golub, et al. LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts. 2026. arXiv:2601.18089.

Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen, Jiashi Li, Wangding Zeng, et al. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. 2024. arXiv:2401.06066.

Yann N. Dauphin, Angela Fan, Michael Auli, David Grangier. Language Modeling with Gated Convolutional Networks. *Proceedings of the 34th International Conference on Machine Learning*, 2017. <https://proceedings.mlr.press/v70/dauphin17a.html>

Noam Shazeer. GLU Variants Improve Transformer. 2020. arXiv:2002.05202.

Peijie Jiang, Yuqi Feng, Cunyin Peng, Qian Zhao, Jia Liu, Kunlong Chen, Zhiqiang Zhang, Jun Zhou. PowLU: An Activation Function for Stable Pre-Training of LLMs. 2026. arXiv:2605.25704.

William Fedus, Barret Zoph, Noam Shazeer. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. *Journal of Machine Learning Research*, 2022.

DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, et al. DeepSeek-V3 Technical Report. 2024. arXiv:2412.19437.

Ailin Huang, Ang Li, Aobo Kong, others. Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters. *arXiv preprint arXiv:2602.10604*, 2026.

Jianlin Su. Travels in MoE: 6. Promoting Load Balance via Optimal Assignment. 2026. <https://spaces.ac.cn/archives/11619>

Hanchi Sun, Yixin Liu, Yonghui Wu, Lichao Sun. Expert Threshold Routing for Autoregressive Language Modeling with Dynamic Computation Allocation and Load Balancing. 2026. arXiv:2603.11535.

Kimi Team. Kimi-vl technical report. *arXiv preprint arXiv:2504.07491*, 2025.

Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, Jeremy Bernstein. Muon: An Optimizer for Hidden Layers in Neural Networks. 2024. <https://kellerjordan.github.io/posts/muon/>

Jianlin Su. Muon Optimizer Guide: Quick Start and Key Details. 2025. <https://kexue.fm/archives/11416>

Shengding Hu, Yuge Tu, Xu Han, others. MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies. 2024. arXiv:2404.06395.

Bita Darvish Rouhani, Ritchie Zhao, Ankit More, Mathew Hall, Alireza Khodamoradi, Summer Deng, others. Microscaling Data Formats for Deep Learning. *arXiv preprint arXiv:2310.10537*, 2023. arXiv:2310.10537.

Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang, Andrew Howard, Hartwig Adam, Dmitry Kalenichenko. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2018.

Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. 2025. arXiv:2503.01840.

Alexander Samarin, Sergei Krutikov, Anton Shevtsov, Sergei Skvortsov, Filipp Fisin, Alexander Golubev. LK Losses: Direct Acceptance Rate Optimization for Speculative Decoding. 2026. arXiv:2602.23881.

Kimi CLI. 2026. <https://www.kimi.com/code>

Claude Code. 2026. <https://docs.anthropic.com/en/docs/claude-code>

Codex. 2026. <https://github.com/openai/codex>

OpenClaw. 2026. <https://docs.openclaw.ai/>

Hermes Agent. 2026. <https://hermes-agent.nousresearch.com/docs/>

Songlin Yang, Yu Zhang. FLA: A Triton-Based Library for Hardware-Efficient Implementations of Linear Attention Mechanism. 2024. <https://github.com/fla-org/flash-linear-attention>

Benjamin F. Spector, Simran Arora, Aaryan Singhal, Arjun Parthasarathy, Daniel Y. Fu, Christopher Ré. ThunderKittens: Simple, Fast, and Adorable Kernels. *The Thirteenth International Conference on Learning Representations*, 2025. <https://openreview.net/forum?id=0fJfVOSUra>

Lei Wang, Yu Cheng, Yining Shi, Zhengju Tang, Zhiwen Mo, Wenhao Xie, Lingxiao Ma, Yuqing Xia, et al. TileLang: A Composable Tiled Programming Model for AI Systems. *arXiv preprint arXiv:2504.17577*, 2025. <https://arxiv.org/abs/2504.17577>

Yutian Chen, Zhiyuan Li, Yucheng Wang, Ming Wei. FlashKDA: Flash Kimi Delta Attention. 2026. <https://github.com/MoonshotAI/FlashKDA>

Yaoyu Wang. Context Parallelism for DeltaNet. 2025. <https://yywangcs.notion.site/DeltaNet-2a9fc9f5d8058013a498f34e0b25bd52>

Hao Liu, Matei Zaharia, Pieter Abbeel. Ring Attention with Blockwise Transformers for Near-Infinite Context. 2023. arXiv:2310.01889.

Weigao Sun, Zhen Qin, Dong Li, Xuyang Shen, Yu Qiao, Yiran Zhong. Linear Attention Sequence Parallelism. 2024. arXiv:2404.02882.

Weigao Sun, Disen Lan, Yiran Zhong, Xiaoye Qu, Yu Cheng. LASP-2: Rethinking Sequence Parallelism for Linear Attention and Its Hybrid. 2025. arXiv:2502.07563.

Eric Martin, Chris Cundy. Parallelizing Linear Recurrent Neural Nets Over Sequence Length. *Proceedings of ICLR*, 2018. <https://openreview.net/forum?id=HyUNwulC->

Yanping Huang, Youlong Cheng, Ankur Bapna, Orhan Firat, Dehao Chen, Mia Chen, HyoukJoong Lee, Jiquan Ngiam, et al. Gpipe: Efficient training of giant neural networks using pipeline parallelism. *Advances in neural information processing systems*, 2019.

Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary, Vijay Korthikanti, Dmitri Vainbrand, Prethvi Kashinkunti, et al. Efficient large-scale language model training on gpu clusters using megatron-lm. *Proceedings of the international conference for high performance computing, networking, storage and analysis*, 2021.

Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, et al. Gshard: Scaling giant models with conditional computation and automatic sharding. *arXiv preprint arXiv:2006.16668*, 2020.

Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, Yuxiong He. Zero: Memory optimizations toward training trillion parameter models. *SC20: International Conference for High Performance Computing, Networking, Storage and Analysis*, 2020.

Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, Yuxiong He. DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models. 2023. arXiv:2309.14509.

Chenggang Zhao, Shangyan Zhou, Liyue Zhang, Chengqi Deng, Zhean Xu, Yuxuan Liu, Kuai Yu, Jiashi Li, et al. DeepEP: an efficient expert-parallel communication library. *GitHub*, 2025.

Zijie Yan, Hongxiao Bai, Xin Yao, Dennis Liu, Tong Liu, Hongbin Liu, Pingtian Li, Evan Wu, et al. Scalable Training of Mixture-of-Experts Models with Megatron Core. 2026. arXiv:2603.07685.

Xinming Wei, Chao Jin, Tuo Dai, Yinmin Zhong, Shan Yu, Chengxu Yang, Bingyang Wu, Zili Zhang, et al. UltraEP: Unleash MoE Training and Inference on Rack-Scale Nodes with Near-Optimal Load Balancing. 2026. arXiv:2606.04101.

Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao. SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations. 2025. arXiv:2512.14080.

Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving. 2024. arXiv:2407.00079.

Jingyuan Liu, Jianlin Su, Xingcheng Yao, Zhejun Jiang, Guokun Lai, Yulun Du, Yidao Qin, Weixin Xu, et al. Muon is Scalable for LLM Training. 2025. arXiv:2502.16982.

Weiqi Feng, Yangrui Chen, Shaoyu Wang, Yanghua Peng, Haibin Lin, Minlan Yu. Optimus: Accelerating Large-Scale Multi-Modal LLM Training by Bubble Exploitation. *2025 USENIX Annual Technical Conference (USENIX ATC 25)*, 2025. <https://www.usenix.org/conference/atc25/presentation/feng>

Alexandru Agache, Marc Brooker, Alexandra Iordache, Anthony Liguori, Rolf Neugebauer, Phil Piwonka, Diana-Maria Popa. Firecracker: Lightweight Virtualization for Serverless Applications. *17th USENIX Symposium on Networked Systems Design and Implementation (NSDI)*, 2020.

Huiba Li, Yifan Yuan, Rui Du, Kai Ma, Lanzheng Liu, Windsor Hsu. DADI: Block-Level Image Service for Agile and Elastic Application Deployment. *2020 USENIX Annual Technical Conference (USENIX ATC)*, 2020.

Dao AI Lab. ReplaySSM: Cache SSM Inputs, Not State. *://tridao.me/blog/2026/replayssm/*, 2026.

Better MoE Model Inference with Warp Decode. 2026. <https://cursor.com/blog/warp-decode>

David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, Samuel R Bowman. Gpqa: A graduate-level google-proof q&a benchmark. *First Conference on Language Modeling*, 2024.

Artificial Analysis. 2026. <https://artificialanalysis.ai/>

Artificial Analysis Long Context Reasoning (AA-LCR). 2026. <https://artificialanalysis.ai/evaluations/artificial-analysis-long-context-reasoning>

Long Phan, Alice Gatti, Ziwen Han, Nathaniel Li, Josephina Hu, Hugh Zhang, Chen Bo Calvin Zhang, Mohamed Shaaban, et al. Humanity’s Last Exam. 2025. arXiv:2501.14249.

DeepSWE Benchmark. 2026. <https://deepswe.datacurve.ai/>

ProgramBench. 2026. <https://www.vals.ai/benchmarks/programbench>

Mike A Merrill, Alexander G Shaw, Nicholas Carlini, Boxuan Li, Harsh Raj, Ivan Bercovich, Lin Shi, Jeong Yeon Shin, et al. Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces. *arXiv preprint arXiv:2601.11868*, 2026.

FrontierSWE. 2026. <https://www.frontierswe.com/>

SWE Marathon. 2026. <https://www.swe-marathon.org/>

PostTrainBench. 2026. <https://posttrainbench.com/>

Bohan Lyu, Yucheng Yang, Siqiao Huang, Jiaru Zhang, Qixin Xu, Xinghan Li, Xinyang Han, Yicheng Zhang, et al. MLS-Bench: A Holistic and Rigorous Assessment of AI Systems on Building Better AI. 2026. arXiv:2605.08678.

Minyang Tian, Luyu Gao, Shizhuo Dylan Zhang, Xinan Chen, Cunwei Fan, Xuefei Guo, Roland Haas, Pan Ji, et al. SciCode: A Research Coding Benchmark Curated by Scientists. 2024. arXiv:2407.13168.

Jason Wei, Zhiqing Sun, Spencer Papay, Scott McKinney, Jeffrey Han, Isa Fulford, Hyung Won Chung, Alex Tachard Passos, et al. BrowseComp: A Simple Yet Challenging Benchmark for Browsing Agents. 2025. arXiv:2504.12516.

Nikhita Vedula, Marcus Collins, Eugene Agichtein, Oleg Rokhlenko. DeepSearchQA: Bridging the Comprehensiveness Gap for Deep Research Agents. 2025. <https://storage.googleapis.com/deepmind-media/DeepSearchQA/DeepSearchQA_benchmark_paper.pdf>

Manasi Sharma, Chen Bo Calvin Zhang, Chaithanya Bandi, Clinton Wang, Ankit Aich, Huy Nghiem, Tahseen Rabbani, Ye Htet, et al. ResearchRubrics: A Benchmark of Prompts and Rubrics For Evaluating Deep Research Agents. *The Fourteenth International Conference on Learning Representations*, 2026. <https://openreview.net/forum?id=ErnvfmSX0P>

Junlong Li, Wenshuo Zhao, Jian Zhao, Weihao Zeng, Haoze Wu, Xiaochen Wang, Rui Ge, Yuxuan Cao, et al. The Tool Decathlon: Benchmarking Language Agents for Diverse, Realistic, and Long-Horizon Task Execution. 2025. arXiv:2510.25726.

Zijian Wu, Xiangyan Liu, Xinyuan Zhang, Lingjun Chen, Fanqing Meng, Lingxiao Du, Yiran Zhao, Fanshi Zhang, et al. MCPMark: A benchmark for stress-testing realistic and comprehensive mcp use. *arXiv preprint arXiv:2509.24002*, 2025.

Chaithanya Bandi, Razvan-Gabriel Dumitru, Ben Hertzberg, Divyansh Agarwal, Geobio Boo, Tejas Polakam, Sami Hassaan, Jeff Da, et al. MCP-Atlas: A Large-Scale Benchmark for Tool-Use Competency with Real MCP Servers. 2026. arXiv:2602.00933.

Daniel Shepard, Robin Salimans. AutomationBench. 2026. arXiv:2604.18934.

Yuetai Li, Yichen Feng, Zhangchen Xu, Zixian Ma, Kaiyuan Zheng, Fengqing Jiang, Xinghua Sun, Rulin Shao, et al. JobBench: Aligning Agent Work With Human Will. 2026. arXiv:2605.26329.

Tejal Patwardhan, Rachel Dias, Elizabeth Proehl, Grace Kim, Michele Wang, Olivia Watkins, Simón Posada Fishman, Marwan Aljubeh, et al. GDPval: Evaluating AI Model Performance on Real-World Economically Valuable Tasks. 2025. arXiv:2510.04374.

AA-Briefcase: Agentic Knowledge Work Benchmark. 2026. <https://artificialanalysis.ai/evaluations/aa-briefcase>

Agents’ Last Exam. 2026. <https://agents-last-exam.org/leaderboard>

Yiyou Sun, Xinyang Han, Weichen Zhang, Yuanbo Pang, Tianyu Wang, Yuhan Cao, Yixiao Huang, Chris Duroiu, et al. Agents’ Last Exam. 2026. arXiv:2606.05405.

Bertie Vidgen, Austin Mann, Abby Fennelly, John Wright Stanly, Lucas Rothman, Marco Burstein, Julien Benchek, David Ostrofsky, et al. APEX-Agents. 2026. arXiv:2601.14242.

Krista Opsahl-Ong, Arnav Singhvi, Jasmine Collins, Ivan Zhou, Cindy Wang, Ashutosh Baheti, Owen Oertell, Jacob Portes, et al. OfficeQA Pro: An Enterprise Benchmark for End-to-End Grounded Reasoning. 2026. arXiv:2603.08655.

Jian Zhu, Yuzheng Zhang, Zeyao Ma, Bohan Zhang, Armin Schoepf, Daniel Woloch, Peter Yiliu Wang, Guangyu Robert Yang, et al. SpreadsheetBench 2: Evaluating Agents on End-to-End Business Spreadsheet Workflows. 2026. arXiv:2606.29955.

Tianbao Xie, Mengqi Yuan, Danyang Zhang, Xinzhuang Xiong, Zhennan Shen, Zilong Zhou, Xinyuan Wang, Yanxu Chen, et al. Introducing OSWorld-Verified. *xlang.ai*, 2025. <https://xlang.ai/blog/osworld-verified>

Mengqi Yuan, Zilong Zhou, Xinzhuang Xiong, Weiming Wu, Jiayang Sun, Jiamin Song, Kaiqian Cui, Bowen Wang, et al. OSWorld2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks. 2026. arXiv:2606.29537.

Kean Shi, Zihang Li, Tianyi Ma, Zengji Tu, Jialong Wu, Xinbo Xu, Qingyao Yang, Ruoyu Wu, et al. SaaS-Bench: Can Computer-Use Agents Leverage Real-World SaaS to Solve Professional Workflows?. 2026. arXiv:2605.15777.

$\tau^3$-Banking. 2026. <https://taubench.com/blog/tau-knowledge.html>

Harvey LAB: Legal Agent Benchmark. 2026. <https://www.harvey.ai/blog/introducing-harveys-legal-agent-benchmark>

CorpFin v2. 2026. <https://www.vals.ai/benchmarks/corp_fin_v2>

Finance Agent v2. 2026. <https://www.vals.ai/benchmarks/fabv2>

Legal Research Bench. 2026. <https://www.vals.ai/benchmarks/legal_research>

Runjie Zhou, Youbo Shao, Haoyu Lu, Bowei Xing, Tongtong Bai, Yujie Chen, Jie Zhao, Lin Sui, et al. WorldVQA: Measuring Atomic World Knowledge in Multimodal Large Language Models. 2026. arXiv:2602.02537.

Linke Ouyang, Yuan Qu, Hongbin Zhou, Jiawei Zhu, Rui Zhang, Qunshu Lin, Bin Wang, Zhiyuan Zhao, et al. OmniDocBench: Benchmarking Diverse PDF Document Parsing with Comprehensive Annotations. 2025. arXiv:2412.07626.

Kimi Team. PerceptionBench: Evaluating Atomic Visual Perception in Multimodal Large Language Models. 2026. arXiv:2607.24957.

Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, et al. Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis. 2024. arXiv:2405.21075.

Yilun Zhao, Haowei Zhang, Lujing Xie, Tongyan Hu, Guo Gan, Yitao Long, Zhiyuan Hu, Weiyuan Chen, et al. MMVU: Measuring Expert-Level Multi-Discipline Video Understanding. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2025.

Liang Chen, Weichu Xie, Yiyan Liang, Hongfeng He, Hans Zhao, Zhibo Yang, Zhiqi Huang, Haoning Wu, et al. BabyVision: Visual Reasoning Beyond Language. 2026. arXiv:2601.06521.

Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, et al. MMMU-Pro: A More Robust Multi-discipline Multimodal Understanding Benchmark. 2024. arXiv:2409.02813.

Zirui Wang, Mengzhou Xia, Luxi He, Howard Chen, Yitao Liu, Richard Zhu, Kaiqu Liang, Xindi Wu, et al. CharXiv: Charting Gaps in Realistic Chart Understanding in Multimodal LLMs. 2024. arXiv:2406.18521.

Ke Wang, Junting Pan, Weikang Shi, Zimu Lu, Houxing Ren, Aojun Zhou, Mingjie Zhan, Hongsheng Li. Measuring Multimodal Mathematical Reasoning with MATH-Vision Dataset. *Advances in NeurIPS*, 2024. doi:10.52202/079017-3014. <https://proceedings.neurips.cc/paper_files/paper/2024/file/ad0edc7d5fa1a783f063646968b7315b-Paper-Datasets_and_Benchmarks_Track.pdf>

Jonathan Roberts, Mohammad Reza Taesiri, Ansh Sharma, Akash Gupta, Samuel Roberts, Ioana Croitoru, Simion-Vlad Bogolin, Jialu Tang, et al. ZeroBench: An Impossible Visual Benchmark for Contemporary Large Multimodal Models. 2025. arXiv:2502.09696.

Claude Fable 5. 2026. <https://www.anthropic.com/news/claude-fable-5-mythos-5>

GPT-5.6 Sol. 2026. <https://openai.com/index/previewing-gpt-5-6-sol/>

Claude Opus 4.8. 2026. <https://www.anthropic.com/news/claude-opus-4-8>

GPT-5.5. 2026. <https://openai.com/index/introducing-gpt-5-5/>

GLM-5.2. 2026. <https://z.ai/blog/glm-5.2>

Vals AI. 2026. <https://www.vals.ai/>

The Tool Decathlon: Benchmarking Language Agents for Diverse, Realistic, and Long-Horizon Task Execution. <https://toolathlon.xyz/introduction>

JobBench: Aligning Agent Work with Human Will. <https://job-bench.github.io/>

UK AI Security Institute, U.S. Center for AI Standards, Innovation. Preliminary Assessment of Kimi K3’s Cyber Capabilities. *://www.aisi.gov.uk/blog/preliminary-assessment-of-kimi-k3s-cyber-capabilities*, 2026.

LMArena Leaderboard. 2026. <https://lmarena.ai/leaderboard>

Claude Sonnet 5. 2026. <https://www-cdn.anthropic.com/283ef97c476cf442c91d9a37d5b214242a55bb92/Claude%20Sonnet%205%20System%20Card.pdf>

Claude Sonnet 5. 2026. <https://www.anthropic.com/news/claude-sonnet-5>

Philippe Tillet, Hsiang-Tsung Kung, David Cox. Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations. *Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL)*, 2019.

Chris Lattner, Mehdi Amini, Uday Bondhugula, Albert Cohen, Andy Davis, Jacques Pienaar, River Riddle, Tatiana Shpeisman, et al. MLIR: Scaling Compiler Infrastructure for Domain Specific Computation. *2021 IEEE/ACM International Symposium on Code Generation and Optimization (CGO)*, 2021. doi:10.1109/CGO51591.2021.9370308.

Adam Paszke, others. PyTorch: An Imperative Style, High-Performance Deep Learning Library. 2019. arXiv:1912.01703.

NCCL: The NVIDIA Collective Communications Library. 2026. <https://developer.nvidia.com/nccl>

Jason Ansel, Edward Z. Yang, Horace He, Natalia Gimelshein, Animesh Jain, others. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*, 2024. doi:10.1145/3620665.3640366.

cuBLAS. 2026. <https://developer.nvidia.com/cublas>

Inc. Nangate. Nangate 45nm Open Cell Library. *://si2.org/open-cell-library/*, 2010.

Kimi Team. Kimi K3: Open Frontier Intelligence. <https://www.kimi.com/blog/kimi-k3>

Mike Lewis, Shruti Bhosale, Tim Dettmers, Naman Goyal, Luke Zettlemoyer. BASE Layers: Simplifying Training of Large, Sparse Models. *Proceedings of ICML*, 2021.

Yuan Sun. Binary-Integer-Programming Based Algorithm for Expert Load Balancing in Mixture-of-Experts Models. 2025. arXiv:2502.15451.

OpenAI Harmony Response Format. 2025. <https://github.com/openai/harmony>

[^1]: <https://huggingface.co/moonshotai/Kimi-K3>

[^2]: The construction builds on DeltaNet context parallelism . The KDA implementation is available in [FLA PR #691](https://github.com/fla-org/flash-linear-attention/pull/691).

[^3]: <https://github.com/MoonshotAI/MoonEP>

[^4]: AgentENV is open-sourced at <https://github.com/kvcache-ai/AgentENV>

[^5]: <https://github.com/MoonshotAI/minitriton>

[^6]: <https://github.com/MoonshotAI/nano-kpu>
