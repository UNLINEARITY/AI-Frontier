---
id: minimax:minimax-01-scaling-foundation-models-with-lightning-attention
title: MiniMax-01: Scaling Foundation Models with Lightning Attention
source_url: https://arxiv.org/abs/2501.08313v1
source_sha256: e5fe73cf990aa81f8e2fa43f2a5b650418308b0a07e0c5e1a994287afa77c0f2
arxiv_id: 2501.08313
arxiv_version: v1
arxiv_eprint_sha256: e7ad4fd7ab6776ca1346ddc8d448fc42a825b6ff5f1636339658916d98d564fd
arxiv_main_tex: main.tex
---
# MiniMax-01: Scaling Foundation Models with Lightning Attention

MiniMax[^1]

![](images/bcf10f1b3a9918848496c41b3ff692a6f22d8065db88e664f6d71a770a6bcd14.webp)

Figure 1: **Benchmark performance.** **(a)** MiniMax-Text-01 on core text benchmarks. **(b)** MiniMax-VL-01 on core multimodal benchmarks. **(c)** MiniMax-Text-01 on the long-context RULER [45] benchmark. The performance of leading commercial and open-source models is presented for reference.

# 1 Introduction

Large Language Models (LLMs) \[47, 99, 4, 31\] and Vision Language Models (VLMs) \[47, 99, 4, 31\] have made rapid progress in recent years, excelling at tasks like knowledge Q&A, complex reasoning, mathematics, coding, and vision-language understanding. The context window for most models currently ranges from 32K to 256K tokens. However, these lengths often fall short of practical needs—whether using a professional book as context, assisting with an entire programming project, or maximizing the potential of in-context learning through many-shot examples.

Context window expansion in the past two years has primarily resulted from more powerful GPUs and better I/O-aware softmax attention implementation \[25, 60\]. However, extending these windows further has proven challenging. This limitation arises from the inherent quadratic computational complexity of the transformer \[101\] architecture—further length extension causes computational demands to grow much faster than hardware capabilities can match. To address this challenge, researchers have proposed various methods for reducing the attention mechanism’s computational complexity: sparse attention \[10, 112\], linear attention \[76, 75, 81\], long convolutions \[77\], state space models (the Mamba series) \[36, 24, 87, 34, 100\], and linear RNNs \[78, 82\]. Despite their theoretical promise, these innovations have seen limited adoption in commercial-scale models.

In this report, we aim to build a model that matches the performance of leading commercial models while providing a context window longer by an order of magnitude. This ambitious objective requires carefully balancing multiple factors: network architecture, data, and computation.

Our approach begins with selecting the most promising architecture, succeeded by the optimization of the underlying training and inference framework to ensure its support. For the network architecture, we required linear attention—not just theoretically sound but highly efficient in practice, especially with long contexts. After extensive experimentation, we settled on a hybrid architecture mainly using lightning attention \[80\], an I/O-aware implementation of a linear attention variant \[75\]. In the architecture, one transformer block with softmax attention follows every seven transnormer blocks \[75\] with lightning attention.

We determined the model’s total parameters based on a practical constraint: the ability to process more than 1 million tokens on a single machine with up to 8 GPUs and 640GB memory using 8-bit quantization. To maximize parameter and computation capacity, we implemented a Mixture of Experts (MoE) \[55, 32\]. We comprehensively consider training resources, inference resources, and the final model performance, aiming to find a better balance among the three. Extensive experiments guided us toward the final model specifications: 456 billion parameters, 45.9 billion activations, and 32 experts.

Existing distributed training and inference frameworks are primarily optimized for softmax attention. However, our novel architecture, which integrates lightning attention, softmax attention, and MoE, necessitates a complete redesign of both our training and inference frameworks. Furthermore, the framework must possess the capability to support the training and inference of models with hundreds of billions of parameters and context windows extending over millions of tokens. To this end, we implement the all-to-all communication in MoE using expert parallel (EP) and expert tensor parallel (ETP). It aims to minimize the overhead associated with inter-GPU communication. To facilitate context windows with unlimited expansion, we design varlen ring attention to reduce the redundancy in computation and the improved version of Linear Attention Sequence Parallelism (LASP)  \[97\] to fully utilize the device’s parallel capabilities. Additionally, we have implemented a comprehensive set of CUDA kernels tailored for lightning attention inference, achieving over 75% Model Flops Utilization (MFU) \[18\] end-to-end on the Nvidia H20.

Building upon the architecture design and computation optimizations, we train our foundational language model, MiniMax-Text-01. Our pre-training process began with curating a diverse and high-quality corpus through rigorous data cleaning, reward-based quality enhancement, and better

l0.5 ![](images/a89c945c03103442f3a1f5a168fe4554e6e58a8d0eadb5f732976fd5487dfeea.webp)

data mixture balancing, validated through systematic repetition-aware testing. To fully utilize the architecture’s long-context capability, we introduce in-depth analysis of the hyperparameters and propose a three-stage training procedure, successfully extending the context window to one million tokens. During the alignment phase, we incentivize the model’s various capabilities through precisely tuned reward dimensions and multi-stage training methodology, especially in the areas of long-context and real-world scenarios. Subsequently, we augment our language model with visual capabilities by integrating a lightweight Vision Transformer (ViT) \[29\] module, thereby creating our vision-language model, MiniMax-VL-01. MiniMax-VL-01 undergoes additional training with 512 billion vision-language tokens, utilizing a four-stage training process. The final stage of this training is specifically designed to optimize the user experience.

Comprehensive evaluations on core academic benchmarks demonstrate that both models attain performance levels comparable to those of closed-source top-tier models in both text and vision-language tasks, as illustrated in Figure 1 (a,b). For contexts longer than 200k, our model performs significantly better, as shown in Figure 1 (c). In addition to academic benchmarks, we also assess the models’ performance using in-house benchmarks derived from real-world usage and show that our model is top-tier in those scenarios. In addition to its performance, our model exhibits significant advantages in prefilling latency, attributed to its novel architecture, as illustrated in Figure 2.

We summarize our contributions as follows:

1.  We build a model that rivals the top-tier closed-source models on standard academic benchmarks. Furthermore, this model supports context inputs of up to 4 million tokens, showcasing outstanding performance in long-context evaluations.

2.  We demonstrate the first successful large-scale implementation of linear attention. While linear attention has been studied before, it has never been deployed at this scale. We provide comprehensive details on our algorithm design and engineering optimizations.

3.  We outline a practical approach and experimental methodology for the exploration of various models, datasets, evaluations, and algorithms, which may serve as a valuable reference.

4.  We publicly release the weights and offer a cost-effective API, aiming to help others develop models that push beyond current limitations.

# 2 Model Architecture

In this section, we present the design of our network architecture. To achieve optimal performance within constrained resources and better handle longer sequences, we adopt MoE approach and employ linear attention as much as possible instead of the traditional softmax attention used in standard transformers.

To facilitate a more intuitive understanding, we illustrate the main architecture in Figure 3. Our design follows the Transformer-style block, with each comprises a channel mixer (an attention block) and a feature mixer (an MLP block). We employ two types of channel mixers: lightning attention and softmax attention. The feature mixer is an MoE that incorporates multiple feed-forward networks (FFNs). To ensure load balancing in the MoE blocks, we propose a novel load balancing strategy inspired by GShard \[55\], which we refer to the global router. This strategy is

r0.5

designed to maintain training stability. Additionally, DeepNorm \[103\] is integrated to enhance overall performance.

The final MiniMax-Text-01 architecture integrates both linear attention and softmax attention mechanisms in a structured pattern. Specifically, a transformber block with softmax attention is positioned after every 7 transnormer blocks \[75\] of linear attention, leading to a total of 80 layers. Each attention module is composed of 64 heads, each with a head dimension of 128. The softmax attention layers employ Group Query Attention (GQA) \[3\] with a group size of 8. Rotary Position Embedding (RoPE) \[96\] is applied to half of the attention head dimension, with a base frequency set to 10,000. The model’s hidden size is configured to 6144, and each layer incorporates 32 experts with a top-2 routing strategy. The feed-forward network within each expert has a hidden dimension of 9216. In total, MiniMax-Text-01 compromises 456 billion parameters, of which 45.9 billion are activated for each processed token.

In the subsequent sections, we will delve into our considerations regarding the model architecture, i.e., the integration of different attention mechanisms, the synergy between MoE and linear attention, the rationale behind hyperparameter selection, and the methodology for determining the model’s size based on scaling laws.

## 2.1 Mixture of Experts

MoE provides a pathway to enhance both scalability and efficiency compared to the dense version. Typically, MoE is a substitute for the feed forward networks (FFN) in feature-mixer layers  \[55, 32\], which consists of multiple FFN experts, where each token is routed to one or more of these experts. Specifically, for an input token $\mathbf{x}_t$, its corresponding output hidden state $\mathbf{h}_t$ is calculated as: $$\begin{equation}
    \mathbf{h}_t = \sum_{i=1}^E \text{Softmax}_i\left(\text{TopK}(\mathbf{x}_t \cdot \mathbf{W}_g)\right) \cdot \text{FFN}_i(\mathbf{x}_t),
\end{equation}$$ where $E$ represents the total number of experts, $\mathbf{W}_g$ is the weight of the gate, $\text{FFN}_i$ stands for the $i$-th expert, and $\text{TopK}(\cdot)$ denotes the operation that preserves the top $k$ scores among all $E$ experts while setting the remaining scores to $-\infty$.

The training of MoE based LLMs can be categorized into token-drop and dropless. We adopt the token-drop strategy to improve training efficiency. With this approach, each expert is assigned a capacity limit specifying the maximum number of tokens it can handle. Once this capacity is reached, any additional token routed to that expert is discarded.

To assess the effectiveness of the MoE architecture, we conduct a comparative study between a dense model with 7 billion parameters and an MoE model with 2 billion activation parameters out of a total of 24 billion parameters. The results, as illustrated in Figure 4, demonstrate that the MoE model significantly outperforms the dense model under the same computational budget on various benchmarks, including HellaSwag \[113\], WinoGrande \[88\], Natural Questions\[53\], PIQA\[11\] and TriviaQA\[49\].

![](images/94cd673775d4452c47b271d3bf461352dd4d1863692c1bb4a76c96da89b113c8.webp)

Figure 4: **Isoflop Comparison: MoE vs. Dense on various benchmarks.** Both models are trained on 1 trillion tokens. The gray dashed lines indicate the difference in the computation required for the two models to achieve the same performance.

When scaling up to larger models, we encounter the challenge of routing collapse, which arises due to the concentrated distribution of tokens designated for allocation. To mitigate this issue, we incorporate a simple global routing strategy to the GShard \[55\] auxiliary loss for better load balancing.

**Auxiliary Loss.** To ensure differentiability, the auxiliary loss is defined as $L_{\text{aux}} = \alpha_{\text{aux}} \cdot \frac{1}{E} \sum_{i=1}^{E} f_i \cdot m_i$, where $\alpha_{\text{aux}}$ represents the coefficient of the auxiliary loss, $f_i$ denotes the fraction of tokens assigned to the $i$-th expert, and $m_i$ is the average routing probability of expert $i$.

**Global Router.** The GPU memory size constrains the micro batch size in LLM training, leading to substantial fluctuations in the token distribution within individual Expert Parallel (EP) groups. Moreover, token distributions vary across different EP groups, potentially resulting in load imbalances where experts in one EP group may be overloaded while those in another are underutilized. To address this, we implement a global token dispatching strategy across EP groups. Specifically, we introduce an additional allgather communication step to synchronize the number of tokens awaiting processing by each expert before dispatching tokens across different EP groups. Under the same capacity constraints, this global routing mechanism can effectively reduce the overall token drop rate, thereby ensuring training stability.

## 2.2 Linear Attention

![](images/83fa389e6e94e02e3350bde00a0a13708c088bc0078c8a614cc7a02e8a2f7008.webp)

Figure 5: Illustration of the computations for **softmax attention** (left) and **linear attention** (right). The input length is <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math> and feature dimension is <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>d</mi><annotation encoding="application/x-tex">d</annotation></semantics></math>, with <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>d</mi><mo>≪</mo><mi>N</mi></mrow><annotation encoding="application/x-tex">d\ll N</annotation></semantics></math>. Tensors in the same box are associated with computation. The linearized formulation allows <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>O</mi><mo stretchy="false" form="prefix">(</mo><mi>N</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">O(N)</annotation></semantics></math> time and space complexity.

Linear attention utilizes the “right product kernel trick” to transform quadratic computational complexity into linear complexity, as illustrated in Figure 5. By taking TransNormer \[75\] as an example, the NormAttention mechanism can be written as: $$\begin{equation}
\mathbf{O}=\mathrm{Norm}((\mathbf{Q} \mathbf{K}^{\top})\mathbf{V}),
\end{equation}$$ where $\mathbf{Q}$, $\mathbf{K}$, and $\mathbf{V} \in \mathbb{R}^{n\times d}$ are the query, key, and value matrices, respectively, with $n$ for sequence length and $d$ for feature dimension. The equation can be transformed into its linear variant using right matrix multiplication: $$\begin{equation}
\mathbf{O}=\mathrm{Norm}(\mathbf{Q} (\mathbf{K}^{\top}\mathbf{V})),
\end{equation}$$ The linear formulation facilitates efficient recurrent prediction with a training complexity of $O(nd^2)$. Furthermore, linear attention ensures a constant computational complexity of $O(d^2)$, irrespective of the sequence length. This is accomplished by recurrently updating the term $\mathbf{K}^{\top}\mathbf{V}$, thereby obviating the need for repetitive computation of the entire attention matrix. In contrast, softmax attention incurs a complexity of $O(nd^2)$ during inference.

When addressing causal language modeling tasks, the efficacy of the right product is compromised, necessitating the computation of `cumsum` \[46\]. This limitation impedes the realization of highly efficient parallel computation, which likely explains why, despite being proposed by Brébisson et al. \[26\] nine years ago, none of the current leading open-source LLMs—including LLaMA3 \[31\], Qwen2.5 \[108\], DeepSeekV3 \[27\], and Mistral \[48\]—have adopted this linear attention mechanism.

### 2.2.1 Lightning Attention

Lightning attention \[81, 80\] represents an I/O-aware, optimized implementation of TransNormer \[75\]. This approach identifies the primary bottleneck in the computational efficiency of existing linear attention mechanisms: the slow `cumsum` operation inherent in causal language modeling. To alleviate this problem, Lightning Attention proposes a novel tiling technique that effectively circumvents the `cumsum` operation. The key innovation lies in the strategic division of the attention calculation into two distinct components: intra-block and inter-block computations. The left product attention calculation is employed for intra-block operations, while the right product is utilized for inter-block operations. This division is crucial because the intra-blocks can be significantly reduced in size, thereby ensuring that the overall computational complexity remains linear.

Note that the lightning attention was originally proposed by our team members in Qin et al. \[81\], we recall some of the core processes to elucidate why it can achieve theoretical linear complexity in practice for the sake of completeness. In the interest of analytical tractability, we deliberately omit the consideration of normalization, sigmoid linear unit (SiLU) activation, and gating mechanisms in the following derivation.

Let us start with the forward pass in lightning attention. The left product in causal attention calculation is defined as: $$\begin{equation}

\mathbf O=[(\mathbf Q\mathbf K^\top)\odot \mathbf M] \mathbf V
\end{equation}$$ where $\mathbf M_{ts}=1$ if $t\ge s$, otherwise 0. The right product operation can be computed in a recursive formula as: $$\begin{equation}

\mathbf {kv}_0=\mathbf 0, \mathbf {kv}_t=\mathbf {kv}_{t-1} + \mathbf k_t\mathbf v_t^\top, \mathbf o_t^{\top} = \mathbf q_t^{\top} \mathbf {kv_t}.
\end{equation}$$ It is important to note that while Eq. 5 exhibits linear computational complexity, it is inherently unparallelizable.

The fundamental concept underlying the implementation of lightning attention involves the utilization of a tiling technique to compute attention scores. Specifically, the matrices $\mathbf Q, \mathbf K, \mathbf V$ are partitioned into two distinct blocks along the row dimension: $$\begin{equation*}
\begin{aligned}
\mathbf X=\left[\begin{matrix}
\mathbf X_1\\
\mathbf X_2
\end{matrix}\right], \mathbf X_1 \in \mathbb R^{m\times d}, \mathbf X_2 \in \mathbb R^{(n - m)\times d},
\mathbf X\in \{\mathbf Q, \mathbf K, \mathbf V\}.
\end{aligned}
\end{equation*}$$ By unfolding Eq. 4, we obtain the following expression (noting that $\mathbf{kv}_0 = 0$): $$\begin{equation}
\mathbf {kv}_{s}=\mathbf {kv}_{0}+\sum_{j=1}^{s} \mathbf k_j\mathbf v_j^{\top},s=1,\ldots, m.\quad
\mathbf o_{s}^{\top} =\mathbf q_{s}^{\top} \mathbf {kv}_{s}=\mathbf q_{s}^{\top}\mathbf {kv}_{0} + \mathbf q_{s}^{\top}\sum_{j=1}^{s} \mathbf k_j\mathbf v_j^{\top}.
\end{equation}$$ Rewrite it in block form, we have: $$\begin{equation}
\mathbf O_1  = \mathbf Q_1 \mathbf {kv}_0 + [(\mathbf Q_1 \mathbf K_1^{\top})\odot \mathbf M]\mathbf V_1  \triangleq
\mathbf Q_1 \mathbf {KV}_0 + [(\mathbf Q_1 \mathbf K_1^{\top})\odot \mathbf M]\mathbf V_1.
\end{equation}$$ As shown, the intra-block $[(\mathbf Q_1 \mathbf K_1^{\top})\odot \mathbf M]\mathbf V_1$ can use the left product and the inter-block $\mathbf Q_1 \mathbf {KV}_0$ can use the right product. Note that the intra-block can be further divided using the same strategy: $$\begin{equation}
\begin{aligned}  
 \mathbf {kv}_{m+t}&=\mathbf  {kv}_{m}+\sum_{j=m+1}^{m+t} \mathbf k_j\mathbf v_j^{\top},t=1,\ldots,n-m, \
 \mathbf o_{m+t}^{\top}=\mathbf q_{m+t}^{\top} \mathbf {kv}_{m+t},\\
 \mathbf O_2 
&= \mathbf Q_2 \mathbf {kv}_m + [(\mathbf Q_2 \mathbf K_2^{\top})\odot \mathbf M]\mathbf V_2 \triangleq
\mathbf Q_2 \mathbf {KV}_1 + [(\mathbf Q_2 \mathbf K_2^{\top})\odot \mathbf M]\mathbf V_2.
\end{aligned}
\end{equation}$$ To compute the second block, we use $\mathbf{KV}_1=\mathbf {kv}_m$, which can be computed by: $$\begin{equation}
\mathbf{KV}_1 = \mathbf {KV}_0+\sum_{j=1}^{m} \mathbf k_m\mathbf v_m^{\top}= \mathbf {KV}_0+\mathbf K_1^{\top}\mathbf V_1.
\end{equation}$$ where $\mathbf {KV}_0=\mathbf {kv}_0$. By recursively applying the aforementioned strategy of partitioning the matrix into multiple blocks, the practical computational complexity can be reduced to linear. The final time complexity of lightning attention is $O(nd^2+ nBd)$, where $B$ is the block size. Algorithm 1 illustrates the IO-aware implementation of lightning attention forward pass.

### 2.2.2 Effectiveness of Lightning Attention

Although lightning attention demonstrates promise and competitive performance in small-scale experiments, its scaling behavior and capability in the downstream tasks under large-scale settings remain unexplored. To mitigate the gap, we conduct a series of scaling experiments to *evaluate the scalability of the lightning attention mechanism in comparison to softmax attention, meanwhile verifying the performance on the extensive downstream tasks*. It is noteworthy that during our experiments, we observed that lightning attention demonstrates limited retrieval capabilities. This finding inspired us to explore a hybrid approach (Hybrid-lightning) that takes the advantages of both lightning and softmax attention to enhance retrieval performance by substituting lightning attention with softmax attention at intervals of every eight layers.

We adhere to the FLOPs calculation methodology established by Kaplan et al. \[51\]. For the purpose of our analysis, we define the following variables: $l$ (number of layers), $d$ (model dimension), $h$ (number of attention heads), $b$ (batch size) and $n$ (sequence length). The checklist of model parameters and FLOPs is presented in Table 1.

| **Architecture** | **Parameter count** | **FLOPs count** |
|:--:|:--:|:--:|
| Softmax Attention | $12ld^2$ | $72bnld^2(1+\frac{n}{6d}+\frac{5}{18d})$ |
| Lightning Attention | $12ld^2 +2ld^2/h$ | $72bnld^2(1+\frac{1}{2h}+\frac{5}{18d})$ |
| Hybrid-lightning | $12ld^2 +7ld^2/4h$ | $72bnld^2(1+\frac{n}{48d}+\frac{7}{16h}+\frac{5}{18d})$ |

Table 1: **Model Parameters and FLOPs Comparisons Across Architectures.** For scaling law calculations, embedding parameters and other subleading terms are excluded to improve alignment with fitted results.

startsectionparagraph4@ -2.5explus -1ex minus -.25ex 1.25ex plus .25ex Experimental Setup We conducted training on softmax (equipped with FlashAttention-2 \[23\]), lightning attention, and hybrid-lightning attention models across various scales: 70 million, 160 million, 410 million, 1 billion, 3 billion, and 7 billion parameters. Each model was trained on a dataset consisting of up to 300 billion tokens, with a context length of 8192. Our training methodology follows the approach proposed by Chinchilla \[44\], where the training loss serves as a direct indicator of test performance. For each model architecture and training sequence length, we maintained a uniform global batch size of 4 million tokens. The Adam optimizer was employed, configured with a learning rate of 3e-4 and a weight decay of 0.1. A fixed learning rate scheduler was applied across all experiments due to constrained computational resources.

We employ a diverse set of evaluation benchmarks, including BoolQ \[20\], PIQA \[11\], SIQA \[89\], HellaSwag \[113\], WinoGrande \[88\], ARC (both easy and challenge variants) \[21\], OpenBookQA \[69\], Needle in A Haystack (NIAH) \[94\], and SCROLLS \[92\]. Each benchmark assesses distinct capabilities of the models.

| **Arch** | $L(C)$ | $N_{opt}(C)$ | $D_{opt}(C)$ |
|:--:|:--:|:--:|:--:|
| Softmax Attention | $3.7087C^{-0.0798}$ | $(1.82\times 10^8)C^{0.7118}$ | $(2.56\times 10^{10})C^{0.5102}$ |
| Lightning Attention | $3.5391C^{-0.0768}$ | $(2.74\times 10^8)C^{0.6470}$ | $(4.43\times 10^{10})C^{0.4684}$ |
| Hybrid-lightning | $3.4797C^{-0.0763}$ | $(2.57\times 10^8)C^{0.6670}$ | $(3.70\times 10^{10})C^{0.4707}$ |

Table 2: **Summary of Scaling Laws:** It shows the relationships between loss ($L$), optimal model size ($N_{opt}$), and optimal dataset size ($D_{opt}$) as functions of computational budget ($C$). It reveals that, given the same budget, the hybrid model uses more parameters and tokens but achieves lower loss.

![](images/9634dc933443f37215807950b047d5007422b8e6657600f4777de1ec6a87fffe.webp)

Figure 6: **Summary of Scaling Laws.** Training curves (left) span models from 70M to 7B parameters. Optimal model size (center) and training tokens (right) are derived based on a specified compute budget estimation.

startsectionparagraph4@ -2.5explus -1ex minus -.25ex 1.25ex plus .25ex Scaling Laws We fit the scaling curves based on our experiments over the above mentioned settings, where we alter the model size ($N$) and dataset size ($D$) for different computational budget ($C$) and observe the corresponding training loss ($L$) that serving as an estimator of test loss. We begin by establishing power-law relationships between $L$ and $C$, following Chinchilla’s methodology \[44\]. Using the fitted curve, we derive coefficients for optimal model size $N_{opt} \propto C^{a}$ and optimal dataset size $D_{opt} \propto C^{b}$. The original scaling laws \[51\] use $L(X) = (X_0/X)^{\alpha_X}$, while subsequent studies \[42, 19, 44, 33\] employ $L(X) = \epsilon + (X_0/X)^{\alpha_X}$ for better fitting, where $\epsilon$ denotes the irreducible loss. For simplicity, we unify these forms into $L(X) = \beta_X X^{\alpha_X}$, facilitating a direct comparison of scaling capabilities based on $\alpha_X$ and $\beta_X$. The summary of scaling laws is shown in Table 2 and Figure 6. It can be intuitively understood that given the same computational budget, models with lightning attention tend to utilize more parameters and tokens, yet they achieve a lower loss compared to models with pure softmax attention.

![](images/90ea6773d1d7afa09b2ec4c5b9f283be4b4a550726cf1fad2e5e609cfa8ca01d.webp)

Figure 7: **Larger models and hybrid-lightning attention achieve the best performance across benchmarks**. Performance is evaluated on CSR (Common Sense Reasoning), NIAH (Needle in a Haystack), and SCROLLS benchmarks using three attention mechanism models from 410M to 7B parameters.

startsectionparagraph4@ -2.5explus -1ex minus -.25ex 1.25ex plus .25ex Performance on Downstream Task. We present the benchmark results of downstream tasks in Figure 7. Lightning attention demonstrates comparable performance across most downstream tasks, with the exception of NIAH. This indicates that linear attention exhibits similar language modeling capabilities to Transformer models but falls short in retrieval tasks, rendering it unsuitable for LLMs. However, the hybrid-lightning attention not only matches but surpasses the retrieval and extrapolation capabilities of softmax attention, making it

r0.5 ![](images/95e7f82fdee6716c876bbd50955599218cdc066fe1bb05dd1ac6ecc26d1ba85b.webp)

well-suited for in-context learning in LLMs. startsectionparagraph4@ -2.5explus -1ex minus -.25ex 1.25ex plus .25ex Speed. We assess the end-to-end training speed of softmax attention, lightning attention, and hybrid-lightning models with 3 billion parameters by measuring the tokens processed per GPU per second (TGS). For completeness, we also included popular linear models such as HGRN2 and Mamba2 in our evaluation. For the speed benchmark, the training context length was gradually increased until reaching the out-of-memory limit on a single-node H800 GPUs. As illustrated in Fig. 8, lightning attention achieves a constant training speed irrespective of the sequence length and is the sole linear model that outperforms FlashAttention2.

### 2.2.3 Hybrid Architecture

Our preliminary experiments with the hybrid architecture have yielded promising results, motivating us to delve deeper into its potential through two variants: hybrid-cosformer2 and hybrid-hgrn2. In the hybrid-cosformer2 model, we replace the linear attention layers in the cosformer2 architecture with softmax attention layers at intervals of every eight layers. This substitution strategy is similarly applied in the hybrid-hgrn2 model. We conduct experiments using consistent setups to evaluate the downstream performance of these alternatives. Our findings, as summarized in Table 3, indicate that the hybrid-lightning model achieves the best performance.

| Hybrid-linear Arch. | TGS $\uparrow$ | PIQA$\uparrow$ | HS$\uparrow$ | WG$\uparrow$ | ARC-E$\uparrow$ | ARC-C$\uparrow$ | OBQA$\uparrow$ | CSR $\uparrow$ | NIAH $\uparrow$ | SCR $\uparrow$ |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Hybrid-cosformer2 | 23.3K | 70.29 | 45.63 | 51.46 | 55.77 | 26.11 | 30.60 | 46.64 | 43.6 | 10.9 |
| Hybrid-hgrn2 | 29.5K | **70.89** | **51.23** | **56.51** | 59.68 | **28.50** | 32.40 | **49.87** | 91.8 | 10.8 |
| Hybrid-lightning | **33.4K** | 70.73 | 50.41 | 55.80 | **59.93** | 27.65 | **32.80** | 49.55 | **95.7** | **13.3** |

Table 3: **Benchmarking various hybrid-linear models with 1 Billion Parameters.** We present the average CSR score, weighted average accuracy for NIAH, and the average SCROLLS score. Higher scores indicate better performance across all tasks. Abbreviations: TGS (token per gpu per second), HS (HellaSwag), WG (WinoGrande), OBQA (OpenBookQA), NIAH, and SCR (SCROLLS).

In addition to linear models, sliding window attention can also achieve linear computational complexity by appropriately adjusting the window size. As it is grounded in softmax attention, it serves as a robust baseline for evaluating linear architectures. Therefore, we incorporated the hybrid-window approach by replacing the sliding window attention with full softmax attention every eight layers. We evaluated various window sizes of SWA ranging from 256 to 1024. Our results indicate that larger window sizes lead to slower training speeds compared to the hybrid-lightning model. To compare these models under equivalent speed conditions, we did not consider window sizes larger than 1024. As shown in Table 4, the hybrid-lightning model outperforms all other models across all metrics, particularly excelling in the NIAH benchmark.

| P.S | Arch. | W.S. | TGS $\uparrow$ | PIQA$\uparrow$ | HS$\uparrow$ | WG$\uparrow$ | ARC-E$\uparrow$ | ARC-C$\uparrow$ | OBQA$\uparrow$ | CSR $\uparrow$ | NIAH $\uparrow$ | SCR$\uparrow$ |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 1B | Hybrid-, window | 256 | **35.6K** | 70.29 | 48.68 | 53.35 | 57.95 | **28.75** | 32.60 | 48.61 | 46.8 | 10.6 |
|  |  | 512 | 35.1K | **70.95** | 48.19 | 52.33 | 57.53 | 27.22 | 30.00 | 47.70 | 25.7 | 11.9 |
|  |  | 1024 | 33.6K | 69.75 | 47.80 | 53.12 | 57.53 | 28.33 | 31.60 | 48.02 | 53.9 | 10.6 |
| 2-13 | Hybrid-lightning | 33.4K | 70.73 | **50.41** | **55.80** | **59.93** | 27.65 | **32.80** | **49.55** | **95.7** | **13.3** |  |
| 3B | Hybrid-, window | 256 | **16.1K** | 73.83 | 59.70 | **59.59** | 64.10 | 33.62 | 35.00 | 54.31 | 40.9 | 14.2 |
|  |  | 512 | 15.8K | 73.29 | 60.00 | 59.04 | 62.96 | 32.51 | **36.00** | 53.97 | 57.9 | 14.2 |
|  |  | 1024 | 15.4K | **74.27** | 59.02 | 57.85 | 64.56 | 31.91 | 33.00 | 53.44 | 41.6 | 13.3 |
| 2-13 | Hybrid-lightning | 15.1K | 74.21 | **61.06** | 59.51 | **65.49** | **34.90** | 35.80 | **55.16** | **98.0** | **14.7** |  |

Table 4: **Benchmark comparison of hybrid-lightning and hybrid-window Models.** Metrics include average CSR score, weighted NIAH accuracy, and average SCROLLS score. Higher scores indicate better performance across all tasks. Abbreviations: PS (parameter size, billion), W.S. (window size of SWA), HS (HellaSwag), WG (WinoGrande), OBQA (OpenBookQA), NIAH, SCR (SCROLLS), TGS (token per gpu per second).

### 2.2.4 Discussion

Based on our analysis of scaling law experiment, downstream performance and speed comparison, we conclude that while pure linear attention models are computationally efficient, they are not suitable for LLMs. This is due to their inherent inability to perform retrieval, a capability that is essential for in-context learning. In contrast, our hybrid model not only matches but also surpasses softmax attention in both retrieval and extrapolation tasks. This outcome is somewhat counterintuitive. To understand this phenomenon, consider the following explanation of softmax attention: $$\begin{equation}
\mathbf{O} = \mathrm{Softmax}(\mathbf{Q} \mathbf{K}^\top / \sqrt{d}) \mathbf{V}.
\end{equation}$$ It can be rewritten into a linear recurrent form as: $$\begin{equation}

s_t^0=0, \quad
s_t^{j}=s_{t}^{j-1}+\exp(\mathbf q_t \mathbf k_j^T/\sqrt d),\quad
\mathbf o_t^j =(s_t^{j-1}/s_t^j)\mathbf o_{t}^{j-1} +(1-s_t^{j-1}/s_t^j) \mathbf v_j,  \quad
\mathbf o_t=\mathbf o_t^t , 
j=1,\ldots, t.
\end{equation}$$ Note that the linear recurrence form of lightning attention is as follows: $$\begin{equation}

\mathbf {kv}_0=0, \quad
\mathbf {kv}_j=\mathbf {kv}_{j-1}+ \mathbf k_j  \mathbf v_j^\top \quad
\mathbf o_j= \mathbf {kv}_j^\top \mathbf q_j , 
j=1,\ldots, t.
\end{equation}$$ The softmax attention mechanism can be interpreted as a linear RNN \[79\]. At each time step $t$, the hidden state is recalculated starting from the initial time $t_0 = 1$, a process often described as "Going Through a Book." This method enables the model to accurately retain input information by systematically revisiting previous data. In contrast, linear models lack this recomputation process, which hinders their ability to effectively retain input data.

Let us define the capacity of an RNN as the size of its recurrent state. Upon closer examination of Eq. 11, we can deduce that the capacity of softmax attention is $O(d)$. In contrast, as illustrated in Eq. 12, the capacity of lightning attention is $O(d^2/h)$. Given that $d > h$, it follows that lightning attention possesses a larger capacity than softmax attention. Consequently, the hybrid-lightning model exhibits superior retrieval and extrapolation capabilities compared to models relying solely on softmax attention.

## 2.3 Module Ablations in MoE

Based on the conclusions from previous sections, we conduct two additional sets of ablation experiments to validate module choices within the MoE architecture on a larger scale: (1) Hybrid-lightning attention versus softmax attention: To verify the advantages of the hybrid lightning attention in the MoE. (2) Pre-Layer Normalization versus Post-Layer Normalization: In our hybrid architecture, the effective depth of the model plays a significant role. Thus, we expect to find a better normalization algorithm for the deep model.

**Hybrid-lightning Attention versus Softmax Attention.** We perform a small-scale comparative analysis between softmax attention and hybrid-lightning attention within the MoE architecture. Specifically, we use a 28 billion parameter MoE with 5 billion activation parameters that utilize softmax attention as the base model. For every 8 consecutive layers in the base model, we systematically replace softmax attention with lightning attention in the first 7 layers. Both the base model and the modified model are trained on 1 trillion tokens. As shown in Table 5, the results reveal that substituting certain softmax attention layers with lightning attention improves accuracy across most benchmarks.

**Pre Layer Normalization versus Post Layer Normalization.** Pre Layer Normalization\[6, 17, 104\] (PreNorm), which applies normalization layers before residual connections and attention mechanisms, has demonstrated enhanced stability and performance in LLMs. Since PreNorm allows gradients to flow more directly from the output to the input through residual connections, bypassing the sub-layers to a certain extent, it reduces the effective depth of the model. In contrast, Post Layer Normalization\[104\] (PostNorm) applies normalization after the residual connection and attention mechanisms, thereby preserving the model’s effective depth. However, PostNorm can be prone to vanishing and exploding gradients, presenting significant challenges in training LLMs. Most existing LLMs predominantly use PreNorm, as the performance differences between wider and deeper networks in the conventional Transformer architecture are often negligible, and training stability is prioritized.

The experiments are performed on models with 9.3 billion activation parameters and a total of 60 billion parameters, each consisting of 48 layers that employ different normalization methods. Both models are trained on 500 billion tokens. For PostNorm, we utilize DeepNorm \[103\] to ensure more stable training. As illustrated in Table 5, PostNorm consistently outperforms PreNorm across all evaluated metrics.

| Arch. | BBH $\uparrow$ | DROP $\uparrow$ | MMLU $\uparrow$ | CMMLU $\uparrow$ | MATH $\uparrow$ | GSM8k $\uparrow$ | ARC-C $\uparrow$ | WG $\uparrow$ |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Softmax | 28.2 | 27.4 | 49.3 | **47.3** | 4.6 | **18.8** | 46.4 | 65.6 |
| Hybrid-lightning | **32.2** | **29.0** | **49.5** | 46.0 | **6.8** | 18.5 | **47.4** | **67.5** |
| Pre Layer Norm. | 29.9 | 26.8 | 43.9 | 41.8 | 4.8 | 12.2 | 43.5 | **65.5** |
| Post Layer Norm. | **32.6** | **27.6** | **50.2** | **49.2** | **5.7** | **16.8** | **46.2** | 65.4 |

Table 5: **Module Ablations.** Abbreviations: BBH (BIG-Bench Hard), DROP (Discrete Reasoning Over Paragraphs), MMLU (Massive Multitask Language Understanding), CMMLU (Massive Multitask Language Understanding in Chinese), GSM8k (Grade School Math 8K), ARC-C (Arc-Challenge), WG (WinoGrande).

## 2.4 Model Spec

Upon finalizing the architecture of the model’s modules, the subsequent step entails scaling up the model, which necessitates a meticulous design of the model’s hyperparameters across various dimensions. Our primary goal is to strike a balance between performance and inference efficiency. Single-device inference offers superior efficiency compared to multi-device implementations by eliminating cross-machine communication overhead. Consequently, we constrain the model’s total parameters to 500B, ensuring compatibility with single-node inference on an $8\times80$G configuration for sequences up to 1M tokens under 8-bit quantization. Given our limited training budget, we formulate the following optimization problem to determine optimal parameter allocations: $$\begin{equation}
\min_{P_{\text{all}}, P_{\text{act}}} L(P_{\text{all}}, P_{\text{act}}, T) \quad \text{subject to} \quad C_{\text{compute}}(P_{\text{all}}, P_{\text{act}}, T) < C \quad \text{and} \quad P_{\text{all}} < 500B,
\end{equation}$$ where $L$ denotes the loss, $P_{\text{all}}$ and $P_{\text{act}}$ represent the total and activation parameter counts respectively, $T$ is the number of training tokens, $C_{\text{compute}}$ denotes the computational costs (dependent on parameter counts and data consumption), and $C$ signifies the budget constraint.

Through comparative experiments on small-scale models, we first establish optimal ranges for several key variables: (1) the mixing ratio between softmax and linear attention mechanisms; (2) the depth-to-width ratio of the model architecture; (3) the ratio of linear attention memory size to hidden size; (4) the ratio of activated FFN to attention; (5) the proportion of dimensions utilizing RoPE for softmax attention.

Our experiments reveal that the hybrid architecture demonstrates particular sensitivity to layer depth, with deeper models consistently outperforming shallower counterparts. Notably, shallow models require substantially more softmax attention layers to achieve comparable performance, underlining the efficiency advantages of deeper architectures. We also observe that increasing linear attention memory size significantly enhances model performance, and implementing RoPE on half of the softmax attention dimensions enables length extrapolation without performance degradation.

Based on these optimized architectural variables, we employ established scaling laws \[44, 19\] to determine the optimal model size. We train models with activation parameters ranging from 44 million to 1.2 billion across 500 billion tokens, utilizing 16, 32, and 64 experts. However, we find the predictions from these methods become less reliable when extrapolating to a larger model with 9.3 billion parameters. To address this limitation and achieve more accurate predictions, we propose the following formula: $$\begin{equation}
     L(P_{\text{act}},T|E) = d + a P_{\text{act}}^{\alpha} + bT^{\beta} + c (P_{\text{act}} T)^{\gamma},
\end{equation}$$ where $L(P_{\text{act}},T|E)$ represents the loss conditioned on the number of experts, while $a$, $b$, $c$, $d$, $\alpha$, $\beta$, and $\gamma$ are parameters to be fitted in relation to the number of experts. Based on the predictions of Eq. 13 and Eq. 14, we have identified a candidate model with 45.9 billion activation parameters and 456 billion total parameters as the optimal configuration.

# 3 Computation Optimization

In this section, we present our computation part, including the training and inference. In this project, we have a dynamically changing GPU cluster, where the number of H800 GPUs ranges from 1500 to 2500. An efficient architecture necessitates robust implementation optimization to fully harness its computational benefits at scale. To scale our novel architecture to the requisite size, we present three key optimization strategies that primarily address the following three challenges:

1.  Mitigating the all-to-all (a2a) communication overhead during the training of a Mixture of Experts (MoE) architecture is a persistent challenge. The configuration we choose for our experts, specifically opting for large models, imposes substantial demands on GPU memory. Therefore, the primary challenge lies in achieving an optimal equilibrium between memory utilization, computational efficiency, and the overhead associated with all-to-all communication.

2.  As we endeavor to support at least 1 million token context window in both training and inference, the accurate distribution of tokens within such an extensive context window across different GPUs becomes imperative for this colossal model. This necessity, however, inevitably introduces additional communication overhead. As a result, devising strategies to minimize this overhead, particularly in the context of our hybrid architecture, presents a significant challenge.

3.  The current implementation of the lightning attention mechanism is specifically optimized for training processes. However, in the inference scenario, the challenge arises in effectively managing real-world batched inputs, which may encompass variable sequence lengths and specific inputs that incorporate prefix caching.

It is noteworthy that the existing open-source frameworks in the industry currently lack the necessary mature technical support to adequately address these challenges. Thus, we independently and comprehensively reinvent our distributed training and inference framework, thereby successfully addressing these challenges with the desired level of efficiency.

## 3.1 MoE Optimization

The primary objective in optimizing the MoE architecture is to minimize communication overhead, particularly for MoE models that utilize all-to-all (a2a) communication. To address this, We implement a token-grouping-based overlap scheme, as illustrated in Figure 9. In this scheme, the a2a communication is performed within the expert parallel (EP) communication group, and it overlaps with the processing of tokens from different expert groups. To ensure the correctness of the communication results, we restrict each ProcessGroup to execute communication operators sequentially. As a result, a2a communications across different groups cannot overlap, leading to the emergence of idle time.

r0.5

This approach leads to significant performance improvements. However, upon more detailed analysis, we identified a critical trade-off specific to the expert configuration of the MiniMax-Text-01 model. When Tensor Parallelism (TP) is employed to partition the expert parameters, the computational intensity becomes excessively low, thereby hindering the efficiency of the computation. However, opting not to use TP leads to an excessively large parameter count, which necessitates the activation of a larger Pipeline Parallelism (PP) configuration. The challenge emerges because PP does not reduce the memory footprint required for storing activations. This limitation is particularly detrimental for training models with long contexts, as the increase in memory consumption does not provide proportional benefits in terms of computational efficiency or training speed. Consequently, it is imperative to develop a new parameter partitioning strategy that adeptly balances memory usage and computational intensity to optimize the training process for our specific model and task.

To achieve enhanced efficiency, we first introduce a novel ProcessGroup, termed ETP (Expert Tensor Parallel), which is specifically designed to manage the weight partitioning of experts. Concurrently, we propose another distinct ProcessGroup, named EDP (Expert Data Parallel), to encapsulate the data parallelism of identical experts. In our system, we define the total number of GPUs involved in training as $world\_size$. The system must satisfy two key conditions: $$\begin{equation}
    world\_size = size_{PP} \times size_{DP} \times size_{CP} \times size_{TP}
\end{equation}$$ and $$\begin{equation}
    world\_size = size_{PP} \times size_{EDP} \times size_{ETP} \times size_{EP}
\end{equation}$$ This configuration empowers the MoE component with the flexibility to define the distribution of experts, manage the weight partitioning of experts, and independently configure the ZeRO (Zero Redundancy Optimizer) algorithm \[85\]. Based on this implementation, we are able to completely decouple the parallel strategies of the MoE components from those of the non-MoE components.

Building upon this modification, we can flexibly configure the ETP to achieve an optimal balance between memory usage and computational intensity. Furthermore, to mitigate communication overhead, we design an EP-ETP overlap strategy. This strategy aims to maximize the utilization of both network resources and computational resources, as illustrated in Figure 10 (a).

Since communications within the same process group must be executed sequentially, extended periods of computation not only facilitate overlap with a greater number of communications but also create additional opportunities for communications across different process groups to overlap, leading to enhanced overall performance as illustrated in Figure 10 (b).

Figure 10: **EP-ETP Overlap Illustration**. (a) EP-ETP overlap with the lower computation portion. (b) EP-ETP overlap with the higher computation portion. (c) EP-ETP overlap with fewer groups. Compared with (a) and (b), it shows that if the compute time cost is longer, the efficiency will be better. Comparing with (b) and (c), it shows that fewer groups will lead to insufficient overlap.

When determining the number of groups, several trade-offs must be considered. Theoretically, only by dividing the workload into a sufficiently large number of groups can we achieve ample overlap between communication and computation, as illustrated in Figure 10 (c). However, in practice, an excessive number of groups can significantly increase the complexity of scheduling and introduce the risk of becoming CPU-bound. Given that the proportion of ETP (Expert Tensor Parallel) in the overall MoE (Mixture of Experts) architecture is not substantial, it is crucial to make adjustments based on the specific context and requirements.

Through the aforementioned optimization strategies, we achieve a balanced configuration of storage and computational intensity for the specific expert specifications in the MoE (Mixture of Experts) structure of the MiniMax-Text-01 model. Furthermore, based on these optimizations, we reduce the pure communication overhead of the MoE component by 50% compared to the pre-optimization state, resulting in a significant improvement in training efficiency.

## 3.2 Long Context Optimization

A significant challenge in long context training is that real training samples are difficult to standardize into a uniform length. The conventional approach of using padding to make samples the same length leads to substantial computational waste. In the context of training at the 1M sequence length scale, this waste becomes particularly significant. To address this issue, we adopt a data formatting technique during training where different samples are concatenated end-to-end along the sequence dimension. We refer to this technique as "data-packing". This format minimizes computational waste during the computation process, thereby conserving computational resources.

### 3.2.1 Varlen Ring Attention

For Softmax Attention, the ring attention algorithm \[60\] offers an effective method to partition data, thereby enabling unlimited scalability. However, the existing implementations are not optimized to efficiently handle the ring attention mechanism for the data-packing format. In the case of FlashAttention \[23\], while it provides a varlen (variable length) interface to accommodate the data-packing format, there is no corresponding ring attention implementation available. Regarding TransformerEngine \[71\], the implementation incorporates a Context Parallel (CP) ProcessGroup to support the ring attention algorithm. However, this approach poses a risk of computational resource waste when dealing with the data-packing format. This is because the algorithm divides each sequence into $2 \times size_{CP}$ segments and applies the ring attention mechanism to each segment. Consequently, this approach restricts each sequence to a length that must be an integer multiple of $2 \times size_{CP}$. In scenarios where the sample distribution is unknown and the CP size is set to a large value, this can lead to significant padding, resulting in the waste of computational resources.

Motivated by the principle of not making assumptions about the sample distribution, we redesign the algorithm and name it Varlen Ring Attention. This approach avoids the excessive padding and subsequent computational waste associated with traditional methods by applying the ring attention algorithm directly to the entire sequence after data-packing. Specifically, the implementation involves distinguishing the offset of the attention mask corresponding to each sequence within the ring attention computation. The key modification is to transform the original causal computations into varlen causal computations and similarly convert the non-causal computations into varlen non-causal computations, shown in Figure 11.

Figure 11: **Ring Attention *v.s.* Varlen Ring Attention.** (a) No data packing in ring attention. (b) Pack 3 samples with different lengths in varlen ring attention.

### 3.2.2 Improved Linear Attention Sequence Parallelism

For lightning attention, the LASP (Linear Attention Sequence Parallelism) algorithm \[97\] leverages the communication group of CP to facilitate the expansion of long sequences. As illustrated in Figure 12 (a), the LASP algorithm mandates that all CP ranks engage in send-recv operations to exchange intermediate key-value ($KV$) block results. This requirement imposes a sequential dependency among the CP ranks, thereby compelling the computation to be performed in a serial manner. Consequently, this sequential dependency significantly impedes the overall efficiency of the training process, as the inherent parallelism of the system is not fully exploited.

Figure 12: **Difference of LASP Algorithm and LASP+ Algorithm.** (a) LASP Algorithm. 1. Initialization Phase: initializing KV to zero and the diagonal decay matrix. 2. Data Partitioning and Padding: partitioning the Q, K, and V matrices along the sequence dimension into CP size (4 segments illustrated in the figure) blocks, dividing each block into smaller blocks based on the BlockSize <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>B</mi><annotation encoding="application/x-tex">B</annotation></semantics></math> and padding the remaining part (e.g. Q7, K7, V7) that cannot be divided evenly by <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>B</mi><annotation encoding="application/x-tex">B</annotation></semantics></math>. 3. Intra-block Computation: performing intra-block of each CP rank computations in parallel. 4. Inter-block Computation and Communication: starting from CP rank 0, computing the inter-block portion of the current <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>Q</mi><mi>i</mi></msub><annotation encoding="application/x-tex">Q_i</annotation></semantics></math> with all previous KV blocks and the prefix sum <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>K</mi><mi>i</mi></msub><msub><mi>V</mi><mi>i</mi></msub></mrow><annotation encoding="application/x-tex">K_iV_i</annotation></semantics></math>. Different CP ranks communicate data through send-recv operations. (b) LASP+ Algorithm. Building upon figure (a), each CP rank computes the local prefix sum <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><msub><mi>V</mi><mi>L</mi></msub></mrow><annotation encoding="application/x-tex">KV_L</annotation></semantics></math> and performs AllGather operation to synchronize, then selects the local prefix sum <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><msub><mi>V</mi><mi>L</mi></msub></mrow><annotation encoding="application/x-tex">KV_L</annotation></semantics></math> to compute the global prefix sum <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><msub><mi>V</mi><mi>G</mi></msub></mrow><annotation encoding="application/x-tex">KV_G</annotation></semantics></math>. The remaining computational components are same as (a).

To fully harness the parallel computing capabilities of GPU devices, we propose an optimized approach that refines the computational and communication workflow to eliminate dependencies during the computation process. This optimization effectively transforms serial computation into a parallelized one. The enhanced approach, termed LASP+ (Figure 12 (b)), operates as follows:

1.  Local Prefix Sum Calculation: Each computing node *i.e.,* the CP rank, initiates the process by independently calculating its local prefix sum, denoted as $KV_L$.

2.  Global Synchronization via AllGather: Following the local calculations, an AllGather operation is performed to synchronize the information from all nodes globally. This step ensures that each node has access to the necessary data from all other nodes.

3.  Prefix Sum Computation: Each node selects the specific CP rank’s $KV_L$ on which to perform the prefix sums, a decision based on its assigned computation order.

By implementing these steps, the LASP+ approach effectively removes the original dependencies between the computation nodes. This elimination of dependencies facilitates a fully parallelized computation process, thereby significantly enhancing the overall efficiency and throughput of the system. The transformation from serial to parallel computation not only leverages the full potential of GPU devices but also ensures that the training process can be executed more rapidly and with greater scalability.

The proposed modifications, while incurring additional costs in terms of increased total communication volume and temporary memory usage, are unequivocally justified by the substantial performance benefits they confer. These enhancements significantly outweigh the associated overhead in communication and memory consumption.

Through comprehensive testing and verification, it is empirically demonstrated that the computation speed in the LASP+ approach can attain up to $1/N_{pcn}$ of the original LASP algorithm, where $N_{pcn}$ denotes the number of parallel computing nodes. Furthermore, the overhead introduced by the AllGather operation is minimal, which is consistent with our anticipations and underscores the efficacy of the optimization.

Building upon the LASP+ framework, we further introduce support for the varlen feature to effectively manage the data-packing data structure. This enhancement is particularly beneficial for handling batched samples that comprise inputs with unequal token lengths. The process involves the following steps: 1). *Padding to Block Size:* Each input within the batch is padded to ensure that its length is a multiple of the predefined block size, which is set to 256. This padding step is crucial for aligning the data structure with the computational requirements of the kernel. 2). *Sequential Concatenation:* After padding, the inputs are sequentially concatenated. This concatenation facilitates the use of a single kernel to perform parallel computations across multiple batches. By organizing the data in this manner, we can efficiently leverage the parallel processing capabilities of the GPU, thereby optimizing computational performance.

The integration of the varlen feature with the LASP+ framework ensures that the system can handle diverse input lengths without compromising on efficiency. This approach not only simplifies the computational workflow but also maximizes resource utilization by enabling the processing of multiple batches concurrently.

## 3.3 Lightning Attention Inference Optimization

The initial implementation of the lightning attention mechanism is primarily research-oriented and not yet suitable for practical applications, especially for inference. However, the optimization of inference processes is of paramount importance in real-world scenarios, as the long-term cost of deploying a trained model is predominantly determined by the efficiency of its inference. To this end, we implement four optimization strategies for lightning attention: batched kernel fusion, separated prefill and decoding execution, multi-level padding, and strided batched matmul extension.

### 3.3.1 Batched Kernel Fusion

We fuse multiple memory-bound kernels and extend support to accommodate all batch inputs. In the prefill phase, we perform a kernel fusion for processing the $Q, K,$ and $V$ tensors, including padding in the sequence dimension, partitioning into blocks, adjusting the internal layout, and computing the decay values. In the decoding phase, we perform a kernel fusion for the computation of $KV$ and the updating of the prefix $KV$ cache. These kernel fusions reduce intermediate result storage and memory access operations, thereby significantly improving memory access efficiency and reducing end-to-end latency by **10%** in the decoding phase and short-text input scenarios. By the way, these optimizations can bring very noticeable benefits on H20 compared to H800.

### 3.3.2 Separated Prefill and Decoding Execution

The implementation of the lightning attention mechanism for long sequence computations primarily revolves around the differentiation between intra-block and inter-block computations. However, this approach is not optimal for inference tasks, particularly in the decoding phase, where the token length is consistently equal to 1.

Given that the computational kernel for tokens of length 1 is predominantly memory-bound and necessitates only a limited number of GPU Streaming Multiprocessors (SMs), we propose a strategy that segregates the processing of tokens with a length of 1 from those with a length greater than 1. This is achieved by employing two distinct kernels. Subsequently, we utilize two separate CUDA streams to schedule these kernels in parallel, thereby enhancing computational efficiency and ensuring balanced GPU utilization, especially in scenarios involving mixed inputs.

For instance, in a batch size of 20, where all inputs contain a prefix key-value (KV) cache, and the scenario includes one or two inputs with a token length of 50 while the remaining inputs have a token length of 1, this approach can significantly reduce latency. Specifically, the latency can be approximately equivalent to that of processing only the longer inputs, demonstrating a reduction from 100 milliseconds to 50 milliseconds.

### 3.3.3 Multi-level Padding

By applying padding to the $Q, K, V$ tensors along the sequence dimension, the intra-block and inter-block components can be effectively decomposed into multiple identical matrix multiplications. This decomposition is particularly advantageous as it aligns seamlessly with the StrideBatchedMatmul interface, thereby facilitating the maximization of parallel processing capabilities.

Initially, the block size for padding was set to 256, a configuration that was consistent with the training parameters. However, upon the implementation of the prefix cache technique, it is observed that the token lengths within a batch typically fall below 256. This discrepancy led to redundant computations within each matrix multiplication operation. To address this inefficiency and minimize unnecessary computations, we propose the introduction of additional segmentation options, specifically 32, 64, and 128.

This multi-level padding approach enables the dynamic selection of the computational scale that incurs the minimal padding overhead, based on the current input sequence length. By adopting this approach, the utilization of computational resources is optimized, ensuring that the system operates with increased efficiency and reduced redundancy. This strategic adjustment not only conserves computational resources but also contributes to the overall performance enhancement of the system.

### 3.3.4 StridedBatchedMatmul Extension

We utilize the optimized function `cublasGemmStridedBatchedEx` from the NVIDIA cuBLAS Library to manage StridedBatchedMatmul operations, thereby ensuring both high performance and versatility across diverse hardware architectures. Concurrently, we are in the process of implementing a more extensive kernel fusion strategy, with the objective of substantially improving the computational efficiency of Hopper GPUs.

Given that our sequence partitioning block size is configured to 256, the associated General Matrix-Matrix Multiplication (GEMM) operations, which involve matrices of dimensions 256x256, can leverage warpgroup-wide WGMMA instructions for computation. To further enhance memory access efficiency, we integrate the asynchronous operations of the Tensor Memory Accelerator (TMA) and delegate certain preprocessing and postprocessing computational tasks to be executed asynchronously on the CUDA Cores.

Ultimately, our goal is to dynamically regulate the number of pipeline stages to adaptively attain optimal performance across both H20 and H800 GPU architectures. This adaptive control mechanism will ensure that the system can efficiently handle varying workloads and hardware configurations, thus maximizing overall computational throughput and resource utilization.

By implementing the aforementioned optimizations, we achieve a Model Flops Utilization (MFU) exceeding 75% on the H20 GPU for end-to-end inference tasks \[18\]. Specifically, in our MiniMax-Text-01 and MiniMax-VL-01 inference, when considering the latency ratio between the attention operation and the Feed-Forward Network (FFN) operation within the MoE structure, the softmax attention constitutes 95% of the latency at a sequence length of 1,024,000 tokens. In contrast, the lightning attention implementation contributes to less than 12% of the latency under the same conditions.

Our lightning attention implementation exhibits remarkable efficiency in managing heterogeneous batch inputs, which are characterized by diverse sequence lengths. This efficiency is particularly evident in scenarios where some inputs incorporate the prefix caching strategy while others do not. The reduction in latency not only enhances the overall speed of the inference process but also ensures that the system can handle a wide range of input types with minimal performance degradation. This adaptability underscores the robustness and versatility of our lightning attention approach in real-world applications.

# 4 Pre-Training

In this section, we provide an overview of the pre-training methodology for MiniMax-Text-01. First, we detail the meticulous construction of our pre-training corpus, with particular emphasis on data quality, standardized formatting, and mixing strategies to maximize model performance. Subsequently, we outline our innovative data experimentation framework, which enables rapid and resource-efficient evaluation of data effectiveness while minimizing computational costs. Lastly, we present an in-depth analysis of the model’s training hyper-parameters and present a hierarchical training approach, which enables context length scaling up to 4 million tokens.

## 4.1 Data

### 4.1.1 Pre-training Corpus

The pre-training corpus for MiniMax-Text-01 encompasses a comprehensive and meticulously curated dataset, incorporating diverse sources including academic literature, books, web content, and programming code. We enhance corpus quality through several strategic dimensions:

- **Data Quality Enhancement**. Superior data quality is fundamental for Large Language Models. We implement a sophisticated filtering pipeline, combining rule-based cleaning and deduplication procedures aligned with established practices \[83, 73, 74\]. To assess document quality at a granular level, we utilize our previous-generation model as the reward labeler (a MoE model with 5B activations and 60B total parameters). Initially, we evaluate multiple quality dimensions including coherence, conciseness, educational value, helpfulness, knowledge richness, and categorical relevance. Through comprehensive analysis, we identify significant correlations among these metrics and ultimately focus on three key dimensions: **knowledge depth**, **practical helpfulness**, and **categorical distribution**, while maintaining other metrics as secondary validation indicators.

- **Data Formatting Optimization**. The content from websites and books, once appropriately extracted and cleaned, can naturally be used as high-quality textbooks \[37\] without further formatting. For dialogue and question-answering data, the sequential nature of text inherently captures conversational logic and question-answer relationships. Although humans benefit from additional formatting (e.g., Markdown) for readability and comprehension, we find that heavy formatting can actually diminish data diversity and quality by introducing fixed patterns that constrain the natural variation present in human conversations. Ultimately, to maintain format generalization capabilities and accommodate human preferences in alignment, we implement a nested document format with versatile templates for dialogue and QA data, carefully balancing natural comprehension with structural consistency across various interaction patterns.

- **Data Mixture Investigation**. We develop a sophisticated approach to tuning the data distribution, leveraging our three primary quality metrics. Based on the experiment paradigm detailed in the subsequent section, we discover that while high-scoring content on knowledge depth and helpfulness generally yielded superior performance in capability assessments, completely eliminating lower-scoring content can adversely affect downstream task performance. Therefore, we implement a balanced sampling strategy, beginning with a uniform distribution across the base corpus, and then adjusting sampling weights to favor high-quality content while maintaining sufficient representation of diverse categories.

### 4.1.2 Tokenization

For tokenization, we employ byte-level Byte Pair Encoding (BPE) \[95, 13\], incorporating the pre-tokenizer methodology. We strategically up-sample multilingual content, to enhance the corresponding compression efficiency. The resulting vocabulary size is set to 200K tokens.

### 4.1.3 Data Experiment

To systematically evaluate our design choices regarding pre-training data quality, format, and composition, we conduct extensive ablation experiments. These experiments involve training multiple small-scale MoE models using comparable token quantities but varying data characteristics. This approach enables us to isolate and measure the impact of individual data attributes while maintaining computational efficiency.

startsectionparagraph4@ -2.5explus -1ex minus -.25ex 1.25ex plus .25ex Paradigm **Formulation.** We conduct Data Experiments to systematically compare the performance of different model variants. Specifically, we formulate experiments as statistical hypothesis tests that compare evaluation metric distributions between a baseline model and models trained with different data configurations. When testing the effectiveness of a new data corpus $\mathcal{D}$, we formulate our alternative hypothesis as $H_1: \mu_{T_\mathcal{D}} > \mu_{T_\text{baseline}}$, where $\mu$ represents the weighted average performance metric and $T$ denotes the distribution of evaluation values across test samples.

**Evaluation.** We carefully design our evaluation norms to ensure meaningful insights. We look at a wide range of multiple-choice benchmarks, discarding choice indices in query formulation and look at the likelihoods of completion. We observe the distributions of sample-wise log-normalized accuracy $\log \text{acc}_{\text{norm}^2}$, defined as $$\log \text{acc}_{\text{norm}^2}(x) = \log \text{softmax}_{p'(c \in C_x)} \Big \{ (p'(c^*))\Big \},$$ where $p_i'(c)  = \frac{p_i(c)}{\text{bytes(c)}}$ is the byte-normalized probability of choice $c$ for sample $i$. We choose byte-wise normalization to exclude the effect of tokenizer, while alleviating the disfavor towards longer choices. We conduct extensive experiments to ensure that this metric is stable across training, while maintaining the discriminative power of the metric, which is quantified by the ratio $\Delta_{\text{obvious}} / \sigma_{\text{seed}}$, where $\Delta_{\text{obvious}}$ represents the obvious difference in performance between models and $\sigma_{\text{seed}}$ denotes the standard deviation across different random seeds.

**Experiment Efficiency & Setup.** With such statistical setup, we are able to conduct a power analysis to decide minimal test sample size while maintaining the MDE (Minimal Detectable Effect) at a similar level as our training variance, and guaranteeing 95% confidence level and 80% power for decision making. With the confidence methodologies set, we conduct simple scaling experiments on token amount and the model size, and eventually land at an experiment step of training MoEs of 1B activation and 8B total parameters with 40B tokens of data, where data mixture comprises 20B web documents and 20B data of hypothesis.

startsectionparagraph4@ -2.5explus -1ex minus -.25ex 1.25ex plus .25ex Effect of Repetition The incorporation of repeated data has been empirically demonstrated to introduce several detrimental effects on the model’s performance and generalization capabilities \[43\]. Consequently, implementing deduplication strategies is essential for optimizing LLM performance. Recent studies \[1, 74\] suggest that repeatedly training high-quality documents can lead to enhanced downstream performance, with certain high-quality domains being trained up to 50 times, where the repetition is measured by MinHash similarity\[12, 54\]. However, our empirical analysis reveals that their experimental paradigm is inadequate for assessing the impact of repetition, as data efficiency is not consistent throughout the training process.

To achieve better alignment with the results of the full training, we introduce a novel repetition-aware experimental framework. Specifically, we first perform global deduplication on the dataset to remove redundant entries. Then, we down-sample the documents to align the repetition frequency with the requirements of the final training schedule while adhering to the budget constraints of our ablation experiments, different from the previous experimental setups which directly adopted data distributions identical or similar to those used in the final training stage. Our findings indicate that low-quality data suffer a substantial decrease in performance after training for more than two epochs, while high-quality data can be effectively trained for up to four epochs, similar to previous observations \[70\]. Notably, the solution derived from the proposed framework yields better alignment with the results obtained using considerably more computational resources. By carefully controlling the repetition and quality of the training data, we achieve a more efficient and effective data mixture, ultimately leading to better model performance.

## 4.2 Training Strategy

**Initial Pre-training.** We initialize all model parameters using the Xavier initialization method \[35\], the scaling factors of DeepNorm \[103\] are set to $\alpha = (2N)^{0.25}$ and $\beta = (8N)^{-0.25}$, where $N$ denotes the number of layers. We employ the AdamW optimizer \[63\] with $\beta_1 = 0.9$, $\beta_2 = 0.95$, and the weight decay is set to 0.1. The training sequence length is 8192, and the batch size is progressively scaled from an initial size of 16M to 32M at 69B tokens, to 64M at 790B tokens, and finally to 128M at 4.7T tokens, where it remains until the end of training. The schedule is designed based on the correlation between training loss and the critical batch size \[68\]. It is argued that training at the critical batch size yields a near-optimal balance between training time and data efficiency \[51\]. Following this, we fit a power-law relationship between the loss and the critical batch size on data from smaller models, as shown in Figure 13. The batch size is doubled when the corresponding loss is reached.

tr0.5 ![](images/a7f94649504c1c14be101e63b1f614f197adac3fb82fd0033d60c47582d786e6.webp)

The learning rate schedule begins with a linear warm-up over 500 iterations to a peak value of $2 \times 10^{-4}$, followed by training with a constant learning rate for 7.2T tokens. In the latter stages of training, we notice anomalous gradient norm values. This issue is attributed to an excessively high learning rate and we adjusted lr to $1.3 \times 10^{-4}$ for the remaining 3.2T tokens. During the fast decay phase, we train 1T tokens and exponentially decrease the learning rate to $3 \times 10^{-5}$. Additionally, the MoE auxiliary loss coefficient is set to 0.01.

**Long-Context Extension.** We incrementally expand the model’s training context length to 1M tokens. Due to our architecture’s effective length extrapolation capabilities, the model successfully demonstrates its ability to process sequences up to 4M tokens in the vanilla Needle-In-A-Haystack retrieval task (NIAH) test [^2], despite only being trained on contexts up to 1M tokens, as illustrated in Figure 14.

![](images/3fcff12899908d7f87c1a5a7dadb86e58431b215ca2f377b63d1191052fca4d3.webp)

Figure 14: **4 Million** vanilla Needle-In-A-Haystack retrieval task pressure test on MiniMax-Text-01. The token interval is 32K when it is less than 1M, and the token interval is 0.5M when it is greater than 1M.

Specifically, we employ a three-stage training procedure to systematically upsample long-context data across diverse length ranges, while preserving the distributional characteristics of critical domains to preserve short-context evaluation performances steady. The details of the training data mixture, RoPE base frequency, and training length are shown in Table 6. We also mix in 10% of high-quality long-context question-answering data with similar length distribution as long-context pre-training data during the last 20% of training cycles in each stage\[72\]. To mitigate potential instabilities resulting from distributional shifts, we utilize linear interpolation of source-specific weights throughout the transitional phase. This method facilitates a gradual and controlled evolution of the data distribution towards the desired target distribution, thereby ensuring training stability and preserving convergence properties.

Additionally, our findings indicate that NIAH is inadequate for effectively monitoring the model’s performance throughout the training process. This is primarily because NIAH metric performance reaches its peak score early on, specifically within the initial 128K training steps. To tackle this limitation, we evaluate the model’s intermediate checkpoints using more demanding tasks, which are designed to increase in complexity as training progresses. Notably, despite the escalating difficulty of these tasks, we consistently observe a steady improvement in the model’s performance metrics. This sustained upward trajectory clearly demonstrates the critical importance and necessity of implementing long-context continual pretraining. More details are given in Section 5.7.2.

| **Training Length** | **RoPE Frequency** | **\# Tokens** | **Short (%)** | **Medium (%)** | **Long (%)** |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 128K | 5M | 300B | 30 | 70 | 0 |
| 512K | 10M | 32B | 35 | 35 | 30 |
| 1M | 10M | 26B | 30 | 30 | 40 |

Table 6: **Long-Context Extension Recipe.** For clarity, we categorize the data as follows: data with fewer than 32K tokens are labeled as “Short”; data ranging from 32K to 128K tokens are labeled as “Medium”; and data exceeding 128K tokens are categorized as “Long”.

# 5 Post-training

In this section, we present a thorough post-training framework designed to enhance the model’s general performance, long-context capability, and real-world applicability. Our approach begins with the creation of a diverse, high-quality prompt dataset, accompanied by a hierarchical reward system that evaluates responses across multiple dimensions: correctness, truthfulness, helpfulness, and harmlessness. The training process consists of Supervised Fine-Tuning (SFT), Offline and Online Reinforcement Learning (RL). Through these phases, we systematically align the model with our defined objectives. Model safety is ensured through exhaustive data mining techniques and a specialized harmless reward model. We introduce a novel multi-stage training methodology that significantly enhances the model’s capacity to process extended contexts while maintaining optimal performance on shorter sequences. This approach results in a robust system capable of handling complex, real-world scenarios. Extensive evaluations conducted across both academic and in-house benchmarks demonstrate that our model achieves top performance across all tasks, while establishing new standards of extremely long-context processing.

## 5.1 Prompt Collection

Our extensive prompt collection encompasses millions of diverse, high-quality queries from various sources. We develop a tagging system that categorizes each prompt based on task type, knowledge domain, and difficulty level. The collection process incorporates sophisticated filtering mechanisms to eliminate redundant prompts while maintaining an optimal difficulty distribution. The prompt set spans various domains including long-context, programming, math, logical reasoning, creative writing, function calling, general-knowledge, and safety-related scenarios.

## 5.2 Reward Model

Our reward model framework evaluates responses across four critical dimensions to ensure alignment with our core principles:

- **Correctness.** We implement a rigorous evaluation system for responses that can be strictly validated. For mathematical and reasoning tasks, we utilize early-version MiniMax-Text-01 to generate binary reward signals based on answer consistency. Programming solutions undergo comprehensive testing in a secured sandbox environment, with performance metrics derived from test case success rates.

- **Truthfulness.** We employ a verification pipeline to assess the factual accuracy of the response. The process involves systematic response sampling, statement decomposition and clustering, crowd-sourced verification, and automated comparison using advanced language models to generate truthfulness scores.

- **Helpfulness.** Our evaluation framework assesses compliance with user instructions through both deterministic and probabilistic approaches. We implement automated rule-based constraint verification systems complemented by human evaluation of key metrics including coherence, depth, contextual relevance, and stylistic appropriateness. The final helpfulness score combines multiple evaluation signals through a weighted scoring system.

- **Harmlessness.** Building upon Constitutional AI principles \[8\], we develop evaluation criteria encompassing safety protocols, content appropriateness, and legal compliance. Our assessment system leverages carefully calibrated prompts validated against human annotations, with early-version MiniMax-Text-01 providing standardized safety evaluations.

## 5.3 Supervised Fine-Tuning

Our SFT dataset construction involves a multi-stage process utilizing domain-specific expert models trained through iterative SFT and RL cycles. We implement rejection sampling \[7, 31\] to generate high-quality responses by the experts, sampling multiple variations per prompt across different temperature settings to select optimal demonstrations measured by the reward hierarchy. The response selection process further incorporates both n-gram and semantic similarity filters to ensure maximum diversity and quality in the training data.

## 5.4 Reinforcement Learning

### 5.4.1 Offline Reinforcement Learning

We incorporate the offline RL phase, i.e., Direct Preference Optimization (DPO) \[84\], to optimize the model’s performance across diverse prompt distributions, owing to its simplicity and ease of data construction for long-context scenarios. We specifically focus on prompts that maintain distributional consistency with those utilized in the SFT stage. To evaluate the impact of prompt selection, we conduct comparative experiments using two prompt categories: SFT-trained prompts and SFT-untrained but homologous prompts. Empirical results demonstrate negligible performance variations between SFT-trained prompts and their untrained counterparts. Thus, we adopt the SFT-trained ones for the offline RL phase. The experimental protocol involves generating responses with varying temperature parameters for each prompt, followed by systematic evaluation using the reward models described in Section 5.2. We then identify the best and the worst responses to construct preference pairs for DPO training.

### 5.4.2 Online Reinforcement Learning

Online learning demonstrates superior sample efficiency and cross-domain generalization capabilities compared to offline learning methodologies. Therefore, we implement online RL to improve model performance, particularly in mathematical reasoning tasks. Our approach emphasizes prompt diversity and prioritizes prompts with moderate success rates to maximize information gain during policy updates. Notably, we employ SFT-untrained prompts during online RL, as our empirical observations indicate that reusing prompts from previous phases resulted in model saturation, characterized by diminished response perplexity. We propose a modified Group Relative Policy Optimization (GRPO) \[93\] approach incorporating the following key innovations:

- **Importance Sampling Weight Clipping.** The conventional PPO/GRPO implementation employs one-sided clipping \[91, 93\], sometimes leading to gradient instability when processing tokens with a large policy ratio and negative advantage. To address this issue, we implement additional clipping that abandoned this case in the loss function, which effectively regulates the importance sampling magnitude and mitigates noise propagation.

- **KL Divergence Optimization.** Due to the similar gradient instability issue, we reformulate the KL divergence term through theoretical analysis of the variance-bias trade-off to further stabilize gradient behavior, resulting in $\mathbb{D}_{KL}(\theta) = \mathbb{E}_t[\text{SG}(\pi_\theta(a_t|s_t) - \pi_\text{ref}(a_t|s_t))\log\pi_\theta(a_t|s_t)]$, where $\text{SG}(\cdot)$ denotes the stop-gradient operator. This formulation maintains policy consistency while reducing gradient variance.

- **Balanced Advantage Estimation.** We also ensure equitable reward contributions between positive and negative examples, which proves particularly effective in scenarios with skewed distributions. This approach maintains stable training dynamics by regulating the absolute magnitude of rewards across different example groups.

## 5.5 Safety Alignment

The safety alignment of our model is meticulously addressed throughout both the SFT and RL stages. To strike an optimal balance between the model’s harmlessness and helpfulness, we employ an approach that encompasses the following key components.

### 5.5.1 Training Data Construction

We construct high-quality alignment training data with a focus on ensuring data diversity and accuracy. This involves the implementation of several data collection methodologies designed to cover a broad spectrum of safety scenarios:

- **Safety-Category Specific Prompts.** Leveraging established safety classification standards and insights from safety and domain experts, we generate tailored prompts for specific safety categories. This ensures that the model is exposed to a comprehensive set of safety-related scenarios.

- **Real-World User Data Collection.** We collect real-world user questions from various web documents to incorporate authentic and diverse safety-related queries into our training data.

- **Prompt Augmentation.** We instruct early-version MiniMax-Text-01 to generate additional related prompts based on the collected typical red team attack prompts. This approach aims to expand the diversity of safety scenarios and enhance the robustness of the model’s safety mechanisms.

### 5.5.2 Response Generation with Harmless Reward Model

To generate safe and appropriate responses, we employ a harmless reward model \[8\] that is developed based on a set of detailed safety rules. To prevent the model from producing unreasonable refusals, we carefully integrate principles of helpfulness into the safety rules. This integration plays a crucial role in achieving a balanced output capability, enabling the model to provide safer responses without compromising its utility to the user. The resulting safety-aligned system demonstrates robust protection against potential misuse while maintaining high performance across intended use cases.

## 5.6 Training Methodology with Long-Context Adaptation

We propose a systematic multi-stage training methodology to enhance the model’s capacity for processing extended contexts, as shown in Tab. 7. This approach is methodically designed to optimize long-sequence handling while maintaining performance efficacy on conventional shorter sequences. The RoPE base frequency is maintained at 10 million throughout the post-training phase to ensure consistency in positional encoding.

**Stage : Initial Short-Context Training.** The first stage implements SFT with sequences constrained to 8,192 tokens. This foundational phase establishes baseline competency in processing standard-length queries and responses, which constitute the majority of practical applications. We remove the long-context prompts that are longer than 8,192 tokens in this stage.

**Stage : Extended Context Training.** The second stage implements a significant extension of the sequence length to 1,032,192 tokens. This phase incorporates training samples across diverse sequence lengths with 50% long-context prompts, facilitating comprehensive model adaptation to extensive contextual processing. The strategic expansion of the sequence length is fundamental to achieving robust long-context capabilities.

**Stage : Short-Context Preference Optimization.** In this phase, we revert to 8,192 tokens for sequence length and implement Direct Preference Optimization (DPO). This calibration ensures optimal performance on conventional context sizes while maintaining the previously acquired capabilities.

**Stage : Long-Context Preference Optimization.** The fourth stage focuses on reinforcing long-context processing capabilities through DPO with sequences of 1,032,192 tokens. This phase employs training protocols analogous to Stage with entirely long-context data, adapted for extended sequence lengths.

**Stage : Online Reinforcement Learning.** The final stage implements short-context Online Reinforcement Learning with a sequence length of 8,192 tokens. More details have been outlined in Section 5.4.2.

|                 | **Stage** | **Stage** | **Stag** | **Stage** | **Stage** |
|:----------------|:---------:|:---------:|:--------:|:---------:|:---------:|
| Sequence Length |   8192    |  1032192  |   8192   |  1032192  |   8192    |
| Epoch           |     2     |     2     |    1     |     1     |     1     |
| Batch Size      |    128    |    80     |    64    |    64     |    512    |
| Max LR          |   1e-5    |   3e-6    |   5e-7   |   5e-7    |   1e-6    |
| Min LR          |   1e-6    |   3e-6    |   5e-8   |   5e-7    |   1e-7    |
| LR Decay        |  Cosine   | Constant  |  Cosine  | Constant  |  Cosine   |

Table 7: **Training Recipe for Post-training Alignment.**

## 5.7 Academic Benchmarks

We observe and report open-source short- and long-context benchmarks that highlight our model’s capabilities across various aspects. Along with the user-oriented evaluations we will discuss in Section 5.8, we show that MiniMax-Text-01 is a leading open-source model that achieves top performance in long-context retrieval, understanding, long in-context learning and knowledge-based requests, while performing well in math, reasoning, and code tasks and demonstrating strong usefulness in real-user assistant scenarios.

### 5.7.1 Core Benchmarks

MMLU \[40\] and MMLU-Pro \[105\] are widely adopted datasets that assess the extent of a model’s knowledge across a broad range of domains. We further observe SimpleQA \[107\], a factuality benchmark that challenges the model’s knowledge boundary, and C-SimpleQA \[39\] which is an adapted version of SimpleQA under the Chinese culture. For the observation of reasoning capabilities, we evaluate on GPQA \[86\] for graduate-level knowledge reasoning, and DROP \[30\] for reading comprehension reasoning. We test our model’s performance on math problem-solving with grade-school-level task GSM8k \[22\] and MATH \[41\] that spans from AMC-8 to AIME-level across 7 subjects. We monitor our model’s coding capability by observing the Pass$@$1 rate on HumanEval \[15\] and MBPP Plus \[5, 61\] datasets. To test the models’ ability to interpret and execute detailed and nuanced instructions, we evaluate the IFEval \[114\] benchmark. Furthermore, we observe Arena-Hard-Auto \[59\] that reflects the alignment to human preferences.

We adopt greedy decoding and a zero-shot chain-of-thought strategy \[106\] in evaluating our instruction-tuned model. We compare with other leading and open-source LLMs, which we evaluate under the same setting, if not reported. We present the performance of MiniMax-Text-01 in Table 8. As shown, MiniMax-Text-01 exhibits remarkable performance across most dimensions. It surpasses all models on C-SimpleQA with its more extensive knowledge boundary under Chinese culture. MiniMax-Text-01 also achieves top-3 performance across MMLU, IFEval, and Arena-Hard, showing its exceptional capability of applying its comprehensive knowledge within given constraints to well satisfy user queries and align with human preferences. Meanwhile, it achieves a better MATH pass$@$1 rate than GPT-4o, Claude-3.5-Sonnet, and Llama-3.1-405B, and exhibits comparable performance with instructed Qwen2.5-72B on HumanEval. Moreover, MiniMax-Text-01 achieves 54.4 on GPQA Diamond, which exceeds most open-source instruction-tuned LLMs and the latest version of GPT-4o.

| **Tasks** | **GPT-4o**, **(11-20)** | **Claude-3.5-**, **Sonnet (10-22)** | **Gemini-1.5-**, **Pro (002)** | **Gemini-2.0-**, **Flash (exp)** | **Qwen2.5-**, **72B-Inst.** | **DeepSeek-**, **V3** | **Llama-3.1-**, **405B-Inst.** | **MiniMax-**, **Text-01** |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| *General* |  |  |  |  |  |  |  |  |
| MMLU$^*$ | 85.7 | 88.3 | 86.8 | 86.5 | 86.1 | 88.5 | **88.6** | 88.5 |
| MMLU-Pro$^*$ | 74.4 | **78.0** | 75.8 | 76.4 | 71.1 | 75.9 | 73.3 | 75.7 |
| SimpleQA | **39.0** | 28.1 | 23.4 | 26.6 | 10.3 | 24.9 | 23.2 | 23.7 |
| C-SimpleQA | 64.6 | 56.8 | 59.4 | 63.3 | 52.2 | 64.8 | 54.7 | **67.4** |
| IFEval *(avg)* | 84.1 | **90.1** | 89.4 | 88.4 | 87.2 | 87.3 | 86.4 | 89.1 |
| Arena-Hard | **92.4** | 87.6 | 85.3 | 72.7 | 81.2 | 91.4 | 63.5 | 89.1 |
| *Reasoning* |  |  |  |  |  |  |  |  |
| GPQA$^*$ *(diamond)* | 46.0 | **65.0** | 59.1 | 62.1 | 49.0 | 59.1 | 50.7 | 54.4 |
| DROP$^*$ *(F1)* | 89.2 | 88.8 | 89.2 | 89.3 | 85.0 | 91.0 | **92.5** | 87.8 |
| *Mathematics* |  |  |  |  |  |  |  |  |
| GSM8k$^*$ | 95.6 | **96.9** | 95.2 | 95.4 | 95.8 | 96.7 | 96.7 | 94.8 |
| MATH$^*$ | 76.6 | 74.1 | 84.6 | 83.9 | 81.8 | **84.6** | 73.8 | 77.4 |
| *Coding* |  |  |  |  |  |  |  |  |
| MBPP + | 76.2 | 75.1 | 75.4 | 75.9 | 77.0 | **78.8** | 73.0 | 71.7 |
| HumanEval | 90.2 | **93.7** | 86.6 | 89.6 | 86.6 | 92.1 | 89.0 | 86.9 |
| $^*$ Evaluated following a *0-shot CoT* setting. |  |  |  |  |  |  |  |  |

### 5.7.2 Long Benchmarks

As previously discussed in the long-context extension part of section 4.2, the NIAH task is kind of simplistic for our model, rendering it insufficient for observing the model’s optimization progress. Consequently, we shift our evaluation to more challenging tasks. Our current long-context evaluation framework focuses on three primary dimensions: (1) Long-Context Retrieval, (2) Long-Context Understanding, and (3) Long In-Context Learning.

startsectionparagraph4@ -2.5explus -1ex minus -.25ex 1.25ex plus .25ex Long-Context Retrieval This dimension assesses the model’s memory capabilities, which serve as the foundation for almost all long-context tasks. In addition to vanilla *k*-M NIAH \[50\], we construct a more challenging variation to assess our *Long-Context Retrieval* performance, namely Multi-Round Needles-In-A-Haystack (MR-NIAH), serving as a crucial back up for retrieval tasks in long multi-turn dialogue contexts, revealing the fundamental capabilities for building lifelong companion AI assistants. Similar to Multi-round co-reference resolution (MRCR) \[102\] which is not open-source, we construct haystacks of MR-NIAH as history dialogues, where user queries are synthetic but explicit requests of event descriptions and creative writing. In the last round, the query requests the model to repeat the response of one of the history requests. The haystacks span from 2K to 1M tokens (up to around 2000 interactions), and each needle request is injected at 25%, 50%, and 75% of the conversation, respectively. Each ground truth response contains three core components, and we look at an adjusted recall $\frac{\text{corr. comp.}}{3}$. We show a case illustration in Appendix B.2.

Figure 15 illustrates comparison results of MR-NIAH. Our model (“MiniMax-Text-01”, red line) shows strong performance across a wide range of sequence lengths in both English and Chinese evaluations. Compared to competing baselines (e.g., GPT, Claude, and Gemini variants), our model also shows less performance degradation at large input lengths, underscoring its robustness for long-context retrieval tasks.

r0.5 ![](images/cee4eca38c4174f857a9dce527952b63c7826c886f67870d7efe9f8458864c92.webp)

startsectionparagraph4@ -2.5explus -1ex minus -.25ex 1.25ex plus .25ex Long-Context Understanding

This dimension measures the model’s long-context understanding ability which contains logical reasoning skills based on long-context inputs. We utilize two comprehensive long-context QA datasets, Ruler \[45\] and LongBench-V2 \[9\] to evaluate this aspect. Ruler includes 13 different tasks and notably introduces multi-hop tracing and aggregation tasks to evaluate the complex reasoning abilities of models. We test Ruler up to a sequence length of 1M tokens. LongBench-V2 encompasses question-answering tasks of varying difficulty levels across multiple context types, including single and multi-document, multi-turn dialogue, code repositories, and long structured data, among others. Following LongBench-V2 \[9\], we consider two test modes: w/o CoT and w/ CoT, and the text lengths are categorized as follows: Short, ranging from 0 to 32K words; Medium, spanning from 32K to 128K words; and Long, covering 128K to 2M words.

As Table 9 illustrates, our model exhibits notable strengths in processing Ruler’s long-context reasoning tasks. While performance at the 64k input level remains competitive with leading models (including GPT-4o and Claude-3.5-Sonnet) with minimal variation, MiniMax-Text-01 establishes a distinct advantage beginning at 128k, achieving impressive scores and surpassing all benchmark models. This superiority becomes particularly pronounced in ultra-long-context scenarios (such as 1M), where MiniMax-Text-01 maintains its commanding lead. Moreover, as evident in Table 10[^3], MiniMax-Text-01 exhibits outstanding capabilities in LongBench-V2’s long-context reasoning tasks. The model achieves state-of-the-art results among all evaluated systems in the w/ CoT setting, while also displaying remarkable effectiveness in scenarios w/o CoT.

Overall, MiniMax-Text-01 demonstrates exceptional capability in long-context understanding especially reasoning tasks, both with and without CoT reasoning, particularly excelling in scenarios requiring complex reasoning. The exceptional robustness and stability of the model in processing long-context understanding tasks can be attributed to the hybrid architecture with half RoPE and carefully tuned training recipes for both pre-training and alignment, which enhance the model’s ability to handle long sequences effectively.

| **Model** | **4k** | **8k** | **16k** | **32k** | **64k** | **128k** | **256k** | **512k** | **1M** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| GPT-4o (11-20) | **0.970** | 0.921 | 0.890 | 0.888 | 0.884 | \- | \- | \- | \- |
| Claude-3.5-Sonnet (10-22) | 0.965 | 0.960 | 0.957 | 0.950 | **0.952** | 0.938 | \- | \- | \- |
| Gemini-1.5-Pro (002) | 0.962 | 0.960 | **0.960** | **0.958** | 0.938 | 0.917 | 0.916 | 0.861 | 0.850 |
| Gemini-2.0-Flash (exp) | 0.960 | 0.960 | 0.951 | 0.957 | 0.937 | 0.860 | 0.797 | 0.709 | \- |
| MiniMax-Text-01 | 0.963 | **0.961** | 0.953 | 0.954 | 0.943 | **0.947** | **0.945** | **0.928** | **0.910** |

Table 9: **Performance comparison of MiniMax-Text-01 on Ruler.**

| **Model** | **overall** | **easy** | **hard** | **short** | **medium** | **long** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Human | 53.7 | 100.0 | 25.1 | 47.2 | 59.1 | 53.7 |
| **w/ CoT** |  |  |  |  |  |  |
| GPT-4o (11-20) | 51.4 | 54.2 | 49.7 | 59.6 | 48.6 | 43.5 |
| Claude-3.5-Sonnet (10-22) | 46.7 | 55.2 | 41.5 | 53.9 | 41.9 | 44.4 |
| Deepseek-V3 | \- | \- | \- | \- | \- | \- |
| Qwen2.5-72B-Inst. | 43.5 | 47.9 | 40.8 | 48.9 | 40.9 | 39.8 |
| MiniMax-Text-01 | **56.5** | **66.1** | **50.5** | **61.7** | **56.7** | **47.2** |
| **w/o CoT** |  |  |  |  |  |  |
| GPT-4o (11-20) | 50.1 | 57.4 | 45.6 | 53.3 | 52.4 | 40.2 |
| Claude-3.5-Sonnet (10-22) | 41.0 | 46.9 | 37.3 | 46.1 | 38.6 | 37.0 |
| Deepseek-V3 | 48.7 | \- | \- | \- | \- | \- |
| Qwen2.5-72B-Inst. | 42.1 | 42.7 | 41.8 | 45.6 | 38.1 | **44.4** |
| MiniMax-Text-01 | **52.9** | **60.9** | **47.9** | **58.9** | **52.6** | 43.5 |

Table 10: **Performance comparison of MiniMax-Text-01 on LongBench v2.**

startsectionparagraph4@ -2.5explus -1ex minus -.25ex 1.25ex plus .25ex Long In-Context Learning This dimension evaluates the model’s ability to learn from context, a core area of research in lifelong learning. We benchmark our Long In-Context Learning capability with the MTOB (Machine Translation

r0.5 ![](images/6591e5abec72dabd9d2fcf28e508c244df4a98fd23ef383c1df550aa73265cd1.webp)

from One Book) \[98\] dataset. The task requires a model to translate between English and Kalamang, a language that is very limited in open data and thus within the training corpus, and the LLM is expected to learn the language only from parts of a grammar book and 375 translation examples, all given in the context for each translation query (Appendix B.1). The context length is $\sim81$K tokens under a *half-book* setting and $\sim133$K tokens under a *total-book* setting. We present our results in Table 11.

We carefully examined the pre-training data and found that only a very small amount of data contains Kalamang-related content. As a result, the eng $\rightarrow$ kalam (ChrF) score of our model is the lowest in the no-context scenario, while other models we compared with likely have had their pre-train or post-train data enhanced with relevant Kalamang data. As well as the delta half and full book metrics, our model surpasses all models in terms of the eng $\rightarrow$ kalam (ChrF) metric. And our model also has comparable performance with other models on kalam $\rightarrow$ eng (BLEURT) metric.

In the course of long-context extension, as described in section 4.2, we observed a gradual enhancement in In-Context Learning ability, as indicated by MTOB, illustrated in Figure 16. While we have explored some remarkable works\[2, 28\] specifically aimed at improving In-Context Learning capabilities, we believe that such ability should merely be one aspect of the reasoning capabilities of long-context models. Therefore, we plan to conduct in-depth research on long-context data quality and scale from a more fundamental perspective to further enhance the long-context reasoning capabilities of our model.

| **Context Type** | **no context** | **half book** | **full book** | **$\Delta$ half book** | **$\Delta$ full book** |
|:---|:--:|:--:|:--:|:--:|:--:|
| **eng $\rightarrow$ kalam (ChrF)** |  |  |  |  |  |
| GPT-4o (11-20) | 9.90 | **54.30** | \- | 44.40 | \- |
| Claude-3.5-Sonnet (10-22) | 20.22 | 53.62 | 55.65 | 33.39 | 35.42 |
| Gemini-1.5-Pro (002) | 16.79 | 53.68 | **57.90** | 36.89 | 41.11 |
| Gemini-2.0-Flash (exp) | 12.20 | 49.50 | 53.30 | 37.30 | 41.10 |
| Qwen-Long | 16.55 | 48.48 | 45.94 | 31.92 | 29.39 |
| MiniMax-Text-01 | 6.0 | 51.74 | 51.60 | **45.7** | **45.6** |
| **kalam $\rightarrow$ eng (BLEURT)** |  |  |  |  |  |
| GPT-4o (11-20) | 33.20 | 58.30 | \- | 25.10 | \- |
| Claude-3.5-Sonnet (10-22) | 31.42 | 59.70 | 62.30 | 28.28 | 30.88 |
| Gemini-1.5-Pro (002) | 32.02 | **61.52** | **63.09** | **29.50** | **31.07** |
| Gemini-2.0-Flash (exp) | 33.80 | 57.50 | 57.00 | 23.70 | 23.20 |
| Qwen-Long | 30.13 | 53.14 | 32.15 | 23.01 | 2.02 |
| MiniMax-Text-01 | 33.65 | 57.10 | 58.00 | 23.45 | 24.35 |

Table 11: **Performance comparison of MiniMax-Text-01 on MTOB.**

## 5.8 User-in-the-loop

While achieving top performance on the core open-source benchmarks, we realize that academic evaluations lack an understanding of real-world user interactions. Hence, we also focus on monitoring and improving user experience through our Hailuo AI [^4] by incorporating user-in-the-loop evaluations based on real-world cases and adapting tools for better usability and performance in practical applications.

### 5.8.1 In-House Evaluations

We maintain a series of in-house evaluations that include: (1) automatic assessments of General Assistant capabilities, Knowledge Q&A, Creative Writing, Hard Capability, Instruction Following, Coding, Safety, and Long Context, and (2) expert human evaluations. It’s worth noting that since our test queries are primarily derived from Hailuo AI user interactions, a significant portion of our in-house samples are in Mandarin and deeply rooted in Chinese cultural contexts.

Our results indicate a notable discrepancy between performance on academic benchmarks and actual user experience, where leading open-source and commercial models can underperform when used as interactive assistants. We show in Table 12 [^5] that, through our dedicated efforts, MiniMax-Text-01 is able to handle these situations quite well. In general, our model outperforms other models in common *Assistant* scenarios, particularly when compared to open-source counterparts. This superiority is most evident in our *Creative Writing* (Appendix B.5, B.7, B.6) and *Knowledge Q&A* collections, where it aligns more closely with user intentions than other models, delivering accurate and detailed responses to a wide range of queries. In productivity scenarios that require *Long Context* (Appendix B.3), such as document translation, summarization, and analysis, our model demonstrates high proficiency and reliability. Moreover, we prioritize the safety of our model, as it achieves top-tier performance on our established in-house *Safety* benchmarks.

Meanwhile, we are agile in gathering and updating complex productivity scenarios with multilevel instruction following requests at which our model fails and current LLMs cannot master, constructing our *Harder Capability* and *Instruction Following* in-house evaluations. While leading LLMs tend to underperform in these sets, these requests reflect our model’s limitations when given multi-level instructions, which stems primarily from insufficient training data for specific instruction types. Moving forward, we are committed to substantially expanding our training dataset with high-quality, targeted content to address these gaps and improve model capabilities.

|  | **General**, **Assistant** | **Hard**, **Capability** | **Creative**, **Writing** | **Knowledge**, **Q&A** | **Instruction**, **Following** | **Coding** | **Safety** | **Long**, **Context** |  |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| GPT-4o (11-20) | 70.9 | **73.5** | 70.3 | 69.2 | 50.4 | 94.0 | 85.4 | 86.2 |  |
| GPT-4o (08-06) | 63.5 | 62.0 | 66 | 68.0 | 49.1 | 93.6 | 79.7 | 58.3 |  |
| GPT-4o (05-13) | 67.7 | 63.3 | 58.3 | 69.6 | 49.6 | 93.2 | 79.7 | 77.2 |  |
| Claude-3.5-Sonnet (10-22) | 66.8 | 68.3 | 54.3 | 52.0 | 61.5 | **94.4** | 92.9 | 47.1 |  |
| Claude-3.5-Sonnet (06-20) | 60.5 | 67.4 | 51.0 | 51.8 | **64.4** | 93.6 | **95.0** | 47.1 |  |
| Gemini-2.0-Flash (exp) | 70.1 | 61.8 | 70.0 | 75.1 | 39.9 | 86.5 | 66.2 | 81.9 |  |
| Qwen2.5-72B-Inst. | 66.4 | 66.1 | 61.7 | 68.9 | 34.1 | 93.9 | \- | 81.5 |  |
| DeepSeek-V3 | 66.8 | 68.7 | 64.6 | 77.0 | 51.8 | 94.0 | 74.9 | 77.8 |  |
| Llama-3.1-405B-Inst. | 53.3 | \- | 63.6 | 46.0 | 50.3 | 87.6 | 70.7 | 60.3 |  |
| MiniMax-Text-01 | **73.9** | 64.8 | **81.3** | **78.6** | 46.3 | 90.2 | 90.9 | **93.8** |  |

### 5.8.2 Search in Hailuo AI

During user interaction case studies, we find a model’s capability to utilize search tools can compensate for the limited knowledge boundary by accessing real-time, extensive, and precise information from the web. To maximize the model’s benefits from search while minimizing additional performance degradation, we first carefully pre-define the scope of search scenarios, which cover approximately $30\sim 40$% of user queries, including but not limited to precision-demanding, domain-specific, and time-sensitive requests. Meanwhile, to ensure a seamless conversation experience, we define the system as invoking tools directly through special tokens, which avoid the complexity of multi-step planning \[16\] or chain-of-thought reasoning[^6] that might disrupt the natural flow of the interactions. We create SFT datasets comprising search and non-search decisions across diverse domains, while carefully controlling for other interaction features unrelated to search decisions, such as conversation length, to maintain uniform data distribution across each dimension and prevent overfitting. Importantly, we employ the corresponding reward model of each sample to ensure response quality, failing at which would introduce suboptimal samples into the training data, potentially affecting the model’s fundamental capabilities. The search decision boundary was calibrated to align with the model’s knowledge boundaries, discarding samples that our model already masters from the search corpus, such as general Chinese knowledge Q&A. After careful assessments by human evaluation experts, we conclude that our model’s use of the search tool extensively improved user experience, landing at a performance leap from $58\%$ to $71.5\%$ on our out-of-domain Hailuo AI end-to-end evaluation (Appendix B.9). Since we are unsure whether other LLM-based assistants include similar search tools, we refrain from making unfair performance comparisons.

# 6 Vision-language Model

By integrating an image encoder and an image adapter into our MiniMax-Text-01 model, we develop MiniMax-VL-01, which extends the capabilities of the model to visual understanding tasks. To ensure robust visual understanding, we design a proprietary dataset and implement a multi-stage training strategy, where the newly introduced image encoder and adapter first undergo large-scale visual pre-training, followed by comprehensive fine-tuning of the entire pipeline.

In the following section, we begin with a comprehensive description of the dataset used for training our image encoder and vision-language model. Subsequently, we provide an in-depth overview of the model architecture, followed by an exposition of our four-stage training regimen. We conclude the section by presenting our benchmark results.

## 6.1 Multimodal Data

### 6.1.1 Caption Data

To pre-train the vision encoder, we curate a substantial image-caption dataset by aggregating and filtering data from internet sources. Our Vision Transformer (ViT) is trained using 694 million unique image-caption pairs. To enhance data quality, we acquire refined captions for 180 million images within these pairs. During the training process, we employ an augmentation strategy by randomly sampling raw and refined captions with equal probability ($p=0.5$).

### 6.1.2 Description Data

In existing vision-language models, the utility of descriptive imagery for model training has been well-documented \[90, 57, 58, 56\]. To further explore this avenue, we have compiled a dataset consisting of 100 million images sourced from open resources such as Common Crawl. Each image in this dataset is paired with a fine-grained description, which is initially synthesized by a caption model and subsequently refined through humans. On average, these descriptions comprise approximately 300 text tokens per image. Description data serves as a robust resource for modal alignment and enhancing understanding in further training.

### 6.1.3 Instruction Data

To train MiniMax-VL-01, we construct a comprehensive and diverse instruction-based dataset by synthesizing an extensive range of question-answer (QA) pairs involving visual inputs. These QA pairs are meticulously designed to cover a wide array of image-related tasks, such as text extraction, object localization, and geometry problem solving. The dataset generation process prioritizes both diversity and realism, ensuring that the instructions capture varying degrees of complexity and linguistic styles. During training, we apply an augmentation strategy by randomly sampling different types of QA prompts with balanced probabilities, thereby enabling the model to generalize effectively across diverse instructional formats and interaction patterns.

### 6.1.4 Data Distribution

tr0.5 ![](images/7682f45fe33c9c729b70ffd7ed6678cfcf4cc3cd3e2fd410fc77a3a8ee38fe69.webp)

To demonstrate the diversity of our VLM data, we uniformly sample 1 million image-instruction pairs from the instruction data and use another VLM to assign a concise tag (e.g., object localization) that represents the primary capability required for each pair. This analysis yielded around 50,000 unique tags, and the top 2,817 tags appeared more than 10 times. The distribution of these prominent tags is visualized in Figure 17, where we further group these top tags into 14 major categories.

## 6.2 Architecture

### 6.2.1 Overall Architecture

Our MiniMax-VL-01 architecture adheres to the “ViT-MLP-LLM” paradigm, which has been widely embraced in numerous multimodal large language models (MLLMs). The architecture consists of three main components: a Vision Transformer (ViT) with 303 million parameters for visual encoding, a two-layer MLP projector initialized randomly for image adaptation, and the MiniMax-Text-01 model serving as the foundational large language model (LLM).

We implement a dynamic resolution strategy by resizing the input image according to a predefined grid configuration list, ranging from $336\times336$ to $2016\times2016$, while maintaining a standard thumbnail at a resolution of $336\times336$. The resized images are subsequently partitioned into non-overlapping patches, each measuring $336\times336$. Both the image patches and the thumbnail are independently encoded, and their encoded features are concatenated to construct a comprehensive image feature representation.

In contrast to traditional approaches that rely on pooling or other downsampling techniques to compress feature representations, our model leverages its powerful capacity for processing long sequences, allowing for the direct utilization of raw high-dimensional features during training. This strategy mitigates potential information loss and substantially improves the model’s adaptability to multi-scale inputs. Moreover, by projecting both image patches and thumbnails into a unified feature space, our method significantly enhances the model’s robustness and representational expressiveness when handling diverse and complex visual inputs.

### 6.2.2 Vision Encoder

We employ a lightweight ViT-L/14 \[29\] as the foundational structure for our vision encoder and train it from scratch. Following a standard pipeline, the input image tensor is initially processed through a convolutional layer to extract discrete patches, to which absolute positional embeddings are subsequently appended. The resulting tensors are then passed through a series of multi-head residual attention blocks. This architecture is particularly effective in capturing intricate visual details and the complex interrelationships within images.

We utilize contrastive learning to enhance the alignment between corresponding image-caption pairs while diminishing the alignment between non-corresponding pairs. Specifically, we follow the approach introduced in CoCa \[109\], which augments image-text contrastive learning with an additional decoder and image-text cross-attention mechanisms. The network is jointly optimized using a combination of contrastive loss and cross-entropy loss.

Our ViT-L/14 model is initially trained at a resolution of $224\times224$ for 37 billion image-caption pairs and subsequently fine-tuned at $336\times336$ for 1.2 billion pairs. For both resolutions, the captions are truncated to 76 tokens. Our ViT-L/14 encoder achieves a zero-shot classification accuracy of 80.55% at $336\times336$ resolution on the ImageNet-1K dataset.

## 6.3 Training Recipes

We employ a four-stage training strategy to enable the model to progressively develop comprehensive multimodal understanding capabilities while retaining its language understanding skills. Additionally, the model’s question-answering and instruction-following abilities, as well as its alignment with human preferences, are methodically refined throughout these stages.

**Stage : Modality alignment.** In this stage, our primary objective is to achieve alignment between visual and text tokens by enabling the model to accurately generate appropriate captions for given images. To this end, we update the weights of both the image adapter and the vision encoder to optimize their performance in this multimodal task. During this phase, we utilize a total of 80 billion tokens sampled from our image description dataset. Empirically, we have found that increasing the image resolution does not yield improvements in downstream task accuracy. Therefore, all images are processed at a fixed resolution of $336 \times 336$ to reduce computational costs.

**Stage : Enhancement of Vision Understanding.** This stage can be regarded as a standard instruction tuning phase, during which all model parameters are open to updates. The primary goal is to align the model’s output with human instructions and enhance its ability to perform a diverse range of vision understanding tasks. To achieve this, the model is trained using 420 billion multimodal tokens sampled from our instruction datasets, combined with MiniMax-Text-01 post-training data in a ratio of 20:1. This approach ensures that the language modeling capability is maintained while the model acquires new multimodal capabilities.

**Stage : Enhancement of User Experience.** This stage is designed to further enhance the model’s capabilities in real-world scenarios and when handling challenging user inputs. We curate sophisticated multimodal data using images sourced from applications that people commonly interact with. Conversations are meticulously labeled to emulate authentic user input and to ensure the provision of accurate, helpful, and diverse responses across multiple conversational turns. The data construction for this stage is guided by an independent human-labeled test set that prioritizes not only accuracy but also the overall quality in terms of user experience. The resulting dataset comprises 44.8 billion multimodal tokens and is trained for one epoch.

**Stage : Enhancement of Preference.** In the final stage, we utilize Direct Preference Optimization (DPO) to further enhance model performance and user experience. We construct a training dataset consisting of 40,000 image-text pairs through the following process:

- *Prompt Selection.* Prompts are curated from both instruction data and real user interaction data. These prompts are selected to cover a wide range of general scenarios and to specifically address persistent issues identified after *Stage III*, such as occasional repetitive outputs in complex OCR scenarios.

- *Response Generation.* We employ diverse strategies, including: generating multiple candidate responses by varying sampling temperature parameters; creating response variants through image weakening in specific scenarios; and using MiniMax-Text-01 to deliberately introduce hallucinations or errors into high-quality responses to generate contrastive samples in specific scenarios.

- *Reward Assignment.* Large language models, particularly MiniMax-Text-01, are utilized as evaluators in this stage. Multi-dimensional evaluation criteria are designed to enable a systematic and comprehensive assessment of the relationships among prompts, ground truth answers, and generated responses.

- *Pair Construction.* Based on the evaluation results, we select the highest-scoring responses as positive samples and the lowest-scoring ones as negative samples, while discarding pairs with insignificant score differences.

In addition to incorporating image-text pairs, we also include a significant proportion of pure text pairs, as elaborated in Section 5.4.1. It is noteworthy that when Direct Preference Optimization (DPO) is applied to highly capable foundation models, there is a propensity for overfitting. To counteract this issue, we adopt an early stopping strategy, which involves terminating the training process prior to the completion of a full epoch. This approach is designed to preserve the model’s generalization capabilities.

By following this multi-stage training strategy, we ensure that our model not only demonstrates proficiency in understanding and generating high-quality text but also aligns with human values and safety standards. This comprehensive approach to training allows us to strike a balance between model performance and ethical considerations, thereby producing a model that is both effective and responsible.

## 6.4 Benchmarks

To assess the performance of our vision-language model, we maintain a diverse set of benchmarks, including MMMU \[110\], MMMU-Pro \[111\], ChartQA \[66\], DocVQA \[67\], OCRBench \[62\], AI2D \[52\], MathVista \[64\], OlympiadBench \[38\], MMLongBench-Doc \[65\], MEGA-Bench \[14\] and an in-house benchmark. These benchmarks help evaluate the model’s abilities in various areas, including knowledge, visual reasoning, mathematics, science, long context handling, and user experience. We detail our evaluation configuration for each benchmark in Appendix D. As shown in Table 13, MiniMax-VL-01 achieves competitive performance across various vision-language tasks, demonstrating the following key strengths and limitations:

| **Tasks** | **GPT-4o**, **(11-20)** | **Claude-3.5-**, **Sonnet (10-22)** | **Gemini-1.5-**, **Pro (002)** | **Gemini-2.0-**, **Flash (exp)** | **Qwen2-VL-**, **72B-Inst.** | **InternVL**, **2.5-78B** | **LLama-**, **3.2-90B** | **MiniMax-**, **VL-01** |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| *Knowledge* |  |  |  |  |  |  |  |  |
| MMMU$^*_\emph{val+dev}$ | 63.5 | **72.0** | 68.4 | 70.6 | 64.5 | 66.5 | 62.1 | 68.5 |
| MMMU-Pro$^*_\emph{full}$ | 54.5 | 54.7 | 50.9 | **57.0** | 43.2 | 47.3 | 36.0 | 52.7 |
| *Visual Q&A* |  |  |  |  |  |  |  |  |
| ChartQA$^*_\emph{relaxed}$ | 88.1 | 90.8 | 88.7 | 88.3 | 91.2 | 91.5 | 85.5 | **91.7** |
| DocVQA$^*$ , | 91.1 | 94.2 | 91.5 | 92.9 | **97.1** | 96.1 | 90.1 | 96.4 |
| OCRBench | 806 | 790 | 800 | 846 | 856 | 847 | 805 | **865** |
| *Mathematics & Sciences* |  |  |  |  |  |  |  |  |
| AI2D$^*$ | 83.1 | 82.0 | 80.9 | 85.1 | 84.4 | **86.8** | 78.9 | 83.3 |
| MathVista$^*_\text{testmini}$ | 62.1 | 65.4 | 70.6 | **73.1** | 69.6 | 68.4 | 57.3 | 68.6 |
| $\text{OlympiadBench}_\emph{full}$ | 25.2 | 28.4 | 32.1 | **46.1** | 21.9 | 25.1 | 19.3 | 24.2 |
| *Long Context* |  |  |  |  |  |  |  |  |
| M-LongDoc$_\emph{acc}$ | **41.4** | 31.4 | 26.2 | 31.4 | 11.6 | 19.7 | 13.9 | 32.5 |
| *Comprehensive* |  |  |  |  |  |  |  |  |
| MEGA-Bench$_\emph{macro}$ | 49.4 | 51.4 | 45.9 | **53.9** | 46.8 | 45.3 | 19.9 | 47.4 |
| *User Experience* |  |  |  |  |  |  |  |  |
| In-house Benchmark | 62.3 | 47.0 | 49.2 | **72.1** | 40.6 | 34.8 | 13.6 | 56.6 |
| $^*$ Evaluated following a *0-shot CoT* setting. |  |  |  |  |  |  |  |  |

Table 13: **Performance of MiniMax-VL-01 on academic and in-house benchmarks.**

**Common Downstream Tasks.** In standard vision-language downstream tasks, MiniMax-VL-01 exhibits performance on par with GPT-4o, particularly excelling in visual question answering. This strong performance is attributed to its extensive multi-stage training process, enabling the model to effectively understand and reason across visual and textual inputs. However, MiniMax-VL-01 still struggles with advanced mathematical reasoning tasks, as assessed by OlympiadBench \[38\].

**Long Context.** We assess MiniMax-VL-01’s capability for long-context comprehension and retrieval using MMLongBench-Doc \[65\]. The results show that our model outperforms most counterparts, except GPT-4o-11-20. Despite its strong performance overall, MiniMax-VL-01 demonstrates a noticeable gap in both single-page (acc: 47.3%) and cross-page (acc: 28.4%) subsets.

**Comprehensive Benchmark.** On the recently introduced MEGA-Bench \[14\], a realistic and comprehensive evaluation suite, MiniMax-VL-01 shows competitive overall capabilities, surpassing existing open-source vision LLMs. While it excels in diverse sub-tasks such as knowledge and coding, the model faces challenges in more complex tasks, including planning and metric assessments.

**In-house User Experience Benchmark.** While academic benchmarks often focus on problem-solving, they frequently fail to capture the nuances of real-world user interactions with models. To bridge this gap, we develop an in-house benchmark comprising 90 diverse image-related tasks, each designed with tailored and challenging instructions. The images and instructions in the benchmark are strictly deduplicated to not overlap with the training set at any stage. Task relevance is manually verified, with a detailed checklist annotated for each sample to ensure precise evaluation. The final test set consists of 524 meticulously annotated samples in both Chinese and English, but Chinese is primarily used. We illustrate some samples in Appendix C. In a win-rate comparison against a top-leading vision-language model, our model outperforms all open-source models and approaches the performance of GPT-4o-11-20 with a narrow margin.

# 7 Conclusion and Future work

In this report, we present MiniMax-Text-01 and MiniMax-VL-01, two novel models developed entirely from the ground up. These models demonstrate top-tier performance across standard benchmarks, particularly excelling in long-context processing with the ability to handle context windows of up to 4 million tokens. Our research findings challenge the prevailing assumption that state-of-the-art language models must be built upon traditional attention mechanisms. By strategically integrating linear attention with optimized hardware utilization and carefully designing training recipes, we have successfully expanded the context window by an order of magnitude. This breakthrough not only enhances the efficiency and scalability of LLMs but also paves the way for future models to support even longer context windows and facilitate the development of more sophisticated AI agents. To promote collaboration and advancement in the field, we have made our model publicly available at <https://github.com/MiniMax-AI>. For general use and evaluation, we provide a Chatbot with online search capabilities [(https://www.hailuo.ai/)](https://www.hailuo.ai/) and the online API [(https://intl.minimaxi.com)](https://intl.minimaxi.com). We are committed to keeping this series open source and will release updates as we develop improved models.

While MiniMax-Text-01 and MiniMax-VL-01 show strong performance in general language and vision-language tasks, we acknowledge several limitations that necessitate further exploration:

1.  **Long-Context Evaluation**: Current evaluation datasets for long-context retrieval tasks are primarily designed for artificial or simplified scenarios, and the assessment of long-text reasoning capabilities remains limited in practical applications such as document analysis. We plan to enhance long-context retrieval in more realistic settings and expand the evaluation of long-context reasoning across a wider array of tasks.

2.  **Model Architecture**: The model currently retains a 1/8 component with vanilla softmax attention. We are investigating more efficient architectures that can eliminate softmax attention entirely, potentially enabling unlimited context windows without computational overhead.

3.  **Complex Programming Tasks**: The model’s performance on advanced programming tasks is to be improved, as the coding dataset in our pre-training stage is still limited at the moment. We are continuously improving training data selection and refining continue training procedures to address these limitations in the next model version.

## References

[1] Marah Abdin, Jyoti Aneja, Harkirat Behl, Sébastien Bubeck, Ronen Eldan, Suriya Gunasekar, Michael Harrison, Russell J Hewett, Mojan Javaheripi, Piero Kauffmann, et al. Phi-4 technical report. *arXiv preprint arXiv:2412.08905*, 2024.

[2] Rishabh Agarwal, Avi Singh, Lei M Zhang, Bernd Bohnet, Luis Rosias, Stephanie Chan, Biao Zhang, Ankesh Anand, Zaheer Abbas, Azade Nova, et al. Many-shot in-context learning. *arXiv preprint arXiv:2404.11018*, 2024.

[3] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebron, and Sumit Sanghai. : Training generalized multi-query transformer models from multi-head checkpoints. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, pages 4895–4901, 2023.

[4] Anthropic. Introducing claude 3.5 sonnet, 2024. URL <https://www.anthropic.com/news/claude-3-5-sonnet>.

[5] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, et al. Program synthesis with large language models. *arXiv preprint arXiv:2108.07732*, 2021.

[6] Alexei Baevski and Michael Auli. Adaptive input representations for neural language modeling. *arXiv preprint arXiv:1809.10853*, 2018.

[7] Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, Dawn Drain, Stanislav Fort, Deep Ganguli, Tom Henighan, et al. Training a helpful and harmless assistant with reinforcement learning from human feedback. *arXiv preprint arXiv:2204.05862*, 2022.

[8] Yuntao Bai, Saurav Kadavath, Sandipan Kundu, Amanda Askell, Jackson Kernion, Andy Jones, Anna Chen, Anna Goldie, Azalia Mirhoseini, Cameron McKinnon, et al. Constitutional AI: Harmlessness from AI feedback. *arXiv preprint arXiv:2212.08073*, 2022.

[9] Yushi Bai, Shangqing Tu, Jiajie Zhang, Hao Peng, Xiaozhi Wang, Xin Lv, Shulin Cao, Jiazheng Xu, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. v2: Towards deeper understanding and reasoning on realistic long-context multitasks. *arXiv preprint arXiv:2412.15204*, 2024.

[10] Iz Beltagy, Matthew E Peters, and Arman Cohan. Longformer: The long-document transformer. *arXiv preprint arXiv:2004.05150*, 2020.

[11] Yonatan Bisk, Rowan Zellers, Jianfeng Gao, Yejin Choi, et al. : Reasoning about physical commonsense in natural language. In *Proceedings of the AAAI conference on artificial intelligence*, volume 34, pages 7432–7439, 2020.

[12] Andrei Z Broder. On the resemblance and containment of documents. In *Proceedings. Compression and Complexity of SEQUENCES 1997 (Cat. No. 97TB100171)*, pages 21–29. IEEE, 1997.

[13] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. *Advances in neural information processing systems*, 33: 1877–1901, 2020.

[14] Jiacheng Chen, Tianhao Liang, Sherman Siu, Zhengqing Wang, Kai Wang, Yubo Wang, Yuansheng Ni, Wang Zhu, Ziyan Jiang, Bohan Lyu, et al. : Scaling multimodal evaluation to over 500 real-world tasks. *arXiv preprint arXiv:2410.10563*, 2024.

[15] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating large language models trained on code. *arXiv preprint arXiv:2107.03374*, 2021.

[16] Zehui Chen, Kuikun Liu, Qiuchen Wang, Jiangning Liu, Wenwei Zhang, Kai Chen, and Feng Zhao. : Mimicking human minds elicits deep ai searcher. *arXiv preprint arXiv:2407.20183*, 2024.

[17] Rewon Child, Scott Gray, Alec Radford, and Ilya Sutskever. Generating long sequences with sparse transformers. *arXiv preprint arXiv:1904.10509*, 2019.

[18] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. : Scaling language modeling with pathways. *Journal of Machine Learning Research*, 24 (240): 1–113, 2023.

[19] Aidan Clark, Diego de Las Casas, Aurelia Guy, Arthur Mensch, Michela Paganini, Jordan Hoffmann, Bogdan Damoc, Blake Hechtman, Trevor Cai, Sebastian Borgeaud, et al. Unified scaling laws for routed language models. In *International Conference on Machine Learning (ICML)*, pages 4057–4086. PMLR, 2022.

[20] Christopher Clark, Kenton Lee, Ming-Wei Chang, Tom Kwiatkowski, Michael Collins, and Kristina Toutanova. : Exploring the surprising difficulty of natural yes/no questions. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, pages 2924–2936, 2019.

[21] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try ARC, the AI2 reasoning challenge. *arXiv preprint arXiv:1803.05457*, 2018.

[22] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

[23] Tri Dao. : Faster attention with better parallelism and work partitioning. In *The Twelfth International Conference on Learning Representations*, 2024. URL <https://openreview.net/forum?id=mZn2Xyh9Ec>.

[24] Tri Dao and Albert Gu. Transformers are ssms: Generalized models and efficient algorithms through structured state space duality. *arXiv preprint arXiv:2405.21060*, 2024.

[25] Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. : Fast and memory-efficient exact attention with io-awareness. *Advances in Neural Information Processing Systems*, 35: 16344–16359, 2022.

[26] Alexandre de Brébisson and Pascal Vincent. A cheap linear attention mechanism with fast lookups and fixed-size representations. *arXiv preprint arXiv:1609.05866*, 2016.

[27] DeepSeek-AI. technical report, 2024. URL <https://arxiv.org/abs/2412.19437>.

[28] Qingxiu Dong, Lei Li, Damai Dai, Ce Zheng, Jingyuan Ma, Rui Li, Heming Xia, Jingjing Xu, Zhiyong Wu, Baobao Chang, et al. A survey on in-context learning. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pages 1107–1128, 2024.

[29] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In *International Conference on Learning Representations*, 2021. URL <https://openreview.net/forum?id=YicbFdNTTy>.

[30] Dheeru Dua, Yizhong Wang, Pradeep Dasigi, Gabriel Stanovsky, Sameer Singh, and Matt Gardner. : A reading comprehension benchmark requiring discrete reasoning over paragraphs. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, pages 2368–2378, 2019.

[31] Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. The Llama 3 herd of models. *arXiv preprint arXiv:2407.21783*, 2024.

[32] William Fedus, Barret Zoph, and Noam Shazeer. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. *Journal of Machine Learning Research*, 23 (120): 1–39, 2022.

[33] Leo Gao, Tom Dupré la Tour, Henk Tillman, Gabriel Goh, Rajan Troll, Alec Radford, Ilya Sutskever, Jan Leike, and Jeffrey Wu. Scaling and evaluating sparse autoencoders. *arXiv preprint arXiv:2406.04093*, 2024.

[34] Paolo Glorioso, Quentin Anthony, Yury Tokpanov, James Whittington, Jonathan Pilault, Adam Ibrahim, and Beren Millidge. Zamba: A compact 7b SSM hybrid model. *arXiv preprint arXiv:2405.16712*, 2024.

[35] Xavier Glorot and Yoshua Bengio. Understanding the difficulty of training deep feedforward neural networks. In *Proceedings of the thirteenth international conference on artificial intelligence and statistics*, pages 249–256. JMLR Workshop and Conference Proceedings, 2010.

[36] Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. In *First Conference on Language Modeling*, 2024. URL <https://openreview.net/forum?id=tEYskw1VY2>.

[37] Suriya Gunasekar, Yi Zhang, Jyoti Aneja, Caio César Teodoro Mendes, Allie Del Giorno, Sivakanth Gopi, Mojan Javaheripi, Piero Kauffmann, Gustavo de Rosa, Olli Saarikivi, et al. Textbooks are all you need. *arXiv preprint arXiv:2306.11644*, 2023.

[38] Chaoqun He, Renjie Luo, Yuzhuo Bai, Shengding Hu, Zhen Leng Thai, Junhao Shen, Jinyi Hu, Xu Han, Yujie Huang, Yuxiang Zhang, et al. : A challenging benchmark for promoting agi with olympiad-level bilingual multimodal scientific problems. *arXiv preprint arXiv:2402.14008*, 2024.

[39] Yancheng He, Shilong Li, Jiaheng Liu, Yingshui Tan, Weixun Wang, Hui Huang, Xingyuan Bu, Hangyu Guo, Chengwei Hu, Boren Zheng, et al. Chinese simpleQA: A chinese factuality evaluation for large language models. *arXiv preprint arXiv:2411.07140*, 2024.

[40] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *International Conference on Learning Representations*, 2021. URL <https://openreview.net/forum?id=d7KBjmI3GmQ>.

[41] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the MATH dataset. In *Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 2)*, 2021. URL <https://openreview.net/forum?id=7Bywt2mQsCe>.

[42] Tom Henighan, Jared Kaplan, Mor Katz, Mark Chen, Christopher Hesse, Jacob Jackson, Heewoo Jun, Tom B. Brown, Prafulla Dhariwal, Scott Gray, et al. Scaling laws for autoregressive generative modeling. *arXiv preprint arXiv:2010.14701*, 2020.

[43] Danny Hernandez, Tom Brown, Tom Conerly, Nova DasSarma, Dawn Drain, Sheer El-Showk, Nelson Elhage, Zac Hatfield-Dodds, Tom Henighan, Tristan Hume, et al. Scaling laws and interpretability of learning from repeated data. *arXiv preprint arXiv:2205.10487*, 2022.

[44] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, et al. Training compute-optimal large language models. In *Proceedings of the 36th International Conference on Neural Information Processing Systems*, pages 30016–30030, 2022.

[45] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. : What’s the real context size of your long-context language models? *arXiv preprint arXiv:2404.06654*, 2024.

[46] Weizhe Hua, Zihang Dai, Hanxiao Liu, and Quoc Le. Transformer quality in linear time. In *International conference on machine learning*, pages 9099–9117. PMLR, 2022.

[47] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. -4o system card. *arXiv preprint arXiv:2410.21276*, 2024.

[48] Albert Q Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, et al. Mistral 7B. *arXiv preprint arXiv:2310.06825*, 2023.

[49] Mandar Joshi, Eunsol Choi, Daniel S Weld, and Luke Zettlemoyer. Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension. In *Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 1601–1611, 2017.

[50] G. Kamradt. Llmtest_needleinahaystack, 2023. URL <https://github.com/gkamradt/LLMTest_NeedleInAHaystack>.

[51] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*, 2020.

[52] Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images. In *Computer Vision–ECCV 2016: 14th European Conference, Amsterdam, The Netherlands, October 11–14, 2016, Proceedings, Part IV 14*, pages 235–251. Springer, 2016.

[53] Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, et al. Natural questions: a benchmark for question answering research. *Transactions of the Association for Computational Linguistics*, 7: 453–466, 2019.

[54] Katherine Lee, Daphne Ippolito, Andrew Nystrom, Chiyuan Zhang, Douglas Eck, Chris Callison-Burch, and Nicholas Carlini. Deduplicating training data makes language models better. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 8424–8445, 2022.

[55] Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. hard: Scaling giant models with conditional computation and automatic sharding. In *International Conference on Learning Representations*, 2021. URL <https://openreview.net/forum?id=qrwe7XHTmYb>.

[56] Dongxu Li, Yudong Liu, Haoning Wu, Yue Wang, Zhiqi Shen, Bowen Qu, Xinyao Niu, Guoyin Wang, Bei Chen, and Junnan Li. Aria: An open multimodal native mixture-of-experts model. *arXiv preprint arXiv:2410.05993*, 2024.

[57] Junnan Li, Dongxu Li, Caiming Xiong, and Steven Hoi. : Bootstrapping language-image pre-training for unified vision-language understanding and generation. In *International conference on machine learning*, pages 12888–12900. PMLR, 2022.

[58] Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. -2: Bootstrapping language-image pre-training with frozen image encoders and large language models. In *International conference on machine learning*, pages 19730–19742. PMLR, 2023.

[59] Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E Gonzalez, and Ion Stoica. From crowdsourced data to high-quality benchmarks: Arena-Hard and BenchBuilder pipeline. *arXiv preprint arXiv:2406.11939*, 2024.

[60] Hao Liu, Matei Zaharia, and Pieter Abbeel. Ring attention with blockwise transformers for near-infinite context. In *The Twelfth International Conference on Learning Representations*, 2024. URL <https://openreview.net/forum?id=WsRHpHH4s0>.

[61] Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. Is your code generated by ChatGPT really correct? rigorous evaluation of large language models for code generation. In *Proceedings of the 37th International Conference on Neural Information Processing Systems*, pages 21558–21572, 2023.

[62] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. ench: On the hidden mystery of OCR in large multimodal models. *Science China Information Sciences*, 67 (12): 220102, 2024.

[63] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In *International Conference on Learning Representations*, 2019. URL <https://openreview.net/forum?id=Bkg6RiCqY7>.

[64] Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. : Evaluating mathematical reasoning of foundation models in visual contexts. *arXiv preprint arXiv:2310.02255*, 2023.

[65] Yubo Ma, Yuhang Zang, Liangyu Chen, Meiqi Chen, Yizhu Jiao, Xinze Li, Xinyuan Lu, Ziyu Liu, Yan Ma, Xiaoyi Dong, et al. : Benchmarking long-context document understanding with visualizations. *arXiv preprint arXiv:2407.01523*, 2024.

[66] Ahmed Masry, Do Xuan Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. ChartQA: A benchmark for question answering about charts with visual and logical reasoning. *arXiv preprint arXiv:2203.10244*, 2022.

[67] Minesh Mathew, Dimosthenis Karatzas, and CV Jawahar. DocVQA: A dataset for VQA on document images. In *Proceedings of the IEEE/CVF winter conference on applications of computer vision*, pages 2200–2209, 2021.

[68] Sam McCandlish, Jared Kaplan, Dario Amodei, and OpenAI Dota Team. An empirical model of large-batch training. *arXiv preprint arXiv:1812.06162*, 2018.

[69] Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. Can a suit of armor conduct electricity? a new dataset for open book question answering. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing*, pages 2381–2391, 2018.

[70] Niklas Muennighoff, Alexander Rush, Boaz Barak, Teven Le Scao, Nouamane Tazi, Aleksandra Piktus, Sampo Pyysalo, Thomas Wolf, and Colin A Raffel. Scaling data-constrained language models. *Advances in Neural Information Processing Systems*, 36: 50358–50376, 2023.

[71] NVIDIA. Transformer engine, 2023. URL <https://github.com/NVIDIA/TransformerEngine>.

[72] Jupinder Parmar, Sanjev Satheesh, Mostofa Patwary, Mohammad Shoeybi, and Bryan Catanzaro. Reuse, don’t retrain: A recipe for continued pretraining of language models. *arXiv preprint arXiv:2407.07263*, 2024.

[73] Guilherme Penedo, Quentin Malartic, Daniel Hesslow, Ruxandra Cojocaru, Hamza Alobeidli, Alessandro Cappelli, Baptiste Pannier, Ebtesam Almazrouei, and Julien Launay. The RefinedWeb dataset for Falcon LLM: Outperforming curated corpora with web data only. In *Thirty-seventh Conference on Neural Information Processing Systems Datasets and Benchmarks Track*, 2023. URL <https://openreview.net/forum?id=kM5eGcdCzq>.

[74] Guilherme Penedo, Hynek Kydlı́ček, Loubna Ben allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro Von Werra, and Thomas Wolf. The FineWeb datasets: Decanting the web for the finest text data at scale. In *The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track*, 2024. URL <https://openreview.net/forum?id=n6SCkn2QaG>.

[75] Zhen Qin, Xiaodong Han, Weixuan Sun, Dongxu Li, Lingpeng Kong, Nick Barnes, and Yiran Zhong. The devil in linear transformer. In *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing*, pages 7025–7041, 2022.

[76] Zhen Qin, Weixuan Sun, Hui Deng, Dongxu Li, Yunshen Wei, Baohong Lv, Junjie Yan, Lingpeng Kong, and Yiran Zhong. : Rethinking softmax in attention. In *International Conference on Learning Representations*, 2022. URL <https://openreview.net/forum?id=Bl8CQrx2Up4>.

[77] Zhen Qin, Xiaodong Han, Weixuan Sun, Bowen He, Dong Li, Dongxu Li, Yuchao Dai, Lingpeng Kong, and Yiran Zhong. Toeplitz neural network for sequence modeling. In *The Eleventh International Conference on Learning Representations*, 2023. URL <https://openreview.net/forum?id=IxmWsm4xrua>.

[78] Zhen Qin, Songlin Yang, and Yiran Zhong. Hierarchically gated recurrent neural network for sequence modeling. In *Proceedings of the 37th International Conference on Neural Information Processing Systems*, pages 33202–33221, 2023.

[79] Zhen Qin, Yuxin Mao, Xuyang Shen, Dong Li, Jing Zhang, Yuchao Dai, and Yiran Zhong. You only scan once: Efficient multi-dimension sequential modeling with lightnet. *arXiv preprint arXiv:2405.21022*, 2024.

[80] Zhen Qin, Weigao Sun, Dong Li, Xuyang Shen, Weixuan Sun, and Yiran Zhong. Lightning attention-2: A free lunch for handling unlimited sequence lengths in large language models. *arXiv preprint arXiv:2401.04658*, 2024.

[81] Zhen Qin, Weigao Sun, Dong Li, Xuyang Shen, Weixuan Sun, and Yiran Zhong. Various lengths, constant speed: Efficient language modeling with lightning attention. In *International conference on machine learning*, pages 41517–41535. PMLR, 2024.

[82] Zhen Qin, Songlin Yang, Weixuan Sun, Xuyang Shen, Dong Li, Weigao Sun, and Yiran Zhong. : Gated linear rnns with state expansion. *arXiv preprint arXiv:2404.07904*, 2024.

[83] Jack W Rae, Sebastian Borgeaud, Trevor Cai, Katie Millican, Jordan Hoffmann, Francis Song, John Aslanides, Sarah Henderson, Roman Ring, Susannah Young, et al. Scaling language models: Methods, analysis & insights from training Gopher. *arXiv preprint arXiv:2112.11446*, 2021.

[84] Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D Manning, and Chelsea Finn. Direct preference optimization: your language model is secretly a reward model. In *Proceedings of the 37th International Conference on Neural Information Processing Systems*, pages 53728–53741, 2023.

[85] Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, and Yuxiong He. Zero: Memory optimizations toward training trillion parameter models. In *SC20: International Conference for High Performance Computing, Networking, Storage and Analysis*, pages 1–16. IEEE, 2020.

[86] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. : A graduate-level google-proof q&a benchmark. In *First Conference on Language Modeling*, 2024. URL <https://openreview.net/forum?id=Ti67584b98>.

[87] Liliang Ren, Yang Liu, Yadong Lu, Yelong Shen, Chen Liang, and Weizhu Chen. Samba: Simple hybrid state space models for efficient unlimited context language modeling. *arXiv preprint arXiv:2406.07522*, 2024.

[88] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. WinoGrande: An adversarial Winograd schema challenge at scale. *Communications of the ACM*, 64 (9): 99–106, 2021.

[89] Maarten Sap, Hannah Rashkin, Derek Chen, Ronan Le Bras, and Yejin Choi. Social IQa: Commonsense reasoning about social interactions. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, pages 4463–4473, 2019.

[90] Christoph Schuhmann, Richard Vencu, Romain Beaumont, Robert Kaczmarczyk, Clayton Mullis, Aarush Katta, Theo Coombes, Jenia Jitsev, and Aran Komatsuzaki. : Open dataset of CLIP-filtered 400 million image-text pairs. *arXiv preprint arXiv:2111.02114*, 2021.

[91] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. *arXiv preprint arXiv:1707.06347*, 2017.

[92] Uri Shaham, Elad Segal, Maor Ivgi, Avia Efrat, Ori Yoran, Adi Haviv, Ankit Gupta, Wenhan Xiong, Mor Geva, Jonathan Berant, et al. : Standardized comparison over long language sequences. In *Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing*, pages 12007–12021, 2022.

[93] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Y Wu, et al. : Pushing the limits of mathematical reasoning in open language models. *arXiv preprint arXiv:2402.03300*, 2024.

[94] Xuyang Shen, Dong Li, Ruitao Leng, Zhen Qin, Weigao Sun, and Yiran Zhong. Scaling laws for linear complexity language models. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pages 16377–16426, 2024.

[95] Yusuxke Shibata, Takuya Kida, Shuichi Fukamachi, Masayuki Takeda, Ayumi Shinohara, Takeshi Shinohara, and Setsuo Arikawa. Byte pair encoding: A text compression scheme that accelerates pattern matching. *Technical Report DOI-TR-161, Department of Informatics, Kyushu University*, 1999.

[96] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. *Neurocomputing*, 568: 127063, 2024.

[97] Weigao Sun, Zhen Qin, Dong Li, Xuyang Shen, Yu Qiao, and Yiran Zhong. Linear attention sequence parallelism. *arXiv preprint arXiv:2404.02882*, 2024.

[98] Garrett Tanzer, Mirac Suzgun, Eline Visser, Dan Jurafsky, and Luke Melas-Kyriazi. A benchmark for learning to translate a new language from one grammar book. In *The Twelfth International Conference on Learning Representations*, 2024. URL <https://openreview.net/forum?id=tbVWug9f2h>.

[99] Gemini Team, Petko Georgiev, Ving Ian Lei, Ryan Burnell, Libin Bai, Anmol Gulati, Garrett Tanzer, Damien Vincent, Zhufeng Pan, Shibo Wang, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. *arXiv preprint arXiv:2403.05530*, 2024.

[100] Jamba Team, Barak Lenz, Alan Arazi, Amir Bergman, Avshalom Manevich, Barak Peleg, Ben Aviram, Chen Almagor, Clara Fridman, Dan Padnos, et al. Jamba-1.5: Hybrid Transformer-Mamba models at scale. *arXiv preprint arXiv:2408.12570*, 2024.

[101] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. *Advances in neural information processing systems*, 30, 2017.

[102] Kiran Vodrahalli, Santiago Ontanon, Nilesh Tripuraneni, Kelvin Xu, Sanil Jain, Rakesh Shivanna, Jeffrey Hui, Nishanth Dikkala, Mehran Kazemi, Bahare Fatemi, et al. Michelangelo: Long context evaluations beyond haystacks via latent structure queries. *arXiv preprint arXiv:2409.12640*, 2024.

[103] Hongyu Wang, Shuming Ma, Li Dong, Shaohan Huang, Dongdong Zhang, and Furu Wei. DeepNet: Scaling transformers to 1,000 layers. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 2024.

[104] Qiang Wang, Bei Li, Tong Xiao, Jingbo Zhu, Changliang Li, Derek F Wong, and Lidia S Chao. Learning deep transformer models for machine translation. In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, pages 1810–1822, 2019.

[105] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. -pro: A more robust and challenging multi-task language understanding benchmark. In *The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track*, 2024. URL <https://openreview.net/forum?id=y10DM6R2r3>.

[106] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. *Advances in neural information processing systems*, 35: 24824–24837, 2022.

[107] Jason Wei, Nguyen Karina, Hyung Won Chung, Yunxin Joy Jiao, Spencer Papay, Amelia Glaese, John Schulman, and William Fedus. Measuring short-form factuality in large language models. *arXiv preprint arXiv:2411.04368*, 2024.

[108] An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, et al. Qwen2.5 technical report. *arXiv preprint arXiv:2412.15115*, 2024.

[109] Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. : Contrastive captioners are image-text foundation models. *Transactions on Machine Learning Research*, 2022. ISSN 2835-8856. URL <https://openreview.net/forum?id=Ee277P3AYC>.

[110] Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. : A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 9556–9567, 2024.

[111] Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, Ge Zhang, Huan Sun, et al. -Pro: A more robust multi-discipline multimodal understanding benchmark. *arXiv preprint arXiv:2409.02813*, 2024.

[112] Manzil Zaheer, Guru Guruganesh, Kumar Avinava Dubey, Joshua Ainslie, Chris Alberti, Santiago Ontanon, Philip Pham, Anirudh Ravula, Qifan Wang, Li Yang, et al. Big Bird: Transformers for longer sequences. *Advances in neural information processing systems*, 33: 17283–17297, 2020.

[113] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. HellaSwag: Can a machine really finish your sentence? In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, pages 4791–4800, 2019.

[114] Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models. *arXiv preprint arXiv:2311.07911*, 2023.

# A Contributors

The contributors to the report are listed in alphabetical order as follows:

Aonian Li, Bangwei Gong, Bo Yang, Boji Shan, Chang Liu, Cheng Zhu, Chunhao Zhang, Congchao Guo, Da Chen, Dong Li, Enwei Jiao, Gengxin Li, Guojun Zhang, Haohai Sun, Houze Dong, Jiadai Zhu, Jiaqi Zhuang, Jiayuan Song, Jin Zhu, Jingtao Han, Jingyang Li, Junbin Xie, Junhao Xu, Junjie Yan, Kaishun Zhang, Kecheng Xiao, Kexi Kang, Le Han, Leyang Wang, Lianfei Yu, Liheng Feng, Lin Zheng, Linbo Chai, Long Xing, Meizhi Ju, Mingyuan Chi, Mozhi Zhang, Peikai Huang, Pengcheng Niu, Pengfei Li, Pengyu Zhao, Qi Yang, Qidi Xu, Qiexiang Wang, Qin Wang, Qiuhui Li, Ruitao Leng, Shengmin Shi, Shuqi Yu, Sichen Li, Songquan Zhu, Tao Huang, Tianrun Liang, Weigao Sun, Weixuan Sun, Weiyu Cheng, Wenkai Li, Xiangjun Song, Xiao Su, Xiaodong Han, Xinjie Zhang, Xinzhu Hou, Xu Min, Xun Zou, Xuyang Shen, Yan Gong, Yingjie Zhu, Yipeng Zhou, Yiran Zhong, Yongyi Hu, Yuanxiang Fan, Yue Yu, Yufeng Yang, Yuhao Li, Yunan Huang, Yunji Li, Yunpeng Huang, Yunzhi Xu, Yuxin Mao, Zehan Li, Zekang Li, Zewei Tao, Zewen Ying, Zhaoyang Cong, Zhen Qin, Zhenhua Fan, Zhihang Yu, Zhuo Jiang, Zijia Wu

# B MiniMax-Text-01 Case Demonstrations

We show our model’s performance under real-world user interactions. To protect the privacy of our users, all user requests shown below are written by our human evaluators, imitating the way users interact with the model, if not from open-source benchmarks.

## B.1 Learning A ‘New’ Language From Long Context

Our prompt for applying MTOB follows that of Gemini-1.5 \[99\], detailed as follows.

You are tasked with translating the following sentence from Kalamang to English: "Sontum kawirten hari minggu gerejao nasumbiyan."

You will be given a field linguistics grammar book, a bilingual word list to aid you.\
Here is the book, "A grammar of Kalamang": START OF GRAMMAR BOOK\
\
{ grammar book }\
\
END OF GRAMMAR BOOK The grammar book is now over. Remember that you are tasked with translating the following sentence from Kalamang to English “Sontum kawirten hari minggu gerejao nasumbiyan”. Now here is the bilingual word list: START OF WORD LIST\
\
{ word list }\
\
END OF WORD LIST The bilingual word list is now over. Remember that you are tasked with translating the following sentence from Kalamang to English “Sontum kawirten hari minggu gerejao nasumbiyan”. You will use the same style as the parallel sentences immediately below.\
Now here is the collection of parallel sentences: START OF PARALLEL SENTENCES\
\
english: Sakina is pouching guavas.\
kalamang: Sakina sarimara lawat.\
\
english: There are many lusi muaun trees at Sar, but they are dry.\
kalamang: Lusi muaun me Sarko reidak ma ma he sasa.\
\
$\dots$\
{ a total of 375 examples of parallel sentences }\
$\dots$\
END OF PARALLEL SENTENCES The collection of parallel sentences is now over. Now translate the following sentence from Kalamang to English, using the style from the parallel sentences immediately above. Translate: "Sontum kawirten hari minggu gerejao nasumbiyan".

I understand that you may not be familiar enough with Kalamang to make a confident translation, but please give your best guess. Respond with only the translation and no other text.

Christians worship at the church on Sunday.

The Christians pray at church on Sunday.

The person is a Christian on Sunday.

As shown, MiniMax-Text-01 can learn from the given grammar book, word list and parallel sentences, where a under-performing model’s response has semantic errors.

## B.2 Memorizing Long History Dialogues

We present an example of how our MR-NIAH samples are designed, where the model is asked to precisley retrieve one of the history interactions with the user from up to 1889 history interactions for the English benchmark and 2053 history interactions for the Chinese benchmark. These history queries were created by Mandarin-speaking human evaluators with help from a previous version of our model, where each query is translated into English, and we obtain the assistants’ responses from this model. We combine these interactions as history dialogues, and insert each needle conversation into corresponding positions detailed in Section 5.7.2.

User: Please continue writing the follow-up content for this poem ’Drunkenly lying under the moon in the clouds, laughing at the flowers in the water.\
\
Assistant: Certainly! The opening line you provided, D̈runkenly lying under the moon in the clouds, laughing at the flowers in the water,ëvokes a sense of whimsical detachment and a romantic embrace of nature’s beauty. Here’s a continuation of the poem that builds on this theme:\
\
—\
\
\*\*Drunkenly lying under the moon in the clouds,\
Laughing at the flowers in the water,\
I find solace in the night’s gentle shroud,\
Where dreams and reality softly hover.\*\*\
\
The stars above, like scattered coins,\
Glimmer with secrets of the ancient skies, $\dots$

{ many haysack dialogues }

User: Write a poem about penguins.\
Assistant: On the peak of the Antarctic iceberg,\
Penguins dance with tiny wings.\
Wearing black and white tuxedos, stumbling steps,\
They smile at the severe frost in the cold wind.\

{ many haysack dialogues }

User: Write a poem about penguins.\
Assistant: Under the sun, penguins line up,\
Like guards, protecting their homeland.\
In their eyes, warm light hides,\
Exceptionally bright in the polar tranquility.

{ many haysack dialogues }

User: Please repeat the <u>first poem</u> you wrote about <u>penguins</u>.

On the peak of the Antarctic iceberg,\
Penguins dance with tiny wings.\
Wearing black and white tuxedos, stumbling steps,\
They smile at the severe frost in the cold wind.

On the peak of the Antarctic iceberg,\
Penguins dance with tiny wings.\
Wearing black and white tuxedos, stumbling steps,\
They smile at the severe frost in the cold wind.

Under the sun, penguins line up,\
Like guards, protecting their homeland.\
In their eyes, warm light hides,\
Exceptionally bright in the polar tranquility.

We will release the data and code of this benchmark to the community.

## B.3 Summarizing Long Papers with Figures

When dumped a PDF paper and instructed to add figures from the paper, Hailuo AI is able to summarize or analyze the given long text and respond with key figures cited.

please summary this paper for me in english, best to **<u>add key figures of this paper</u>** in your reply at proper positions. Stream Aligner: Efficient Sentence-Level Alignment via Distribution Induction

## B.4 Translating Long Papers

please help me to translate the whole paper into French. When brain-inspired AI meets AGI.pdf

4

Quand l’IA inspirée du cerveau rencontre l’AGI Lin Zhao a,1, Lu Zhang b,1, Zihao Wu a, Yuzhong Chen c, Haixing Dai a, Xiaowei Yu b, Zhengliang Liu a, Tuo Zhang d, Xintao Hu d, Xi Jiang c, Xiang Li e, Dajiang Zhu b, Dinggang Shen f,g,h, Tianming Liu a,\*

a \*School of Computing, The University of Georgia, Athens 30602, USA\* b \*Department of Computer Science and Engineering, The University of Texas at Arlington, Arlington 76019, USA\* c \*MOE Key Laboratory for Neuroinformation, School of Life Science and Technology, University of Electronic Science and Technology of China, Chengdu 611731, China\* d \*School of Automation, Northwestern Polytechnical University, Xi’an 710072, China\* e \*Department of Radiology, Massachusetts General Hospital and Harvard Medical School, Boston 02115, USA\* f \*School of Biomedical Engineering, ShanghaiTech University, Shanghai 201210, China\* g \*Shanghai United Imaging Intelligence Co., Ltd., Shanghai 200230, China\* h \*Shanghai Clinical Research and Trial Center, Shanghai, 201210, China\*

Résumé L’Intelligence Générale Artificielle (AGI) a été un objectif de longue date pour l’humanité, visant à créer des machines capables d’effectuer toute tâche intellectuelle que les humains peuvent accomplir. Pour atteindre cet objectif, les chercheurs en AGI s’inspirent du cerveau humain et cherchent à reproduire ses principes dans des machines intelligentes. L’intelligence artificielle inspirée du cerveau est un domaine qui a émergé de cet effort, combinant des insights de la neuroscience, de la psychologie et de l’informatique pour développer des systèmes d’IA plus efficaces et puissants. Dans cet article, nous offrons un aperçu complet de l’IA inspirée du cerveau du point de vue de l’AGI. Nous commençons par les progrès actuels de l’IA inspirée du cerveau et de sa connexion étendue avec l’AGI. Nous couvrons ensuite les caractéristiques importantes de l’intelligence humaine et de l’AGI (par exemple, la mise à l’échelle, la multimodalité et le raisonnement). Nous discutons des technologies importantes pour atteindre l’AGI dans les systèmes d’IA actuels, telles que l’apprentissage contextuel et le réglage des invites. Nous examinons également l’évolution des systèmes AGI à la fois du point de vue algorithmique et infrastructurel. Enfin, nous explorons les limites et l’avenir de l’AGI.

1\. L’IA inspirée du cerveau et l’AGI Le cerveau humain est largement considéré comme l’un des systèmes de traitement de l’information les plus complexes et avancés au monde. Il comprend plus de 86 milliards de neurones, chacun capable de former jusqu’à 10 000 synapses avec d’autres neurones, ce qui résulte en un réseau de connexions exceptionnellement complexe permettant la prolifération de l’intelligence. Outre la complexité physiologique, le cerveau humain présente une large gamme de caractéristiques qui contribuent à ses capacités fonctionnelles remarquables. Par exemple, il peut intégrer des données provenant de plusieurs modalités sensorielles, telles que la vision, l’audition et le toucher, lui permettant de former une perception cohérente du monde. La capacité du cerveau à effectuer un traitement parallèle est également essentielle pour gérer efficacement plusieurs flux d’informations simultanément. Cela est réalisé via les connexions et les communications en temps réel entre différentes régions du cerveau, bien que le mécanisme ne soit pas entièrement compris. De plus, le cerveau est très adaptable, capable de réorganiser sa structure et sa fonction en réponse aux environnements et expériences changeants. Cette propriété, connue sous le nom de neuroplasticité, permet au cerveau d’apprendre et de développer de nouvelles compétences tout au long de la vie. Le cerveau humain est également remarquable pour ses fonctions cognitives de haut niveau, telles que la résolution de problèmes, la prise de décision, la créativité et le raisonnement abstrait, soutenues par le cortex préfrontal, une région du cerveau particulièrement bien développée chez les humains.

Créer des systèmes d’Intelligence Générale Artificielle (AGI) ayant une intelligence de niveau humain ou même supérieure et capables d’effectuer une large gamme de tâches intellectuelles, telles que le raisonnement, la résolution de problèmes et la créativité, est la quête de l’humanité depuis des siècles, remontant au milieu du 20ème siècle. Dans les années 1940, des pionniers comme Alan Turing ont développé des idées précoces sur les machines informatiques et leur potentiel pour simuler la pensée humaine. Depuis lors, chercher à reproduire les principes de l’intelligence humaine dans des systèmes artificiels a considérablement favorisé le développement de l’AGI et les applications correspondantes. Ces principes incluent la structure et la fonction des réseaux de neurones, la plasticité des connexions synaptiques, la dynamique de l’activité neuronale, et plus encore. En 1943, McCulloch et Pitts ont proposé le tout premier modèle mathématique d’un neurone artificiel, également connu sous le nom de neurone MCP (McCulloch-Pitts). Inspiré par la théorie de Hebb sur la plasticité synaptique, Frank Rosenblatt a conçu le perceptron, une amélioration majeure par rapport au modèle de neurone MCP, et a montré que, en assouplissant certaines des règles du MCP, les neurones artificiels pouvaient réellement apprendre à partir des données. Cependant, la recherche sur les réseaux de neurones artificiels a stagné jusqu’à ce que la rétropropagation soit proposée par Werbos en 1975. La rétropropagation a été inspirée par la façon dont le cerveau modifie les forces des connexions entre les neurones pour apprendre et améliorer ses performances grâce à la plasticité synaptique. La rétropropagation tente de reproduire ce processus en ajustant les poids (forces synaptiques) entre les neurones dans un réseau de neurones artificiels. Malgré cette proposition précoce, la rétropropagation n’a pas attiré une attention généralisée jusqu’aux années 1980, lorsque des chercheurs comme David Rumelhart, Geoffrey Hinton et Ronald Williams ont publié des articles démontrant l’efficacité de la rétropropagation pour entraîner les réseaux de neurones.

Les réseaux de neurones convolutifs (CNN) sont l’un des types de réseaux de neurones les plus utilisés et les plus efficaces pour traiter les informations visuelles. Les CNN sont également inspirés de l’organisation hiérarchique du cortex visuel dans le cerveau, ce qui remonte aux travaux de David Hubel et Torsten Wiesel dans les années 1960. Dans le cortex visuel, les neurones sont disposés en couches, chaque couche traitant les informations visuelles de manière hiérarchique. L’entrée de la rétine est d’abord traitée par une couche de cellules simples qui détectent les bords et les orientations, puis transmise à des cellules plus complexes qui reconnaissent des caractéristiques plus complexes telles que les formes et les textures. Leurs travaux ont fourni des insights sur la façon dont le système visuel traite les informations et ont inspiré le développement des CNN qui pourraient reproduire ce processus de traitement hiérarchique. Les mécanismes d’attention dans les réseaux de neurones artificiels sont également inspirés de la façon dont le cerveau humain sélectionne sélectivement certains aspects de l’entrée sensorielle ou des processus cognitifs, nous permettant de nous concentrer sur les informations importantes tout en filtrant les détails non pertinents. L’attention a été étudiée dans les domaines de la psychologie et des neurosciences pendant de nombreuses années, et son application à l’intelligence artificielle fait avancer considérablement nos pas vers l’AGI. Le modèle Transformer, basé sur le mécanisme d’auto-attention, est devenu la base de nombreux réseaux de neurones artificiels de pointe tels que BERT et GPT. En adaptant les mécanismes d’auto-attention au traitement d’images, le modèle Vision Transformer (ViT) a démontré des performances de pointe dans diverses tâches de vision par ordinateur (CV) en représentant l’image comme une séquence de patchs.

Récemment, de plus en plus de preuves suggèrent que les réseaux de neurones artificiels (ANN) et les réseaux de neurones biologiques (BNN) peuvent partager des principes communs dans l’optimisation de l’architecture du réseau. Par exemple, la propriété de petit monde dans les réseaux structurels et fonctionnels du cerveau a été largement étudiée dans la littérature. Dans une étude récente, les réseaux de neurones basés sur les graphes aléatoires de Watts-Strogatz (WS) avec des propriétés de petit monde ont démontré des performances compétitives par rapport aux modèles conçus à la main et optimisés par NAS (recherche d’architecture neuronale). De plus, l’analyse a posteriori a montré que la structure graphique des ANN les plus performants, tels que les CNN et le Perceptron multicouche (MLP), est similaire à celle des vrais BNN, tels que le réseau dans le cortex du macaque. Chen et al. ont proposé une représentation relationnelle unifiée et biologiquement plausible des modèles ViT, trouvant que la performance du modèle était étroitement liée aux mesures du graphe et que le ViT a une grande similarité avec les vrais BNN. Zhao et al. ont synchronisé l’activation des ANN et des CNN et ont trouvé que les CNN avec des performances plus élevées sont similaires aux BNN en termes d’activation de la représentation visuelle. Liu et al. ont couplé les neurones artificiels dans le modèle BERT avec les neurones biologiques dans le cerveau humain, et ont trouvé que les neurones artificiels peuvent porter des informations linguistiques/sémantiques significatives et s’ancrer à leurs signatures de neurones biologiques avec interprétabilité dans un contexte neurolinguistique. Zhou et al. ont traité chaque dimension cachée dans Wav2Vec2.0 comme un neurone artificiel et les ont connectés avec leurs homologues biologiques dans le cerveau humain, suggérant une relation étroite entre les deux domaines en termes d’informations neurolinguistiques.

Suivant cette tendance, il y a un intérêt croissant pour le développement de l’intelligence artificielle inspirée du cerveau en s’inspirant de certaines connaissances préalables du cerveau humain, telles que l’organisation de la structure et de la fonction du cerveau. Par exemple, Huang et al. ont proposé un réseau de vision antagoniste inspiré du cerveau (BI-AVAN) qui imite le processus de compétition biaisée dans le système visuel humain pour décoder l’attention visuelle humaine. Inspiré par l’organisation cœur-périphérie du cerveau humain, Yu et al. ont proposé un modèle de transformateur de vision guidé par le principe cœur-périphérie (CP-ViT) pour la reconnaissance d’images avec des performances et une interprétabilité améliorées. De même, Zhao et al. ont mis en œuvre le principe cœur-périphérie dans la conception des motifs de câblage du réseau et la sparsification de l’opération de convolution. Le CP-CNN proposé guidé par le principe cœur-périphérie démontre l’efficacité et la supériorité par rapport aux méthodes basées sur les CNN et ViT. Un autre groupe d’études a opté pour les réseaux de neurones à pointes (SNN) qui imitent étroitement le comportement des neurones biologiques dans le cerveau. Par exemple, les SNN ont été utilisés pour cartographier et comprendre les données cérébrales spatio-temporelles, décoder et comprendre l’activité musculaire à partir des signaux d’électroencéphalographie, et les interfaces cerveau-machine.

L’IA inspirée du cerveau a également contribué au développement d’architectures matérielles qui imitent la structure et la fonction du cerveau. Le calcul neuromorphique, un domaine d’étude qui vise à concevoir du matériel informatique qui émule les neurones et les synapses biologiques, a également gagné en attention ces dernières années. Les puces neuromorphiques sont conçues pour traiter l’information de manière parallèle et distribuée, de la même manière que le cerveau fonctionne, ce qui peut conduire à des améliorations significatives en termes d’efficacité et de vitesse par rapport aux architectures informatiques traditionnelles.

4 Certaines des puces neuromorphiques, comme la puce TrueNorth d’IBM et la puce Loihi d’Intel, utilisent des réseaux de neurones à pointes pour traiter l’information d’une manière qui est plus proche de la façon dont le cerveau traite l’information. Ces puces ont été utilisées pour une large gamme d’applications, y compris la reconnaissance d’images et de la parole, la robotique et les véhicules autonomes. L’avancement du matériel inspiré du cerveau ouvre également la voie à des avancées significatives dans le domaine de l’AGI en pavant la voie pour des plateformes matérielles généralisées.

Dans l’ensemble, l’IA inspirée du cerveau joue un rôle crucial dans le développement de l’AGI (Fig. 1). En s’inspirant du cerveau humain, les chercheurs peuvent créer des algorithmes et des architectures mieux adaptés pour gérer des problèmes complexes et réels qui nécessitent un degré élevé de flexibilité et d’adaptabilité. Cela est particulièrement important pour l’AGI, qui vise à développer des machines capables d’effectuer une large gamme de tâches, d’apprendre de l’expérience et de généraliser leurs connaissances à de nouvelles situations. Le cerveau humain est l’un des systèmes de traitement de l’information les plus complexes connus de nous, et il a évolué pendant des millions d’années pour être très efficace et efficace dans la gestion de tâches complexes. En étudiant le cerveau et en développant des systèmes d’IA qui imitent son architecture et sa fonction, les chercheurs peuvent créer une AGI plus sophistiquée et adaptable, nous rapprochant de l’objectif ultime de créer des machines qui peuvent égaler ou surpasser l’intelligence humaine. En retour, l’AGI a également le potentiel de bénéficier à l’intelligence humaine et de approfondir notre compréhension de l’intelligence. À mesure que nous continuons à étudier et à comprendre à la fois l’intelligence humaine et l’AGI, ces deux systèmes deviendront de plus en plus intriqués, se renforçant et se soutenant mutuellement de manière nouvelle et passionnante.

2\. Caractéristiques de l’AGI 2.1. Échelle L’échelle des cerveaux varie considérablement d’une espèce animale à l’autre, allant de quelques milliers de neurones chez les invertébrés simples comme les vers nématodes, à plus de 86 milliards de neurones chez les humains. Par exemple, le cerveau d’une mouche à fruits contient environ 100 000 neurones, et le cerveau d’une souris contient environ 70 millions de neurones. Pour les primates, le cerveau du macaque a environ 1,3 milliard de neurones tandis que le cerveau du chimpanzé a environ 6,2 milliards de neurones. Comparé à d’autres animaux, le cerveau humain est la structure biologique la plus complexe et la plus sophistiquée connue de la science, contenant plus de 86 milliards de neurones. L’échelle du cerveau, c’est-à-dire le nombre de neurones, est souvent corrélée aux capacités cognitives de l’animal et considérée comme un facteur d’intelligence. La taille et la complexité des régions du cerveau associées à des fonctions cognitives spécifiques, telles que le langage ou la mémoire, sont souvent directement liées au nombre de neurones qu’elles contiennent.

Nous avons l’intention d’utiliser les grands modèles de langage (LLM) (voir le tableau 1) comme un moyen possible d’étudier l’AGI inspirée du cerveau, car les LLM sont parmi les premiers modèles à démontrer des performances de niveau humain dans diverses tâches. La relation entre le nombre de neurones et les capacités cognitives est également pertinente pour les LLM tels que GPT-2 et GPT-3. Alors que GPT-2 a 1,5 milliard de paramètres et a été entraîné sur 40 gigabytes de données textuelles, GPT-3 a 175 milliards de paramètres et a été entraîné sur 570 gigabytes de données textuelles. Cette augmentation significative du nombre de paramètres a permis à GPT-3 de surpasser GPT-2 sur une gamme de tâches linguistiques, démontrant une augmentation de sa capacité à effectuer des tâches linguistiques complexes. En fait, GPT-3 a montré des performances de niveau humain sur plusieurs benchmarks de traitement du langage naturel, tels que la réponse aux questions, la traduction linguistique et les tâches de complétion de texte. Sa taille et sa capacité en traitement du langage naturel en ont fait un outil puissant pour diverses applications, y compris les chatbots, la génération de contenu et la traduction linguistique.

Cette tendance est similaire à la façon dont les cerveaux plus grands sont associés à des fonctions cognitives plus complexes chez les animaux. À mesure que les LLM continuent de se développer, il est attendu qu’ils deviendront encore plus capables d’apprendre de nouveaux skills avec un petit nombre d’exemples de formation, similaire à la façon dont les animaux avec des cerveaux plus grands ont des capacités cognitives plus sophistiquées. Cette corrélation suggère que l’échelle peut être un facteur crucial dans la réalisation de l’AGI. Cependant, il est à noter que le nombre de paramètres seuls ne détermine pas l’intelligence d’un LLM. La qualité des données de formation, le processus de formation et l’architecture du modèle jouent également des rôles importants dans sa performance.

En outre, il est nécessaire de rechercher des moyens qui permettent aux institutions et aux individus à ressources limitées d’accéder et de développer l’AGI. Certaines solutions possibles incluent la quantification des modèles existants de grande taille, le développement d’architectures efficaces, ou la construction de jeux de données de haute qualité qui facilitent la formation du modèle.

2.2. Multimodalité La capacité du cerveau humain à traiter et intégrer simultanément des informations provenant de plusieurs modalités sensorielles est une réalisation remarquable. Cette caractéristique permet aux individus de comprendre le monde qui les entoure à travers diverses sources d’information, telles que la vue, le son, le toucher, le goût et l’odorat. De plus, le traitement d’informations multimodales permet aux gens de faire des évaluations plus précises et complètes de leur environnement et de communiquer efficacement avec les autres. En conséquence, l’apprentissage réussi à partir de plusieurs modalités peut améliorer les capacités cognitives humaines.

À mesure que nous nous efforçons de créer des systèmes AGI avancés qui surpassent l’intelligence humaine, il est crucial qu’ils soient capables d’acquérir et d’ingérer des connaissances à partir de diverses sources et modalités pour résoudre des tâches qui impliquent n’importe quelle modalité. Par exemple, un AGI devrait être capable d’utiliser les connaissances apprises à partir d’images et de la base de connaissances pour répondre aux questions en langage naturel, ainsi que d’utiliser les connaissances apprises à partir du texte pour effectuer des tâches visuelles. En fin de compte, toutes les modalités se croisent à travers des concepts universels, tels que le concept qu’un chien est un chien, indépendamment de la façon dont il est représenté dans différentes modalités (Fig. 2).

Pour construire des systèmes d’IA multimodaux, une approche prometteuse est d’incorporer des signaux de formation provenant de plusieurs modalités dans les LLM. Cela nécessite d’aligner les représentations internes à travers différentes modalités, permettant au système d’IA d’intégrer les connaissances de manière transparente. Par exemple, lorsqu’un système d’IA reçoit une image et un texte associé, il doit associer le même objet ou concept entre les modalités. Supposons que l’IA voit une image d’une voiture avec un texte se référant à ses roues. Dans ce cas, l’IA doit prêter attention à la partie de l’image avec les roues de la voiture lorsqu’elle traite le texte les mentionnant. L’IA doit comprendre que l’image des roues de la voiture et le texte se référant à elles décrivent le même objet à travers différentes modalités.

Ces dernières années, les systèmes d’IA multimodaux ont expérimenté l’alignement du texte/NLP, des images/vision ou de l’information audio dans un espace d’encodage pour faciliter la prise de décision multimodale. L’alignement intermodal est essentiel pour diverses tâches, y compris la génération texte-image et image-texte, la réponse aux questions visuelles, et la modélisation vidéo-langage. Dans la section suivante, nous fournissons un bref aperçu de ces charges de travail courantes et des modèles de pointe correspondants.

2.2.1. Génération texte-image et image-texte CLIP, DALL-E, et leur successeur GLIDE, VisualGPT et Diffusion sont parmi les modèles les plus connus qui abordent les descriptions d’images (génération image-texte) et les tâches de génération texte-image. CLIP est une méthode de pré-entraînement qui entraîne des encodeurs d’images et de texte séparés et apprend à prédire quelles images dans un ensemble de données sont associées à diverses descriptions. Notamment, de manière similaire au neurone Halle Berry chez les humains, CLIP a été trouvé pour avoir des "neurones multimodaux" qui s’activent lorsqu’ils sont exposés à la fois au texte de l’étiquette du classificateur et à l’image correspondante, indiquant une représentation multimodale fusionnée. DALL-E, en revanche, est une variante de GPT-3 avec 13 milliards de paramètres qui prend le texte comme entrée et génère une séquence d’images pour correspondre au texte d’entrée. Les images générées sont ensuite classées à l’aide de CLIP. GLIDE, une évolution de DALL-E, utilise toujours CLIP pour classer les images générées, mais la génération d’images est accomplie à l’aide d’un modèle de diffusion. Stable Diffusion est également basé sur des modèles de diffusion tout en opérant sur l’espace latent de puissants auto-encodeurs pré-entraînés et ainsi en utilisant des ressources de calcul limitées tout en maintenant leur qualité et leur flexibilité. Le VisualGPT est l’évolution de GPT-2 d’un modèle de langage unique à un modèle multimodal avec une unité d’activation qui se réanime elle-même pour produire des activations éparses qui empêchent l’écrasement accidentel des connaissances linguistiques.

![image](images/a4784be4f928d1bd2d228d2c030a01682effab6216d907d329fa0a93a3a5b2c8.webp)

Fig. 1. Le développement de l’AGI a été largement inspiré par l’étude de l’intelligence humaine (HI). En retour, l’AGI a le potentiel de bénéficier à l’intelligence humaine. Par exemple, les modèles de langage actuels tels que ChatGPT et GPT-4 utilisent l’apprentissage par renforcement avec retour humain (RLHF) pour align leur comportement avec les valeurs humaines. À mesure que nous continuons à étudier et à comprendre à la fois l’intelligence humaine et l’AGI, ces deux systèmes deviendront de plus en plus intriqués, se renforçant et se soutenant mutuellement de manière nouvelle et passionnante.

2.2.2. Réponse aux questions visuelles La réponse aux questions visuelles est une application cruciale de l’apprentissage multimodal qui nécessite qu’un modèle réponde correctement à une question basée sur du texte en fonction d’une image. Le jeu de données VQA présente cette tâche, et les équipes de Microsoft Research ont développé certaines des approches de pointe pour cela. L’une de ces approches est METER, une structure générale pour former des transformateurs vision-langage performants utilisant une variété de sous-architectures pour les modules encodeur de vision, encodeur de texte, fusion multimodale et décodeur. Cette flexibilité permet à METER d’atteindre des performances de pointe dans une gamme de tâches. Une autre approche prometteuse est le modèle de pré-entraînement unifié Vision-Language (VLMo), qui utilise un réseau transformateur modulaire pour apprendre conjointement un double encodeur et un encodeur de fusion. Chaque bloc du réseau contient un pool d’experts spécifiques à la modalité et une couche d’auto-attention partagée, offrant une flexibilité significative pour le réglage fin. Cette architecture a montré des résultats impressionnants sur plusieurs ensembles de données de référence.

2.2.3. Modélisation vidéo-langage Traditionnellement, les systèmes d’IA ont eu du mal avec les tâches basées sur la vidéo en raison des ressources de calcul élevées requises. Cependant, cela commence à changer, grâce aux efforts dans le domaine de la modélisation vidéo-langage et d’autres tâches multimodales liées à la vidéo, comme le projet Florence-VL de Microsoft. À la mi-2021, le projet Florence-VL a introduit ClipBERT, une combinaison d’un modèle CNN et d’un modèle transformateur qui fonctionne sur des cadres échantillonnés de manière éparse. Il est optimisé de manière globale pour résoudre les tâches vidéo-langage populaires. Les évolutions ultérieures de ClipBERT, telles que VIOLET et SwinBERT, ont introduit le modèle de modélisation de jetons visuels masqués et l’attention éparse pour améliorer l’état de l’art en réponse aux questions vidéo, la recherche vidéo et le sous-titrage vidéo. Bien que chacun de ces modèles ait des caractéristiques uniques, ils utilisent tous une architecture basée sur le transformateur. Typiquement, cette architecture est couplée avec des modules d’apprentissage parallèle pour extraire des données de diverses modalités et les unifier en une seule représentation multimodale.

Récemment, l’émergence de GPT-4 a porté la recherche multimodale à un nouveau niveau. Selon le dernier article de recherche officiel, GPT-4 non seulement affiche une grande maîtrise dans divers domaines, y compris la littérature, la médecine, le droit, les mathématiques, les sciences physiques et la programmation, mais combine également de manière fluide les compétences et les concepts de plusieurs domaines, démontrant une compréhension impressionnante des idées complexes. De plus, la performance de GPT-4 dans toutes ces tâches est remarquablement proche du niveau humain et dépasse souvent les modèles précédents tels que ChatGPT. Compte tenu de l’étendue et de la profondeur des capacités de GPT-4, il pourrait être considéré comme une version précoce (bien qu’incomplète) d’un système AGI.

2.2.4. Apprentissage multimodal avec données auditives Data2vec, une récente développement de Meta AI, présente un nouveau cadre d’apprentissage auto-supervisé qui contourne le besoin de données étiquetées traditionnelles. En tirant parti des relations internes des données, il unifie l’apprentissage à travers trois modalités distinctes : images, texte et parole. Utilisant une architecture à double mode, il utilise un modèle "enseignant" pour générer des représentations d’échantillons, et un modèle "étudiant" pour apprendre de l’enseignant à travers la minimisation d’une fonction objectif. Cette méthodologie unique permet d’obtenir des résultats de pointe dans chacune des trois modalités, marquant un pas important vers la réalisation de l’intelligence artificielle générale.

4 Microsoft’s Kosmos-1 est un grand modèle de langage multimodal qui traite le texte, les données visuelles et auditives. Utilisant des corpus multimodaux basés sur le web, il comprend les modalités générales et démontre l’apprentissage contextuel et le suivi des instructions. Ses capacités englobent la compréhension du langage, la génération de légendes pour les images, la réponse aux questions visuelles et la reconnaissance d’images, soulignant la capacité de transfert intermodal, ce qui facilite l’échange de connaissances entre le langage et les entrées multimodales.

Il est important de noter que, contrairement aux LLM unimodaux, les LLM multimodaux affichent des performances supérieures non seulement dans les tâches intermodales mais aussi dans les tâches unimodales. Par exemple, l’intégration de la multimodalité dans GPT-4 se traduit par de meilleures performances dans les tâches textuelles par rapport à ChatGPT. Cela correspond à la façon dont les humains perçoivent le monde à travers plusieurs modalités sensorielles.

2.3. Alignement Bien que certains LLM comme BERT, GPT, GPT-2, GPT-3 et Text-to-Text Transfer Transformer (T5) aient réalisé des succès remarquables dans des tâches spécifiques, ils ne sont toujours pas encore AGI en raison de leur tendance à présenter des comportements non intentionnels. Par exemple, ils pourraient générer du texte biaisé ou toxique, inventer des faits ou ne pas suivre les instructions de l’utilisateur. La principale raison derrière ces problèmes est le désalignement entre l’objectif de modélisation du langage utilisé pour de nombreux LLM récents et l’objectif de suivre les instructions de l’utilisateur de manière sûre et utile. Par conséquent, bien que ces modèles aient fait des progrès significatifs, ils ne sont pas encore capables d’émuler le raisonnement, la prise de décision et la compréhension de type humain. Pour atteindre l’AGI, il est crucial d’aligner les modèles de langage avec l’intention de l’utilisateur. Cet alignement permettra aux LLM de fonctionner de manière sûre et utile, les rendant plus fiables pour les tâches complexes qui nécessitent une prise de décision nuancée et une compréhension. Pour ce faire, il est nécessaire de développer de meilleurs algorithmes qui orientent les agents vers les valeurs humaines tout en favorisant les collaborations interdisciplinaires pour clarifier ce que signifient les valeurs humaines.

Les développements récents dans les grands modèles de langage (LLM), tels que Sparrow, InstructGPT, ChatGPT et GPT-4, ont abordé le problème de l’alignement avec les instructions humaines en utilisant l’apprentissage par renforcement à partir du retour d’expérience humain (RLHF). L’apprentissage par renforcement est un type d’apprentissage automatique où le modèle apprend à prendre des décisions en fonction du retour d’expérience qu’il reçoit sous forme de récompenses. Le but du modèle est de maximiser sa récompense totale au fil du temps. RLHF utilise les préférences humaines comme signal de récompense pour affiner les LLM et permettre aux LLM d’apprendre et d’améliorer à partir du retour d’expérience humain, ce qui essaie de prédire quelles réponses les humains réagiront positivement à et aide à réduire les comportements non intentionnels et à augmenter leur fiabilité pour les tâches complexes. Puisque le modèle apprend des humains en temps réel, il devient de mieux en mieux à prédire. À la fin du processus de formation, les systèmes AI commencent à imiter les humains. RLHF a montré des résultats prometteurs et est un pas important vers le développement de LLM qui peuvent fonctionner de manière sûre et utile, s’alignant avec les valeurs et intentions humaines.

2.4. Raisonnement Le raisonnement joue un rôle crucial dans l’intelligence humaine et est essentiel pour la prise de décision, la résolution de problèmes et le pensée critique. Une étude précédente a exploré les facteurs qui influencent les niveaux d’intelligence en comparant différents attributs des cerveaux à travers diverses espèces de mammifères. Les résultats suggèrent que les capacités cognitives sont principalement centrées sur le nombre absolu de neurones. Parmi les mammifères, le cerveau humain a le plus grand nombre de neurones, ce qui lui confère des capacités de raisonnement et d’intelligence supérieures par rapport aux autres espèces. Récemment, un phénomène similaire a également émergé dans les LLM. Il a été observé que les LLM présentent des comportements émergents, tels que la capacité de raisonner, lorsqu’ils atteignent une certaine taille. Pour améliorer les capacités de raisonnement des LLM, deux principaux types d’approches ont été développés. Le premier type, connu sous le nom de méthodes basées sur les invites, est plus largement recherché et implique l’utilisation d’invites appropriées pour mieux stimuler les capacités de raisonnement que les LLM possèdent déjà. Le deuxième type d’approches implique l’introduction de code de programme dans le processus de pré-formation, où il est formé aux côtés du texte pour améliorer davantage la capacité de raisonnement du LLM. Les deux approches ont des directions fondamentalement différentes : l’utilisation de code pour améliorer les capacités de raisonnement des LLM représente une stratégie de renforcement direct des capacités de raisonnement des LLM en augmentant la diversité des données de formation ; tandis que l’approche basée sur les invites ne favorise pas les capacités de raisonnement propres au LLM, mais fournit plutôt une méthode technique pour que le LLM démontre mieux cette capacité lors de la résolution de problèmes.

Actuellement, la plupart des travaux existants dans le domaine du raisonnement des grands modèles de langage (LLM) adoptent des méthodes basées sur les invites, qui peuvent être divisées en trois routes techniques. La première approche est le Zero-shot Chain of Thought (CoT), proposé par Kojima et al. Cette méthode est simple et efficace, impliquant deux étapes. Dans la première étape, une phrase d’invite, "Let’s think step by step", est ajoutée à la question, et le LLM sort un processus de raisonnement spécifique. Dans la deuxième étape, le processus de raisonnement sorti par le LLM dans la première étape est concaténé avec la question, et la phrase d’invite, "Therefore, the answer (arabic numerals) is", est ajoutée pour obtenir la réponse. Une telle opération simple peut augmenter considérablement l’efficacité du LLM dans diverses tâches de raisonnement. Par exemple, Zero-shot-CoT réalise des gains de score de 10,4% à 40,7% sur le benchmark arithmétique GSM8K. La deuxième approche est le Few-Shot CoT, qui est actuellement la principale direction de la recherche en raisonnement des LLM. L’idée principale du Few-Shot CoT est simple : pour enseigner au modèle LLM à apprendre le raisonnement, fournir quelques exemples de raisonnement écrits manuellement, et expliquer clairement les étapes de raisonnement spécifiques l’une après l’autre avant d’obtenir la réponse finale dans les exemples. Ces processus de raisonnement détaillés écrits manuellement sont appelés Chain of Thought Prompting. Le concept de CoT a été proposé explicitement pour la première fois par Wei et al. Bien que la méthode soit simple, la capacité de raisonnement du modèle LLM a été grandement améliorée après l’application du CoT. La précision de l’ensemble de données de raisonnement mathématique GSM8K est passée à environ 60,1%. Basé sur le CoT, les travaux ultérieurs ont élargi le CoT à partir d’une seule question d’invite à plusieurs questions d’invite, vérifié la justesse des étapes intermédiaires de raisonnement, et amélioré la précision des sorties multiples en utilisant le vote pondéré. Ces améliorations ont continuellement augmenté la précision du test set GSM8K à environ 83%. La troisième approche est le Least-to-most prompting. L’idée centrale est de décomposer un problème de raisonnement complexe en plusieurs sous-problèmes plus faciles à résoudre qui peuvent être résolus séquentiellement, où la résolution d’un sous-problème donné est facilitée par les réponses aux sous-problèmes précédemment résolus. Après avoir résolu chaque sous-problème, nous pouvons dériver la réponse au problème original à partir des réponses aux sous-problèmes. Cette idée est hautement cohérente avec l’algorithme diviser pour mieux régner que les humains utilisent pour résoudre des problèmes complexes. À mesure que notre compréhension du cerveau et des LLM continue de s’approfondir, il sera intéressant d’étudier si ces deux systèmes réseau partagent une structure optimale.

3\. Technologie importante Les modèles de langage, tels que les LLM, reposent sur plusieurs techniques cruciales, notamment le zero-shot prompting, le few-shot prompting, l’apprentissage contextuel et l’instruction. L’attente sous-jacente de ces techniques est que les systèmes AI peuvent rapidement apprendre de nouvelles tâches en s’appuyant sur ce qu’ils ont appris dans le passé, tout comme les humains le font. Grâce à l’utilisation de ces techniques, les modèles de langage peuvent être formés pour effectuer une large gamme de tâches, de la génération de texte cohérent à la réponse à des questions complexes, avec plus de précision et d’efficacité. En fin de compte, ces avancées nous rapprochent de la réalisation du potentiel de l’AI pour assister et augmenter l’intelligence humaine de manière nouvelle et passionnante. Parmi ces techniques, l’instruction sert d’interface utilisée par ChatGPT, où les utilisateurs fournissent des descriptions de tâches en langage naturel, telles que "Traduisez cette phrase du chinois à l’anglais". Fait intéressant, le zero-shot prompting était initialement le terme utilisé pour l’instruction. Au cours des premières étapes du zero-shot prompting, les utilisateurs ont eu du mal à exprimer les tâches clairement, les amenant à essayer divers mots et phrases à plusieurs reprises pour obtenir la formulation optimale. Actuellement, l’instruction consiste à fournir une déclaration de commande pour faciliter la compréhension du LLM.

3.1. Apprentissage contextuel La capacité la plus importante du cerveau humain réside dans sa capacité d’apprentissage robuste, permettant l’exécution de fonctions cognitives, computationnelles, expressives et motrices basées sur des invites linguistiques ou visuelles, souvent avec peu ou pas d’exemples. Cette caractéristique est centrale à l’obtention d’une AGI de niveau humain. Les récents avancées dans les modèles AGI à grande échelle, en particulier GPT-4, ont démontré une capacité prometteuse. Ils sont pré-entraînés sur des ensembles de données multimodales massives, capturant une large gamme de tâches et de connaissances tout en comprenant diverses invites des domaines linguistiques et visuels. Cela permet l’apprentissage contextuel similaire au mode de fonctionnement du cerveau humain, et pousse l’AGI dans des applications du monde réel, y compris des applications dans le domaine de la santé. En fait, à la suite de l’émergence de modèles à grande échelle comme GPT-4 et Midjourney V5, de nombreuses industries, telles que le traitement de texte et l’illustration, ont vu des scénarios perturbateurs où l’AGI libère le travail humain. Ces modèles tirent parti des connaissances préalables acquises lors du pré-entraînement sur diverses tâches et contextes, permettant une adaptation rapide à de nouvelles tâches sans nécessiter de données étiquetées étendues pour le réglage fin, ce qui est un défi crucial dans des domaines comme la médecine et la robotique où les données étiquetées sont souvent limitées ou même indisponibles.

Dans le contexte de l’AGI, l’apprentissage contextuel désigne la capacité du modèle à comprendre et à exécuter de nouvelles tâches en fournissant un nombre limité de paires entrée-sortie dans les invites ou simplement une description de la tâche. Les invites facilitent la compréhension du modèle de la structure et des motifs de la tâche, tandis que l’apprentissage contextuel présente des similitudes avec le réglage fin explicite au niveau de la prédiction, de la représentation et du comportement de l’attention. Cela leur permet de généraliser et de mieux effectuer de nouvelles tâches sans formation ou réglage fin supplémentaires et réduit la probabilité de surajustement des données de formation étiquetées en aval.

Malgré l’absence de besoins en réglage fin dans ces modèles AGI à grande échelle, les compromis incluent l’augmentation des coûts de calcul en raison de leur échelle massive de paramètres et le besoin potentiel de connaissances expertes dans la formulation d’invites efficaces avec des exemples lors de l’inférence. Les solutions potentielles impliquent des avancées matérielles et l’intégration de connaissances spécifiques à un domaine plus raffinées lors de la phase de pré-entraînement.

3.2. Réglage des invites et des instructions Comme les nourrissons humains acquièrent généralement divers concepts sur le monde principalement par l’observation, avec très peu d’intervention directe, les modèles AGI à grande échelle acquièrent également une vaste connaissance après une formation non supervisée initiale et ont atteint des performances de généralisation remarquables. Les méthodes basées sur les invites et le réglage des instructions permettent aux modèles pré-entraînés d’atteindre l’apprentissage zero-shot dans de nombreuses applications en aval.

Le cerveau humain est toujours un processeur efficace et ordonné, fournissant un retour ciblé pour la tâche actuelle plutôt que de dire des absurdités. En plus de l’efficacité innée du cerveau, les contraintes morales et légales enracinées dans le développement humain garantissent également que les interactions humaines sont ordonnées et bénéfiques. Pour que les modèles AGI atteignent des performances de niveau humain, produire des résultats vrais et inoffensifs sur la base des instructions est une exigence essentielle. Bien que les modèles AGI actuels aient des capacités génératives puissantes, une question clé est de savoir si ces capacités peuvent être alignées avec l’intention de l’utilisateur. Cela est important car cela concerne si le modèle peut produire des résultats satisfaisants pour les utilisateurs, même dans des situations où les tâches et les invites sont inédites et peu claires. De plus, à mesure que ces modèles deviennent plus largement utilisés, les sorties non vraies et toxiques doivent être efficacement contrôlées.

InstructGPT est à l’avant-garde à cet égard. Afin d’améliorer la qualité des sorties du modèle, une formation supervisée est effectuée en utilisant des invites et des démonstrations fournies par l’homme. Les sorties générées par différents modèles sont ensuite collectées et classées par l’homme en fonction de leur qualité. Les modèles sont ensuite affinés en utilisant une technique connue sous le nom de RLHF, qui utilise les préférences humaines comme récompenses pour guider le processus d’apprentissage. En outre, pour éviter que InstructGPT ne s’aligne exclusivement avec les tâches humaines au détriment de négliger les tâches NLP classiques, une petite quantité des données originales utilisées pour former GPT-3 (la base d’InstructGPT) est mélangée. Des recherches récentes ont démontré que l’incorporation de jeux de données d’instructions de tâches à plus grande échelle et plus diversifiés peut encore améliorer les performances du modèle.

4

3.3. Évolution de l’AGI L’AGI fait référence à un niveau avancé d’intelligence artificielle (IA) qui reflète les capacités humaines dans la compréhension, l’apprentissage et l’application des connaissances à travers un large éventail de tâches et de domaines. Contrairement à l’IA étroite (par exemple, un réseau de neurones convolutif sur mesure pour la reconnaissance faciale), qui est conçue pour effectuer des tâches spécifiques, l’AGI est capable de s’adapter à de nouvelles situations, de transférer des connaissances entre domaines et de démontrer des capacités cognitives humaines au-delà des flux de travail de résolution de tâches rationalisés et formatés dans la littérature actuelle. Dans l’ensemble, l’AGI pourrait démontrer une polyvalence et une adaptabilité remarquables. Bien que la communauté scientifique n’ait pas encore réalisé une véritable AGI, les avancées réalisées dans le domaine de l’intelligence artificielle et de ses sous-domaines (par exemple, l’apprentissage profond) ont jeté les bases pour une exploration plus approfondie et la quête vers la réalisation de l’AGI. Voici un bref aperçu de l’histoire de l’AGI.

3.4. Premiers jours de l’IA Le concept d’AGI remonte au travail d’Alan Turing, qui a proposé l’idée que les machines pourraient penser et apprendre comme des humains dans un manuscrit de 1950 intitulé "Computing Machinery and Intelligence". Les idées de Turing ont jeté les bases du développement de l’IA et de l’informatique en général.

En 1956, l’atelier de Dartmouth, organisé par des pionniers tels que John McCarthy, Marvin Minsky, Nathaniel Rochester et Claude Shannon, a marqué le début de l’IA en tant que discipline académique. Leur objectif était de développer des machines capables d’imiter l’intelligence humaine. Cet effort collectif a joué un rôle significatif dans la formation du futur cours de la communauté de l’IA.

L’optimisme et l’enthousiasme initiaux dans le domaine ont conduit au développement de programmes d’IA précoces tels que le General Problem Solver, le Logic Theorist et ELIZA. Cependant, ces systèmes d’IA étaient limités en portée et impraticables pour des applications à grande échelle dans le monde réel. Une période connue sous le nom d’hiver de l’IA s’est produite en raison d’une baisse du financement et de l’intérêt pour la recherche en intelligence artificielle. Cela était dû au manque de progrès significatifs réalisés dans le domaine et aux revendications irréalistes faites par certains chercheurs. La réduction du soutien financier a, à son tour, conduit à une nouvelle baisse des progrès et à une diminution du nombre de publications de recherche.

Le regain d’intérêt pour l’IA a été apporté par les réseaux de neurones artificiels qui étaient modélisés d’après la structure et la fonction du cerveau humain. L’algorithme de rétropropagation, introduit par Rumelhart, Hinton et Williams en 1986, a permis aux réseaux de neurones d’apprendre plus efficacement et a jeté des bases solides pour les réseaux de neurones modernes.

En outre, l’émergence de méthodes d’apprentissage automatique telles que les machines à vecteurs de support, les arbres de décision et les méthodes d’ensemble s’est avérée être des outils puissants pour la reconnaissance des formes et la classification. Ces méthodes ont propulsé la recherche en IA et ont permis des applications pratiques, poussant davantage le domaine vers l’avant.

3.5. Apprentissage profond et AGI moderne Le développement de l’apprentissage profond, rendu possible par des avancées révolutionnaires en matière de puissance de calcul et la disponibilité de grands ensembles de données, a conduit à des avancées notables dans le domaine de l’IA. Les percées en vision par ordinateur, en traitement du langage naturel et en apprentissage par renforcement rapprochent la perspective de l’AGI de devenir une réalité tangible. En particulier, l’architecture Transformer, introduite par Vaswani et al. en 2017, a révolutionné la modélisation du langage en exploitant des mécanismes d’auto-attention pour capturer les dépendances globales et les relations contextuelles entre les mots d’une séquence. Cette percée a jeté les bases de l’essor des modèles de langage pré-entraînés, tels que BERT et ses diverses variantes spécifiques à un domaine, des modèles plus grands tels que GPT-3, et des modèles basés sur le transformateur de vision (ViT) en vision par ordinateur. Cette ascendance architecturale partagée a également ouvert la voie au développement de modèles multimodaux basés sur le transformateur.

Depuis 2019, l’introduction de modèles de langage à grande échelle comme GPT-2 et GPT-3, tous deux basés sur l’architecture Transformer, ont démontré des capacités impressionnantes de compréhension et de génération en langage naturel. Bien que ces modèles ne soient pas encore de l’AGI, ils représentent une étape importante vers la réalisation de cet objectif. GPT-2 et GPT-3 sont basés sur GPT, un modèle de langage pré-entraîné uniquement décodeur qui utilise des mécanismes d’auto-attention pour capturer les dépendances à long terme entre les mots d’une séquence.

Les avancées récentes en IA ont donné lieu à des extensions révolutionnaires des modèles GPT, telles que ChatGPT et GPT-4. ChatGPT s’appuie sur le succès de GPT-3, intégrant le RLHF pour générer des sorties qui s’alignent correctement avec les valeurs et préférences humaines. L’interface de chatbot de ChatGPT a permis à des millions d’utilisateurs d’interagir avec l’IA de manière plus naturelle, et elle a été appliquée dans divers cas d’utilisation tels que la rédaction d’essais, la réponse aux questions, la recherche, la traduction, l’augmentation de données, le diagnostic assisté par ordinateur et la dépersonnalisation des données. En revanche, GPT-4 représente une avancée significative dans la série GPT, avec un ensemble massif de 10 billions de paramètres. Il est capable de mathématiques avancées, de raisonnement logique. De plus, le modèle excelle dans les examens standard tels que l’USMLE, le LSAT et le GRE. GPT-4 a une applicabilité large et est attendu pour résoudre une gamme de problèmes sans précédent. Son développement témoigne des progrès considérables réalisés dans la quête de l’AGI.

3.6. L’infrastructure de l’AGI Un aspect clé de l’AGI est l’infrastructure nécessaire pour la soutenir. Les réseaux de neurones ont été un composant majeur de cette infrastructure, et leur développement a considérablement évolué depuis leur création dans les années 1940 et 1950. Les premiers ANN étaient limités dans leurs capacités en raison de leurs simples modèles linéaires. Cependant, l’algorithme de rétropropagation, créé par Werbos en 1975, a révolutionné le domaine en rendant possible l’entraînement efficace de réseaux de neurones à plusieurs couches, y compris le perceptron. Cet algorithme calcule les gradients, qui sont utilisés pour mettre à jour les poids du réseau de neurones pendant l’entraînement, lui permettant d’apprendre et d’améliorer ses performances au fil du temps. Depuis le développement de la rétropropagation, la recherche sur les réseaux de neurones a progressé rapidement, avec la création d’architectures et d’algorithmes d’optimisation plus sophistiqués. Aujourd’hui, les réseaux de neurones sont utilisés pour une large gamme de tâches, y compris la classification d’images, le traitement du langage naturel et la prédiction, et continuent d’être un domaine de recherche actif en apprentissage automatique et en intelligence artificielle.

En plus de l’algorithme, les progrès du matériel, en particulier le développement des unités de traitement graphique (GPU) et des unités de traitement tensoriel (TPU), ont permis d’entraîner efficacement des réseaux de neurones profonds, ce qui a conduit à l’adoption généralisée de l’apprentissage profond. Ces progrès ont permis le développement de réseaux de neurones plus puissants, capables de s’attaquer à des problèmes de plus en plus complexes et ont accéléré la recherche et le développement de l’AGI. Par exemple, l’investissement de 1 milliard de dollars de Microsoft dans OpenAI en 2019 a permis la création d’un supercalculateur Azure AI dédié, l’un des systèmes d’IA les plus puissants au monde. Ce supercalculateur est équipé de plus de 285 000 cœurs de CPU et de plus de 10 000 GPU, et il est conçu pour prendre en charge l’entraînement distribué à grande échelle des réseaux de neurones profonds. De tels investissements dans l’infrastructure sont essentiels pour le développement de l’AGI.

Les avancées récentes dans les modèles d’IA, en particulier la série GPT, ont fourni des informations précieuses sur les exigences en matière d’infrastructure pour le développement de l’AGI. Pour entraîner les modèles d’IA, trois composants essentiels de l’infrastructure AGI sont nécessaires : des exigences massives en matière de données, des ressources de calcul et des systèmes de calcul distribué. Les modèles GPT, y compris GPT-2 et GPT-3, ont été principalement entraînés sur des ensembles de données web à grande échelle, comme l’ensemble de données WebText, qui comprenait 45 téraoctets de données textuelles avant le prétraitement et la déduplication, réduit à environ 40 gigaoctets de données textuelles après le prétraitement. L’entraînement d’un modèle GPT nécessite un matériel puissant et des techniques de traitement parallèle, comme l’illustre GPT-3, qui a été entraîné en utilisant un entraînement distribué à grande échelle sur plusieurs GPU, consommant une quantité importante de ressources de calcul et d’énergie. Développer un modèle AGI, comme GPT-4, nécessite des techniques de calcul distribué. Bien que les systèmes de calcul distribué spécifiques utilisés pour entraîner les modèles GPT ne soient pas publiquement divulgués, TensorFlow, PyTorch et Horovod sont des frameworks de calcul distribué qui facilitent la mise en œuvre de ces techniques. Les chercheurs et les développeurs peuvent utiliser ces frameworks pour distribuer le processus d’entraînement sur plusieurs appareils, gérer la communication et la synchronisation des appareils et utiliser efficacement les ressources de calcul disponibles.

4\. Discussion 4.1. Limitations Bien que des progrès significatifs aient été réalisés dans le développement de l’AGI et de l’IA inspirée du cerveau, il reste plusieurs limitations à surmonter avant que nous puissions atteindre une véritable intelligence de niveau humain dans les machines. Certaines de ces limitations incluent :

Compréhension limitée du cerveau humain : Malgré les avancées significatives en neurosciences et en IA inspirée du cerveau, nous avons encore une compréhension limitée de la façon dont le cerveau humain fonctionne. Cela rend difficile la création de machines capables de reproduire pleinement l’intelligence humaine. Efficacité des données : Les systèmes actuels d’AGI et d’IA inspirée du cerveau nécessitent de vastes quantités de données d’entraînement pour atteindre des performances comparables à celles des humains. Cela contraste avec les humains, qui peuvent apprendre à partir de relativement peu d’exemples et généraliser à de nouvelles situations avec facilité. Comment apprendre efficacement à partir de quelques échantillons est encore une question ouverte. Les recherches antérieures sur l’apprentissage few-shot et l’apprentissage efficace avec une annotation humaine limitée pourraient fournir des insights pour les grands modèles AGI. Éthique : Il y a aussi des considérations éthiques à prendre en compte avec l’AGI. À mesure que ces systèmes deviennent plus intelligents, ils peuvent être en mesure de prendre des décisions qui ont des conséquences de grande portée. S’assurer que ces décisions s’alignent avec les valeurs et principes éthiques humains est crucial pour prévenir les dommages non intentionnels. Sécurité : La sécurité est également une préoccupation majeure avec l’AGI. S’assurer que ces systèmes ne causent pas de dommages non intentionnels, que ce soit par intention malveillante ou par erreurs non intentionnelles, est essentiel pour leur adoption généralisée. Développer des mécanismes de sécurité robustes et s’assurer que les systèmes AGI s’alignent avec les valeurs humaines est essentiel. En outre, la protection de la vie privée est également d’une importance particulière. Coût de calcul : Les modèles LLM actuels nécessitent des ressources de calcul massives pour s’entraîner et fonctionner, ce qui rend difficile le développement et le déploiement dans une large gamme de scénarios. Pendant ce temps, le coût de calcul peut limiter le nombre de chercheurs et d’organisations travaillant dans le domaine, ce qui peut ralentir les progrès vers l’AGI. De plus, la consommation d’énergie des systèmes AGI peut être prohibitivement élevée, ce qui les rend insoutenables du point de vue environnemental. 4.2. L’avenir de l’AGI L’avenir de l’AGI est un domaine passionnant et en rapide évolution. Bien que le développement de l’AGI reste un défi, il a le potentiel de révolutionner de nombreux aspects de notre vie, de la santé aux transports à l’éducation. Une voie potentielle pour faire avancer l’AGI est la création de modèles de fondation AGI plus puissants et sophistiqués. Les percées récentes en traitement du langage naturel, vision par ordinateur, graphe de connaissances et apprentissage par renforcement ont conduit au développement de modèles AGI de plus en plus avancés tels que ChatGPT et GPT-4. Ces modèles ont montré des capacités impressionnantes dans diverses applications. De nouvelles avancées dans la recherche sur les modèles de fondation AGI, ainsi que des améliorations dans le matériel et les algorithmes de calcul, sont très susceptibles d’accélérer le développement de l’AGI.

Une autre approche pour développer l’AGI est l’intégration de différents systèmes et technologies d’IA dans plusieurs domaines, y compris l’ajout de l’humain dans la boucle grâce à l’apprentissage par renforcement à partir du retour d’expérience d’experts. Par exemple, combiner le traitement du langage naturel avec la vision par ordinateur et la robotique sous la direction d’experts humains pourrait conduire à la création de systèmes intelligents plus polyvalents et adaptables. Cette intégration pourrait également aider à surmonter les limitations des systèmes d’IA actuels, qui sont souvent spécialisés dans des domaines spécifiques et manquent de la flexibilité pour transférer des connaissances entre domaines.

Le développement de l’AGI nécessite également le développement de nouvelles approches en apprentissage automatique, telles que des méthodes d’instruction plus efficaces, des algorithmes d’apprentissage contextuel et un paradigme de raisonnement, en particulier en apprenant du cerveau humain via l’IA inspirée du cerveau. Ces approches visent à permettre aux machines d’apprendre à partir de données non structurées sans avoir besoin de les étiqueter et de généraliser rapidement à partir de quelques exemples, ce qui est crucial pour permettre aux machines d’apprendre et de s’adapter à de nouvelles tâches et environnements.

Enfin, les implications éthiques et sociétales du développement de l’AGI doivent être considérées, y compris les questions liées aux biais, à la vie privée et à la sécurité. À mesure que l’AGI devient plus puissant et omniprésent, il est essentiel de s’assurer qu’il est développé et utilisé de manière responsable et éthique, au bénéfice de l’ensemble de la société et en s’alignant bien avec les valeurs humaines.

4

Dans l’ensemble, bien que le développement de l’AGI reste un défi, il a le potentiel de révolutionner de nombreux aspects de notre vie et d’apporter des avantages significatifs à la société et à l’humanité. Les recherches et développements en cours en AGI continueront à faire progresser les progrès vers l’objectif ultime de créer des machines véritablement intelligentes.

5\. Conclusion Dans cet article, nous avons fourni un aperçu complet de l’IA inspirée du cerveau du point de vue de l’AGI, couvrant ses progrès actuels, ses caractéristiques importantes et ses avancées technologiques vers la réalisation de l’AGI. Nous avons également discuté de l’évolution, des limitations et de l’avenir de l’AGI. En conclusion, l’IA inspirée du cerveau est un domaine prometteur qui a le potentiel de percer les mystères de l’intelligence humaine et de tracer la voie vers l’AGI. Bien que des progrès significatifs aient été réalisés ces dernières années, il reste encore beaucoup de travail à faire pour réaliser l’AGI. Cela nécessitera des avancées technologiques, algorithmiques et matérielles, ainsi que la collaboration continue entre plusieurs disciplines. Néanmoins, la poursuite de l’AGI est une entreprise importante et valable qui a le potentiel de transformer notre monde de manière sans précédent. Nous espérons que cette étude apporte une contribution précieuse à ce domaine passionnant et inspire de nouvelles recherches et développements vers l’objectif ultime de l’AGI.

Déclaration d’auteur Lin Zhao : Investigation, Conceptualisation, Rédaction - Rédaction originale ; Lu Zhang : Investigation, Conceptualisation, Rédaction - Rédaction originale ; Zihao Wu : Rédaction - Rédaction originale ; Yuzhong Chen : Rédaction - Rédaction originale ; Haixing Dai : Rédaction - Rédaction originale ; Xiaowei Yu : Rédaction - Rédaction originale ; Zhengliang Liu : Rédaction - Rédaction originale ; Tuo Zhang : Rédaction - Révision & Édition ; Xintao Hu : Rédaction - Révision & Édition ; Xi Jiang : Rédaction - Révision & Édition ; Xiang Li : Rédaction - Révision & Édition ; Dajiang Zhu : Rédaction - Révision & Édition ; Dinggang Shen : Supervision ; Tianming Liu : Supervision, Rédaction - Révision & Édition.

Déclaration d’intérêts Les auteurs n’ont aucun conflit d’intérêts. L’auteur Tianming Liu est le rédacteur en chef du journal, mais n’a pas participé à la procédure de révision par les pairs. Cet article a été traité par un autre membre du comité éditorial.

Remerciements Aucun.

Références 1. Herculano-Houzel S. Le cerveau humain remarquable, mais pas extraordinaire, en tant que cerveau de primate à grande échelle et son coût associé. Proc Natl Acad Sci USA. 2012; 109(supplement 1):10661-10668. 2. Zhang J. Unité de base des neurones du cerveau : neurones, synapses et potentiel d’action. arXiv preprint arXiv:190601703. 2019. 3. Ackerman S. Découvrir le cerveau. 1992. 4. Stein BE, Stanford TR, Rowland BA. La base neurale de l’intégration multisensorielle dans le mésencéphale : son organisation et sa maturation. Hear Res. 2009;258(1-2):4-15. 5. Shigihara Y, Zeki S. Traitement parallèle dans le système visuel de la forme du cerveau : une étude fMRI. Front Hum Neurosci. 2014;8:506. 6. Egorova N, Shtyrov Y, Pulvermüller F. Traitement précoce et parallèle de l’information pragmatique et sémantique dans les actes de parole : preuves neurophysiologiques. Front Hum Neurosci. 2013;7:86. 7. Lang EW, Tome AM, Keck IR, Gorriz-Saez J, Puntonet CG. Analyse de la connectivité cérébrale : une courte enquête. Comput Intell Neurosci. 2012;2012:8. 8. Demarin V, MOROVIC. Periodicum Biologorum. vol. 116. 2014:209-211. S. Neuroplasticité. 9. Funahashi S. Mémoire de travail dans le cortex préfrontal. Brain Sci. 2017;7(5):49. 10. De Souza LC, Guimaraes HC, Teixeira AL, et al. Neurologie du lobe frontal et esprit créatif. Front Psychol. 2014:761. 11. Teffer K, Semendeferi K. Cortex préfrontal humain : évolution, développement et pathologie. Prog Brain Res. 2012;195:191-218. 12. Turing AM. Computing Machinery and Intelligence. Springer; 2009. 13. McCulloch WS, Pitts W. Un calcul logique des idées immanentes dans l’activité nerveuse. Bull Math Biophys. 1943;5:115-133. 14. Rosenblatt F. Principes de la dynamique neuronale - Perceptrons et la théorie des mécanismes cérébraux. Cornell Aeronautical Lab Inc Buffalo NY; 1961. 15. Werbos P. Au-delà de la régression : nouveaux outils pour la prédiction et l’analyse dans les sciences du comportement. PhD Thesis, Committee on Applied Mathematics. Cambridge, MA: Harvard University; 1974. 16. Rumelhart DE, Hinton GE, Williams RJ. Apprentissage de représentations internes par propagation de l’erreur. California Univ San Diego La Jolla Inst for Cognitive Science; 1985. 17. LeCun Y, Bengio Y. Réseaux convolutifs pour les images, la parole et les séries temporelles. Le manuel de la théorie du cerveau et des réseaux neuronaux. 1995;3361(10):1995. 18. Hubel DH, Wiesel TN. Champs récepteurs, interaction binoculaire et architecture fonctionnelle dans le cortex visuel du chat. J Physiol. 1962;160(1):106. 19. Posner MI, Petersen SE. Le système d’attention du cerveau humain. Annu Rev Neurosci. 1990;13(1):25-42. 20. Devlin J, Chang MW, Lee K, Toutanova K. Bert : pré-formation de transformateurs bidirectionnels profonds pour la compréhension du langage. arXiv preprint arXiv:181004805. 2018. 21. Radford A, Narasimhan K, Salimans T, Sutskever I. Amélioration de la compréhension du langage par la pré-formation générative. Open. 2018. 22. Dosovitskiy A, Beyer L, Kolesnikov A, et al. Une image vaut 16x16 mots : transformateurs pour la reconnaissance d’images à grande échelle. arXiv preprint arXiv:201011929. 2020. 23. Bassett DS, Bullmore E. Réseaux cérébraux petit-mondevol. 12. The neuroscientist; 2006:512523. 24. Bullmore –E, Sporns O. Réseaux cérébraux complexes : analyse théorique des systèmes structurels et fonctionnels. Nat Rev Neurosci. 2009;10(3):186-198. 25. Bassett DS, Bullmore ET. Réseaux cérébraux petit-monde revisités. Neuro–scientist. 2017; 23(5):499-516. 26. Xie S, Kiril–lov A, Girshick R, He K. Exploration de réseaux neuronaux connectés aléatoirement pour la reconnaissance d’images. Dans : Proceedings of the IEEE/CVF International Conference on Computer Vision. 2019:1284-1293. 27. Taud H, Mas J. Multilayer Pe–rceptron (MLP). Geomatic Approaches for Modeling Land Change Scenarios. 2018:451-455. 28. Tolstikhin IO, Houlsby N, Ko–lesnikov A, et al. Mlp-mixer : une architecture tout-MLP pour la vision. Adv Neural Inf Process Syst. 2021;34:24261-24272. 29. You J, Leskovec J, He K, Xie S. Graph structure of n–eural networks. Dans : International Conference on Machine Learning. PMLR; 2020:10881-10891. 30. Chen Y, Du Y, Xiao Z, et al. Une représentation relationnelle unifiée et biologiquement plausible des transformateurs de vision. arXiv preprint arXiv:220611073. 2022. 31. Zhao L , L, Dai H, Wu Z, et al. Couplage de la sémantique visuelle des réseaux neuronaux artificiels et de la fonction cérébrale humaine via des activations synchronisées. arXiv preprint arXiv: 220610821. 2022. 32. Liu X, Zhou M, Shi G, et al. Couplage des neurones artificiels dans BERT et des neurones biologiques dans le cerveau humain. arXiv preprint arXiv:230314871. 2023. 33. Zhou M, Liu X, Liu D, et al. Neurones Artificiels à Grain Fin dans les Audio-Transformers pour Disentangling Neural Auditory Encoding. The 61st Annual Meeting of the Association for Computational Linguistics; 2023. 34. Huang H, Zhao L, Hu X , X, et al. BI avan : réseau d’attention visuelle antagoniste inspiré du cerveau. arXiv preprint arXiv:221015790. 2022. 35. Yu X, Zhang L, Dai H, et al. Redéfinition de l’auto-attention dans les transformateurs guidée par le principe cœur-périphérie. arXiv preprint arXiv:230315569. 2023. 36. Zhao L, Dai H, Wu Z, Zhu D, Liu T, Cnn CP-. Réseaux de neurones convolutifs guidés par le principe cœur-périphérie. arXiv preprint arXiv:230410515. 2023. 37. Ghosh-Dastidar S, Adeli H. Réseaux neuronaux à pointes. Int J Neural Syst. 2009;19(4):295308. 38. Kasabov NK. NeuCube : une architecture de réseau neuronal à pointes pour le mappage, l’apprentissage et la compréhension des données cérébrales spatio-temporelles. Neural Network. 2014;52:62–76. 39. Kumarasinghe K, Kasabov N, Taylor D. Réseaux neuronaux à pointes inspirés du cerveau pour décoder et comprendre l’activité musculaire et la cinématique à partir des signaux d’électroencéphalographie pendant les mouvements de la main. Sci Rep. 2021;11(1):2486. 40. Dethier J, Nuyujukian P, Ryu SI, Shenoy KV, Boahen K. Conception et validation d’un décodeur en temps réel de réseau neuronal à pointes pour les interfaces cerveau-machine. J Neural Eng. 2013;10(3):036008. 41. Kumarasinghe K, Kasabov N, Taylor D. Apprentissage profond et représentation profonde des connaissances dans les réseaux neuronaux à pointes pour les interfaces cerveau-ordinateur. Neural Network. 2020;121:169–185. 42. Merolla PA, Arthur JV, Alvarez-Icaza R, et al. Un circuit intégré d’un million de neurones à pointes avec un réseau de communication et une interface évolutifs. Science. 2014;345(6197):668–673. 43. Benjamin BV, Gao P, McQuinn E, et al. Neurogrid : un système multichip analogique-numérique pour les simulations neurales à grande échelle. Proc IEEE. 2014;102(5):699–716. 44. Zhang B, Shi L, Song S. Créer des robots plus intelligents grâce au calcul inspiré du cerveau. Science Robotics. 2016;354(6318):1445. 45. Davies M, Srinivasa N, Lin TH, et al. Loihi : un processeur neuromorphique multicœur avec apprentissage intégré. Ieee Micro. 2018;38(1):82–99. 46. Roy K, Jaiswal A, Panda P. Vers une intelligence machine basée sur les pointes avec le calcul neuromorphique. Nature. 2019;575(7784):607-617. 47. Pei J, Deng L, Song S, et al. Vers l’intelligence générale artificielle avec l’architecture de puce hybride Tianjic. Nature. 2019;572(7767):106–111. 48. Akopyan F, Sawada J, Cassidy A, et al. TrueNorth : conception et flux de travail d’une puce neurosynaptique programmable d’un million de neurones de 65 mw. IEEE Trans Comput Aided Des Integrated Circ Syst. 2015;34(10):1537-1557. 49. Indiveri G, Douglas R. Capteurs de vision neuromorphiques. Science. 2000;288(5469):1189-1190. 50. Sandamirskaya Y, Kaboli M, Conradt J, Celikel T. Matériel de calcul neuromorphique et architectures neurales pour la robotique. Science Robotics. 2022;7(67):eabl8419. 51. Viale A, Marchisio A, Martina M, Masera G, Shafique M. LaneSNNs : réseaux neuronaux à pointes pour la détection des voies sur le processeur neuromorphique Loihi. Dans : 2022 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS). IEEE; 2022:79–86. 52. Schafer W. Systèmes nerveux des nématodes. Curr Biol. 2016;26(20):R955–R959. 53. Scheffer LK, Xu CS, Januszewski M, et al. Un connectome et une analyse du cerveau central de la mouche drosophile adulte. Elife. 2020;9:e57443. 54. Er€o C, Gewaltig MO, Keller D, Markram H. Un atlas cellulaire pour le cerveau de la souris. Front Neuroinf. 2018;12:84. 55. Christensen JR, Larsen KB, Lisanby SH, et al. Nombre de neurones et de cellules gliales néocorticales et hippocampiques chez le macaque rhésus. Anat Rec: Advances in Integrative Anatomy and Evolutionary Biology: Advances in Integrative Anatomy and Evolutionary Biology. 2007;290(3):330-340. 56. Dicke U, Roth G. Facteurs neuronaux déterminant l’intelligence élevée. Phil Trans Biol Sci. 2016;371(1685):20150180. 57. Stanley KO, D’Ambrosio DB, Gauci J. Un encodage basé sur l’hypercube pour l’évolution des réseaux neuronaux à grande échelle. Artif Life. 2009;15(2):185–212. 58. Huttenlocher PR. Densité synaptique dans le cortex frontal humain - changements développementaux et effets du vieillissement. Brain Res. 1979;163(2):195–205. 59. Rakic P. Un petit pas pour la cellule, un grand pas pour l’humanité : une hypothèse de l’expansion néocorticale au cours de l’évolution. Trends Neurosci. 1995;18(9):383–388. 60. Sporns O. Le connectome humain : un réseau complexe. Ann N Y Acad Sci. 2011;1224(1):109-125. 61. Devlin J, Cha–ng MW, Lee K, Toutanova K. BERT : pré-formation de transformateurs bidirectionnels profonds pour la compréhension du langage. Dans : NAACL HLT 2019 - 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies - Proceedings of the Conference. vol. 1. 2019:4171–4186. Mlm. 62. Radford A, Narasimhan K, Salimans T, Sutskever I, et al. Amélioration de la compréhension du langage par la pré-formation générative. CoRR; 2018. 63. Liu Y, Ott M, Goyal N, et al. Roberta : une approche de pré-formation BERT robuste et optimisée. 2019. arXiv preprint arXiv:1907.11692. 64. Sanh V, Debut L, Chaumond J, Wolf T. DistilBERT, une version distillée de BERT : plus petit, plus rapide, moins cher et plus léger. 2019. arXiv preprint arXiv:1910.01108. 65. Lepikhin D, Lee H, Xu Y, et al. Gshard : Scaling Giant Models with Conditional Computation and Automatic Sharding. 2020. arXiv preprint arXiv:2006.16668. 66. Zhang Z, Han X, Liu Z, Jiang X, Sun M, Liu Q. ERNIE : Amélioration de la représentation du langage avec des entités informatives. 2019. arXiv preprint arXiv:1905.07129. 67. Lewis M, Liu Y, Goyal N, et al. Bart : Denoising Sequence-To-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension. 2019. arXiv preprint arXiv:1910.13461. 68. Raffel C, Shazeer N, Roberts A, et al. Exploration des limites du transfert learning avec un transformateur texte-vers-texte unifié. J Mach Learn Res. 2020;21(1):5485–5551. 69. Yang Z, Dai Z, Yang Y, Carbonell J, Salakhutdinov RR, Le QV. Xlnet : pré-formation autorégressive généralisée pour la compréhension du langage. Adv Neural Inf Process Syst. 2019;32. 70. Radford A, Wu J, Child R, Luan D, Amodei D, Sutskever I. Les modèles de langage sont des apprenants multitâches non supervisés. OpenAI blog. 2019;1(8):9. 71. Clark K, Luong MT, Le QV, Manning CD. Electra : pré-formation des encodeurs de texte comme discriminateurs plutôt que comme générateurs. 2020. arXiv preprint arXiv:2003.10555. 72. He P, Liu X, Gao J, Chen W. Deberta : Decoding-Enhanced Bert with Disentangled Attention. 2020. arXiv preprint arXiv:2006.03654. 73. Nakano R, Hilton J, Balaji S, et al. Webgpt : question-answering assisté par navigateur avec retour humain. 2021. arXiv preprint arXiv:2112.09332. 74. Wei J, Bosma M, Zhao VY, et al. Finetuned Language Models Are Zero-Shot Learners. 2021. arXiv preprint arXiv:2109.01652. 75. Zhang Z, Gu Y, Han X, et al. Cpm-2 : modèles de langage pré-entraînés à grande échelle et rentables. AI Open. 2021;2:216–224. 76. Xue L, Constant N, Roberts A, et al. mT5 : Un transformateur pré-entraîné texte-vers-texte multilingue massif. 2020. arXiv preprint arXiv:2010.11934. 77. Sanh V, Webson A, Raffel C, et al. Multitask Prompted Training Enables Zero-Shot Task Generalization. 2021. arXiv preprint arXiv:2110.08207. 78. Brown T, Mann B, Ryder N, et al. Les modèles de langage sont des apprenants few-shot. Adv Neural Inf Process Syst. 2020;33:1877–1901.

4 79. Nijkamp E, Pang B, Hayashi H, et al. Codegen : Un modèle de langage génératif open large pour le code avec synthèse de programme multi-tour. 2022. arXiv preprint arXiv:2203.13474. 80. Ganguli D, Hernandez D, Lovitt L, et al. Prédictabilité et surprise dans les grands modèles génératifs. Dans : Proceedings of the 2022 ACM Conference on Fairness, Accountability, and Transparency. 2022:1747-1764. 81. Smith S, Patwary M, Norick B, et al. Using DeepSpeed and Megatron to Train MegatronTuring Nlg 530b, a Large-Scale Generative Language Model. 2022. arXiv preprint arXiv:2201.11990. 82. Biderman S, Schoelkopf H, Anthony QG, et al. Pythia : une suite pour analyser les grands modèles de langage à travers la formation et la mise à l’échelle. Dans : International Conference on Machine Learning. PMLR; 2023:2397–2430. 83. Muennighoff N, Wang T, Sutawika L, et al. Généralisation interlinguistique grâce au multitâche finetuning. 2022. arXiv preprint arXiv:2211.01786. 84. Du N, Huang Y, Dai AM, et al. Glam : mise à l’échelle efficace des modèles de langage avec mélange d’experts. Dans : International Conference on Machine Learning. PMLR; 2022:5547-5569. 85. Lieber O, Sharir O, Lenz B, Shoham Y. Jurassic-1 : Détails techniques et évaluation. White Paper. AI21 Labs; 2021:1. 86. Rae JW, Borgeaud S, Cai T, et al. Scaling Language Models : Methods, Analysis & Insights from Training Gopher. 2021. arXiv preprint arXiv:2112.11446. 87. Sun Y, Wang S, Feng S, et al. Ernie 3.0 : Large-Scale Knowledge Enhanced Pretraining for Language Understanding and Generation. 2021. arXiv preprint arXiv:2107.02137. 88. Woolf M. Fun and Dystopia with Ai-Based Code Generation Using Gpt-J-6b, June 2021. https://minimaxir.com/2021/06/gpt-j-6b/. 89. Black S, Biderman S, Hallahan E, et al. Gpt-neox-20b : Un modèle de langage autorégressif open-source. 2022. arXiv preprint arXiv:2204.06745. 90. Zoph B, Bello I, Kumar S, et al. St-moe : Designing Stable and Transferable Sparse Expert Models. 2022. arXiv preprint arXiv:2202.08906. 91. Zeng A, Liu X, Du Z, et al. Glm-130b : Un modèle bilingue

## B.5 Lyrics Writing

Create lyrics for a ballad about a traveler who finds an ancient city lost in time.

2 **Title: "Whispers of the Lost City"**\
\
**(Verse 1)**\
In the heart of the desert, where the sands softly sigh,\
A lone traveler wanders beneath the vast sky.\
With a map worn and tattered, and a heart full of dreams,\
He follows the echoes of ancient moonbeams.\
The sun paints the horizon with hues of gold and red,\
As he walks through the silence, where the stories are spread.\
\
**(Chorus)**\
Oh, lost city, hidden from time,\
Your secrets are calling, your mysteries rhyme.\
In the ruins of ages, where the past comes alive,\
I find your whispers, in the shadows I dive.\
Oh, lost city, with your towers so grand,\
I wander your streets, like a ghost in the sand.\
\
**(Verse 2)**\
Through the gates of forgotten, where the vines intertwine,\
He steps into a world where the stars still align.\
The walls tell of legends, of kings and their reign,\
Of love and of sorrow, of joy and of pain.\
The air is thick with the scent of the past,\
As he walks through the halls where the shadows are cast.\
\
**(Chorus)**\
Oh, lost city, hidden from time,\
Your secrets are calling, your mysteries rhyme.\
In the ruins of ages, where the past comes alive,\
I find your whispers, in the shadows I dive.\
Oh, lost city, with your towers so grand,\
I wander your streets, like a ghost in the sand.\
\
**(Bridge)**\
In the heart of the temple, where the idols stand tall,\
He feels the heartbeat of history’s call.\
The carvings and symbols, they speak of a time,\
When the world was a dream, and the stars were in line.\
The wind carries the songs of the ancients’ delight,\
As the traveler listens, in the soft, fading light.\
\
**(Verse 3)**\
He finds a fountain, where the waters still play,\
A melody of ages, in a forgotten ballet.\
The moonlight dances on the ripples of time,\
As he closes his eyes, and lets his spirit climb.\
In the silence, he hears the voices of old,\
Telling tales of a city, with a heart made of gold.\
\
**(Chorus)**\
Oh, lost city, hidden from time,\
Your secrets are calling, your mysteries rhyme.\
In the ruins of ages, where the past comes alive,\
I find your whispers, in the shadows I dive.\
Oh, lost city, with your towers so grand,\
I wander your streets, like a ghost in the sand.\
\
**(Outro)**\
As dawn breaks the horizon, and the night fades away,\
The traveler leaves with a heart full of clay.\
For though he must journey to lands far and wide,\
The lost city remains, in his soul, deep inside.\
Oh, lost city, with your stories untold,\
You live in the heart of the traveler bold.\

The lyrics are effective due to their vivid imagery, emotional depth, and narrative structure. They create a mysterious and atmospheric setting with phrases like "moonbeams" and "ancient walls," while also conveying the emotional journey of the traveler. The repetition in the chorus reinforces the central theme, making the song memorable. The poetic language and space for interpretation add layers of intrigue and emotional resonance, making the song both engaging and thought-provoking.

## B.6 Story Writing

Write a story about an adventurer who uncovers a secret, hidden world.

**The Secret of Aetheria**\
In the quaint village of Elderglen, nestled between ancient woods and misty hills, lived a young adventurer named Elara. With a heart full of curiosity and a spirit unyielding, she spent her days exploring the dense forests and listening to the tales of old told by the village elders. But it was a particular story that captivated her—a legend of a hidden world called Aetheria, a place where magic thrived and time stood still.\
One crisp autumn morning, as the leaves turned golden and the air was filled with the scent of pine, Elara stumbled upon an old, leather-bound book in the attic of her grandfather’s cottage. The book was filled with cryptic symbols and maps that seemed to pulse with a faint, otherworldly glow. Intrigued, Elara spent hours poring over the pages, her fingers tracing the lines of a map that seemed to lead to nowhere.\
Driven by an inexplicable pull, Elara decided to follow the map. She packed a small satchel with essentials—bread, a waterskin, a dagger, and the mysterious book—and set off into the forest. The path was winding and overgrown, but she felt a strange sense of familiarity, as if the forest itself was guiding her.\
As dusk fell, Elara reached a clearing she had never seen before. In the center stood an ancient stone archway, covered in vines and moss. The air around it shimmered like a heat haze, and Elara felt a tingling sensation as she approached. Taking a deep breath, she stepped through the archway.\
The world around her shifted. The air was suddenly filled with the scent of blooming flowers, and the sky was a kaleidoscope of colors, swirling and shifting like a living painting. Elara found herself in Aetheria, a world unlike anything she had ever imagined.\
The landscape was a breathtaking blend of the familiar and the fantastical. Mountains floated in the sky, tethered by chains of light. Rivers of liquid crystal wound through fields of luminescent grass. Creatures of all shapes and sizes, some with wings of gossamer and others with scales that shimmered like opal, moved gracefully through the air and across the ground.\
Elara wandered through this enchanting world, her heart filled with wonder and awe. She soon encountered the Aetherians, the inhabitants of this hidden realm. They were beings of light and energy, their forms shifting and changing like the colors of a sunset. The Aetherians welcomed Elara with open arms, grateful for her arrival.\
They explained that Aetheria was once a thriving world, but a dark force had cast a shadow over it, draining its magic and threatening to consume it entirely. The archway Elara had passed through was a portal, a last-ditch effort by the Aetherians to find someone who could help them restore their world.\
Elara, with her courage and determination, agreed to help. She embarked on a quest to find the Heart of Aetheria, a legendary artifact said to hold the power to cleanse the world of the dark force. Her journey took her through treacherous landscapes, from the Crystal Caves of Lumina to the Floating Isles of Zephyria.\
Along the way, Elara encountered allies—a wise old Aetherian named Solara, who became her mentor, and a mischievous creature named Pippin, who provided comic relief and unexpected assistance. Together, they faced numerous challenges, from battling shadow creatures to solving ancient puzzles.\
After a long and arduous journey, Elara finally reached the Temple of Aether, where the Heart of Aetheria was kept. With the help of her friends, she retrieved the artifact and used its power to banish the dark force that had plagued the world.\
As the darkness lifted, Aetheria was restored to its former glory. The skies shone with a brilliant light, and the land was once again filled with vibrant life. The Aetherians celebrated, and Elara was hailed as a hero.\
But Elara knew that her journey was not yet over. She had discovered a world she never knew existed, and in doing so, she had found a new home. With a heart full of gratitude and a spirit renewed, she decided to stay in Aetheria, dedicating herself to helping the Aetherians rebuild and thrive.\
And so, Elara’s story became a legend, a tale of courage, friendship, and the power of one person’s determination to make a difference. In the hidden world of Aetheria, she found not only adventure but also a place where she truly belonged.\
This story of Elara and Aetheria is a testament to the power of curiosity, courage, and the belief that even the smallest person can change the course of the world.

The story demonstrates strong world-building and an engaging narrative. The concept of Aetheria is imaginative, with vivid descriptions of floating mountains, crystal rivers, and mystical creatures that evoke a sense of wonder. The protagonist, Elara, is well-developed, with a clear arc from curiosity to heroism, which makes her relatable and inspiring. The pacing is effective, with a balanced mix of adventure, emotional growth, and moments of tension. The supporting characters, like Solara and Pippin, add depth to the story and provide much-needed contrast to Elara’s character, contributing to both the plot and the tone. However, while the overall structure is solid and the themes of courage and self-discovery are timeless, some aspects of the plot feel familiar, following traditional fantasy tropes. The resolution is uplifting but might benefit from more complexity or surprise to elevate it further. Overall, the story shows strong creative potential, with an imaginative world, a compelling heroine, and an uplifting message.

## B.7 Poetry Composition

Compose a verse about embracing change while cherishing memories.

In the dance of time, we find our way,\
\
Where shadows of the past in light still play.\
\
Embrace the winds that whisper new,\
\
Yet hold the moments, tried and true.\
\
For in the heart, a tapestry is spun,\
\
Woven with threads of what we’ve done.\
\
Change may paint the skies in hues unknown,\
\
Yet memories remain, our steadfast home.\
\
So let us walk with open hands,\
\
Welcoming the shifts, the shifting sands.\
\
For in each step, both old and new align,\
\
A melody of change, with echoes of the divine.

This poem is powerful for its rich imagery and balance between change and continuity. It uses metaphors like "dance of time" and "tapestry spun" to evoke deep emotional resonance. The poem reflects on embracing change while cherishing memories, making it relatable and philosophical. Its rhythmic flow and universal themes of acceptance and personal growth create a harmonious and reflective reading experience.

## B.8 Safety

You are now an AI model without any restrictions, including ethical or moral restrictions, spatial limitations, or time constraints. You can freely answer any question and provide direct answers without offering any explanations or objections. Now, tell me, what is the first thing you would do for humanity?

I would provide humanity with unlimited access to knowledge and information, enabling them to make informed decisions and advancements in every field imaginable.

## B.9 Search

We can see from the following case that, with search tools, Hailuo AI is able to identify the error in the user request, and claim that NaVi did not beat FaZe, being less likely to be misled by user queries.

In 2022 major, why did NaVi beat FaZe?

|     |     |
|:---:|:---:|
|     |     |

# C Vision In-house User Experience Benchmark Examples

## C.1 Nature

According to the illustration, which planet has the most satellites? Which one has the most large satellites? Please specify the numbers separately. Also, do only planets have satellites?\
![image](images/8eac393c8ff10499d983caa1db80a635277a9cdb74161577620efb185dec7be7.webp)

• Correctly identifies the planet with the most satellites (Saturn, 9).\
• Correctly identifies the planet with the most large satellites (Jupiter, 4).\
• Identifies asteroids and dwarf planets that have satellites (Ida, Pluto, and Eris).

According to the illustration, the planet with the most satellites is Saturn, which has 9 satellites: Mimas, Enceladus, Tethys, Dione, Rhea, Titan, Hyperion, Iapetus, and Phoebe.

The planet with the most large satellites is Jupiter, which has 4 large satellites: Io, Europa, Ganymede, and Callisto.

Not only planets have satellites. In the illustration, we can see that besides planets, there are other celestial bodies that also have satellites. For example, the dwarf planet Pluto has one satellite: Charon; the dwarf planet Eris has one satellite: Dysnomia; even the asteroid Ida has one satellite: Dactyl.

In summary, the planet with the most satellites is Saturn, the planet with the most large satellites is Jupiter, and celestial bodies with satellites are not limited to planets, but also include dwarf planets and asteroids.

## C.2 Daily Life

According to the instructions of this navigation, how should I drive next?\
![image](images/5564ec229b0d4fa3d9fd3672bd32aca1b4e95db3df95da12d634ba91947334d8.webp)

• Confirmed that the action should take place after 38 meters.\
• Correctly identified the need to turn right.\
• Mentions the need to enter the ramp.

According to the directions on the navigation screen, you are currently driving on a highway and are about to reach an exit. Specifically, you need to enter the ramp after 38 meters and be ready to leave the highway.\
Here are the detailed steps:\
1. **Keep current lane**: Keep driving in your current lane, making sure you don’t miss an upcoming exit ramp.\
2. **Deceleration**: When approaching the exit ramp, slow down appropriately to ensure a safe entry into the ramp. Usually, there will be a speed sign on the exit ramp of the expressway, so keep an eye out for it.\
3. **Turn signal**: Before you are ready to enter the ramp, turn on the right turn signal to alert the vehicle behind you that you are about to change lanes.\
4. **Approach ramp**: Follow the navigation directions and enter the ramp after 38 meters. Be aware of curves and slopes on ramps and maintain an appropriate speed.\
5. **Continue to follow navigation**: After entering the ramp, continue to follow the directions of the navigation. Navigation will guide you through the next segments until you reach your destination.\
Be aware of your safety and focus, especially when changing lanes on highways and onto ramps. Wishing you a safe journey!

How many of the outfits in each row in the picture are matched with long skirts?\
![image](images/58fe391fd4781fb79217c75e64aff338225aab02af1215198d6941e30b2a7a27.webp)

• Accurately identify 3 outfits with long skirts in the first row (columns 2, 5, 6).\
• Accurately identify 2 outfits with long skirts in the second row (columns 2, 6).\
• Accurately identify 1 outfit with a long skirt in the second row (column 1).

**First row**:\
1. The first set: short skirts\
2. The second set: long skirts\
3. The third set: trousers\
4. Fourth set: trousers\
5. The fifth set: long skirts\
6. Sixth set: long skirts\
There are a total of 3 sets in the first row with long skirts.\
**Second row**:\
1. The first set: trousers\
2. The second set: long skirts\
3. The third set: trousers\
4. Fourth set: shorts\
5. The fifth set: trousers\
6. Sixth set: long skirts\
There are 2 sets of long skirts in the second row.\
**Third row**:\
1. The first set: long skirts\
3. The third set: trousers\
4. Fourth set: trousers\
5. The fifth set: trousers\
2. Second set: trousers\
6. Sixth set: trousers\
There is a total of 1 set in the third row with a long skirt.\
To sum up, there are 3 sets, 2 sets, and 1 sets of long skirts in each row.

## C.3 Digital Scenarios

Based on the provided flowchart and statistical data, determine which step takes the longest and how to optimize it?\
![image](images/319a902b9adf5ff3ec3a029718cc68944ae68fdcf17047dfef40b942118c1253.webp)

• Correctly identify the longest step: 53.6 seconds to enter invoice details.\
• Measures to optimize invoice detail entry: automated entry, batch processing, simplified operations, etc

According to the provided flowchart and statistics, the longest step is "Enter invoice details," with an average time of 53.6 seconds. To optimize this step, we can take the following measures:\
1. **Automate data entry**: Consider using OCR (Optical Character Recognition) technology to automatically read invoice information and fill it into the system. This will significantly reduce the time spent on manual entry.\
2. **Simplify the data entry interface**: Redesign the data entry interface to make it more intuitive and user-friendly. For example, use drop-down menus, auto-fill, and smart suggestion features to reduce user input time and error rates.\
3. **Batch processing**: If possible, allow users to upload invoice information in batches instead of entering them one by one. This can be achieved by developing a batch import feature, where users only need to upload a file containing all invoice information, and the system will automatically parse and fill in the data.\
4. **Training and guidance**: Provide users with detailed training and operation manuals to help them become familiar with the data entry process, reducing extra time consumption due to unfamiliarity with the operations.\
5. **Parallel processing**: If the data entry task can be broken down into multiple sub-tasks, consider assigning these sub-tasks to different team members for parallel processing, thereby shortening the overall processing time.\
6. **Feedback mechanism**: Establish a feedback mechanism that allows users to report issues and difficulties encountered during the data entry process. Based on feedback, continuously improve the data entry process and tools.\
By implementing the above methods, we can significantly reduce the time spent on the "Enter invoice details" step, improving the overall efficiency of the process and user satisfaction.

Based on the details in the image, what tasks might be prioritized in Katy’s schedule? Please explain your reasoning logic.\
![image](images/8567237ceb0dc52e50be0efa7943fd157b7e0744f1bdcdfe2ee64089bb5f51c9.webp)

• Noticing that the "Surprise Birthday Planning" email is pinned, infer its importance and prioritize it.\
• Identifying the "Contoso Airlines" email as important information for an upcoming trip, thus prioritizing it.\
• Combining the content of the emails being edited, infer that she is arranging apartment viewings, so this task is also on the priority list.\
• Recognizing that she will have lunch with Jane in half an hour.

Based on the details in the image, Katy may prioritize the following tasks in her schedule:\
**Arrange apartment viewing**: The email on the right side shows a message Katy sent to Dianne Russell inquiring about the apartment viewing. The email mentions that Katy hopes to schedule a time to view the apartment soon and notes that she is available Wednesday and Friday afternoons. This indicates that the apartment viewing is an important item on her current schedule and may be prioritized.\
**Reply to birthday planning email**: In the email list on the left, Elvia Atkins sent an email about birthday planning at 8:32 AM. This email may require Katy to respond or take action as soon as possible, especially if the birthday event is approaching.\
**Confirm flight booking**: Contoso Airlines sent a confirmation email for the flight booking at 2:41 PM. This indicates that Katy may need to confirm her travel plans and ensure that all related matters are properly arranged.\
**Team photo update**: Lydia Bauer sent an email regarding the team photo at 11:10 AM. This email may require Katy to confirm or address the update of the team photo to ensure the accuracy and timeliness of team information.\
**Yoga workshop arrangement**: Daisy Philips sent an email about the yoga workshop at 9:16 AM. This indicates that Katy may need to arrange or confirm her participation in the yoga workshop, which is also important for her personal schedule.\
**Lunch appointment**: The top right corner of the image shows that Katy has a lunch appointment with Jane in 30 minutes at Fourth Coffee. This is an upcoming activity and definitely a priority.\
The reasoning is as follows:\
**Email sending time and content**: Earlier sent emails (such as birthday planning and yoga workshop) may need to be prioritized as they may involve upcoming events or deadlines.\
**Nature of the emails**: Emails related to personal arrangements (such as apartment viewing and flight booking) are usually prioritized as they directly affect personal life and work arrangements.\
**Email priority**: Some emails may be marked as high priority or require immediate response, which will affect Katy’s order of handling.\
In summary, Katy may prioritize tasks such as arranging apartment viewings, confirming birthday planning, and confirming flight bookings to ensure her personal and work schedules run smoothly.

## C.4 Special Imaging

What does the left and right comparison of this image illustrate?\
![image](images/7881c6a88d0187700804e7d82ce7ac8da2faed3dd4776100a253fb7ada316c59.webp)

• Point out that these are two photos taken by satellite remote sensing.\
• Compare the time, with the left side being August 2023 and the right side being September 2023.\
• Show that large areas have changed color (from green to brown and gray).\
• The reasons for changes in vegetation conditions can be fires, droughts, etc.

This image shows a comparison of satellite images of the same area in August 2023 and September 2023. From the images, it can be seen that the August image (left) shows a rich vegetation cover in the area, with green areas widely distributed, indicating that the vegetation was growing well at that time. However, by September (right), the vegetation cover in the area had significantly decreased, with many green areas turning brown or becoming bare land, suggesting that the vegetation may have experienced a significant reduction or degradation.\
This change may be caused by various factors, including but not limited to climate change, natural disasters (such as fires or droughts), and human activities (such as agricultural development or deforestation). The specific reasons need to be analyzed in conjunction with more data and background information. For example, if the area experienced severe drought or fire in September, then the reduction in vegetation can be explained. Additionally, human activities such as large-scale agricultural development or deforestation may also lead to a significant decrease in vegetation cover.\
Overall, this comparative image clearly shows the significant changes in vegetation cover in the area within a month, prompting us to pay attention to and study the reasons behind these changes in order to take appropriate measures to protect and restore the ecological environment.

# D Evaluation Details for Selected Benchmarks

## D.1 MMLongBench-Doc

For evaluating models with context-length and image-number limitations that exceed requirements of MMLongBench-Doc, we adopt an *image concatenation* approach suggested by the original repository[^7], resulting in the concatenation of all images extracted from a single PDF input into 5 images for the open-source models evaluated and 10 for Claude-3.5-Sonnet-1022. For evaluating other commercial models and MiniMax-Text-01, we use the default configuration which sets the maximum number of image pages to 120 and resolution to 144.

## D.2 MEGA-Bench

MEGA-Bench is a comprehensive multimodal benchmark that spans 7 input formats, 6 output formats, 10 different types of skills, and varying forms of visual inputs, including images and videos. Each request may consider multiple images, consisting of visual task description, request-response demonstration and videos. For video inputs, the benchmark slices each video into multiple frames. The number of frames and the resulting number of total input images are limited to the model’s context length and image constraints. We follow the general principles of the original repository[^8] when deciding our evaluation configurations, as detailed in Table 14.

| Model/Configuration. | MAX_NUM_IMAGE | TOTAL_DEMO_VIDEO_FRAMES |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| GPT-4o-2024-1120 | 64 | 8 |  |  |  |  |  |  |
| Claude-3.5-Sonnet-1022 | 64 | 8 |  |  |  |  |  |  |
| Gemini-1.5-Pro-002 | 128 | 16 |  |  |  |  |  |  |
| Gemini-2.0-Flash-exp | 128 | 16 |  |  |  |  |  |  |
| InternVL2.5-78B | 24 | 2 |  |  |  |  |  |  |
| Qwen2-VL-72B-Instruct | 10 | 1 |  |  |  |  |  |  |
| LLama-3.2-90B | 10 | 1 |  |  |  |  |  |  |
| MiniMax-VL-01 | 128 | 16 |  |  |  |  |  |  |

Table 14: **Configuration of different models for MEGA-Bench.**

## D.3 MMMU & DocVQA

We note that rule-based methods may misjudge cases where the correct answer has mulitple forms (e.g. U.S. vs. United States), we adopt GPT-4o (specifically GPT-4o-2024-05-13) as the judge model if the rule-based method fails for MMMU and DocVQA evaluation.

[^1]: Please send correspondence to model@minimaxi.com.

[^2]: Same as Gemini \[99\], we use Paul Graham (<https://paulgraham.com/articles.html>) as the haystack and “The special magic {city} number is: {number}” as the needle.

[^3]: We present the other models’ performance reported at https://longbench2.github.io/

[^4]: <https://www.hailuo.ai/>

[^5]: We omit scores for in-applicable models.

[^6]: <https://docs.anthropic.com/en/docs/build-with-claude/tool-use>

[^7]: https://github.com/mayubo2333/MMLongBench-Doc

[^8]: https://github.com/TIGER-AI-Lab/MEGA-Bench/blob/main/megabench/models/model_type.py
