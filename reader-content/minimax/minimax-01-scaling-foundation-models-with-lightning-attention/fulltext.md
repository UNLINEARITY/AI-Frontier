---
id: minimax:minimax-01-scaling-foundation-models-with-lightning-attention
title: MiniMax-01: Scaling Foundation Models with Lightning Attention
source_url: https://github.com/MiniMax-AI/MiniMax-01
source_sha256: e5fe73cf990aa81f8e2fa43f2a5b650418308b0a07e0c5e1a994287afa77c0f2
ocr_sha256: fb31425262a00cccb5127ba53acf0848f2e347eec043d76c7732828cf363130f
---

# MiniMax-01: Scaling Foundation Models with Lightning Attention

MiniMax $^{1}$

We introduce MiniMax-01 series, including MiniMax-Text-01 and MiniMax-VL-01, which are comparable to top-tier models while offering superior capabilities in processing longer contexts. The core lies in lightning attention and its efficient scaling. To maximize computational capacity, we integrate it with Mixture of Experts (MoE), creating a model with 32 experts and 456 billion total parameters, of which 45.9 billion are activated for each token. We develop an optimized parallel strategy and highly efficient computation-communication overlap techniques for MoE and lightning attention. This approach enables us to conduct efficient training and inference on models with hundreds of billions of parameters across contexts spanning millions of tokens. The context window of MiniMax-Text-01 can reach up to 1 million tokens during training and extrapolate to 4 million tokens during inference at an affordable cost. Our vision-language model, MiniMax-VL-01 is built through continued training with 512 billion vision-language tokens. Experiments on both standard and in-house benchmarks show that our models match the performance of state-of-the-art models like GPT-4o and Claude-3.5-Sonnet while offering a 20-32 times longer context window. We publicly release MiniMax-01 at https://github.com/MiniMax-AI.

![](images/1b16abe1dc6d07ec7c46da6380218da6a918b96ac74587379126dc91990468dd.webp)

![](images/66aff104d3be0db3351e1e08761f194e08717411efc643cdcd28d11e0e6d370c.webp)  
(b) Core multimodal benchmark performance

![](images/dd7dbdfbabdd08a1ff8c944a14cef96a209b78b7a20d5d8858d8e0bb75e3ba01.webp)  
(c) Long-context RULER performance

Figure 1 | Benchmark performance. (a) MiniMax-Text-01 on core text benchmarks. (b) MiniMax-VL-01 on core multimodal benchmarks. (c) MiniMax-Text-01 on the long-context RULER (Hsieh et al., 2024) benchmark. The performance of leading commercial and open-source models is presented for reference.

## 1 Introduction

Large Language Models (LLMs) (Anthropic, 2024; Dubey et al., 2024; Hurst et al., 2024; Team et al., 2024a) and Vision Language Models (VLMs) (Anthropic, 2024; Dubey et al., 2024; Hurst et al., 2024; Team et al., 2024a) have made rapid progress in recent years, excelling at tasks like knowledge Q&A, complex reasoning, mathematics, coding, and vision-language understanding. The context window for most models currently ranges from 32K to 256K tokens. However, these lengths often fall short of practical needs—whether using a professional book as context, assisting with an entire programming project, or maximizing the potential of in-context learning through many-shot examples.

Context window expansion in the past two years has primarily resulted from more powerful GPUs and better I/O-aware softmax attention implementation (Dao et al., 2022; Liu et al., 2024a). However, extending these windows further has proven challenging. This limitation arises from the inherent quadratic computational complexity of the transformer (Vaswani et al., 2017) architecture—further length extension causes computational demands to grow much faster than hardware capabilities can match. To address this challenge, researchers have proposed various methods for reducing the attention mechanism's computational complexity: sparse attention (Beltagy et al., 2020; Zaheer et al., 2020), linear attention (Qin et al., 2022a,b, 2024c), long convolutions (Qin et al., 2023a), state space models (the Mamba series) (Dao and Gu, 2024; Glorioso et al., 2024; Gu and Dao, 2024; Ren et al., 2024; Team et al., 2024b), and linear RNNs (Qin et al., 2023b, 2024d). Despite their theoretical promise, these innovations have seen limited adoption in commercial-scale models.

In this report, we aim to build a model that matches the performance of leading commercial models while providing a context window longer by an order of magnitude. This ambitious objective requires carefully balancing multiple factors: network architecture, data, and computation.

Our approach begins with selecting the most promising architecture, succeeded by the optimization of the underlying training and inference framework to ensure its support. For the network architecture, we required linear attention—not just theoretically sound but highly efficient in practice, especially with long contexts. After extensive experimentation, we settled on a hybrid architecture mainly using lightning attention (Qin et al., 2024b), an I/O-aware implementation of a linear attention variant (Qin et al., 2022a). In the architecture, one transformer block with softmax attention follows every seven transnormer blocks (Qin et al., 2022a) with lightning attention.

We determined the model's total parameters based on a practical constraint: the ability to process more than 1 million tokens on a single machine with up to 8 GPUs and 640GB memory using 8-bit quantization. To maximize parameter and computation capacity, we implemented a Mixture of Experts (MoE) (Fedus et al., 2022; Lepikhin et al., 2021). We comprehensively consider training resources, inference resources, and the final model performance, aiming to find a better balance among the three. Extensive experiments guided us toward the final model specifications: 456 billion parameters, 45.9 billion activations, and 32 experts.

Existing distributed training and inference frameworks are primarily optimized for softmax attention. However, our novel architecture, which integrates lightning attention, softmax attention, and MoE, necessitates a complete redesign of both our training and inference frameworks. Furthermore, the framework must possess the capability to support the training and inference of models with hundreds of billions of parameters and context windows extending over millions of tokens. To this end, we implement the all-to-all communication in MoE using expert parallel (EP) and expert tensor parallel (ETP). It aims to minimize the overhead associated with inter-GPU communication. To facilitate context windows with unlimited expansion, we design varlen ring attention to reduce the redundancy in computation and the improved version of Linear Attention Sequence Parallelism (LASP) (Sun et al., 2024) to fully utilize the device's parallel capabilities. Additionally, we have implemented a comprehensive set of CUDA kernels tailored for lightning attention inference, achieving over 75% Model Flops Utilization (MFU) (Chowdhery et al., 2023) end-to-end on the Nvidia H20.

Building upon the architecture design and computation optimizations, we train our foundational language model, MiniMax-Text-01. Our pre-training process began with curating a diverse and high-quality corpus through rigorous data cleaning, reward-based quality enhancement, and better

![](images/987505beb67b1cc04335d6d0ee7f39f16e82b2ed968f179c4d261d3ef8ae44a5.webp)  
Figure 2 | Prefilling latency of different models. The MiniMax-Text-01 and Llama3-70B models are tested on H800 GPUs with tensor parallelism set to 8, utilizing a custom inference framework with 8-bit weight-only quantization (W8A16). Other models are tested through their official APIs. Within the maximum length supported by each model, a sufficient number of uniformly distributed points were selected for testing. After removing outliers, the data is fitted with a quadratic function.

data mixture balancing, validated through systematic repetition-aware testing. To fully utilize the architecture's long-context capability, we introduce in-depth analysis of the hyperparameters and propose a three-stage training procedure, successfully extending the context window to one million tokens. During the alignment phase, we incentivize the model's various capabilities through precisely tuned reward dimensions and multi-stage training methodology, especially in the areas of long-context and real-world scenarios. Subsequently, we augment our language model with visual capabilities by integrating a lightweight Vision Transformer (ViT) (Dosovitskiy et al., 2021) module, thereby creating our vision-language model, MiniMax-VL-01. MiniMax-VL-01 undergoes additional training with 512 billion vision-language tokens, utilizing a four-stage training process. The final stage of this training is specifically designed to optimize the user experience.

Comprehensive evaluations on core academic benchmarks demonstrate that both models attain performance levels comparable to those of closed-source top-tier models in both text and vision-language tasks, as illustrated in Figure 1 (a,b). For contexts longer than 200k, our model performs significantly better,

as shown in Figure 1 (c). In addition to academic benchmarks, we also assess the models' performance using in-house benchmarks derived from real-world usage and show that our model is top-tier in those scenarios. In addition to its performance, our model exhibits significant advantages in prefilling latency, attributed to its novel architecture, as illustrated in Figure 2.

We summarize our contributions as follows:

1. We build a model that rivals the top-tier closed-source models on standard academic benchmarks. Furthermore, this model supports context inputs of up to 4 million tokens, showcasing outstanding performance in long-context evaluations.

2. We demonstrate the first successful large-scale implementation of linear attention. While linear attention has been studied before, it has never been deployed at this scale. We provide comprehensive details on our algorithm design and engineering optimizations.

3. We outline a practical approach and experimental methodology for the exploration of various models, datasets, evaluations, and algorithms, which may serve as a valuable reference.

4. We publicly release the weights and offer a cost-effective API, aiming to help others develop

models that push beyond current limitations.

## 2 Model Architecture

In this section, we present the design of our network architecture. To achieve optimal performance within constrained resources and better handle longer sequences, we adopt MoE approach and employ linear attention as much as possible instead of the traditional softmax attention used in standard transformers.

To facilitate a more intuitive understanding, we illustrate the main architecture in Figure 3. Our design follows the Transformer-style block, with each comprises a channel mixer (an attention block) and a feature mixer (an MLP block). We employ two types of channel mixers: lightning attention and softmax attention. The feature mixer is an MoE that incorporates multiple feed-forward networks (FFNs). To ensure load balancing in the MoE blocks, we propose a novel load balancing strategy inspired by GShard (Lepikhin et al., 2021), which we refer to the global router. This strategy is

tionally, DeepNorm (Wang et al., 2024a) is integrated to enhance overall performance.

The final MiniMax-Text-01 architecture integrates both linear attention and softmax attention mechanisms in a structured pattern. Specifically, a transformber block with softmax attention is positioned after every 7 transnormer blocks (Qin et al., 2022a) of linear attention, leading to a total of 80 layers. Each attention module is composed of 64 heads, each with a head dimension of 128. The softmax attention layers employ Group Query Attention (GQA) (Ainslie et al., 2023) with a group size of 8. Rotary Position Embedding (RoPE) (Su et al., 2024) is applied to half of the attention head dimension, with a base frequency set to 10,000. The model's hidden size is configured to 6144, and each layer incorporates 32 experts with a top-2 routing strategy. The feed-forward network within each expert has a hidden dimension of 9216. In total, MiniMax-Text-01 compromises 456 billion parameters, of which 45.9 billion are activated for each processed token.

![](images/52ea48395428f3c89702a2d8ad45790731cb995155baf2c82acf761af9a9c2d6.webp)  
Figure 3 | The architecture of MiniMax-Text-01.

In the subsequent sections, we will delve into our considerations regarding the model architecture, i.e., the integration of different attention mechanisms, the synergy between MoE and linear attention, the rationale behind hyperparameter selection, and the methodology for determining the model's size based on scaling laws.

### 2.1 Mixture of Experts

MoE provides a pathway to enhance both scalability and efficiency compared to the dense version. Typically, MoE is a substitute for the feed forward networks (FFN) in feature-mixer layers (Fedus et al., 2022; Lepikhin et al., 2021), which consists of multiple FFN experts, where each token is routed to one or more of these experts. Specifically, for an input token $x_{t}$, its corresponding output hidden state $h_{t}$ is calculated as:

![](images/69ae9a40bc25d044f43e2ff2ed94a841dd239f75182cb07cd01bf453ba0cfa64.webp)  
Figure 4 | Isoflop Comparison: MoE vs. Dense on various benchmarks. Both models are trained on 1 trillion tokens. The gray dashed lines indicate the difference in the computation required for the two models to achieve the same performance.

$$
\mathbf {h} _ {t} = \sum_ {i = 1} ^ {E} \operatorname{Softmax} _ {i} \left(\operatorname{TopK} \left(\mathbf {x} _ {t} \cdot \mathbf {W} _ {g}\right)\right) \cdot \operatorname{FFN} _ {i} \left(\mathbf {x} _ {t}\right),\tag{1}
$$

where E represents the total number of experts, $W_{g}$ is the weight of the gate, $FFN_{i}$ stands for the i-th expert, and $\text{TopK}(\cdot)$ denotes the operation that preserves the top k scores among all E experts while setting the remaining scores to $-\infty$.

The training of MoE based LLMs can be categorized into token-drop and dropless. We adopt the token-drop strategy to improve training efficiency. With this approach, each expert is assigned a capacity limit specifying the maximum number of tokens it can handle. Once this capacity is reached, any additional token routed to that expert is discarded.

To assess the effectiveness of the MoE architecture, we conduct a comparative study between a dense model with 7 billion parameters and an MoE model with 2 billion activation parameters out of a total of 24 billion parameters. The results, as illustrated in Figure 4, demonstrate that the MoE model significantly outperforms the dense model under the same computational budget on various benchmarks, including HellaSwag (Zellers et al., 2019), WinoGrande (Sakaguchi et al., 2021), Natural Questions (Kwiatkowski et al., 2019), PIQA (Bisk et al., 2020) and TriviaQA (Joshi et al., 2017). When scaling up to larger models, we encounter the challenge of routing collapse, which arises due to the concentrated distribution of tokens designated for allocation. To mitigate this issue, we incorporate a simple global routing strategy to the GShard (Lepikhin et al., 2021) auxiliary loss for better load balancing.

Auxiliary Loss. To ensure differentiability, the auxiliary loss is defined as $L_{aux} = \alpha_{aux} \cdot \frac{1}{E} \sum_{i=1}^{E} f_i \cdot m_i$, where $\alpha_{aux}$ represents the coefficient of the auxiliary loss, $f_i$ denotes the fraction of tokens assigned to the i-th expert, and $m_i$ is the average routing probability of expert i.

Global Router. The GPU memory size constrains the micro batch size in LLM training, leading to substantial fluctuations in the token distribution within individual Expert Parallel (EP) groups. Moreover, token distributions vary across different EP groups, potentially resulting in load imbalances where experts in one EP group may be overloaded while those in another are underutilized. To address this, we implement a global token dispatching strategy across EP groups. Specifically, we introduce an additional allgather communication step to synchronize the number of tokens awaiting processing by each expert before dispatching tokens across different EP groups. Under the same capacity constraints, this global routing mechanism can effectively reduce the overall token drop rate, thereby ensuring training stability.

![](images/6dbb3cbcb1823da3ed7883f4c4d9d64a3ec8db1a58bcd2c0b99ef71abb22cab4.webp)

![](images/52ee7c0a817f6e1979587bb122df45a6888163b99259ca53fe19dfd4fb613b4b.webp)  
Figure 5 | Illustration of the computations for softmax attention (left) and linear attention (right). The input length is N and feature dimension is d, with $d \ll N$. Tensors in the same box are associated with computation. The linearized formulation allows $O(N)$ time and space complexity.

### 2.2 Linear Attention

Linear attention utilizes the “right product kernel trick” to transform quadratic computational complexity into linear complexity, as illustrated in Figure 5. By taking TransNormer (Qin et al., 2022a) as an example, the NormAttention mechanism can be written as:

$$
\mathbf {O} = \operatorname{Norm} \left(\left(\mathbf {Q K} ^ {\top}\right) \mathbf {V}\right),\tag{2}
$$

where Q, K, and $V \in R^{n \times d}$ are the query, key, and value matrices, respectively, with n for sequence length and d for feature dimension. The equation can be transformed into its linear variant using right matrix multiplication:

$$
\mathbf {O} = \operatorname{Norm} (\mathbf {Q} (\mathbf {K} ^ {\top} \mathbf {V})),\tag{3}
$$

The linear formulation facilitates efficient recurrent prediction with a training complexity of $O(nd^{2})$. Furthermore, linear attention ensures a constant computational complexity of $O(d^{2})$, irrespective of the sequence length. This is accomplished by recurrently updating the term $K^{\top}V$, thereby obviating the need for repetitive computation of the entire attention matrix. In contrast, softmax attention incurs a complexity of $O(nd^{2})$ during inference.

When addressing causal language modeling tasks, the efficacy of the right product is compromised, necessitating the computation of cumsum (Hua et al., 2022). This limitation impedes the realization of highly efficient parallel computation, which likely explains why, despite being proposed by Brébisson et al. (de Brébisson and Vincent, 2016) nine years ago, none of the current leading open-source LLMs—including LLaMA3 (Dubey et al., 2024), Qwen2.5 (Yang et al., 2024), DeepSeekV3 (DeepSeekAI, 2024), and Mistral (Jiang et al., 2023)—have adopted this linear attention mechanism.

#### 2.2.1 Lightning Attention

Lightning attention (Qin et al., 2024b,c) represents an I/O-aware, optimized implementation of TransNormer (Qin et al., 2022a). This approach identifies the primary bottleneck in the computational efficiency of existing linear attention mechanisms: the slow cumsum operation inherent in causal language modeling. To alleviate this problem, Lightning Attention proposes a novel tiling technique that effectively circumvents the cumsum operation. The key innovation lies in the strategic division of the attention calculation into two distinct components: intra-block and inter-block computations. The left product attention calculation is employed for intra-block operations, while the right product is utilized for inter-block operations. This division is crucial because the intra-blocks can be significantly reduced in size, thereby ensuring that the overall computational complexity remains linear.

Note that the lightning attention was originally proposed by our team members in Qin et al. (2024c), we recall some of the core processes to elucidate why it can achieve theoretical linear complexity in practice for the sake of completeness. In the interest of analytical tractability, we deliberately omit the consideration of normalization, sigmoid linear unit (SiLU) activation, and gating mechanisms in the following derivation.

Let us start with the forward pass in lightning attention. The left product in causal attention calculation is defined as:

$$
\mathbf {O} = [ (\mathbf {Q K} ^ {\top}) \odot \mathbf {M} ] \mathbf {V}\tag{4}
$$

where $M_{ts} = 1$ if $t \geq s$, otherwise 0. The right product operation can be computed in a recursive formula as:

$$
\mathbf {k} \mathbf {v} _ {0} = \mathbf {0}, \mathbf {k} \mathbf {v} _ {t} = \mathbf {k} \mathbf {v} _ {t - 1} + \mathbf {k} _ {t} \mathbf {v} _ {t} ^ {\top}, \mathbf {o} _ {t} ^ {\top} = \mathbf {q} _ {t} ^ {\top} \mathbf {k} \mathbf {v} _ {t}.\tag{5}
$$

It is important to note that while Eq. 5 exhibits linear computational complexity, it is inherently unparallelizable.

The fundamental concept underlying the implementation of lightning attention involves the utilization of a tiling technique to compute attention scores. Specifically, the matrices Q, K, V are partitioned into two distinct blocks along the row dimension:

$$
\mathbf {X} = \left[ \begin{array}{c} \mathbf {X} _ {1} \\ \mathbf {X} _ {2} \end{array} \right], \mathbf {X} _ {1} \in \mathbb {R} ^ {m \times d}, \mathbf {X} _ {2} \in \mathbb {R} ^ {(n - m) \times d}, \mathbf {X} \in \{\mathbf {Q}, \mathbf {K}, \mathbf {V} \}.
$$

By unfolding Eq. 4, we obtain the following expression (noting that $kv_{0}=0$ ):

$$
\mathbf {k} \mathbf {v} _ {s} = \mathbf {k} \mathbf {v} _ {0} + \sum_ {j = 1} ^ {s} \mathbf {k} _ {j} \mathbf {v} _ {j} ^ {\top}, s = 1, \dots , m. \quad \mathbf {o} _ {s} ^ {\top} = \mathbf {q} _ {s} ^ {\top} \mathbf {k} \mathbf {v} _ {s} = \mathbf {q} _ {s} ^ {\top} \mathbf {k} \mathbf {v} _ {0} + \mathbf {q} _ {s} ^ {\top} \sum_ {j = 1} ^ {s} \mathbf {k} _ {j} \mathbf {v} _ {j} ^ {\top}.\tag{6}
$$

Rewrite it in block form, we have:

$$
\mathbf {O} _ {1} = \mathbf {Q} _ {1} \mathbf {k v} _ {0} + [ (\mathbf {Q} _ {1} \mathbf {K} _ {1} ^ {\top}) \odot \mathbf {M} ] \mathbf {V} _ {1} \triangleq \mathbf {Q} _ {1} \mathbf {K V} _ {0} + [ (\mathbf {Q} _ {1} \mathbf {K} _ {1} ^ {\top}) \odot \mathbf {M} ] \mathbf {V} _ {1}.\tag{7}
$$

As shown, the intra-block $[(\mathbf{Q}_{1}\mathbf{K}_{1}^{\top})\odot\mathbf{M}]\mathbf{V}_{1}$ can use the left product and the inter-block $Q_{1}KV_{0}$ can use the right product. Note that the intra-block can be further divided using the same strategy:

$$
\mathbf {k} \mathbf {v} _ {m + t} = \mathbf {k} \mathbf {v} _ {m} + \sum_ {j = m + 1} ^ {m + t} \mathbf {k} _ {j} \mathbf {v} _ {j} ^ {\top}, t = 1, \ldots , n - m, \mathbf {o} _ {m + t} ^ {\top} = \mathbf {q} _ {m + t} ^ {\top} \mathbf {k} \mathbf {v} _ {m + t},\tag{8}
$$

$$
\mathbf {O} _ {2} = \mathbf {Q} _ {2} \mathbf {k v} _ {m} + [ (\mathbf {Q} _ {2} \mathbf {K} _ {2} ^ {\top}) \odot \mathbf {M} ] \mathbf {V} _ {2} \triangleq \mathbf {Q} _ {2} \mathbf {K V} _ {1} + [ (\mathbf {Q} _ {2} \mathbf {K} _ {2} ^ {\top}) \odot \mathbf {M} ] \mathbf {V} _ {2}.
$$

To compute the second block, we use $KV_{1} = kv_{m}$, which can be computed by:

$$
\mathbf {K V} _ {1} = \mathbf {K V} _ {0} + \sum_ {j = 1} ^ {m} \mathbf {k} _ {m} \mathbf {v} _ {m} ^ {\top} = \mathbf {K V} _ {0} + \mathbf {K} _ {1} ^ {\top} \mathbf {V} _ {1}.\tag{9}
$$

where $KV_{0} = kv_{0}$. By recursively applying the aforementioned strategy of partitioning the matrix into multiple blocks, the practical computational complexity can be reduced to linear. The final time complexity of lightning attention is $O(nd^{2} + nBd)$, where B is the block size. Algorithm 1 illustrates the IO-aware implementation of lightning attention forward pass.

```txt
Algorithm 1 Lightning Attention Forward Pass

Input: Q, K, V ∈ R^{n×d}, block sizes B.

Divide X into T = n/B blocks X1, X2, ...X_T of size B × d each, where X ∈ {Q, K, V, O}.

Initialize mask M ∈ R^{B×B}, where M_ts = 1, if t ≥ s, else 0.

Initialize KV = 0 ∈ R^{d×d}.

for t = 1, ..., T do

    Load Q_t, K_t, V_t ∈ R^{B×d} from HBM to on-chip SRAM.

    On chip, compute O_intra = [(Q_t K_t^T) ⊙ M]V_t.

    On chip, compute O_inter = Q_t(KV).

    On chip, compute KV = KV + K_t^T V_t.

    Write O_t = O_intra + O_inter to HBM as the t-th block of O.

end for

Return O.
```

#### 2.2.2 Effectiveness of Lightning Attention

Although lightning attention demonstrates promise and competitive performance in small-scale experiments, its scaling behavior and capability in the downstream tasks under large-scale settings remain unexplored. To mitigate the gap, we conduct a series of scaling experiments to evaluate the scalability of the lightning attention mechanism in comparison to softmax attention, meanwhile verifying the performance on the extensive downstream tasks. It is noteworthy that during our experiments, we observed that lightning attention demonstrates limited retrieval capabilities. This finding inspired us to explore a hybrid approach (Hybrid-lightning) that takes the advantages of both lightning and softmax attention to enhance retrieval performance by substituting lightning attention with softmax attention at intervals of every eight layers.

We adhere to the FLOPs calculation methodology established by Kaplan et al. (2020). For the purpose of our analysis, we define the following variables: l (number of layers), d (model dimension), h (number of attention heads), b (batch size) and n (sequence length). The checklist of model parameters and FLOPs is presented in Table 1.

Table 1 | Model Parameters and FLOPs Comparisons Across Architectures. For scaling law calculations, embedding parameters and other subleading terms are excluded to improve alignment with fitted results.

<table><tr><td>Architecture</td><td>Parameter count</td><td>FLOPs count</td></tr><tr><td>Softmax Attention</td><td> $12ld^{2}$ </td><td> $72bnld^{2}(1 + \frac{n}{6d} + \frac{5}{18d})$ </td></tr><tr><td>Lightning Attention</td><td> $12ld^{2} + 2ld^{2}/h$ </td><td> $72bnld^{2}(1 + \frac{1}{2h} + \frac{5}{18d})$ </td></tr><tr><td>Hybrid-lightning</td><td> $12ld^{2} + 7ld^{2}/4h$ </td><td> $72bnld^{2}(1 + \frac{n}{48d} + \frac{7}{16h} + \frac{5}{18d})$ </td></tr></table>

##### 2.2.2.1 Experimental Setup

We conducted training on softmax (equipped with FlashAttention-2 (Dao, 2024)), lightning attention, and hybrid-lightning attention models across various scales: 70 million, 160 million, 410 million, 1 billion, 3 billion, and 7 billion parameters. Each model was trained on a dataset consisting of up to 300 billion tokens, with a context length of 8192. Our training methodology follows the approach proposed by Chinchilla (Hoffmann et al., 2022), where the training loss serves as a direct indicator of test performance. For each model architecture and training sequence length, we maintained a uniform global batch size of 4 million tokens. The Adam optimizer was employed, configured with a learning rate of 3e-4 and a weight decay of 0.1. A fixed learning rate scheduler was applied across all experiments due to constrained computational resources.

Table 2 | Summary of Scaling Laws: It shows the relationships between loss (L), optimal model size ( $N_{opt}$ ), and optimal dataset size ( $D_{opt}$ ) as functions of computational budget (C). It reveals that, given the same budget, the hybrid model uses more parameters and tokens but achieves lower loss.

<table><tr><td>Arch</td><td> $L(C)$ </td><td> $N_{opt}(C)$ </td><td> $D_{opt}(C)$ </td></tr><tr><td>Softmax Attention</td><td> $3.7087C^{-0.0798}$ </td><td> $(1.82 \times 10^{8})C^{0.7118}$ </td><td> $(2.56 \times 10^{10})C^{0.5102}$ </td></tr><tr><td>Lightning Attention</td><td> $3.5391C^{-0.0768}$ </td><td> $(2.74 \times 10^{8})C^{0.6470}$ </td><td> $(4.43 \times 10^{10})C^{0.4684}$ </td></tr><tr><td>Hybrid-lightning</td><td> $3.4797C^{-0.0763}$ </td><td> $(2.57 \times 10^{8})C^{0.6670}$ </td><td> $(3.70 \times 10^{10})C^{0.4707}$ </td></tr></table>

![](images/0aad2b99e51fc9f8bd82cac8cf798eab8674e371114f842e01506f967850cc31.webp)

![](images/1ea1a080a5a34420c52da2515817d301be8a2c291334b3800dfb096ab342fa57.webp)

![](images/e18d5636f67d47e83241f556d47dd51064b505bc5cd23a4c6af44439b069864d.webp)  
Figure 6 | Summary of Scaling Laws. Training curves (left) span models from 70M to 7B parameters. Optimal model size (center) and training tokens (right) are derived based on a specified compute budget estimation.

We employ a diverse set of evaluation benchmarks, including BoolQ (Clark et al., 2019), PIQA (Bisk et al., 2020), SIQA (Sap et al., 2019), HellaSwag (Zellers et al., 2019), WinoGrande (Sakaguchi et al., 2021), ARC (both easy and challenge variants) (Clark et al., 2018), OpenBookQA (Mihaylov et al., 2018), Needle in A Haystack (NIAH) (Shen et al., 2024), and SCROLLS (Shaham et al., 2022). Each benchmark assesses distinct capabilities of the models.

##### 2.2.2.2 Scaling Laws

We fit the scaling curves based on our experiments over the above mentioned settings, where we alter the model size $(N)$ and dataset size $(D)$ for different computational budget $(C)$ and observe the corresponding training loss $(L)$ that serving as an estimator of test loss. We begin by establishing power-law relationships between L and C, following Chinchilla's methodology (Hoffmann et al., 2022). Using the fitted curve, we derive coefficients for optimal model size $N_{opt} \propto C^{a}$ and optimal dataset size $D_{opt} \propto C^{b}$. The original scaling laws (Kaplan et al., 2020) use $L(X) = (X_{0}/X)^{\alpha_{X}}$, while subsequent studies (Clark et al., 2022; Gao et al., 2024; Henighan et al., 2020; Hoffmann et al., 2022) employ $L(X) = \epsilon + (X_{0}/X)^{\alpha_{X}}$ for better fitting, where $\epsilon$ denotes the irreducible loss. For simplicity, we unify these forms into $L(X) = \beta_{X} X^{\alpha_{X}}$, facilitating a direct comparison of scaling capabilities based on $\alpha_{X}$ and $\beta_{X}$. The summary of scaling laws is shown in Table 2 and Figure 6. It can be intuitively understood that given the same computational budget, models with lightning attention tend to utilize more parameters and tokens, yet they achieve a lower loss compared to models with pure softmax attention.

![](images/cd19fda960878caea539550fef526a1f530b0f44032abbaacf1fe6d1fd2d2971.webp)  
Figure 7 | Larger models and hybrid-lightning attention achieve the best performance across benchmarks. Performance is evaluated on CSR (Common Sense Reasoning), NIAH (Needle in a Haystack), and SCROLLS benchmarks using three attention mechanism models from 410M to 7B parameters.

##### 2.2.2.3 Performance on Downstream Task.

We present the benchmark results of downstream tasks in Figure 7. Lightning attention demonstrates comparable performance across most downstream tasks, with the exception of NIAH. This indicates that linear attention exhibits similar language modeling capabilities to Transformer models but falls short in retrieval tasks, rendering it unsuitable for LLMs. However, the hybrid-lightning attention not only matches but surpasses the retrieval and extrapolation capabilities of softmax attention, making it well-suited for in-context learning in LLMs.

##### 2.2.2.4 Speed.

We assess the end-to-end training speed of softmax attention, lightning attention, and hybrid-lightning models with 3 billion parameters by measuring the tokens processed per GPU per second (TGS). For completeness, we also included popular linear models such as HGRN2 and Mamba2 in our evaluation. For the speed benchmark, the training context length was gradually increased until reaching the out-of-memory limit on a single-node H800 GPUs. As illustrated in Fig. 8, lightning attention achieves a constant training speed irrespective of the sequence length and is the sole linear model that outperforms FlashAttention2.

![](images/bb9d03cdeee048f402bb6b6291b4c3a8c3a571b5143df60c2fb25bba2a43a368.webp)

Figure 8 | The training speed of various attention mechanisms, including softmax, lightning, hybrid-lightning, HGRN2, and Mamba2, was benchmarked across sequence lengths ranging from 1,024 to 65,536. Performance was measured in terms of training speed, reported as tokens processed per GPU per second (TGS).

#### 2.2.3 Hybrid Architecture

Our preliminary experiments with the hybrid architecture have yielded promising results, motivating us to delve deeper into its potential through two variants: hybrid-cosformer2 and hybrid-hgrn2. In the hybrid-cosformer2 model, we replace the linear attention layers in the cosformer2 architecture with softmax attention layers at intervals of every eight layers. This substitution strategy is similarly applied in the hybrid-hgrn2 model. We conduct experiments using consistent setups to evaluate the downstream performance of these alternatives. Our findings, as summarized in Table 3, indicate that the hybrid-lightning model achieves the best performance.

Table 3 | Benchmarking various hybrid-linear models with 1 Billion Parameters. We present the average CSR score, weighted average accuracy for NIAH, and the average SCROLLS score. Higher scores indicate better performance across all tasks. Abbreviations: TGS (token per gpu per second), HS (HellaSwag), WG (WinoGrande), OBQA (OpenBookQA), NIAH, and SCR (SCROLLS).

<table><tr><td>Hybrid-linear Arch.</td><td>TGS ↑</td><td>PIQA↑</td><td>HS↑</td><td>WG↑</td><td>ARC-E↑</td><td>ARC-C↑</td><td>OBQA↑</td><td>CSR ↑</td><td>NIAH ↑</td><td>SCR ↑</td></tr><tr><td>Hybrid-cosformer2</td><td>23.3K</td><td>70.29</td><td>45.63</td><td>51.46</td><td>55.77</td><td>26.11</td><td>30.60</td><td>46.64</td><td>43.6</td><td>10.9</td></tr><tr><td>Hybrid-hgrn2</td><td>29.5K</td><td>70.89</td><td>51.23</td><td>56.51</td><td>59.68</td><td>28.50</td><td>32.40</td><td>49.87</td><td>91.8</td><td>10.8</td></tr><tr><td>Hybrid-lightning</td><td>33.4K</td><td>70.73</td><td>50.41</td><td>55.80</td><td>59.93</td><td>27.65</td><td>32.80</td><td>49.55</td><td>95.7</td><td>13.3</td></tr></table>

In addition to linear models, sliding window attention can also achieve linear computational complexity by appropriately adjusting the window size. As it is grounded in softmax attention, it serves as a robust baseline for evaluating linear architectures. Therefore, we incorporated the hybrid-window approach by replacing the sliding window attention with full softmax attention every eight layers. We evaluated various window sizes of SWA ranging from 256 to 1024. Our results indicate that larger window sizes lead to slower training speeds compared to the hybrid-lightning model. To compare these models under equivalent speed conditions, we did not consider window sizes larger than 1024. As shown in Table 4, the hybrid-lightning model outperforms all other models across all metrics, particularly excelling in the NIAH benchmark.

Table 4 | Benchmark comparison of hybrid-lightning and hybrid-window Models. Metrics include average CSR score, weighted NIAH accuracy, and average SCROLLS score. Higher scores indicate better performance across all tasks. Abbreviations: PS (parameter size, billion), W.S. (window size of SWA), HS (HellaSwag), WG (WinoGrande), OBQA (OpenBookQA), NIAH, SCR (SCROLLS), TGS (token per gpu per second).

<table><tr><td>P.S</td><td>Arch.</td><td>W.S.</td><td>TGS ↑</td><td>PIQA↑</td><td>HS↑</td><td>WG↑</td><td>ARC-E↑</td><td>ARC-C↑</td><td>OBQA↑</td><td>CSR ↑</td><td>NIAH ↑</td><td>SCR↑</td></tr><tr><td rowspan="4">1B</td><td rowspan="3">Hybrid-window</td><td>256</td><td>35.6K</td><td>70.29</td><td>48.68</td><td>53.35</td><td>57.95</td><td>28.75</td><td>32.60</td><td>48.61</td><td>46.8</td><td>10.6</td></tr><tr><td>512</td><td>35.1K</td><td>70.95</td><td>48.19</td><td>52.33</td><td>57.53</td><td>27.22</td><td>30.00</td><td>47.70</td><td>25.7</td><td>11.9</td></tr><tr><td>1024</td><td>33.6K</td><td>69.75</td><td>47.80</td><td>53.12</td><td>57.53</td><td>28.33</td><td>31.60</td><td>48.02</td><td>53.9</td><td>10.6</td></tr><tr><td colspan="2">Hybrid-lightning</td><td>33.4K</td><td>70.73</td><td>50.41</td><td>55.80</td><td>59.93</td><td>27.65</td><td>32.80</td><td>49.55</td><td>95.7</td><td>13.3</td></tr><tr><td rowspan="4">3B</td><td rowspan="3">Hybrid-window</td><td>256</td><td>16.1K</td><td>73.83</td><td>59.70</td><td>59.59</td><td>64.10</td><td>33.62</td><td>35.00</td><td>54.31</td><td>40.9</td><td>14.2</td></tr><tr><td>512</td><td>15.8K</td><td>73.29</td><td>60.00</td><td>59.04</td><td>62.96</td><td>32.51</td><td>36.00</td><td>53.97</td><td>57.9</td><td>14.2</td></tr><tr><td>1024</td><td>15.4K</td><td>74.27</td><td>59.02</td><td>57.85</td><td>64.56</td><td>31.91</td><td>33.00</td><td>53.44</td><td>41.6</td><td>13.3</td></tr><tr><td colspan="2">Hybrid-lightning</td><td>15.1K</td><td>74.21</td><td>61.06</td><td>59.51</td><td>65.49</td><td>34.90</td><td>35.80</td><td>55.16</td><td>98.0</td><td>14.7</td></tr></table>

#### 2.2.4 Discussion

Based on our analysis of scaling law experiment, downstream performance and speed comparison, we conclude that while pure linear attention models are computationally efficient, they are not suitable for LLMs. This is due to their inherent inability to perform retrieval, a capability that is essential for in-context learning. In contrast, our hybrid model not only matches but also surpasses softmax attention in both retrieval and extrapolation tasks. This outcome is somewhat counterintuitive. To understand this phenomenon, consider the following explanation of softmax attention:

$$
\mathbf {O} = \mathrm{Softmax} (\mathbf {Q K} ^ {\top} / \sqrt {d}) \mathbf {V}.\tag{10}
$$

It can be rewritten into a linear recurrent form as:

$$
s _ {t} ^ {0} = 0, \quad s _ {t} ^ {j} = s _ {t} ^ {j - 1} + \exp (\mathbf {q} _ {t} \mathbf {k} _ {j} ^ {T} / \sqrt {d}), \quad \mathbf {o} _ {t} ^ {j} = (s _ {t} ^ {j - 1} / s _ {t} ^ {j}) \mathbf {o} _ {t} ^ {j - 1} + (1 - s _ {t} ^ {j - 1} / s _ {t} ^ {j}) \mathbf {v} _ {j}, \quad \mathbf {o} _ {t} = \mathbf {o} _ {t} ^ {t}, j = 1, \ldots , t.\tag{11}
$$

Note that the linear recurrence form of lightning attention is as follows:

$$
\mathbf {k} \mathbf {v} _ {0} = 0, \quad \mathbf {k} \mathbf {v} _ {j} = \mathbf {k} \mathbf {v} _ {j - 1} + \mathbf {k} _ {j} \mathbf {v} _ {j} ^ {\top} \quad \mathbf {o} _ {j} = \mathbf {k} \mathbf {v} _ {j} ^ {\top} \mathbf {q} _ {j}, j = 1, \dots , t.\tag{12}
$$

The softmax attention mechanism can be interpreted as a linear RNN (Qin et al., 2024a). At each time step t, the hidden state is recalculated starting from the initial time $t_{0} = 1$, a process often described as "Going Through a Book." This method enables the model to accurately retain input information by systematically revisiting previous data. In contrast, linear models lack this recomputation process, which hinders their ability to effectively retain input data.

Let us define the capacity of an RNN as the size of its recurrent state. Upon closer examination of Eq. 11, we can deduce that the capacity of softmax attention is $O(d)$. In contrast, as illustrated in Eq. 12, the capacity of lightning attention is $O(d^{2}/h)$. Given that d > h, it follows that lightning attention possesses a larger capacity than softmax attention. Consequently, the hybrid-lightning model exhibits superior retrieval and extrapolation capabilities compared to models relying solely on softmax attention.

### 2.3 Module Ablations in MoE

Based on the conclusions from previous sections, we conduct two additional sets of ablation experiments to validate module choices within the MoE architecture on a larger scale: (1) Hybrid-lightning attention versus softmax attention: To verify the advantages of the hybrid lightning attention in the MoE. (2) Pre-Layer Normalization versus Post-Layer Normalization: In our hybrid architecture, the effective depth of the model plays a significant role. Thus, we expect to find a better normalization algorithm for the deep model.

Hybrid-lightning Attention versus Softmax Attention. We perform a small-scale comparative analysis between softmax attention and hybrid-lightning attention within the MoE architecture. Specifically, we use a 28 billion parameter MoE with 5 billion activation parameters that utilize softmax attention as the base model. For every 8 consecutive layers in the base model, we systematically replace softmax attention with lightning attention in the first 7 layers. Both the base model and the modified model are trained on 1 trillion tokens. As shown in Table 5, the results reveal that substituting certain softmax attention layers with lightning attention improves accuracy across most benchmarks.

Pre Layer Normalization versus Post Layer Normalization. Pre Layer Normalization(Baevski and Auli, 2018; Child et al., 2019; Wang et al., 2019) (PreNorm), which applies normalization layers before residual connections and attention mechanisms, has demonstrated enhanced stability and performance in LLMs. Since PreNorm allows gradients to flow more directly from the output to the input through residual connections, bypassing the sub-layers to a certain extent, it reduces the effective depth of the model. In contrast, Post Layer Normalization(Wang et al., 2019) (PostNorm) applies normalization after the residual connection and attention mechanisms, thereby preserving the model's effective depth. However, PostNorm can be prone to vanishing and exploding gradients, presenting significant challenges in training LLMs. Most existing LLMs predominantly use PreNorm, as the performance differences between wider and deeper networks in the conventional Transformer architecture are often negligible, and training stability is prioritized.

The experiments are performed on models with 9.3 billion activation parameters and a total of 60 billion parameters, each consisting of 48 layers that employ different normalization methods. Both models are trained on 500 billion tokens. For PostNorm, we utilize DeepNorm (Wang et al., 2024a) to ensure more stable training. As illustrated in Table 5, PostNorm consistently outperforms PreNorm across all evaluated metrics.

Table 5 | Module Ablations. Abbreviations: BBH (BIG-Bench Hard), DROP (Discrete Reasoning Over Paragraphs), MMLU (Massive Multitask Language Understanding), CMMLU (Massive Multitask Language Understanding in Chinese), GSM8k (Grade School Math 8K), ARC-C (Arc-Challenge), WG (WinoGrande).

<table><tr><td>Arch.</td><td>BBH ↑</td><td>DROP ↑</td><td>MMLU ↑</td><td>CMMLU ↑</td><td>MATH ↑</td><td>GSM8k ↑</td><td>ARC-C ↑</td><td>WG ↑</td></tr><tr><td>Softmax</td><td>28.2</td><td>27.4</td><td>49.3</td><td>47.3</td><td>4.6</td><td>18.8</td><td>46.4</td><td>65.6</td></tr><tr><td>Hybrid-lightning</td><td>32.2</td><td>29.0</td><td>49.5</td><td>46.0</td><td>6.8</td><td>18.5</td><td>47.4</td><td>67.5</td></tr><tr><td>Pre Layer Norm.</td><td>29.9</td><td>26.8</td><td>43.9</td><td>41.8</td><td>4.8</td><td>12.2</td><td>43.5</td><td>65.5</td></tr><tr><td>Post Layer Norm.</td><td>32.6</td><td>27.6</td><td>50.2</td><td>49.2</td><td>5.7</td><td>16.8</td><td>46.2</td><td>65.4</td></tr></table>

### 2.4 Model Spec

Upon finalizing the architecture of the model's modules, the subsequent step entails scaling up the model, which necessitates a meticulous design of the model's hyperparameters across various dimensions. Our primary goal is to strike a balance between performance and inference efficiency. Single-device inference offers superior efficiency compared to multi-device implementations by eliminating cross-machine communication overhead. Consequently, we constrain the model's total parameters to 500B, ensuring compatibility with single-node inference on an $8 \times 80\mathrm{G}$ configuration for sequences up to 1M tokens under 8-bit quantization. Given our limited training budget, we formulate the following optimization problem to determine optimal parameter allocations:

$$
\min _ {P _ {\text {all}}, P _ {\text {act}}} L (P _ {\text {all}}, P _ {\text {act}}, T) \quad \text {subject to} \quad C _ {\text {compute}} (P _ {\text {all}}, P _ {\text {act}}, T) <   C \quad \text {and} \quad P _ {\text {all}} <   5 0 0 B,\tag{13}
$$

where L denotes the loss, $P_{all}$ and $P_{act}$ represent the total and activation parameter counts respectively, T is the number of training tokens, $C_{compute}$ denotes the computational costs (dependent on parameter counts and data consumption), and C signifies the budget constraint.

Through comparative experiments on small-scale models, we first establish optimal ranges for several key variables: (1) the mixing ratio between softmax and linear attention mechanisms; (2) the depth-to-width ratio of the model architecture; (3) the ratio of linear attention memory size to hidden size; (4) the ratio of activated FFN to attention; (5) the proportion of dimensions utilizing RoPE for softmax attention.

Our experiments reveal that the hybrid architecture demonstrates particular sensitivity to layer depth, with deeper models consistently outperforming shallower counterparts. Notably, shallow models require substantially more softmax attention layers to achieve comparable performance, underlining the efficiency advantages of deeper architectures. We also observe that increasing linear attention memory size significantly enhances model performance, and implementing RoPE on half of the softmax attention dimensions enables length extrapolation without performance degradation.

Based on these optimized architectural variables, we employ established scaling laws (Clark et al., 2022; Hoffmann et al., 2022) to determine the optimal model size. We train models with activation parameters ranging from 44 million to 1.2 billion across 500 billion tokens, utilizing 16, 32, and 64 experts. However, we find the predictions from these methods become less reliable when extrapolating to a larger model with 9.3 billion parameters. To address this limitation and achieve more accurate predictions, we propose the following formula:

$$
L (P _ {\mathrm{act}}, T | E) = d + a P _ {\mathrm{act}} ^ {\alpha} + b T ^ {\beta} + c (P _ {\mathrm{act}} T) ^ {\gamma},\tag{14}
$$

where $L(P_{\mathrm{act}}, T|E)$ represents the loss conditioned on the number of experts, while a, b, c, d, $\alpha$, $\beta$, and $\gamma$ are parameters to be fitted in relation to the number of experts. Based on the predictions of Eq. 13 and Eq. 14, we have identified a candidate model with 45.9 billion activation parameters and 456 billion total parameters as the optimal configuration.

## 3 Computation Optimization

In this section, we present our computation part, including the training and inference. In this project, we have a dynamically changing GPU cluster, where the number of H800 GPUs ranges from 1500 to 2500. An efficient architecture necessitates robust implementation optimization to fully harness its computational benefits at scale. To scale our novel architecture to the requisite size, we present three key optimization strategies that primarily address the following three challenges:

1. Mitigating the all-to-all (a2a) communication overhead during the training of a Mixture of Experts (MoE) architecture is a persistent challenge. The configuration we choose for our experts, specifically opting for large models, imposes substantial demands on GPU memory. Therefore, the primary challenge lies in achieving an optimal equilibrium between memory utilization, computational efficiency, and the overhead associated with all-to-all communication.

2. As we endeavor to support at least 1 million token context window in both training and inference, the accurate distribution of tokens within such an extensive context window across different GPUs becomes imperative for this colossal model. This necessity, however, inevitably introduces additional communication overhead. As a result, devising strategies to minimize this overhead, particularly in the context of our hybrid architecture, presents a significant challenge.

3. The current implementation of the lightning attention mechanism is specifically optimized for training processes. However, in the inference scenario, the challenge arises in effectively managing real-world batched inputs, which may encompass variable sequence lengths and specific inputs that incorporate prefix caching.

It is noteworthy that the existing open-source frameworks in the industry currently lack the necessary mature technical support to adequately address these challenges. Thus, we independently and comprehensively reinvent our distributed training and inference framework, thereby successfully addressing these challenges with the desired level of efficiency.

### 3.1 MoE Optimization

The primary objective in optimizing the MoE architecture is to minimize communication overhead, particularly for MoE models that utilize all-to-all (a2a) communication. To address this, We implement a token-grouping-based overlap scheme, as illustrated in Figure 9. In this scheme, the a2a communication is performed within the expert parallel (EP) communication group, and it overlaps with the processing of tokens from different expert groups. To ensure the correctness of the communication results, we restrict each ProcessGroup to execute communication operators sequentially. As a result, a2a communications across different groups cannot overlap, leading to the emergence of idle time.

This approach leads to significant performance improvements. However, upon more detailed analysis, we identified a critical trade-off specific to the expert configuration of the MiniMax-Text-01 model. When Tensor Parallelism (TP) is employed to partition the expert parameters, the computational intensity becomes excessively low, thereby hindering the efficiency of the computation. However, opting not to use TP leads to an excessively large parameter count, which necessitates the activation of a larger Pipeline Parallelism (PP) configuration. The challenge emerges because PP does

![](images/6a973fd7307c4132b4cd27534bc7ac4acfd877992c604b03d7dcab9d02ac83d0.webp)  
Figure 9 | Expert Parallel (EP) Overlap Illustration. Chunk tokens into 2 groups thus computation can overlap with communication between different groups.

not reduce the memory footprint required for storing activations. This limitation is particularly detrimental for training models with long contexts, as the increase in memory consumption does not provide proportional benefits in terms of computational efficiency or training speed. Consequently, it is imperative to develop a new parameter partitioning strategy that adeptly balances memory usage and computational intensity to optimize the training process for our specific model and task.

To achieve enhanced efficiency, we first introduce a novel ProcessGroup, termed ETP (Expert Tensor Parallel), which is specifically designed to manage the weight partitioning of experts. Concurrently, we propose another distinct ProcessGroup, named EDP (Expert Data Parallel), to encapsulate the data parallelism of identical experts. In our system, we define the total number of GPUs involved in training as world\_size. The system must satisfy two key conditions:

$$
w o r l d \_ s i z e = s i z e _ {P P} \times s i z e _ {D P} \times s i z e _ {C P} \times s i z e _ {T P}\tag{15}
$$

and

$$
w o r l d \_ s i z e = s i z e _ {P P} \times s i z e _ {E D P} \times s i z e _ {E T P} \times s i z e _ {E P}\tag{16}
$$

This configuration empowers the MoE component with the flexibility to define the distribution of experts, manage the weight partitioning of experts, and independently configure the ZeRO (Zero Redundancy Optimizer) algorithm (Rajbhandari et al., 2020). Based on this implementation, we are able to completely decouple the parallel strategies of the MoE components from those of the non-MoE components.

Building upon this modification, we can flexibly configure the ETP to achieve an optimal balance between memory usage and computational intensity. Furthermore, to mitigate communication overhead, we design an EP-ETP overlap strategy. This strategy aims to maximize the utilization of both network resources and computational resources, as illustrated in Figure 10 (a).

Since communications within the same process group must be executed sequentially, extended periods of computation not only facilitate overlap with a greater number of communications but also create additional opportunities for communications across different process groups to overlap, leading to enhanced overall performance as illustrated in Figure 10 (b).

When determining the number of groups, several trade-offs must be considered. Theoretically, only by dividing the workload into a sufficiently large number of groups can we achieve ample overlap between communication and computation, as illustrated in Figure 10 (c). However, in practice, an excessive number of groups can significantly increase the complexity of scheduling and introduce the risk of becoming CPU-bound. Given that the proportion of ETP (Expert Tensor Parallel) in the overall MoE (Mixture of Experts) architecture is not substantial, it is crucial to make adjustments based on the specific context and requirements.

![](images/3ed63e1a4ffe769146f2a96831196fbfd50a625768fa2c05733a2925245c57ce.webp)  
Figure 10 | EP-ETP Overlap Illustration. (a) EP-ETP overlap with the lower computation portion. (b) EP-ETP overlap with the higher computation portion. (c) EP-ETP overlap with fewer groups. Compared with (a) and (b), it shows that if the compute time cost is longer, the efficiency will be better. Comparing with (b) and (c), it shows that fewer groups will lead to insufficient overlap.

Through the aforementioned optimization strategies, we achieve a balanced configuration of storage and computational intensity for the specific expert specifications in the MoE (Mixture of Experts) structure of the MiniMax-Text-01 model. Furthermore, based on these optimizations, we reduce the pure communication overhead of the MoE component by 50% compared to the pre-optimization state, resulting in a significant improvement in training efficiency.

### 3.2 Long Context Optimization

A significant challenge in long context training is that real training samples are difficult to standardize into a uniform length. The conventional approach of using padding to make samples the same length leads to substantial computational waste. In the context of training at the 1M sequence length scale, this waste becomes particularly significant. To address this issue, we adopt a data formatting technique during training where different samples are concatenated end-to-end along the sequence dimension. We refer to this technique as "data-packing". This format minimizes computational waste during the computation process, thereby conserving computational resources.

#### 3.2.1 Varlen Ring Attention

For Softmax Attention, the ring attention algorithm (Liu et al., 2024a) offers an effective method to partition data, thereby enabling unlimited scalability. However, the existing implementations are not optimized to efficiently handle the ring attention mechanism for the data-packing format. In the case of FlashAttention (Dao, 2024), while it provides a varlen (variable length) interface to accommodate the data-packing format, there is no corresponding ring attention implementation available. Regarding TransformerEngine (NVIDIA, 2023), the implementation incorporates a Context Parallel (CP) ProcessGroup to support the ring attention algorithm. However, this approach poses a risk of computational resource waste when dealing with the data-packing format. This is because the algorithm divides each sequence into $2 \times size_{CP}$ segments and applies the ring attention mechanism to each segment. Consequently, this approach restricts each sequence to a length that must be an integer multiple of $2 \times size_{CP}$. In scenarios where the sample distribution is unknown and the CP size is set to a large value, this can lead to significant padding, resulting in the waste of computational resources.

![](images/a924e2b66adb3550070a8a358e9cc9bdcb17530edc0532790381780e295ae896.webp)  
Figure 11 | Ring Attention v.s. Varlen Ring Attention. (a) No data packing in ring attention. (b) Pack 3 samples with different lengths in varlen ring attention.

Motivated by the principle of not making assumptions about the sample distribution, we redesign the algorithm and name it Varlen Ring Attention. This approach avoids the excessive padding and subsequent computational waste associated with traditional methods by applying the ring attention algorithm directly to the entire sequence after data-packing. Specifically, the implementation involves distinguishing the offset of the attention mask corresponding to each sequence within the ring attention computation. The key modification is to transform the original causal computations into varlen causal computations and similarly convert the non-causal computations into varlen non-causal computations, shown in Figure 11.

#### 3.2.2 Improved Linear Attention Sequence Parallelism

For lightning attention, the LASP (Linear Attention Sequence Parallelism) algorithm (Sun et al., 2024) leverages the communication group of CP to facilitate the expansion of long sequences. As illustrated in Figure 12 (a), the LASP algorithm mandates that all CP ranks engage in send-recv operations to exchange intermediate key-value (KV) block results. This requirement imposes a sequential dependency among the CP ranks, thereby compelling the computation to be performed in a serial manner. Consequently, this sequential dependency significantly impedes the overall efficiency of the training process, as the inherent parallelism of the system is not fully exploited.

To fully harness the parallel computing capabilities of GPU devices, we propose an optimized approach that refines the computational and communication workflow to eliminate dependencies during the computation process. This optimization effectively transforms serial computation into a parallelized one. The enhanced approach, termed LASP+ (Figure 12 (b)), operates as follows:

1. Local Prefix Sum Calculation: Each computing node i.e., the CP rank, initiates the process by

![](images/f9266d9477bc6231668af637342f43c8bec6e6c11ed21e2265b1cae2727bd764.webp)

block size padding

☐ init $KV = K_{0}V_{0}$ with zeros shape $[d, d]$

init diag with decay shape $[d,d]$

Initialize Phase

![](images/915f8b376858e18e15c99e5c4186cf2feb48516fdd126f17e714ecd4a422f89e.webp)

Figure 12 | Difference of LASP Algorithm and LASP+ Algorithm. (a) LASP Algorithm. 1. Initialization Phase: initializing KV to zero and the diagonal decay matrix. 2. Data Partitioning and Padding: partitioning the Q, K, and V matrices along the sequence dimension into CP size (4 segments illustrated in the figure) blocks, dividing each block into smaller blocks based on the BlockSize B and padding the remaining part (e.g. Q7, K7, V7) that cannot be divided evenly by B. 3. Intra-block Computation: performing intra-block of each CP rank computations in parallel. 4. Inter-block Computation and Communication: starting from CP rank 0, computing the inter-block portion of the current $Q_{i}$ with all previous KV blocks and the prefix sum $K_{i}V_{i}$. Different CP ranks communicate data through send-recv operations. (b) LASP+ Algorithm. Building upon figure (a), each CP rank computes the local prefix sum $KV_{L}$ and performs AllGather operation to synchronize, then selects the local prefix sum $KV_{L}$ to compute the global prefix sum $KV_{G}$. The remaining computational components are same as (a).

independently calculating its local prefix sum, denoted as $KV_{L}$.

2. Global Synchronization via AllGather: Following the local calculations, an AllGather operation is performed to synchronize the information from all nodes globally. This step ensures that each node has access to the necessary data from all other nodes.

3. Prefix Sum Computation: Each node selects the specific CP rank's $KV_{L}$ on which to perform the prefix sums, a decision based on its assigned computation order.

By implementing these steps, the LASP+ approach effectively removes the original dependencies between the computation nodes. This elimination of dependencies facilitates a fully parallelized computation process, thereby significantly enhancing the overall efficiency and throughput of the system. The transformation from serial to parallel computation not only leverages the full potential of GPU devices but also ensures that the training process can be executed more rapidly and with greater scalability.

The proposed modifications, while incurring additional costs in terms of increased total communication volume and temporary memory usage, are unequivocally justified by the substantial performance benefits they confer. These enhancements significantly outweigh the associated overhead in communication and memory consumption.

Through comprehensive testing and verification, it is empirically demonstrated that the computation speed in the LASP+ approach can attain up to $1/N_{pcn}$ of the original LASP algorithm, where $N_{pcn}$ denotes the number of parallel computing nodes. Furthermore, the overhead introduced by the AllGather operation is minimal, which is consistent with our anticipations and underscores the efficacy of the optimization.

Building upon the LASP+ framework, we further introduce support for the varlen feature to effectively manage the data-packing data structure. This enhancement is particularly beneficial for handling batched samples that comprise inputs with unequal token lengths. The process involves the following steps: 1). Padding to Block Size: Each input within the batch is padded to ensure that its length is a multiple of the predefined block size, which is set to 256. This padding step is crucial for aligning the data structure with the computational requirements of the kernel. 2). Sequential Concatenation: After padding, the inputs are sequentially concatenated. This concatenation facilitates the use of a single kernel to perform parallel computations across multiple batches. By organizing the data in this manner, we can efficiently leverage the parallel processing capabilities of the GPU, thereby optimizing computational performance.

The integration of the varlen feature with the LASP+ framework ensures that the system can handle diverse input lengths without compromising on efficiency. This approach not only simplifies the computational workflow but also maximizes resource utilization by enabling the processing of multiple batches concurrently.

### 3.3 Lightning Attention Inference Optimization

The initial implementation of the lightning attention mechanism is primarily research-oriented and not yet suitable for practical applications, especially for inference. However, the optimization of inference processes is of paramount importance in real-world scenarios, as the long-term cost of deploying a trained model is predominantly determined by the efficiency of its inference. To this end, we implement four optimization strategies for lightning attention: batched kernel fusion, separated prefill and decoding execution, multi-level padding, and strided batched matmul extension.

#### 3.3.1 Batched Kernel Fusion

We fuse multiple memory-bound kernels and extend support to accommodate all batch inputs. In the prefill phase, we perform a kernel fusion for processing the Q, K, and V tensors, including padding in the sequence dimension, partitioning into blocks, adjusting the internal layout, and computing the decay values. In the decoding phase, we perform a kernel fusion for the computation of KV and the updating of the prefix KV cache. These kernel fusions reduce intermediate result storage and memory access operations, thereby significantly improving memory access efficiency and reducing end-to-end latency by 10% in the decoding phase and short-text input scenarios. By the way, these optimizations can bring very noticeable benefits on H20 compared to H800.

#### 3.3.2 Separated Prefill and Decoding Execution

The implementation of the lightning attention mechanism for long sequence computations primarily revolves around the differentiation between intra-block and inter-block computations. However, this approach is not optimal for inference tasks, particularly in the decoding phase, where the token length is consistently equal to 1.

Given that the computational kernel for tokens of length 1 is predominantly memory-bound and necessitates only a limited number of GPU Streaming Multiprocessors (SMs), we propose a strategy that segregates the processing of tokens with a length of 1 from those with a length greater than 1. This is achieved by employing two distinct kernels. Subsequently, we utilize two separate CUDA streams to schedule these kernels in parallel, thereby enhancing computational efficiency and ensuring balanced GPU utilization, especially in scenarios involving mixed inputs.

For instance, in a batch size of 20, where all inputs contain a prefix key-value (KV) cache, and the scenario includes one or two inputs with a token length of 50 while the remaining inputs have a token length of 1, this approach can significantly reduce latency. Specifically, the latency can be approximately equivalent to that of processing only the longer inputs, demonstrating a reduction from 100 milliseconds to 50 milliseconds.

#### 3.3.3 Multi-level Padding

By applying padding to the Q, K, V tensors along the sequence dimension, the intra-block and inter-block components can be effectively decomposed into multiple identical matrix multiplications. This decomposition is particularly advantageous as it aligns seamlessly with the StrideBatchedMatmul interface, thereby facilitating the maximization of parallel processing capabilities.

Initially, the block size for padding was set to 256, a configuration that was consistent with the training parameters. However, upon the implementation of the prefix cache technique, it is observed that the token lengths within a batch typically fall below 256. This discrepancy led to redundant computations within each matrix multiplication operation. To address this inefficiency and minimize unnecessary computations, we propose the introduction of additional segmentation options, specifically 32, 64, and 128.

This multi-level padding approach enables the dynamic selection of the computational scale that incurs the minimal padding overhead, based on the current input sequence length. By adopting this approach, the utilization of computational resources is optimized, ensuring that the system operates with increased efficiency and reduced redundancy. This strategic adjustment not only conserves computational resources but also contributes to the overall performance enhancement of the system.

#### 3.3.4 StridedBatchedMatmul Extension

We utilize the optimized function cublasGemmStridedBatchedEx from the NVIDIA cuBLAS Library to manage StridedBatchedMatmul operations, thereby ensuring both high performance and versatility across diverse hardware architectures. Concurrently, we are in the process of implementing a more extensive kernel fusion strategy, with the objective of substantially improving the computational efficiency of Hopper GPUs.

Given that our sequence partitioning block size is configured to 256, the associated General Matrix-Matrix Multiplication (GEMM) operations, which involve matrices of dimensions 256x256, can leverage warpgroup-wide WGMMA instructions for computation. To further enhance memory access efficiency, we integrate the asynchronous operations of the Tensor Memory Accelerator (TMA) and delegate certain preprocessing and postprocessing computational tasks to be executed asynchronously on the CUDA Cores.

Ultimately, our goal is to dynamically regulate the number of pipeline stages to adaptively attain optimal performance across both H20 and H800 GPU architectures. This adaptive control mechanism will ensure that the system can efficiently handle varying workloads and hardware configurations, thus maximizing overall computational throughput and resource utilization.

By implementing the aforementioned optimizations, we achieve a Model Flops Utilization (MFU) exceeding 75% on the H20 GPU for end-to-end inference tasks (Chowdhery et al., 2023). Specifically, in our MiniMax-Text-01 and MiniMax-VL-01 inference, when considering the latency ratio between the attention operation and the Feed-Forward Network (FFN) operation within the MoE structure, the softmax attention constitutes 95% of the latency at a sequence length of 1,024,000 tokens. In contrast, the lightning attention implementation contributes to less than 12% of the latency under the same conditions.

Our lightning attention implementation exhibits remarkable efficiency in managing heterogeneous batch inputs, which are characterized by diverse sequence lengths. This efficiency is particularly evident in scenarios where some inputs incorporate the prefix caching strategy while others do not. The reduction in latency not only enhances the overall speed of the inference process but also ensures that the system can handle a wide range of input types with minimal performance degradation. This adaptability underscores the robustness and versatility of our lightning attention approach in real-world applications.

## 4 Pre-Training

In this section, we provide an overview of the pre-training methodology for MiniMax-Text-01. First, we detail the meticulous construction of our pre-training corpus, with particular emphasis on data quality, standardized formatting, and mixing strategies to maximize model performance. Subsequently, we outline our innovative data experimentation framework, which enables rapid and resource-efficient evaluation of data effectiveness while minimizing computational costs. Lastly, we present an in-depth analysis of the model's training hyper-parameters and present a hierarchical training approach, which enables context length scaling up to 4 million tokens.

### 4.1 Data

#### 4.1.1 Pre-training Corpus

The pre-training corpus for MiniMax-Text-01 encompasses a comprehensive and meticulously curated dataset, incorporating diverse sources including academic literature, books, web content, and programming code. We enhance corpus quality through several strategic dimensions:

\- Data Quality Enhancement. Superior data quality is fundamental for Large Language Models. We implement a sophisticated filtering pipeline, combining rule-based cleaning and deduplication procedures aligned with established practices (Penedo et al., 2023, 2024; Rae et al., 2021). To assess document quality at a granular level, we utilize our previous-generation model as the reward labeler (a MoE model with 5B activations and 60B total parameters). Initially, we evaluate multiple quality dimensions including coherence, conciseness, educational value, helpfulness, knowledge richness, and categorical relevance. Through comprehensive analysis, we identify significant correlations among these metrics and ultimately focus on three key dimensions: knowledge depth, practical helpfulness, and categorical distribution, while maintaining other metrics as secondary validation indicators.

\- Data Formatting Optimization. The content from websites and books, once appropriately extracted and cleaned, can naturally be used as high-quality textbooks (Gunasekar et al., 2023) without further formatting. For dialogue and question-answering data, the sequential nature of text inherently captures conversational logic and question-answer relationships. Although humans benefit from additional formatting (e.g., Markdown) for readability and comprehension, we find that heavy formatting can actually diminish data diversity and quality by introducing fixed patterns that constrain the natural variation present in human conversations. Ultimately, to maintain format generalization capabilities and accommodate human preferences in alignment, we implement a nested document format with versatile templates for dialogue and QA data, carefully balancing natural comprehension with structural consistency across various interaction patterns.

\- Data Mixture Investigation. We develop a sophisticated approach to tuning the data distribution, leveraging our three primary quality metrics. Based on the experiment paradigm detailed in the subsequent section, we discover that while high-scoring content on knowledge depth and helpfulness generally yielded superior performance in capability assessments, completely eliminating lower-scoring content can adversely affect downstream task performance. Therefore, we implement a balanced sampling strategy, beginning with a uniform distribution across the base corpus, and then adjusting sampling weights to favor high-quality content while maintaining sufficient representation of diverse categories.

#### 4.1.2 Tokenization

For tokenization, we employ byte-level Byte Pair Encoding (BPE) (Brown et al., 2020; Shibata et al., 1999), incorporating the pre-tokenizer methodology. We strategically up-sample multilingual content, to enhance the corresponding compression efficiency. The resulting vocabulary size is set to 200K tokens.

#### 4.1.3 Data Experiment

To systematically evaluate our design choices regarding pre-training data quality, format, and composition, we conduct extensive ablation experiments. These experiments involve training multiple small-scale MoE models using comparable token quantities but varying data characteristics. This approach enables us to isolate and measure the impact of individual data attributes while maintaining computational efficiency.

##### 4.1.3.1 Paradigm

Formulation. We conduct Data Experiments to systematically compare the performance of different model variants. Specifically, we formulate experiments as statistical hypothesis tests that compare evaluation metric distributions between a baseline model and models trained with different data configurations. When testing the effectiveness of a new data corpus D, we formulate our alternative hypothesis as $H_{1} : \mu_{T_{D}} > \mu_{T_{baseline}}$, where $\mu$ represents the weighted average performance metric and T denotes the distribution of evaluation values across test samples.

Evaluation. We carefully design our evaluation norms to ensure meaningful insights. We look at a wide range of multiple-choice benchmarks, discarding choice indices in query formulation and look at the likelihoods of completion. We observe the distributions of sample-wise log-normalized accuracy $\log acc_{norm^{2}}$, defined as

$$
\log \operatorname{acc} _ {\text { norm } ^ {2}} (x) = \log \operatorname{softmax} _ {p ^ {\prime} (c \in C _ {x})} \left\{(p ^ {\prime} (c ^ {*})) \right\},
$$

where $p_{i}^{\prime}(c) = \frac{p_{i}(c)}{\text{bytes}(c)}$ is the byte-normalized probability of choice c for sample i. We choose byte-wise normalization to exclude the effect of tokenizer, while alleviating the disfavor towards longer choices. We conduct extensive experiments to ensure that this metric is stable across training, while maintaining the discriminative power of the metric, which is quantified by the ratio $\Delta_{obvious}/\sigma_{seed}$, where $\Delta_{obvious}$ represents the obvious difference in performance between models and $\sigma_{seed}$ denotes the standard deviation across different random seeds.

Experiment Efficiency & Setup. With such statistical setup, we are able to conduct a power analysis to decide minimal test sample size while maintaining the MDE (Minimal Detectable Effect) at a similar level as our training variance, and guaranteeing 95% confidence level and 80% power for decision making. With the confidence methodologies set, we conduct simple scaling experiments on token amount and the model size, and eventually land at an experiment step of training MoEs of 1B activation and 8B total parameters with 40B tokens of data, where data mixture comprises 20B web documents and 20B data of hypothesis.

##### 4.1.3.2 Effect of Repetition

The incorporation of repeated data has been empirically demonstrated to introduce several detrimental effects on the model's performance and generalization capabilities (Hernandez et al., 2022). Consequently, implementing deduplication strategies is essential for optimizing LLM performance. Recent studies (Abdin et al., 2024; Penedo et al., 2024) suggest that repeatedly training high-quality documents can lead to enhanced downstream performance, with certain high-quality domains being trained up to 50 times, where the repetition is measured by MinHash similarity(Broder, 1997; Lee et al., 2022). However, our empirical analysis reveals that their experimental paradigm is inadequate for assessing the impact of repetition, as data efficiency is not consistent throughout the training process.

To achieve better alignment with the results of the full training, we introduce a novel repetition-aware experimental framework. Specifically, we first perform global deduplication on the dataset to remove redundant entries. Then, we down-sample the documents to align the repetition frequency with the requirements of the final training schedule while adhering to the budget constraints of our ablation experiments, different from the previous experimental setups which directly adopted data distributions identical or similar to those used in the final training stage. Our findings indicate that low-quality data suffer a substantial decrease in performance after training for more than two epochs, while high-quality data can be effectively trained for up to four epochs, similar to previous observations (Muennighoff et al., 2023). Notably, the solution derived from the proposed framework yields better alignment with the results obtained using considerably more computational resources. By carefully controlling the repetition and quality of the training data, we achieve a more efficient and effective data mixture, ultimately leading to better model performance.

### 4.2 Training Strategy

Initial Pre-training. We initialize all model parameters using the Xavier initialization method (Glorot and Bengio, 2010), the scaling factors of DeepNorm (Wang et al., 2024a) are set to $\alpha = (2N)^{0.25}$ and $\beta = (8N)^{-0.25}$, where $N$ denotes the number of layers. We employ the AdamW optimizer (Loshchilov and Hutter, 2019) with $\beta_{1} = 0.9$, $\beta_{2} = 0.95$, and the weight decay is set to 0.1. The training sequence length is 8192, and the batch size is progressively scaled from an initial size of 16M to 32M at 69B tokens, to 64M at 790B tokens, and finally to 128M at 4.7T tokens, where it remains until the end of training. The schedule is designed based on the correlation between training loss and the critical batch size (McCandlish et al., 2018). It is argued that training at the critical batch size yields a near-optimal balance between training time and data efficiency (Kaplan et al., 2020). Following this, we fit a power-law relationship between the loss and the critical batch size on data from smaller models, as shown in Figure 13. The batch size is doubled when the corresponding loss is reached.

The learning rate schedule begins with a linear warm-up over 500 iterations to a peak value of $2 \times 10^{-4}$, followed by training with a constant learning rate for 7.2T tokens. In the latter stages of training, we notice anomalous gradient norm values. This issue is attributed to an excessively high learning rate and we adjusted lr to $1.3 \times 10^{-4}$ for the remaining 3.2T tokens. During the fast decay phase, we train 1T tokens and exponentially decrease the learning rate to $3 \times 10^{-5}$. Additionally, the MoE auxiliary loss coefficient is set to 0.01.

Long-Context Extension. We incrementally expand the model's training context length to 1M tokens. Due to our architecture's effective length extrapolation capabilities, the model suc-

![](images/f81bb2401150b6e903725f8ff3763d5c5f30cc92eb7e1eeb05d458fc344522c4.webp)  
Figure 13 | The power-law fit for the training loss and the critical batch size, utilizing data from models ranging from 50M to 600M in activated parameters counts. We mark the points where the batch size is doubled with dashed gray lines.

cessfully demonstrates its ability to process sequences up to 4M tokens in the vanilla Needle-In-A-Haystack retrieval task (NIAH) test $^{2}$, despite only being trained on contexts up to 1M tokens, as illustrated in Figure 14.

Specifically, we employ a three-stage training procedure to systematically upsample long-context data across diverse length ranges, while preserving the distributional characteristics of critical domains to preserve short-context evaluation performances steady. The details of the training data mixture, RoPE base frequency, and training length are shown in Table 6. We also mix in 10% of high-quality long-context question-answering data with similar length distribution as long-context pre-training data during the last 20% of training cycles in each stage(Parmar et al., 2024). To mitigate potential instabilities resulting from distributional shifts, we utilize linear interpolation of source-specific weights throughout the transitional phase. This method facilitates a gradual and controlled evolution of the data distribution towards the desired target distribution, thereby ensuring training stability

![](images/72e676c8a63791c1dcb3363c8c06733e6123609c795feef3bbb44cc15fc46cf7.webp)  
Figure 14 | 4 Million vanilla Needle-In-A-Haystack retrieval task pressure test on MiniMax-Text-01. The token interval is 32K when it is less than 1M, and the token interval is 0.5M when it is greater than 1M.

and preserving convergence properties.

Additionally, our findings indicate that NIAH is inadequate for effectively monitoring the model's performance throughout the training process. This is primarily because NIAH metric performance reaches its peak score early on, specifically within the initial 128K training steps. To tackle this limitation, we evaluate the model's intermediate checkpoints using more demanding tasks, which are designed to increase in complexity as training progresses. Notably, despite the escalating difficulty of these tasks, we consistently observe a steady improvement in the model's performance metrics. This sustained upward trajectory clearly demonstrates the critical importance and necessity of implementing long-context continual pretraining. More details are given in Section 5.7.2.

Table 6 | Long-Context Extension Recipe. For clarity, we categorize the data as follows: data with fewer than 32K tokens are labeled as “Short”; data ranging from 32K to 128K tokens are labeled as “Medium”; and data exceeding 128K tokens are categorized as “Long”.

<table><tr><td>Training Length</td><td>RoPE Frequency</td><td># Tokens</td><td>Short (%)</td><td>Medium (%)</td><td>Long (%)</td></tr><tr><td>128K</td><td>5M</td><td>300B</td><td>30</td><td>70</td><td>0</td></tr><tr><td>512K</td><td>10M</td><td>32B</td><td>35</td><td>35</td><td>30</td></tr><tr><td>1M</td><td>10M</td><td>26B</td><td>30</td><td>30</td><td>40</td></tr></table>

## 5 Post-training

In this section, we present a thorough post-training framework designed to enhance the model's general performance, long-context capability, and real-world applicability. Our approach begins with the creation of a diverse, high-quality prompt dataset, accompanied by a hierarchical reward system that evaluates responses across multiple dimensions: correctness, truthfulness, helpfulness, and harmlessness. The training process consists of Supervised Fine-Tuning (SFT), Offline and Online Reinforcement Learning (RL). Through these phases, we systematically align the model with our defined objectives. Model safety is ensured through exhaustive data mining techniques and a specialized harmless reward model. We introduce a novel multi-stage training methodology that significantly enhances the model's capacity to process extended contexts while maintaining optimal performance on shorter sequences. This approach results in a robust system capable of handling complex, real-world scenarios. Extensive evaluations conducted across both academic and in-house benchmarks demonstrate that our model achieves top performance across all tasks, while establishing new standards of extremely long-context processing.

### 5.1 Prompt Collection

Our extensive prompt collection encompasses millions of diverse, high-quality queries from various sources. We develop a tagging system that categorizes each prompt based on task type, knowledge domain, and difficulty level. The collection process incorporates sophisticated filtering mechanisms to eliminate redundant prompts while maintaining an optimal difficulty distribution. The prompt set spans various domains including long-context, programming, math, logical reasoning, creative writing, function calling, general-knowledge, and safety-related scenarios.

### 5.2 Reward Model

Our reward model framework evaluates responses across four critical dimensions to ensure alignment with our core principles:

\- Correctness. We implement a rigorous evaluation system for responses that can be strictly validated. For mathematical and reasoning tasks, we utilize early-version MiniMax-Text-01 to generate binary reward signals based on answer consistency. Programming solutions undergo comprehensive testing in a secured sandbox environment, with performance metrics derived from test case success rates.

\- Truthfulness. We employ a verification pipeline to assess the factual accuracy of the response. The process involves systematic response sampling, statement decomposition and clustering, crowd-sourced verification, and automated comparison using advanced language models to generate truthfulness scores.

\- Helpfulness. Our evaluation framework assesses compliance with user instructions through both deterministic and probabilistic approaches. We implement automated rule-based constraint verification systems complemented by human evaluation of key metrics including coherence, depth, contextual relevance, and stylistic appropriateness. The final helpfulness score combines multiple evaluation signals through a weighted scoring system.

\- Harmlessness. Building upon Constitutional AI principles (Bai et al., 2022b), we develop evaluation criteria encompassing safety protocols, content appropriateness, and legal compliance. Our assessment system leverages carefully calibrated prompts validated against human annotations, with early-version MiniMax-Text-01 providing standardized safety evaluations.

### 5.3 Supervised Fine-Tuning

Our SFT dataset construction involves a multi-stage process utilizing domain-specific expert models trained through iterative SFT and RL cycles. We implement rejection sampling (Bai et al., 2022a; Dubey et al., 2024) to generate high-quality responses by the experts, sampling multiple variations per prompt across different temperature settings to select optimal demonstrations measured by the reward hierarchy. The response selection process further incorporates both n-gram and semantic similarity filters to ensure maximum diversity and quality in the training data.

### 5.4 Reinforcement Learning

#### 5.4.1 Offline Reinforcement Learning

We incorporate the offline RL phase, i.e., Direct Preference Optimization (DPO) (Rafailov et al., 2023), to optimize the model's performance across diverse prompt distributions, owing to its simplicity and ease of data construction for long-context scenarios. We specifically focus on prompts that maintain distributional consistency with those utilized in the SFT stage. To evaluate the impact of prompt selection, we conduct comparative experiments using two prompt categories: SFT-trained prompts and SFT-untrained but homologous prompts. Empirical results demonstrate negligible performance variations between SFT-trained prompts and their untrained counterparts. Thus, we adopt the SFT-trained ones for the offline RL phase. The experimental protocol involves generating responses with varying temperature parameters for each prompt, followed by systematic evaluation using the reward models described in Section 5.2. We then identify the best and the worst responses to construct preference pairs for DPO training.

#### 5.4.2 Online Reinforcement Learning

Online learning demonstrates superior sample efficiency and cross-domain generalization capabilities compared to offline learning methodologies. Therefore, we implement online RL to improve model performance, particularly in mathematical reasoning tasks. Our approach emphasizes prompt diversity and prioritizes prompts with moderate success rates to maximize information gain during policy updates. Notably, we employ SFT-untrained prompts during online RL, as our empirical observations indicate that reusing prompts from previous phases resulted in model saturation, characterized by diminished response perplexity. We propose a modified Group Relative Policy Optimization (GRPO) (Shao et al., 2024) approach incorporating the following key innovations:

\- Importance Sampling Weight Clipping. The conventional PPO/GRPO implementation employs one-sided clipping (Schulman et al., 2017; Shao et al., 2024), sometimes leading to gradient instability when processing tokens with a large policy ratio and negative advantage. To address this issue, we implement additional clipping that abandoned this case in the loss function, which effectively regulates the importance sampling magnitude and mitigates noise propagation.

\- KL Divergence Optimization. Due to the similar gradient instability issue, we reformulate the KL divergence term through theoretical analysis of the variance-bias trade-off to further stabilize gradient behavior, resulting in $\mathbb{D}_{KL}(\theta) = \mathbb{E}_t[\mathrm{SG}(\pi_\theta(a_t|s_t) - \pi_{\mathrm{ref}}(a_t|s_t))\log \pi_\theta(a_t|s_t)]$, where $\mathrm{SG}(\cdot)$ denotes the stop-gradient operator. This formulation maintains policy consistency while reducing gradient variance.

\- Balanced Advantage Estimation. We also ensure equitable reward contributions between positive and negative examples, which proves particularly effective in scenarios with skewed distributions. This approach maintains stable training dynamics by regulating the absolute magnitude of rewards across different example groups.

### 5.5 Safety Alignment

The safety alignment of our model is meticulously addressed throughout both the SFT and RL stages. To strike an optimal balance between the model's harmlessness and helpfulness, we employ an approach that encompasses the following key components.

#### 5.5.1 Training Data Construction

We construct high-quality alignment training data with a focus on ensuring data diversity and accuracy. This involves the implementation of several data collection methodologies designed to cover a broad spectrum of safety scenarios:

\- Safety-Category Specific Prompts. Leveraging established safety classification standards and insights from safety and domain experts, we generate tailored prompts for specific safety categories. This ensures that the model is exposed to a comprehensive set of safety-related scenarios.

• Real-World User Data Collection. We collect real-world user questions from various web documents to incorporate authentic and diverse safety-related queries into our training data.

\- Prompt Augmentation. We instruct early-version MiniMax-Text-01 to generate additional related prompts based on the collected typical red team attack prompts. This approach aims to expand the diversity of safety scenarios and enhance the robustness of the model's safety mechanisms.

#### 5.5.2 Response Generation with Harmless Reward Model

To generate safe and appropriate responses, we employ a harmless reward model (Bai et al., 2022b) that is developed based on a set of detailed safety rules. To prevent the model from producing unreasonable refusals, we carefully integrate principles of helpfulness into the safety rules. This integration plays a crucial role in achieving a balanced output capability, enabling the model to provide safer responses without compromising its utility to the user. The resulting safety-aligned system demonstrates robust protection against potential misuse while maintaining high performance across intended use cases.

### 5.6 Training Methodology with Long-Context Adaptation

We propose a systematic multi-stage training methodology to enhance the model's capacity for processing extended contexts, as shown in Tab. 7. This approach is methodically designed to optimize long-sequence handling while maintaining performance efficacy on conventional shorter sequences. The RoPE base frequency is maintained at 10 million throughout the post-training phase to ensure consistency in positional encoding.

Stage I: Initial Short-Context Training. The first stage implements SFT with sequences constrained to 8,192 tokens. This foundational phase establishes baseline competency in processing standard-length queries and responses, which constitute the majority of practical applications. We remove the long-context prompts that are longer than 8,192 tokens in this stage.

Stage II: Extended Context Training. The second stage implements a significant extension of the sequence length to 1,032,192 tokens. This phase incorporates training samples across diverse sequence lengths with 50% long-context prompts, facilitating comprehensive model adaptation to extensive contextual processing. The strategic expansion of the sequence length is fundamental to achieving robust long-context capabilities.

Stage III: Short-Context Preference Optimization. In this phase, we revert to 8,192 tokens for sequence length and implement Direct Preference Optimization (DPO). This calibration ensures optimal performance on conventional context sizes while maintaining the previously acquired capabilities.

Stage IV: Long-Context Preference Optimization. The fourth stage focuses on reinforcing long-context processing capabilities through DPO with sequences of 1,032,192 tokens. This phase employs training protocols analogous to Stage III with entirely long-context data, adapted for extended sequence lengths.

Stage V: Online Reinforcement Learning. The final stage implements short-context Online Reinforcement Learning with a sequence length of 8,192 tokens. More details have been outlined in Section 5.4.2.

Table 7 | Training Recipe for Post-training Alignment.

<table><tr><td></td><td>Stage I</td><td>Stage II</td><td>Stag III</td><td>Stage IV</td><td>Stage V</td></tr><tr><td>Sequence Length</td><td>8192</td><td>1032192</td><td>8192</td><td>1032192</td><td>8192</td></tr><tr><td>Epoch</td><td>2</td><td>2</td><td>1</td><td>1</td><td>1</td></tr><tr><td>Batch Size</td><td>128</td><td>80</td><td>64</td><td>64</td><td>512</td></tr><tr><td>Max LR</td><td>1e-5</td><td>3e-6</td><td>5e-7</td><td>5e-7</td><td>1e-6</td></tr><tr><td>Min LR</td><td>1e-6</td><td>3e-6</td><td>5e-8</td><td>5e-7</td><td>1e-7</td></tr><tr><td>LR Decay</td><td>Cosine</td><td>Constant</td><td>Cosine</td><td>Constant</td><td>Cosine</td></tr></table>

### 5.7 Academic Benchmarks

We observe and report open-source short- and long-context benchmarks that highlight our model's capabilities across various aspects. Along with the user-oriented evaluations we will discuss in Section 5.8, we show that MiniMax-Text-01 is a leading open-source model that achieves top performance in long-context retrieval, understanding, long in-context learning and knowledge-based requests, while performing well in math, reasoning, and code tasks and demonstrating strong usefulness in real-user assistant scenarios.

#### 5.7.1 Core Benchmarks

MMLU (Hendrycks et al., 2021a) and MMLU-Pro (Wang et al., 2024b) are widely adopted datasets that assess the extent of a model's knowledge across a broad range of domains. We further observe SimpleQA (Wei et al., 2024), a factuality benchmark that challenges the model's knowledge boundary, and C-SimpleQA (He et al., 2024b) which is an adapted version of SimpleQA under the Chinese culture. For the observation of reasoning capabilities, we evaluate on GPQA (Rein et al., 2024) for graduate-level knowledge reasoning, and DROP (Dua et al., 2019) for reading comprehension reasoning. We test our model's performance on math problem-solving with grade-school-level task GSM8k (Cobbe et al., 2021) and MATH (Hendrycks et al., 2021b) that spans from AMC-8 to AIME-level across 7 subjects. We monitor our model's coding capability by observing the Pass@1 rate on HumanEval (Chen et al., 2021) and MBPP Plus (Austin et al., 2021; Liu et al., 2023) datasets. To test the models' ability to interpret and execute detailed and nuanced instructions, we evaluate the IFEval (Zhou et al., 2023) benchmark. Furthermore, we observe Arena-Hard-Auto (Li et al., 2024b) that reflects the alignment to human preferences.

We adopt greedy decoding and a zero-shot chain-of-thought strategy (Wei et al., 2022) in evaluating our instruction-tuned model. We compare with other leading and open-source LLMs, which we evaluate under the same setting, if not reported. We present the performance of MiniMax-Text-01 in Table 8. As shown, MiniMax-Text-01 exhibits remarkable performance across most dimensions. It surpasses all models on C-SimpleQA with its more extensive knowledge boundary under Chinese culture. MiniMax-Text-01 also achieves top-3 performance across MMLU, IFEval, and Arena-Hard, showing its exceptional capability of applying its comprehensive knowledge within given constraints to well satisfy user queries and align with human preferences. Meanwhile, it achieves a better MATH pass@1 rate than GPT-4o, Claude-3.5-Sonnet, and Llama-3.1-405B, and exhibits comparable performance with instructed Qwen2.5-72B on HumanEval. Moreover, MiniMax-Text-01 achieves 54.4 on GPQA Diamond, which exceeds most open-source instruction-tuned LLMs and the latest version of GPT-4o.

Table 8 | Performance of MiniMax-Text-01 on core academic benchmarks.

<table><tr><td>Tasks</td><td>GPT-4o (11-20)</td><td>Claude-3.5-Sonnet (10-22)</td><td>Gemini-1.5-Pro (002)</td><td>Gemini-2.0-Flash (exp)</td><td>Qwen2.5-72B-Inst.</td><td>DeepSeek-V3</td><td>Llama-3.1-405B-Inst.</td><td>MiniMax-Text-01</td></tr><tr><td colspan="9">General</td></tr><tr><td>MMLU*</td><td>85.7</td><td>88.3</td><td>86.8</td><td>86.5</td><td>86.1</td><td>88.5</td><td>88.6</td><td>88.5</td></tr><tr><td>MMLU-Pro*</td><td>74.4</td><td>78.0</td><td>75.8</td><td>76.4</td><td>71.1</td><td>75.9</td><td>73.3</td><td>75.7</td></tr><tr><td>SimpleQA</td><td>39.0</td><td>28.1</td><td>23.4</td><td>26.6</td><td>10.3</td><td>24.9</td><td>23.2</td><td>23.7</td></tr><tr><td>C-SimpleQA</td><td>64.6</td><td>56.8</td><td>59.4</td><td>63.3</td><td>52.2</td><td>64.8</td><td>54.7</td><td>67.4</td></tr><tr><td>IFEval (avg)</td><td>84.1</td><td>90.1</td><td>89.4</td><td>88.4</td><td>87.2</td><td>87.3</td><td>86.4</td><td>89.1</td></tr><tr><td>Arena-Hard</td><td>92.4</td><td>87.6</td><td>85.3</td><td>72.7</td><td>81.2</td><td>91.4</td><td>63.5</td><td>89.1</td></tr><tr><td colspan="9">Reasoning</td></tr><tr><td>GPQA* (diamond)</td><td>46.0</td><td>65.0</td><td>59.1</td><td>62.1</td><td>49.0</td><td>59.1</td><td>50.7</td><td>54.4</td></tr><tr><td>DROP* (F1)</td><td>89.2</td><td>88.8</td><td>89.2</td><td>89.3</td><td>85.0</td><td>91.0</td><td>92.5</td><td>87.8</td></tr><tr><td colspan="9">Mathematics</td></tr><tr><td>GSM8k*</td><td>95.6</td><td>96.9</td><td>95.2</td><td>95.4</td><td>95.8</td><td>96.7</td><td>96.7</td><td>94.8</td></tr><tr><td>MATH*</td><td>76.6</td><td>74.1</td><td>84.6</td><td>83.9</td><td>81.8</td><td>84.6</td><td>73.8</td><td>77.4</td></tr><tr><td colspan="9">Coding</td></tr><tr><td>MBPP +</td><td>76.2</td><td>75.1</td><td>75.4</td><td>75.9</td><td>77.0</td><td>78.8</td><td>73.0</td><td>71.7</td></tr><tr><td>HumanEval</td><td>90.2</td><td>93.7</td><td>86.6</td><td>89.6</td><td>86.6</td><td>92.1</td><td>89.0</td><td>86.9</td></tr><tr><td colspan="9">* Evaluated following a 0-shot CoT setting.</td></tr></table>

#### 5.7.2 Long Benchmarks

As previously discussed in the long-context extension part of section 4.2, the NIAH task is kind of simplistic for our model, rendering it insufficient for observing the model's optimization progress. Consequently, we shift our evaluation to more challenging tasks. Our current long-context evaluation framework focuses on three primary dimensions: (1) Long-Context Retrieval, (2) Long-Context Understanding, and (3) Long In-Context Learning.

##### 5.7.2.1 Long-Context Retrieval

This dimension assesses the model's memory capabilities, which serve as the foundation for almost all long-context tasks. In addition to vanilla $k$ -M NIAH (Kamradt, 2023), we construct a more challenging variation to assess our Long-Context Retrieval performance, namely Multi-Round Needles-In-A-Haystack (MR-NIAH), serving as a crucial back up for retrieval tasks in long multi-turn dialogue contexts, revealing the fundamental capabilities for building lifelong companion AI assistants. Similar to Multi-round co-reference resolution (MRCR) (Vodrahalli et al., 2024) which is not open-source, we construct haystacks of MR-NIAH as history dialogues, where user queries are synthetic but explicit requests of event descriptions and creative writing. In the last round, the query requests the model to repeat the response of one of the history requests. The haystacks span from 2K to 1M tokens (up to around 2000 interactions), and each needle request is injected at $25\%$, $50\%$, and $75\%$ of the conversation, respectively. Each ground truth response contains three core components, and we look at an adjusted recall $\frac{corr. comp.}{3}$. We show a case illustration in Appendix B.2.

Figure 15 illustrates comparison results of MR-NIAH. Our model (“MiniMax-Text-01”, red line) shows strong performance across a wide range of sequence lengths in both English and Chinese evaluations. Compared to competing baselines (e.g., GPT, Claude, and Gemini variants), our model also shows less performance degradation at large input lengths, underscoring its robustness for long-context retrieval tasks.

##### 5.7.2.2 Long-Context Understanding

This dimension measures the model's long-context understanding ability which contains logical reasoning skills based on long-context inputs. We utilize two comprehensive long-context QA datasets, Ruler (Hsieh et al., 2024) and LongBench-V2 (Bai et al., 2024) to evaluate this aspect. Ruler includes 13 different tasks and notably introduces multi-hop tracing and aggregation tasks to evaluate the complex reasoning abilities of models. We test Ruler up to a sequence length of 1M tokens. LongBench-V2 encompasses question-answering tasks of varying difficulty levels across multiple context types, including single and multi-document, multi-turn dialogue, code repositories, and long structured data, among others. Following LongBench-V2 (Bai et al., 2024), we consider two test

![](images/965e178f9941b1432344944fc609051d597bfef486b373d5971883ea8d35bf22.webp)  
Figure 15 | MR-NIAH in English and Chinese.

modes: w/o CoT and w/ CoT, and the text lengths are categorized as follows: Short, ranging from 0 to 32K words; Medium, spanning from 32K to 128K words; and Long, covering 128K to 2M words.

As Table 9 illustrates, our model exhibits notable strengths in processing Ruler's long-context reasoning tasks. While performance at the 64k input level remains competitive with leading models (including GPT-4o and Claude-3.5-Sonnet) with minimal variation, MiniMax-Text-01 establishes a distinct advantage beginning at 128k, achieving impressive scores and surpassing all benchmark models. This superiority becomes particularly pronounced in ultra-long-context scenarios (such as 1M), where MiniMax-Text-01 maintains its commanding lead. Moreover, as evident in Table $10^{3}$, MiniMax-Text-01 exhibits outstanding capabilities in LongBench-V2's long-context reasoning tasks. The model achieves state-of-the-art results among all evaluated systems in the w/ CoT setting, while also displaying remarkable effectiveness in scenarios w/o CoT.

Overall, MiniMax-Text-01 demonstrates exceptional capability in long-context understanding especially reasoning tasks, both with and without CoT reasoning, particularly excelling in scenarios requiring complex reasoning. The exceptional robustness and stability of the model in processing long-context understanding tasks can be attributed to the hybrid architecture with half RoPE and carefully tuned training recipes for both pre-training and alignment, which enhance the model's ability to handle long sequences effectively.

Table 9 | Performance comparison of MiniMax-Text-01 on Ruler.

<table><tr><td>Model</td><td>4k</td><td>8k</td><td>16k</td><td>32k</td><td>64k</td><td>128k</td><td>256k</td><td>512k</td><td>1M</td></tr><tr><td>GPT-4o (11-20)</td><td>0.970</td><td>0.921</td><td>0.890</td><td>0.888</td><td>0.884</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Claude-3.5-Sonnet (10-22)</td><td>0.965</td><td>0.960</td><td>0.957</td><td>0.950</td><td>0.952</td><td>0.938</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Gemini-1.5-Pro (002)</td><td>0.962</td><td>0.960</td><td>0.960</td><td>0.958</td><td>0.938</td><td>0.917</td><td>0.916</td><td>0.861</td><td>0.850</td></tr><tr><td>Gemini-2.0-Flash (exp)</td><td>0.960</td><td>0.960</td><td>0.951</td><td>0.957</td><td>0.937</td><td>0.860</td><td>0.797</td><td>0.709</td><td>-</td></tr><tr><td>MiniMax-Text-01</td><td>0.963</td><td>0.961</td><td>0.953</td><td>0.954</td><td>0.943</td><td>0.947</td><td>0.945</td><td>0.928</td><td>0.910</td></tr></table>

Table 10 | Performance comparison of MiniMax-Text-01 on LongBench v2.

<table><tr><td>Model</td><td>overall</td><td>easy</td><td>hard</td><td>short</td><td>medium</td><td>long</td></tr><tr><td>Human</td><td>53.7</td><td>100.0</td><td>25.1</td><td>47.2</td><td>59.1</td><td>53.7</td></tr><tr><td colspan="7">w/ CoT</td></tr><tr><td>GPT-4o (11-20)</td><td>51.4</td><td>54.2</td><td>49.7</td><td>59.6</td><td>48.6</td><td>43.5</td></tr><tr><td>Claude-3.5-Sonnet (10-22)</td><td>46.7</td><td>55.2</td><td>41.5</td><td>53.9</td><td>41.9</td><td>44.4</td></tr><tr><td>Deepseek-V3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Qwen2.5-72B-Inst.</td><td>43.5</td><td>47.9</td><td>40.8</td><td>48.9</td><td>40.9</td><td>39.8</td></tr><tr><td>MiniMax-Text-01</td><td>56.5</td><td>66.1</td><td>50.5</td><td>61.7</td><td>56.7</td><td>47.2</td></tr><tr><td colspan="7">w/o CoT</td></tr><tr><td>GPT-4o (11-20)</td><td>50.1</td><td>57.4</td><td>45.6</td><td>53.3</td><td>52.4</td><td>40.2</td></tr><tr><td>Claude-3.5-Sonnet (10-22)</td><td>41.0</td><td>46.9</td><td>37.3</td><td>46.1</td><td>38.6</td><td>37.0</td></tr><tr><td>Deepseek-V3</td><td>48.7</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Qwen2.5-72B-Inst.</td><td>42.1</td><td>42.7</td><td>41.8</td><td>45.6</td><td>38.1</td><td>44.4</td></tr><tr><td>MiniMax-Text-01</td><td>52.9</td><td>60.9</td><td>47.9</td><td>58.9</td><td>52.6</td><td>43.5</td></tr></table>

##### 5.7.2.3 Long In-Context Learning

This dimension evaluates the model's ability to learn from context, a core area of research in lifelong learning. We benchmark our Long In-Context Learning capability with the MTOB (Machine Translation

from One Book) (Tanzer et al., 2024) dataset.

The task requires a model to translate between English and Kalamang, a language that is very limited in open data and thus within the training corpus, and the LLM is expected to learn the language only from parts of a grammar book and 375 translation examples, all given in the context for each translation query (Appendix B.1). The context length is $\sim 81\mathrm{K}$ tokens under a half-book setting and $\sim 133\mathrm{K}$ tokens under a total-book setting. We present our results in Table 11.

![](images/24056a2bd0f10a794c98f9c70fff8464dbaccfe2d8b8ff70b4bdb37b50c00162.webp)  
Figure 16 | Changes of eng → kalam (ChrF) during the whole long-context extension training process.

We carefully examined the pre-training data and found that only a very small amount of data contains Kalamang-related content. As a result, the eng → kalam (ChrF) score of our model is the lowest in the no-context scenario, while other models we compared with likely have had their pre-train or post-train data enhanced with relevant Kalamang data. As well as the delta half and full book metrics, our model surpasses all models in terms of the eng → kalam (ChrF) metric. And our model also has comparable performance with other models on kalam → eng (BLEURT) metric.

In the course of long-context extension, as described in section 4.2, we observed a gradual enhancement in In-Context Learning ability, as indicated by MTOB, illustrated in Figure 16. While we have explored some remarkable works(Agarwal et al., 2024; Dong et al., 2024) specifically aimed at improving In-Context Learning capabilities, we believe that such ability should merely be one aspect of the reasoning capabilities of long-context models. Therefore, we plan to conduct in-depth research on long-context data quality and scale from a more fundamental perspective to further enhance the long-context reasoning capabilities of our model.

Table 11 | Performance comparison of MiniMax-Text-01 on MTOB.

<table><tr><td>Context Type</td><td>no context</td><td>half book</td><td>full book</td><td>Δ half book</td><td>Δ full book</td></tr><tr><td colspan="6">eng → kalam (ChrF)</td></tr><tr><td>GPT-4o (11-20)</td><td>9.90</td><td>54.30</td><td>-</td><td>44.40</td><td>-</td></tr><tr><td>Claude-3.5-Sonnet (10-22)</td><td>20.22</td><td>53.62</td><td>55.65</td><td>33.39</td><td>35.42</td></tr><tr><td>Gemini-1.5-Pro (002)</td><td>16.79</td><td>53.68</td><td>57.90</td><td>36.89</td><td>41.11</td></tr><tr><td>Gemini-2.0-Flash (exp)</td><td>12.20</td><td>49.50</td><td>53.30</td><td>37.30</td><td>41.10</td></tr><tr><td>Qwen-Long</td><td>16.55</td><td>48.48</td><td>45.94</td><td>31.92</td><td>29.39</td></tr><tr><td>MiniMax-Text-01</td><td>6.0</td><td>51.74</td><td>51.60</td><td>45.7</td><td>45.6</td></tr><tr><td colspan="6">kalam → eng (BLEURT)</td></tr><tr><td>GPT-4o (11-20)</td><td>33.20</td><td>58.30</td><td>-</td><td>25.10</td><td>-</td></tr><tr><td>Claude-3.5-Sonnet (10-22)</td><td>31.42</td><td>59.70</td><td>62.30</td><td>28.28</td><td>30.88</td></tr><tr><td>Gemini-1.5-Pro (002)</td><td>32.02</td><td>61.52</td><td>63.09</td><td>29.50</td><td>31.07</td></tr><tr><td>Gemini-2.0-Flash (exp)</td><td>33.80</td><td>57.50</td><td>57.00</td><td>23.70</td><td>23.20</td></tr><tr><td>Qwen-Long</td><td>30.13</td><td>53.14</td><td>32.15</td><td>23.01</td><td>2.02</td></tr><tr><td>MiniMax-Text-01</td><td>33.65</td><td>57.10</td><td>58.00</td><td>23.45</td><td>24.35</td></tr></table>

### 5.8 User-in-the-loop

While achieving top performance on the core open-source benchmarks, we realize that academic evaluations lack an understanding of real-world user interactions. Hence, we also focus on monitoring and improving user experience through our Hailuo AI $^{4}$ by incorporating user-in-the-loop evaluations based on real-world cases and adapting tools for better usability and performance in practical applications.

#### 5.8.1 In-House Evaluations

We maintain a series of in-house evaluations that include: (1) automatic assessments of General Assistant capabilities, Knowledge Q&A, Creative Writing, Hard Capability, Instruction Following, Coding, Safety, and Long Context, and (2) expert human evaluations. It's worth noting that since our test queries are primarily derived from Hailuo AI user interactions, a significant portion of our in-house samples are in Mandarin and deeply rooted in Chinese cultural contexts.

Our results indicate a notable discrepancy between performance on academic benchmarks and actual user experience, where leading open-source and commercial models can underperform when used as interactive assistants. We show in Table 12 $^{5}$ that, through our dedicated efforts, MiniMax-Text-01 is able to handle these situations quite well. In general, our model outperforms other models in common Assistant scenarios, particularly when compared to open-source counterparts. This superiority is most evident in our Creative Writing (Appendix B.5, B.7, B.6) and Knowledge Q&A collections, where it aligns more closely with user intentions than other models, delivering accurate and detailed responses to a wide range of queries. In productivity scenarios that require Long Context (Appendix B.3), such as document translation, summarization, and analysis, our model demonstrates high proficiency and reliability. Moreover, we prioritize the safety of our model, as it achieves top-tier performance on our established in-house Safety benchmarks.

Table 12 | Performance comparison of MiniMax-Text-01 on in-house benchmarks.

<table><tr><td></td><td>General Assistant</td><td>Hard Capability</td><td>Creative Writing</td><td>Knowledge Q&amp;A</td><td>Instruction Following</td><td>Coding</td><td>Safety</td><td>Long Context</td></tr><tr><td>GPT-4o (11-20)</td><td>70.9</td><td>73.5</td><td>70.3</td><td>69.2</td><td>50.4</td><td>94.0</td><td>85.4</td><td>86.2</td></tr><tr><td>GPT-4o (08-06)</td><td>63.5</td><td>62.0</td><td>66</td><td>68.0</td><td>49.1</td><td>93.6</td><td>79.7</td><td>58.3</td></tr><tr><td>GPT-4o (05-13)</td><td>67.7</td><td>63.3</td><td>58.3</td><td>69.6</td><td>49.6</td><td>93.2</td><td>79.7</td><td>77.2</td></tr><tr><td>Claude-3.5-Sonnet (10-22)</td><td>66.8</td><td>68.3</td><td>54.3</td><td>52.0</td><td>61.5</td><td>94.4</td><td>92.9</td><td>47.1</td></tr><tr><td>Claude-3.5-Sonnet (06-20)</td><td>60.5</td><td>67.4</td><td>51.0</td><td>51.8</td><td>64.4</td><td>93.6</td><td>95.0</td><td>47.1</td></tr><tr><td>Gemini-2.0-Flash (exp)</td><td>70.1</td><td>61.8</td><td>70.0</td><td>75.1</td><td>39.9</td><td>86.5</td><td>66.2</td><td>81.9</td></tr><tr><td>Qwen2.5-72B-Inst.</td><td>66.4</td><td>66.1</td><td>61.7</td><td>68.9</td><td>34.1</td><td>93.9</td><td>-</td><td>81.5</td></tr><tr><td>DeepSeek-V3</td><td>66.8</td><td>68.7</td><td>64.6</td><td>77.0</td><td>51.8</td><td>94.0</td><td>74.9</td><td>77.8</td></tr><tr><td>Llama-3.1-405B-Inst.</td><td>53.3</td><td>-</td><td>63.6</td><td>46.0</td><td>50.3</td><td>87.6</td><td>70.7</td><td>60.3</td></tr><tr><td>MiniMax-Text-01</td><td>73.9</td><td>64.8</td><td>81.3</td><td>78.6</td><td>46.3</td><td>90.2</td><td>90.9</td><td>93.8</td></tr></table>

Meanwhile, we are agile in gathering and updating complex productivity scenarios with multilevel instruction following requests at which our model fails and current LLMs cannot master, constructing our Harder Capability and Instruction Following in-house evaluations. While leading LLMs tend to underperform in these sets, these requests reflect our model's limitations when given multi-level instructions, which stems primarily from insufficient training data for specific instruction types. Moving forward, we are committed to substantially expanding our training dataset with high-quality, targeted content to address these gaps and improve model capabilities.

#### 5.8.2 Search in Hailuo AI

During user interaction case studies, we find a model's capability to utilize search tools can compensate for the limited knowledge boundary by accessing real-time, extensive, and precise information from the web. To maximize the model's benefits from search while minimizing additional performance degradation, we first carefully pre-define the scope of search scenarios, which cover approximately 30 \~ 40% of user queries, including but not limited to precision-demanding, domain-specific, and time-sensitive requests. Meanwhile, to ensure a seamless conversation experience, we define the system as invoking tools directly through special tokens, which avoid the complexity of multi-step planning (Chen et al., 2024b) or chain-of-thought reasoning $^{6}$ that might disrupt the natural flow of the interactions. We create SFT datasets comprising search and non-search decisions across diverse domains, while carefully controlling for other interaction features unrelated to search decisions, such as conversation length, to maintain uniform data distribution across each dimension and prevent overfitting. Importantly, we employ the corresponding reward model of each sample to ensure response quality, failing at which would introduce suboptimal samples into the training data, potentially affecting the model's fundamental capabilities. The search decision boundary was calibrated to align with the model's knowledge boundaries, discarding samples that our model already masters from the search corpus, such as general Chinese knowledge Q&A. After careful assessments by human evaluation experts, we conclude that our model's use of the search tool extensively improved user experience, landing at a performance leap from $58\%$ to $71.5\%$ on our out-of-domain Hailuo AI end-to-end evaluation (Appendix B.9). Since we are unsure whether other LLM-based assistants include similar search tools, we refrain from making unfair performance comparisons.

## 6 Vision-language Model

By integrating an image encoder and an image adapter into our MiniMax-Text-01 model, we develop MiniMax-VL-01, which extends the capabilities of the model to visual understanding tasks. To ensure robust visual understanding, we design a proprietary dataset and implement a multi-stage training strategy, where the newly introduced image encoder and adapter first undergo large-scale visual pre-training, followed by comprehensive fine-tuning of the entire pipeline.

In the following section, we begin with a comprehensive description of the dataset used for training our image encoder and vision-language model. Subsequently, we provide an in-depth overview of the model architecture, followed by an exposition of our four-stage training regimen. We conclude the section by presenting our benchmark results.

### 6.1 Multimodal Data

#### 6.1.1 Caption Data

To pre-train the vision encoder, we curate a substantial image-caption dataset by aggregating and filtering data from internet sources. Our Vision Transformer (ViT) is trained using 694 million unique image-caption pairs. To enhance data quality, we acquire refined captions for 180 million images within these pairs. During the training process, we employ an augmentation strategy by randomly sampling raw and refined captions with equal probability $p = 0.5$.

#### 6.1.2 Description Data

In existing vision-language models, the utility of descriptive imagery for model training has been well-documented (Li et al., 2024a, 2022, 2023; Schuhmann et al., 2021). To further explore this avenue, we have compiled a dataset consisting of 100 million images sourced from open resources such as Common Crawl. Each image in this dataset is paired with a fine-grained description, which is initially synthesized by a caption model and subsequently refined through humans. On average, these descriptions comprise approximately 300 text tokens per image. Description data serves as a robust resource for modal alignment and enhancing understanding in further training.

#### 6.1.3 Instruction Data

To train MiniMax-VL-01, we construct a comprehensive and diverse instruction-based dataset by synthesizing an extensive range of question-answer (QA) pairs involving visual inputs. These QA pairs are meticulously designed to cover a wide array of image-related tasks, such as text extraction, object localization, and geometry problem solving. The dataset generation process prioritizes both diversity and realism, ensuring that the instructions capture varying degrees of complexity and linguistic styles. During training, we apply an augmentation strategy by randomly sampling different types of QA prompts with balanced probabilities, thereby enabling the model to generalize effectively across diverse instructional formats and interaction patterns.

#### 6.1.4 Data Distribution

To demonstrate the diversity of our VLM data, we uniformly sample 1 million image-instruction pairs from the instruction data and use another VLM to assign a concise tag (e.g., object localization) that represents the primary capability required for each pair. This analysis yielded around 50,000 unique tags, and the top 2,817 tags appeared more than 10 times. The distribution of these prominent tags is visualized in Figure 17, where we further group these top tags into 14 major categories.

### 6.2 Architecture

#### 6.2.1 Overall Architecture

Our MiniMax-VL-01 architecture adheres to the “ViT-MLP-LLM” paradigm, which has been widely embraced in numerous multimodal large language models (MLLMs). The architecture consists of three main components: a Vision Transformer (ViT) with 303 million parameters for visual encoding, a two-layer MLP projector initialized randomly for image adaptation, and the MiniMax-Text-01 model serving as the foundational large language model (LLM).

![](images/001600985b099089e57cd5812e5ce5b5aff6db1e7f40ffbad567b47d4b3827fb.webp)  
Figure 17 | Visualization of top tags of sampled instruction data. The category and percentage for each group of clustered tags are displayed in the inner layer, only top-10 tags of each group are displayed for clarity.

We implement a dynamic resolution strategy by resizing the input image according to a predefined grid configuration list, ranging from $336 \times 336$ to $2016 \times 2016$, while maintaining a standard thumbnail at a resolution of $336 \times 336$. The resized images are subsequently partitioned into non-overlapping patches, each measuring $336 \times 336$. Both the image patches and the thumbnail are independently encoded, and their encoded features are concatenated to construct a comprehensive image feature representation.

In contrast to traditional approaches that rely on pooling or other downsampling techniques to compress feature representations, our model leverages its powerful capacity for processing long sequences, allowing for the direct utilization of raw high-dimensional features during training. This strategy mitigates potential information loss and substantially improves the model's adaptability to multi-scale inputs. Moreover, by projecting both image patches and thumbnails into a unified feature space, our method significantly enhances the model's robustness and representational expressiveness when handling diverse and complex visual inputs.

#### 6.2.2 Vision Encoder

We employ a lightweight ViT-L/14 (Dosovitskiy et al., 2021) as the foundational structure for our vision encoder and train it from scratch. Following a standard pipeline, the input image tensor is initially processed through a convolutional layer to extract discrete patches, to which absolute positional embeddings are subsequently appended. The resulting tensors are then passed through a series of multi-head residual attention blocks. This architecture is particularly effective in capturing intricate visual details and the complex interrelationships within images.

We utilize contrastive learning to enhance the alignment between corresponding image-caption pairs while diminishing the alignment between non-corresponding pairs. Specifically, we follow the approach introduced in CoCa (Yu et al., 2022), which augments image-text contrastive learning with an additional decoder and image-text cross-attention mechanisms. The network is jointly optimized using a combination of contrastive loss and cross-entropy loss.

Our ViT-L/14 model is initially trained at a resolution of $224 \times 224$ for 37 billion image-caption pairs and subsequently fine-tuned at $336 \times 336$ for 1.2 billion pairs. For both resolutions, the captions are truncated to 76 tokens. Our ViT-L/14 encoder achieves a zero-shot classification accuracy of 80.55% at $336 \times 336$ resolution on the ImageNet-1K dataset.

### 6.3 Training Recipes

We employ a four-stage training strategy to enable the model to progressively develop comprehensive multimodal understanding capabilities while retaining its language understanding skills. Additionally, the model's question-answering and instruction-following abilities, as well as its alignment with human preferences, are methodically refined throughout these stages.

Stage I: Modality alignment. In this stage, our primary objective is to achieve alignment between visual and text tokens by enabling the model to accurately generate appropriate captions for given images. To this end, we update the weights of both the image adapter and the vision encoder to optimize their performance in this multimodal task. During this phase, we utilize a total of 80 billion tokens sampled from our image description dataset. Empirically, we have found that increasing the image resolution does not yield improvements in downstream task accuracy. Therefore, all images are processed at a fixed resolution of $336 \times 336$ to reduce computational costs.

Stage II: Enhancement of Vision Understanding. This stage can be regarded as a standard instruction tuning phase, during which all model parameters are open to updates. The primary goal is to align the model's output with human instructions and enhance its ability to perform a diverse range of vision understanding tasks. To achieve this, the model is trained using 420 billion multimodal tokens sampled from our instruction datasets, combined with MiniMax-Text-01 post-training data in a ratio of 20:1. This approach ensures that the language modeling capability is maintained while the model acquires new multimodal capabilities.

Stage III: Enhancement of User Experience. This stage is designed to further enhance the model's capabilities in real-world scenarios and when handling challenging user inputs. We curate sophisticated multimodal data using images sourced from applications that people commonly interact with. Conversations are meticulously labeled to emulate authentic user input and to ensure the provision of accurate, helpful, and diverse responses across multiple conversational turns. The data construction for this stage is guided by an independent human-labeled test set that prioritizes not only accuracy but also the overall quality in terms of user experience. The resulting dataset comprises 44.8 billion multimodal tokens and is trained for one epoch.

Stage IV: Enhancement of Preference. In the final stage, we utilize Direct Preference Optimization (DPO) to further enhance model performance and user experience. We construct a training dataset consisting of 40,000 image-text pairs through the following process:

\- Prompt Selection. Prompts are curated from both instruction data and real user interaction data. These prompts are selected to cover a wide range of general scenarios and to specifically address persistent issues identified after Stage III, such as occasional repetitive outputs in complex OCR scenarios.

\- Response Generation. We employ diverse strategies, including: generating multiple candidate responses by varying sampling temperature parameters; creating response variants through image weakening in specific scenarios; and using MiniMax-Text-01 to deliberately introduce hallucinations or errors into high-quality responses to generate contrastive samples in specific scenarios.

\- Reward Assignment. Large language models, particularly MiniMax-Text-01, are utilized as evaluators in this stage. Multi-dimensional evaluation criteria are designed to enable a systematic and comprehensive assessment of the relationships among prompts, ground truth answers, and generated responses.

\- Pair Construction. Based on the evaluation results, we select the highest-scoring responses as positive samples and the lowest-scoring ones as negative samples, while discarding pairs with insignificant score differences.

In addition to incorporating image-text pairs, we also include a significant proportion of pure text pairs, as elaborated in Section 5.4.1. It is noteworthy that when Direct Preference Optimization (DPO) is applied to highly capable foundation models, there is a propensity for overfitting. To counteract this issue, we adopt an early stopping strategy, which involves terminating the training process prior to the completion of a full epoch. This approach is designed to preserve the model's generalization capabilities.

By following this multi-stage training strategy, we ensure that our model not only demonstrates proficiency in understanding and generating high-quality text but also aligns with human values and safety standards. This comprehensive approach to training allows us to strike a balance between model performance and ethical considerations, thereby producing a model that is both effective and responsible.

### 6.4 Benchmarks

To assess the performance of our vision-language model, we maintain a diverse set of benchmarks, including MMMU (Yue et al., 2024a), MMMU-Pro (Yue et al., 2024b), ChartQA (Masry et al., 2022), DocVQA (Mathew et al., 2021), OCRBench (Liu et al., 2024b), AI2D (Kembhavi et al., 2016), MathVista (Lu et al., 2023), OlympiadBench (He et al., 2024a), MMLongBench-Doc (Ma et al., 2024), MEGA-Bench (Chen et al., 2024a) and an in-house benchmark. These benchmarks help evaluate the model's abilities in various areas, including knowledge, visual reasoning, mathematics, science, long context handling, and user experience. We detail our evaluation configuration for each benchmark in Appendix D. As shown in Table 13, MiniMax-VL-01 achieves competitive performance across various vision-language tasks, demonstrating the following key strengths and limitations:

Common Downstream Tasks. In standard vision-language downstream tasks, MiniMax-VL-01 exhibits performance on par with GPT-4o, particularly excelling in visual question answering. This strong performance is attributed to its extensive multi-stage training process, enabling the model to effectively understand and reason across visual and textual inputs. However, MiniMax-VL-01 still struggles with advanced mathematical reasoning tasks, as assessed by OlympiadBench (He et al., 2024a).

Long Context. We assess MiniMax-VL-01's capability for long-context comprehension and retrieval using MMLongBench-Doc (Ma et al., 2024). The results show that our model outperforms most counterparts, except GPT-4o-11-20. Despite its strong performance overall, MiniMax-VL-01 demonstrates a noticeable gap in both single-page (acc: $47.3\%$ ) and cross-page (acc: $28.4\%$ ) subsets.

Table 13 | Performance of MiniMax-VL-01 on academic and in-house benchmarks.

<table><tr><td>Tasks</td><td>GPT-4o(11-20)</td><td>Claude-3.5-Sonnet (10-22)</td><td>Gemini-1.5-Pro (002)</td><td>Gemini-2.0-Flash (exp)</td><td>Qwen2-VL-72B-Inst.</td><td>InternVL2.5-78B</td><td>LLama-3.2-90B</td><td>MiniMax-VL-01</td></tr><tr><td colspan="9">Knowledge</td></tr><tr><td> $MMMU^{*}_{val+dev}$ </td><td>63.5</td><td>72.0</td><td>68.4</td><td>70.6</td><td>64.5</td><td>66.5</td><td>62.1</td><td>68.5</td></tr><tr><td> $MMMU-Pro^{*}_{full}$ </td><td>54.5</td><td>54.7</td><td>50.9</td><td>57.0</td><td>43.2</td><td>47.3</td><td>36.0</td><td>52.7</td></tr><tr><td colspan="9">Visual Q&amp;A</td></tr><tr><td> $ChartQA^{*}_{relaxed}$ </td><td>88.1</td><td>90.8</td><td>88.7</td><td>88.3</td><td>91.2</td><td>91.5</td><td>85.5</td><td>91.7</td></tr><tr><td>DocVQA*</td><td>91.1</td><td>94.2</td><td>91.5</td><td>92.9</td><td>97.1</td><td>96.1</td><td>90.1</td><td>96.4</td></tr><tr><td>OCRBench</td><td>806</td><td>790</td><td>800</td><td>846</td><td>856</td><td>847</td><td>805</td><td>865</td></tr><tr><td colspan="9">Mathematics &amp; Sciences</td></tr><tr><td>AI2D*</td><td>83.1</td><td>82.0</td><td>80.9</td><td>85.1</td><td>84.4</td><td>86.8</td><td>78.9</td><td>83.3</td></tr><tr><td> $MathVista^{*}_{testmini}$ </td><td>62.1</td><td>65.4</td><td>70.6</td><td>73.1</td><td>69.6</td><td>68.4</td><td>57.3</td><td>68.6</td></tr><tr><td> $OlympiadBench_{full}$ </td><td>25.2</td><td>28.4</td><td>32.1</td><td>46.1</td><td>21.9</td><td>25.1</td><td>19.3</td><td>24.2</td></tr><tr><td colspan="9">Long Context</td></tr><tr><td>M-LongDocacc</td><td>41.4</td><td>31.4</td><td>26.2</td><td>31.4</td><td>11.6</td><td>19.7</td><td>13.9</td><td>32.5</td></tr><tr><td colspan="9">Comprehensive</td></tr><tr><td>MEGA-Benchmacro</td><td>49.4</td><td>51.4</td><td>45.9</td><td>53.9</td><td>46.8</td><td>45.3</td><td>19.9</td><td>47.4</td></tr><tr><td colspan="9">User Experience</td></tr><tr><td>In-house Benchmark</td><td>62.3</td><td>47.0</td><td>49.2</td><td>72.1</td><td>40.6</td><td>34.8</td><td>13.6</td><td>56.6</td></tr><tr><td colspan="9">* Evaluated following a O-shot CoT setting.</td></tr></table>

Comprehensive Benchmark. On the recently introduced MEGA-Bench (Chen et al., 2024a), a realistic and comprehensive evaluation suite, MiniMax-VL-01 shows competitive overall capabilities, surpassing existing open-source vision LLMs. While it excels in diverse sub-tasks such as knowledge and coding, the model faces challenges in more complex tasks, including planning and metric assessments.

In-house User Experience Benchmark. While academic benchmarks often focus on problem-solving, they frequently fail to capture the nuances of real-world user interactions with models. To bridge this gap, we develop an in-house benchmark comprising 90 diverse image-related tasks, each designed with tailored and challenging instructions. The images and instructions in the benchmark are strictly deduplicated to not overlap with the training set at any stage. Task relevance is manually verified, with a detailed checklist annotated for each sample to ensure precise evaluation. The final test set consists of 524 meticulously annotated samples in both Chinese and English, but Chinese is primarily used. We illustrate some samples in Appendix C. In a win-rate comparison against a top-leading vision-language model, our model outperforms all open-source models and approaches the performance of GPT-4o-11-20 with a narrow margin.

## 7 Conclusion and Future work

In this report, we present MiniMax-Text-01 and MiniMax-VL-01, two novel models developed entirely from the ground up. These models demonstrate top-tier performance across standard benchmarks, particularly excelling in long-context processing with the ability to handle context windows of up to 4 million tokens. Our research findings challenge the prevailing assumption that state-of-the-art language models must be built upon traditional attention mechanisms. By strategically integrating linear attention with optimized hardware utilization and carefully designing training recipes, we have successfully expanded the context window by an order of magnitude. This breakthrough not only enhances the efficiency and scalability of LLMs but also paves the way for future models to support even longer context windows and facilitate the development of more sophisticated AI agents. To promote collaboration and advancement in the field, we have made our model publicly available at https://github.com/MiniMax-AI. For general use and evaluation, we provide a Chatbot with online search capabilities (https://www.hailuo.ai/) and the online API (https://intl.minimaxi.com). We are committed to keeping this series open source and will release updates as we develop improved models.

While MiniMax-Text-01 and MiniMax-VL-01 show strong performance in general language and vision-language tasks, we acknowledge several limitations that necessitate further exploration:

1. Long-Context Evaluation: Current evaluation datasets for long-context retrieval tasks are primarily designed for artificial or simplified scenarios, and the assessment of long-text reasoning capabilities remains limited in practical applications such as document analysis. We plan to enhance long-context retrieval in more realistic settings and expand the evaluation of long-context reasoning across a wider array of tasks.

2. Model Architecture: The model currently retains a 1/8 component with vanilla softmax attention. We are investigating more efficient architectures that can eliminate softmax attention entirely, potentially enabling unlimited context windows without computational overhead.

3. Complex Programming Tasks: The model's performance on advanced programming tasks is to be improved, as the coding dataset in our pre-training stage is still limited at the moment. We are continuously improving training data selection and refining continue training procedures to address these limitations in the next model version.

## References

Marah Abdin, Jyoti Aneja, Harkirat Behl, Sébastien Bubeck, Ronen Eldan, Suriya Gunasekar, Michael Harrison, Russell J Hewett, Mojan Javaheripi, Piero Kauffmann, et al. Phi-4 technical report. arXiv preprint arXiv:2412.08905, 2024.

Rishabh Agarwal, Avi Singh, Lei M Zhang, Bernd Bohnet, Luis Rosias, Stephanie Chan, Biao Zhang, Ankesh Anand, Zaheer Abbas, Azade Nova, et al. Many-shot in-context learning. arXiv preprint arXiv:2404.11018, 2024.

Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebron, and Sumit Sanghai. GQA: Training generalized multi-query transformer models from multi-head checkpoints. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 4895–4901, 2023.

Anthropic. Introducing claude 3.5 sonnet, 2024. URL https://www.anthropic.com/news/claude-3-5-sonnet.

Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, et al. Program synthesis with large language models. arXiv preprint arXiv:2108.07732, 2021.

Alexei Baevski and Michael Auli. Adaptive input representations for neural language modeling. arXiv preprint arXiv:1809.10853, 2018.

Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, Dawn Drain, Stanislav Fort, Deep Ganguli, Tom Henighan, et al. Training a helpful and harmless assistant with reinforcement learning from human feedback. arXiv preprint arXiv:2204.05862, 2022a.

Yuntao Bai, Saurav Kadavath, Sandipan Kundu, Amanda Askell, Jackson Kernion, Andy Jones, Anna Chen, Anna Goldie, Azalia Mirhoseini, Cameron McKinnon, et al. Constitutional AI: Harmlessness from AI feedback. arXiv preprint arXiv:2212.08073, 2022b.

Yushi Bai, Shangqing Tu, Jiajie Zhang, Hao Peng, Xiaozhi Wang, Xin Lv, Shulin Cao, Jiazheng Xu, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. LongBench v2: Towards deeper understanding and reasoning on realistic long-context multitasks. arXiv preprint arXiv:2412.15204, 2024.

Iz Beltagy, Matthew E Peters, and Arman Cohan. Longformer: The long-document transformer. arXiv preprint arXiv:2004.05150, 2020.

Yonatan Bisk, Rowan Zellers, Jianfeng Gao, Yejin Choi, et al. PIQA: Reasoning about physical commonsense in natural language. In Proceedings of the AAAI conference on artificial intelligence, volume 34, pages 7432–7439, 2020.

Andrei Z Broder. On the resemblance and containment of documents. In Proceedings. Compression and Complexity of SEQUENCES 1997 (Cat. No. 97TB100171), pages 21–29. IEEE, 1997.

Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. Advances in neural information processing systems, 33:1877–1901, 2020.

Jiacheng Chen, Tianhao Liang, Sherman Siu, Zhengqing Wang, Kai Wang, Yubo Wang, Yuansheng Ni, Wang Zhu, Ziyan Jiang, Bohan Lyu, et al. MEGA-Bench: Scaling multimodal evaluation to over 500 real-world tasks. arXiv preprint arXiv:2410.10563, 2024a.

Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating large language models trained on code. arXiv preprint arXiv:2107.03374, 2021.

Zehui Chen, Kuikun Liu, Qiuchen Wang, Jiangning Liu, Wenwei Zhang, Kai Chen, and Feng Zhao. MindSearch: Mimicking human minds elicits deep ai searcher. arXiv preprint arXiv:2407.20183, 2024b.

Rewon Child, Scott Gray, Alec Radford, and Ilya Sutskever. Generating long sequences with sparse transformers. arXiv preprint arXiv:1904.10509, 2019.

Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. PaLM: Scaling language modeling with pathways. Journal of Machine Learning Research, 24(240):1–113, 2023.

Aidan Clark, Diego de Las Casas, Aurelia Guy, Arthur Mensch, Michela Paganini, Jordan Hoffmann, Bogdan Damoc, Blake Hechtman, Trevor Cai, Sebastian Borgeaud, et al. Unified scaling laws for routed language models. In International Conference on Machine Learning (ICML), pages 4057–4086. PMLR, 2022.

Christopher Clark, Kenton Lee, Ming-Wei Chang, Tom Kwiatkowski, Michael Collins, and Kristina Toutanova. BoolQ: Exploring the surprising difficulty of natural yes/no questions. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pages 2924–2936, 2019.

Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try ARC, the AI2 reasoning challenge. arXiv preprint arXiv:1803.05457, 2018.

Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168, 2021.

Tri Dao. FlashAttention-2: Faster attention with better parallelism and work partitioning. In The Twelfth International Conference on Learning Representations, 2024. URL https://openreview.net/forum?id=mZn2Xyh9Ec.

Tri Dao and Albert Gu. Transformers are ssms: Generalized models and efficient algorithms through structured state space duality. arXiv preprint arXiv:2405.21060, 2024.

Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. FlashAttention: Fast and memory-efficient exact attention with io-awareness. Advances in Neural Information Processing Systems, 35:16344–16359, 2022.

Alexandre de Brébisson and Pascal Vincent. A cheap linear attention mechanism with fast lookups and fixed-size representations. arXiv preprint arXiv:1609.05866, 2016.

DeepSeek-AI. DeepSeek-V3 technical report, 2024. URL https://arxiv.org/abs/2412.19437.

Qingxiu Dong, Lei Li, Damai Dai, Ce Zheng, Jingyuan Ma, Rui Li, Heming Xia, Jingjing Xu, Zhiyong Wu, Baobao Chang, et al. A survey on in-context learning. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 1107–1128, 2024.

Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In International Conference on Learning Representations, 2021. URL https://openreview.net/forum?id=YicbFdNTTy.

Dheeru Dua, Yizhong Wang, Pradeep Dasigi, Gabriel Stanovsky, Sameer Singh, and Matt Gardner. DROP: A reading comprehension benchmark requiring discrete reasoning over paragraphs. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pages 2368–2378, 2019.

Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. The Llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

William Fedus, Barret Zoph, and Noam Shazeer. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. Journal of Machine Learning Research, 23(120):1–39, 2022.

Leo Gao, Tom Dupré la Tour, Henk Tillman, Gabriel Goh, Rajan Troll, Alec Radford, Ilya Sutskever, Jan Leike, and Jeffrey Wu. Scaling and evaluating sparse autoencoders. arXiv preprint arXiv:2406.04093, 2024.

Paolo Glorioso, Quentin Anthony, Yury Tokpanov, James Whittington, Jonathan Pilault, Adam Ibrahim, and Beren Millidge. Zamba: A compact 7b SSM hybrid model. arXiv preprint arXiv:2405.16712, 2024.

Xavier Glorot and Yoshua Bengio. Understanding the difficulty of training deep feedforward neural networks. In Proceedings of the thirteenth international conference on artificial intelligence and statistics, pages 249–256. JMLR Workshop and Conference Proceedings, 2010.

Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. In First Conference on Language Modeling, 2024. URL https://openreview.net/forum?id=tEYskw1VY2.

Suriya Gunasekar, Yi Zhang, Jyoti Aneja, Caio César Teodoro Mendes, Allie Del Giorno, Sivakanth Gopi, Mojan Javaheripi, Piero Kauffmann, Gustavo de Rosa, Olli Saarikivi, et al. Textbooks are all you need. arXiv preprint arXiv:2306.11644, 2023.

Chaoqun He, Renjie Luo, Yuzhuo Bai, Shengding Hu, Zhen Leng Thai, Junhao Shen, Jinyi Hu, Xu Han, Yujie Huang, Yuxiang Zhang, et al. OlympiadBench: A challenging benchmark for promoting agi with olympiad-level bilingual multimodal scientific problems. arXiv preprint arXiv:2402.14008, 2024a.

Yancheng He, Shilong Li, Jiaheng Liu, Yingshui Tan, Weixun Wang, Hui Huang, Xingyuan Bu, Hangyu Guo, Chengwei Hu, Boren Zheng, et al. Chinese simpleQA: A chinese factuality evaluation for large language models. arXiv preprint arXiv:2411.07140, 2024b.

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In International Conference on Learning Representations, 2021a. URL https://openreview.net/forum?id=d7KBjmI3GmQ.

Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the MATH dataset. In Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 2), 2021b. URL https://openreview.net/forum?id=7Bywt2mQsCe.

Tom Henighan, Jared Kaplan, Mor Katz, Mark Chen, Christopher Hesse, Jacob Jackson, Heewoo Jun, Tom B. Brown, Prafulla Dhariwal, Scott Gray, et al. Scaling laws for autoregressive generative modeling. arXiv preprint arXiv:2010.14701, 2020.

Danny Hernandez, Tom Brown, Tom Conerly, Nova DasSarma, Dawn Drain, Sheer El-Showk, Nelson Elhage, Zac Hatfield-Dodds, Tom Henighan, Tristan Hume, et al. Scaling laws and interpretability of learning from repeated data. arXiv preprint arXiv:2205.10487, 2022.

Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, et al. Training compute-optimal large language models. In Proceedings of the 36th International Conference on Neural Information Processing Systems, pages 30016–30030, 2022.

Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. RULER: What's the real context size of your long-context language models? arXiv preprint arXiv:2404.06654, 2024.

Weizhe Hua, Zihang Dai, Hanxiao Liu, and Quoc Le. Transformer quality in linear time. In International conference on machine learning, pages 9099–9117. PMLR, 2022.

Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. GPT-4o system card. arXiv preprint arXiv:2410.21276, 2024.

Albert Q Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, et al. Mistral 7B. arXiv preprint arXiv:2310.06825, 2023.

Mandar Joshi, Eunsol Choi, Daniel S Weld, and Luke Zettlemoyer. Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension. In Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1601–1611, 2017.

G. Kamradt. Llmtest\_needleinahaystack, 2023. URL https://github.com/gkamradt/LLMTest\_NeedleInAHaystack.

Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. arXiv preprint arXiv:2001.08361, 2020.

Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images. In Computer Vision–ECCV 2016: 14th European Conference, Amsterdam, The Netherlands, October 11–14, 2016, Proceedings, Part IV 14, pages 235–251. Springer, 2016.

Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, et al. Natural questions: a benchmark for question answering research. Transactions of the Association for Computational Linguistics, 7:453–466, 2019.

Katherine Lee, Daphne Ippolito, Andrew Nystrom, Chiyuan Zhang, Douglas Eck, Chris Callison-Burch, and Nicholas Carlini. Deduplicating training data makes language models better. In Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 8424–8445, 2022.

Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. GShard: Scaling giant models with conditional computation and automatic sharding. In International Conference on Learning Representations, 2021. URL https://openreview.net/forum?id=qrwe7XHTmYb.

Dongxu Li, Yudong Liu, Haoning Wu, Yue Wang, Zhiqi Shen, Bowen Qu, Xinyao Niu, Guoyin Wang, Bei Chen, and Junnan Li. Aria: An open multimodal native mixture-of-experts model. arXiv preprint arXiv:2410.05993, 2024a.

Junnan Li, Dongxu Li, Caiming Xiong, and Steven Hoi. BLIP: Bootstrapping language-image pre-training for unified vision-language understanding and generation. In International conference on machine learning, pages 12888–12900. PMLR, 2022.

Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. BLIP-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. In International conference on machine learning, pages 19730–19742. PMLR, 2023.

Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E Gonzalez, and Ion Stoica. From crowdsourced data to high-quality benchmarks: Arena-Hard and BenchBuilder pipeline. arXiv preprint arXiv:2406.11939, 2024b.

Hao Liu, Matei Zaharia, and Pieter Abbeel. Ring attention with blockwise transformers for near-infinite context. In The Twelfth International Conference on Learning Representations, 2024a. URL https://openreview.net/forum?id=WsRHpHH4s0.

Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. Is your code generated by ChatGPT really correct? rigorous evaluation of large language models for code generation. In Proceedings of the 37th International Conference on Neural Information Processing Systems, pages 21558–21572, 2023.

Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. OCRBench: On the hidden mystery of OCR in large multimodal models. Science China Information Sciences, 67(12):220102, 2024b.

Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In International Conference on Learning Representations, 2019. URL https://openreview.net/forum?id=Bkg6RiCqY7.

Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. MathVista: Evaluating mathematical reasoning of foundation models in visual contexts. arXiv preprint arXiv:2310.02255, 2023.

Yubo Ma, Yuhang Zang, Liangyu Chen, Meiqi Chen, Yizhu Jiao, Xinze Li, Xinyuan Lu, Ziyu Liu, Yan Ma, Xiaoyi Dong, et al. MMLongBench-Doc: Benchmarking long-context document understanding with visualizations. arXiv preprint arXiv:2407.01523, 2024.

Ahmed Masry, Do Xuan Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. ChartQA: A benchmark for question answering about charts with visual and logical reasoning. arXiv preprint arXiv:2203.10244, 2022.

Minesh Mathew, Dimosthenis Karatzas, and CV Jawahar. DocVQA: A dataset for VQA on document images. In Proceedings of the IEEE/CVF winter conference on applications of computer vision, pages 2200–2209, 2021.

Sam McCandlish, Jared Kaplan, Dario Amodei, and OpenAI Dota Team. An empirical model of large-batch training. arXiv preprint arXiv:1812.06162, 2018.

Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. Can a suit of armor conduct electricity? a new dataset for open book question answering. In Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pages 2381–2391, 2018.

Niklas Muennighoff, Alexander Rush, Boaz Barak, Teven Le Scao, Nouamane Tazi, Aleksandra Piktus, Sampo Pyysalo, Thomas Wolf, and Colin A Raffel. Scaling data-constrained language models. Advances in Neural Information Processing Systems, 36:50358–50376, 2023.

NVIDIA. Transformer engine, 2023. URL https://github.com/NVIDIA/TransformerEngine.

Jupinder Parmar, Sanjev Satheesh, Mostofa Patwary, Mohammad Shoeybi, and Bryan Catanzaro. Reuse, don't retrain: A recipe for continued pretraining of language models. arXiv preprint arXiv:2407.07263, 2024.

Guilherme Penedo, Quentin Malartic, Daniel Hesslow, Ruxandra Cojocaru, Hamza Alobeidli, Alessandro Cappelli, Baptiste Pannier, Ebtesam Almazrouei, and Julien Launay. The RefinedWeb dataset for Falcon LLM: Outperforming curated corpora with web data only. In Thirty-seventh Conference on Neural Information Processing Systems Datasets and Benchmarks Track, 2023. URL https://openreview.net/forum?id=kM5eGcdCzq.

Guilherme Penedo, Hynek Kydlíček, Loubna Ben allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro Von Werra, and Thomas Wolf. The FineWeb datasets: Decanting the web for the finest text data at scale. In The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track, 2024. URL https://openreview.net/forum?id=n6SCkn2QaG.

Zhen Qin, Xiaodong Han, Weixuan Sun, Dongxu Li, Lingpeng Kong, Nick Barnes, and Yiran Zhong. The devil in linear transformer. In Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing, pages 7025–7041, 2022a.

Zhen Qin, Weixuan Sun, Hui Deng, Dongxu Li, Yunshen Wei, Baohong Lv, Junjie Yan, Lingpeng Kong, and Yiran Zhong. cosFormer: Rethinking softmax in attention. In International Conference on Learning Representations, 2022b. URL https://openreview.net/forum?id=B18CQrx2Up4.

Zhen Qin, Xiaodong Han, Weixuan Sun, Bowen He, Dong Li, Dongxu Li, Yuchao Dai, Lingpeng Kong, and Yiran Zhong. Toeplitz neural network for sequence modeling. In The Eleventh International Conference on Learning Representations, 2023a. URL https://openreview.net/forum?id=IXmWsm4xrua.

Zhen Qin, Songlin Yang, and Yiran Zhong. Hierarchically gated recurrent neural network for sequence modeling. In Proceedings of the 37th International Conference on Neural Information Processing Systems, pages 33202–33221, 2023b.

Zhen Qin, Yuxin Mao, Xuyang Shen, Dong Li, Jing Zhang, Yuchao Dai, and Yiran Zhong. You only scan once: Efficient multi-dimension sequential modeling with lightnet. arXiv preprint arXiv:2405.21022, 2024a.

Zhen Qin, Weigao Sun, Dong Li, Xuyang Shen, Weixuan Sun, and Yiran Zhong. Lightning attention-2: A free lunch for handling unlimited sequence lengths in large language models. arXiv preprint arXiv:2401.04658, 2024b.

Zhen Qin, Weigao Sun, Dong Li, Xuyang Shen, Weixuan Sun, and Yiran Zhong. Various lengths, constant speed: Efficient language modeling with lightning attention. In International conference on machine learning, pages 41517–41535. PMLR, 2024c.

Zhen Qin, Songlin Yang, Weixuan Sun, Xuyang Shen, Dong Li, Weigao Sun, and Yiran Zhong. HGRN2: Gated linear rnns with state expansion. arXiv preprint arXiv:2404.07904, 2024d.

Jack W Rae, Sebastian Borgeaud, Trevor Cai, Katie Millican, Jordan Hoffmann, Francis Song, John Aslanides, Sarah Henderson, Roman Ring, Susannah Young, et al. Scaling language models: Methods, analysis & insights from training Gopher. arXiv preprint arXiv:2112.11446, 2021.

Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D Manning, and Chelsea Finn. Direct preference optimization: your language model is secretly a reward model. In Proceedings of the 37th International Conference on Neural Information Processing Systems, pages 53728–53741, 2023.

Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, and Yuxiong He. Zero: Memory optimizations toward training trillion parameter models. In SC20: International Conference for High Performance Computing, Networking, Storage and Analysis, pages 1–16. IEEE, 2020.

David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. GPQA: A graduate-level google-proof q&a benchmark. In First Conference on Language Modeling, 2024. URL https://openreview.net/forum?id=Ti67584b98.

Liliang Ren, Yang Liu, Yadong Lu, Yelong Shen, Chen Liang, and Weizhu Chen. Samba: Simple hybrid state space models for efficient unlimited context language modeling. arXiv preprint arXiv:2406.07522, 2024.

Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. WinoGrande: An adversarial Winograd schema challenge at scale. Communications of the ACM, 64(9):99–106, 2021.

Maarten Sap, Hannah Rashkin, Derek Chen, Ronan Le Bras, and Yejin Choi. Social IQa: Commonsense reasoning about social interactions. In Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), pages 4463–4473, 2019.

Christoph Schuhmann, Richard Vencu, Romain Beaumont, Robert Kaczmarczyk, Clayton Mullis, Aarush Katta, Theo Coombes, Jenia Jitsev, and Aran Komatsuzaki. LAION-400M: Open dataset of CLIP-filtered 400 million image-text pairs. arXiv preprint arXiv:2111.02114, 2021.

John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017.

Uri Shaham, Elad Segal, Maor Ivgi, Avia Efrat, Ori Yoran, Adi Haviv, Ankit Gupta, Wenhan Xiong, Mor Geva, Jonathan Berant, et al. SCROLLS: Standardized comparison over long language sequences. In Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing, pages 12007–12021, 2022.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Y Wu, et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

Xuyang Shen, Dong Li, Ruitao Leng, Zhen Qin, Weigao Sun, and Yiran Zhong. Scaling laws for linear complexity language models. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 16377–16426, 2024.

Yusuxke Shibata, Takuya Kida, Shuichi Fukamachi, Masayuki Takeda, Ayumi Shinohara, Takeshi Shinohara, and Setsuo Arikawa. Byte pair encoding: A text compression scheme that accelerates pattern matching. Technical Report DOI-TR-161, Department of Informatics, Kyushu University, 1999.

Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. Neurocomputing, 568:127063, 2024.

Weigao Sun, Zhen Qin, Dong Li, Xuyang Shen, Yu Qiao, and Yiran Zhong. Linear attention sequence parallelism. arXiv preprint arXiv:2404.02882, 2024.

Garrett Tanzer, Mirac Suzgun, Eline Visser, Dan Jurafsky, and Luke Melas-Kyriazi. A benchmark for learning to translate a new language from one grammar book. In The Twelfth International Conference on Learning Representations, 2024. URL https://openreview.net/forum?id=tbVWug9f2h.

Gemini Team, Petko Georgiev, Ving Ian Lei, Ryan Burnell, Libin Bai, Anmol Gulati, Garrett Tanzer, Damien Vincent, Zhufeng Pan, Shibo Wang, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530, 2024a.

Jamba Team, Barak Lenz, Alan Arazi, Amir Bergman, Avshalom Manevich, Barak Peleg, Ben Aviram, Chen Almagor, Clara Fridman, Dan Padnos, et al. Jamba-1.5: Hybrid Transformer-Mamba models at scale. arXiv preprint arXiv:2408.12570, 2024b.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. Advances in neural information processing systems, 30, 2017.

Kiran Vodrahalli, Santiago Ontanon, Nilesh Tripuraneni, Kelvin Xu, Sanil Jain, Rakesh Shivanna, Jeffrey Hui, Nishanth Dikkala, Mehran Kazemi, Bahare Fatemi, et al. Michelangelo: Long context evaluations beyond haystacks via latent structure queries. arXiv preprint arXiv:2409.12640, 2024.

Hongyu Wang, Shuming Ma, Li Dong, Shaohan Huang, Dongdong Zhang, and Furu Wei. DeepNet: Scaling transformers to 1,000 layers. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2024a.

Qiang Wang, Bei Li, Tong Xiao, Jingbo Zhu, Changliang Li, Derek F Wong, and Lidia S Chao. Learning deep transformer models for machine translation. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pages 1810–1822, 2019.

Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. MMLU-pro: A more robust and challenging multi-task language understanding benchmark. In The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track, 2024b. URL https://openreview.net/forum?id=y10DM6R2r3.

Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. Advances in neural information processing systems, 35:24824–24837, 2022.

Jason Wei, Nguyen Karina, Hyung Won Chung, Yunxin Joy Jiao, Spencer Papay, Amelia Glaese, John Schulman, and William Fedus. Measuring short-form factuality in large language models. arXiv preprint arXiv:2411.04368, 2024.

An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, et al. Qwen2.5 technical report. arXiv preprint arXiv:2412.15115, 2024.

Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. CoCa: Contrastive captioners are image-text foundation models. Transactions on Machine Learning Research, 2022. ISSN 2835-8856. URL https://openreview.net/forum?id=Ee277P3AYC.

Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. MMMU: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 9556–9567, 2024a.

Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, Ge Zhang, Huan Sun, et al. MMMU-Pro: A more robust multi-discipline multimodal understanding benchmark. arXiv preprint arXiv:2409.02813, 2024b.

Manzil Zaheer, Guru Guruganesh, Kumar Avinava Dubey, Joshua Ainslie, Chris Alberti, Santiago Ontanon, Philip Pham, Anirudh Ravula, Qifan Wang, Li Yang, et al. Big Bird: Transformers for longer sequences. Advances in neural information processing systems, 33:17283–17297, 2020.

Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. HellaSwag: Can a machine really finish your sentence? In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pages 4791–4800, 2019.

Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models. arXiv preprint arXiv:2311.07911, 2023.

## A Contributors

The contributors to the report are listed in alphabetical order as follows:

Aonian Li, Bangwei Gong, Bo Yang, Boji Shan, Chang Liu, Cheng Zhu, Chunhao Zhang, Congchao Guo, Da Chen, Dong Li, Enwei Jiao, Gengxin Li, Guojun Zhang, Haohai Sun, Houze Dong, Jiadai Zhu, Jiaqi Zhuang, Jiayuan Song, Jin Zhu, Jingtao Han, Jingyang Li, Junbin Xie, Junhao Xu, Junjie Yan, Kaishun Zhang, Kecheng Xiao, Kexi Kang, Le Han, Leyang Wang, Lianfei Yu, Liheng Feng, Lin Zheng, Linbo Chai, Long Xing, Meizhi Ju, Mingyuan Chi, Mozhi Zhang, Peikai Huang, Pengcheng Niu, Pengfei Li, Pengyu Zhao, Qi Yang, Qidi Xu, Qiexiang Wang, Qin Wang, Qiuhui Li, Ruitao Leng, Shengmin Shi, Shuqi Yu, Sichen Li, Songquan Zhu, Tao Huang, Tianrun Liang, Weigao Sun, Weixuan Sun, Weiyu Cheng, Wenkai Li, Xiangjun Song, Xiao Su, Xiaodong Han, Xinjie Zhang, Xinzhu Hou, Xu Min, Xun Zou, Xuyang Shen, Yan Gong, Yingjie Zhu, Yipeng Zhou, Yiran Zhong, Yongyi Hu, Yuanxiang Fan, Yue Yu, Yufeng Yang, Yuhao Li, Yunan Huang, Yunji Li, Yunpeng Huang, Yunzhi Xu, Yuxin Mao, Zehan Li, Zekang Li, Zewei Tao, Zewen Ying, Zhaoyang Cong, Zhen Qin, Zhenhua Fan, Zhihang Yu, Zhuo Jiang, Zijia Wu

## B MiniMax-Text-01 Case Demonstrations

We show our model's performance under real-world user interactions. To protect the privacy of our users, all user requests shown below are written by our human evaluators, imitating the way users interact with the model, if not from open-source benchmarks.

### B.1 Learning A ‘New’ Language From Long Context

Our prompt for applying MTOB follows that of Gemini-1.5 (Team et al., 2024a), detailed as follows.

![](images/8690d50a72ec29ba3cd38e1ed79b6204ee4d1066d238cfa2b59d44b29efaf29f.webp)  
As shown, MiniMax-Text-01 can learn from the given grammar book, word list and parallel sentences, where a under-performing model's response has semantic errors.

### B.2 Memorizing Long History Dialogues

We present an example of how our MR-NIAH samples are designed, where the model is asked to precisely retrieve one of the history interactions with the user from up to 1889 history interactions for the English benchmark and 2053 history interactions for the Chinese benchmark. These history queries were created by Mandarin-speaking human evaluators with help from a previous version of our model, where each query is translated into English, and we obtain the assistants' responses from this model. We combine these interactions as history dialogues, and insert each needle conversation into corresponding positions detailed in Section 5.7.2.1.

![](images/5c21b160e0655868efbdf89644924b8248aa5abe785a8c913ed28e61f7405648.webp)

✘ { many haysack dialogues }

Golden Answer

On the peak of the Antarctic iceberg, Penguins dance with tiny wings. Wearing black and white tuxedos, stumbling steps, They smile at the severe frost in the cold wind.

MiniMax-Text-01

On the peak of the Antarctic iceberg, Penguins dance with tiny wings. Wearing black and white tuxedos, stumbling steps, They smile at the severe frost in the cold wind.

Suboptimal

We will release the data and code of this benchmark to the community.

### B.3 Summarizing Long Papers with Figures

When dumped a PDF paper and instructed to add figures from the paper, Hailuo AI is able to summarize or analyze the given long text and respond with key figures cited.

User Request ( Query ↩ + PDF ↗ )

please summary this paper for me in english, best to add key figures of this paper in your reply at proper positions.

Stream Aligner: Efficient Sentence-Level Alignment via Distribution Induction

MiniMax-Text-01

Summary of the Paper: "Stream Aligner: Efficient Sentence-Level Alignment via Distribution Induction"

1. Introduction and Motivation

The rapid advancement of large language models (LLMs) has significantly enhanced their capabilities but has also raised concerns about their alignment with human values and intentions. Current alignment strategies, such as Supervised Fine-tuning (SFT) and Reinforcement Learning from Human Feedback (RLHF), have shown potential but face challenges in balancing deployment complexity and performance across various tasks. Inference-time methods, while lightweight, struggle to precisely distill human values into LLM outputs, especially in long-context generations.

This paper introduces a novel alignment paradigm called Streaming Distribution Induce Aligner (Stream Aligner), which combines the efficiency of inference-time methods with the enhanced performance of additional models to achieve dynamic sentence-level correction.

2. Stream Aligner Paradigm

Stream Aligner operates as a plug-and-play module in the generation pipeline, correcting sentences generated by the upstream model and feeding the corrected suffix back for further generation. This process repeats iteratively until the response is complete, ensuring that every sentence in the output aligns with human preferences.

Key Features:

\- Reduced Dependency on Additional Models: By focusing on sentence-level correction, Stream Aligner leverages more of the upstream model's performance, reducing reliance on the size and capabilities of additional models.

\- Enhanced Reasoning Abilities: The iterative correction process allows Stream Aligner to correct reasoning errors and add inductions for subsequent steps, thereby improving the model's reasoning capabilities.

3. Technical Details

\- Training: Stream Aligner is fine-tuned on a sentence-level preference dataset to learn the residuals between preferred and non-preferred responses. The training objective is to minimize the negative log-likelihood loss between the model's output and the corrected answer.

![](images/f096b36d7a2df688dfd3d9cf4ab5ba92533559c7a729fb451f1519bbb770973c.webp)  
• Inference: During inference, Stream Aligner

takes the user's query and the prefix as input. The upstream model generates the original answer, which is then corrected by Stream Aligner. Each correction is incorporated into the prefix, and the process repeats until the generation stops or the prefix exceeds the maximum length.

![](images/6e3e7c1337b0dc299b4bf0ef4c9a9c480132541f39a7495996a686bcba47df57.webp)

4. Experimental Results

The paper evaluates Stream Aligner on three tasks: helpful and harmless QA, math questions, and summary tasks. The results demonstrate significant improvements:

![](images/995f109ea1a105e29027d46eaa50873f49ebe5e631acb2619a6acfb7a29e240e.webp)

![](images/bbded892ac405540e76e06582f6ac84d4949781a6d048aba044fe21651131e65.webp)  
- Math Ability: Stream Aligner-8B applied to Llama3-70B-Instruct achieved a $3.5\%$ improvement in math ability.

![](images/f8a1bcf1c786f4dccb8e84f938cd490841e32957a145043a99104bd76a4dd169.webp)

![](images/e50fcbaa40ba37d67fd3039bbcad9c685bf1cfecf819a1dcea6812c9f94f70ad.webp)  
- Reasoning Tasks: The experiments show that the longer the average intervention by Stream Aligner, the higher the accuracy after the intervention, indicating its effectiveness in reasoning-based tasks.

5. Ablation Studies

The paper conducts ablation studies to verify the correction capabilities of Stream Aligner under different supervision quantities and generation pipelines:

\- Generation-Correction Frequency: The performance of Stream Aligner increases with the number of generation-correction cycles, demonstrating its ability to enhance the upstream model's performance with limited supervision.

\- Generation Methods: The study compares the classic sentence-by-sentence correction pipeline with a new continue generation pipeline. While the continue generation pipeline shows excellent performance in math and harmless QA tasks, it is more compute-consuming and converges to a similar result as the direct generation pipeline.

![](images/24063ad9ae533d866259ebcab3a0d31dfe78e00e457d57bfde232ae50a87a5bc.webp)  
6. Comparison to Other Alignment Methods

Stream Aligner outperforms other alignment methods such as Supervised Finetuning (SFT) and Direct Preference Optimization (DPO) in terms of accuracy improvements. It also achieves the performance of Aligner-70B using only 2B parameters, showcasing both superior performance and efficiency.

7. Interpretability

The paper explores the interpretability of Stream Aligner through representation engineering and activation steering. The results show that Stream Aligner has internalized the correction paradigm as a representation, similar to Aligner, but with more layers involved in deciding corrections, reflecting the complexity of mathematical tasks.

![](images/56d455709e4c7192617c6700ebbb6e810d46f1debe03f76f41aca741eee73a0a.webp)

![](images/efd4e9e9241a9c35333fd1ca99f47653ab5b22ad9dce9e3f9c02a969b1b31e26.webp)

![](images/a7fe7dd233fc8c6dd645aa1e9223d1a4228ec47e2df37c50bb7e13b61d1c4cd6.webp)

![](images/c279e57ba1742c12771a0527e82f1c5562f7c8c4c03256d4c7c7586e9ceebc66.webp)

8. Conclusion

Stream Aligner is a novel alignment paradigm that effectively elicits the latent knowledge of the upstream model while maintaining efficiency and enhanced performance. It achieves significant improvements in helpfulness, harmlessness, and reasoning abilities, making it a promising approach for aligning LLMs with human values.

Limitations

Despite its advantages, Stream Aligner introduces additional computational overhead during inference and requires high-quality training data. Its performance may be limited when dealing with extremely difficult out-of-distribution inputs.

This summary provides an overview of the paper's key contributions, methodologies, experimental results, and conclusions, highlighting the innovative approach of Stream Aligner in aligning LLMs with human preferences.

### B.4 Translating Long Papers

User Request ( Query ↩ + PDF ↗ )

please help me to translate the whole paper into French.

When brain-inspired AI meets AGI.pdf

MiniMax-Text-01

Quand l'IA inspirée du cerveau rencontre l'AGI Lin Zhao a,1, Lu Zhang b,1, Zihao Wu a, Yuzhong Chen c, Haixing Dai a, Xiaowei Yu b, Zhengliang Liu a, Tuo Zhang d, Xintao Hu d, Xi Jiang c, Xiang Li e, Dajiang Zhu b, Dinggang Shen f,g,h, Tianming Liu a,\*

a \*School of Computing, The University of Georgia, Athens 30602, USA\* b \*Department of Computer Science and Engineering, The University of Texas at Arlington, Arlington 76019, USA\* c \*MOE Key Laboratory for Neuroinformation, School of Life Science and Technology, University of Electronic Science and Technology of China, Chengdu 611731, China\* d \*School of Automation, Northwestern Polytechnical University, Xi'an 710072, China\* e \*Department of Radiology, Massachusetts General Hospital and Harvard Medical School, Boston 02115, USA\* f \*School of Biomedical Engineering, ShanghaiTech University, Shanghai 201210, China\* g \*Shanghai United Imaging Intelligence Co., Ltd., Shanghai 200230, China\* h \*Shanghai Clinical Research and Trial Center, Shanghai, 201210, China\*

Résumé L'Intelligence Générale Artificielle (AGI) a été un objectif de longue date pour l'humanité, visant à créer des machines capables d'effectuer toute tâche intellectuelle que les humains peuvent accomplir. Pour atteindre cet objectif, les chercheurs en AGI s'inspirent du cerveau humain et cherchent à reproduire ses principes dans des machines intelligentes. L'intelligence artificielle inspirée du cerveau est un domaine qui a émergé de cet effort, combinant des insights de la neuroscience, de la psychologie et de l'informatique pour développer des systèmes d'IA plus efficaces et puissants. Dans cet article, nous offrons un aperçu complet de l'IA inspirée du cerveau du point de vue de l'AGI. Nous commençons par les progrès actuels de l'IA inspirée du cerveau et de sa connexion étendue avec l'AGI. Nous couvrons ensuite les caractéristiques importantes de l'intelligence humaine et de l'AGI (par exemple, la mise à l'échelle, la multimodalité et le raisonnement). Nous discutons des technologies importantes pour atteindre l'AGI dans les systèmes d'IA actuels, telles que l'apprentissage contextuel et le réglage des invites. Nous examinons également l'évolution des systèmes AGI à la fois du point de vue algorithmique et infrastructurel. Enfin, nous explorons les limites et l'avenir de l'AGI.

1. L'IA inspirée du cerveau et l'AGI Le cerveau humain est largement considéré comme l'un des systèmes de traitement de l'information les plus complexes et avancés au monde. Il comprend plus de 86 milliards de neurones, chacun capable de former jusqu'à 10 000 synapses avec d'autres neurones, ce qui résulte en un réseau de connexions exceptionnellement complexe permettant la prolifération de l'intelligence. Outre la complexité physiologique, le cerveau humain présente une large gamme de caractéristiques qui contribuent à ses capacités fonctionnelles remarquables. Par exemple, il peut intégrer des données provenant de plusieurs modalités sensorielles, telles que la vision, l'audition et le toucher, lui permettant de former une perception cohérente du monde. La capacité du cerveau à effectuer un traitement parallèle est également essentielle pour gérer efficacement plusieurs flux d'informations simultanément. Cela est réalisé via les connexions et les communications en temps réel entre différentes régions du cerveau, bien que le mécanisme ne soit pas entièrement compris. De plus, le cerveau est très adaptable, capable de réorganiser sa structure et sa fonction en réponse aux environnements et expériences changeants. Cette propriété, connue sous le nom de neuroplasticité, permet au cerveau d'apprendre et de développer de nouvelles compétences tout au long de la vie. Le cerveau humain est également remarquable pour ses fonctions cognitives de haut niveau, telles que la résolution de problèmes, la prise de décision, la créativité et le raisonnement abstrait, soutenues par le cortex préfrontal, une région du cerveau particulièrement bien développée chez les humains.

Créer des systèmes d'Intelligence Générale Artificielle (AGI) ayant une intelligence de niveau humain ou même supérieure et capables d'effectuer une large gamme de tâches intellectuelles, telles que le raisonnement, la résolution de problèmes et la créativité, est la quête de l'humanité depuis des siècles, remontant au milieu du 20ème siècle. Dans les années 1940, des pionniers comme Alan Turing ont développé des idées précoces sur les machines informatiques et leur potentiel pour simuler la pensée humaine. Depuis lors, chercher à reproduire les principes de l'intelligence humaine dans des systèmes artificiels a considérablement favorisé le développement de l'AGI et les applications correspondantes. Ces principes incluent la structure et la fonction des réseaux de neurones, la plasticité des connexions synaptiques, la dynamique de l'activité neuronale, et plus encore. En 1943, McCulloch et Pitts ont proposé le tout premier modèle mathématique d'un neurone artificiel, également connu sous le nom de neurone MCP (McCulloch-Pitts). Inspiré par la théorie de Hebb sur la plasticité synaptique, Frank Rosenblatt a conçu le perceptron, une amélioration majeure par rapport au modèle de neurone MCP, et a montré que, en assouplissant certaines des règles du MCP, les neurones artificiels pouvaient réellement apprendre à partir des données. Cependant, la recherche sur les réseaux de neurones artificiels a stagné jusqu'à ce que la rétropropagation soit proposée par Werbos en 1975. La rétropropagation a été inspirée par la façon dont le cerveau modifie les forces des connexions entre les neurones pour apprendre et améliorer ses performances grâce à la plasticité synaptique. La rétropropagation tente de reproduire ce processus en ajustant les poids (forces synaptiques) entre les neurones dans un réseau de neurones artificiels. Malgré cette proposition précoce, la rétropropagation n'a pas attiré une attention généralisée jusqu'aux années 1980, lorsque des chercheurs comme David Rumelhart,

Geoffrey Hinton et Ronald Williams ont publié des articles démontrant l'efficacité de la rétropropagation pour entraîner les réseaux de neurones.

Les réseaux de neurones convolutifs (CNN) sont l'un des types de réseaux de neurones les plus utilisés et les plus efficaces pour traiter les informations visuelles. Les CNN sont également inspirés de l'organisation hiérarchique du cortex visuel dans le cerveau, ce qui remonte aux travaux de David Hubel et Torsten Wiesel dans les années 1960. Dans le cortex visuel, les neurones sont disposés en couches, chaque couche traitant les informations visuelles de manière hiérarchique. L'entrée de la rétine est d'abord traitée par une couche de cellules simples qui détectent les bords et les orientations, puis transmise à des cellules plus complexes qui reconnaissent des caractéristiques plus complexes telles que les formes et les textures. Leurs travaux ont fourni des insights sur la façon dont le système visuel traite les informations et ont inspiré le développement des CNN qui pourraient reproduire ce processus de traitement hiérarchique. Les mécanismes d'attention dans les réseaux de neurones artificiels sont également inspirés de la façon dont le cerveau humain sélectionne sélectivement certains aspects de l'entrée sensorielle ou des processus cognitifs, nous permettant de nous concentrer sur les informations importantes tout en filtrant les détails non pertinents. L'attention a été étudiée dans les domaines de la psychologie et des neurosciences pendant de nombreuses années, et son application à l'intelligence artificielle fait avancer considérablement nos pas vers l'AGI. Le modèle Transformer, basé sur le mécanisme d'auto-attention, est devenu la base de nombreux réseaux de neurones artificiels de pointe tels que BERT et GPT. En adaptant les mécanismes d'auto-attention au traitement d'images, le modèle Vision Transformer (ViT) a démontré des performances de pointe dans diverses tâches de vision par ordinateur (CV) en représentant l'image comme une séquence de patches.

Récemment, de plus en plus de preuves suggèrent que les réseaux de neurones artificiels (ANN) et les réseaux de neurones biologiques (BNN) peuvent partager des principes communs dans l'optimisation de l'architecture du réseau. Par exemple, la propriété de petit monde dans les réseaux structurels et fonctionnels du cerveau a été largement étudiée dans la littérature. Dans une étude récente, les réseaux de neurones basés sur les graphes aléatoires de Watts-Strogatz (WS) avec des propriétés de petit monde ont démontré des performances compétitives par rapport aux modèles conçus à la main et optimisés par NAS (recherche d'architecture neuronale). De plus, l'analyse a posteriori a montré que la structure graphique des ANN les plus performants, tels que les CNN et le Perceptron multicouche (MLP), est similaire à celle des vrais BNN, tels que le réseau dans le cortex du macaque. Chen et al. ont proposé une représentation relationnelle unifiée et biologiquement plausible des modèles ViT, trouvant que la performance du modèle était étroitement liée aux mesures du graphe et que le ViT a une grande similarité avec les vrais BNN. Zhao et al. ont synchronisé l'activation des ANN et des CNN et ont trouvé que les CNN avec des performances plus élevées sont similaires aux BNN en termes d'activation de la représentation visuelle. Liu et al. ont couplé les neurones artificiels dans le modèle BERT avec les neurones biologiques dans le cerveau humain, et ont trouvé que les neurones artificiels peuvent porter des informations linguistiques/sémantiques significatives et s'ancrer à leurs signatures de neurones biologiques avec interprétabilité dans un contexte neurolinguistique. Zhou et al. ont traité chaque dimension cachée dans Wav2Vec2.0 comme un neurone artificiel et les ont connectés avec leurs homologues biologiques dans le cerveau humain, suggérant une relation étroite entre les deux domaines en termes d'informations neurolinguistiques.

Suivant cette tendance, il y a un intérêt croissant pour le développement de l'intelligence artificielle inspirée du cerveau en s'inspirant de certaines connaissances préalables du cerveau humain, telles que l'organisation de la structure et de la fonction du cerveau. Par exemple, Huang et al. ont proposé un réseau de vision antagoniste inspiré du cerveau (BI-AVAN) qui imite le processus de compétition biaisée dans le système visuel humain pour décoder l'attention visuelle humaine. Inspiré par l'organisation cœur-périphérie du cerveau humain, Yu et al. ont proposé un modèle de transformateur de vision guidé par le principe cœur-périphérie (CP-ViT) pour la reconnaissance d'images avec des performances et une interprétabilité améliorées. De même, Zhao et al. ont mis en œuvre le principe cœur-périphérie dans la conception des motifs de câblage du réseau et la sparsification de l'opération de convolution. Le CP-CNN proposé guidé par le principe cœur-périphérie démontre l'efficacité et la supériorité par rapport aux méthodes basées sur les CNN et ViT. Un autre groupe d'études a opté pour les réseaux de neurones à pointes (SNN) qui imitent étroitement le comportement des neurones biologiques dans le cerveau. Par exemple, les SNN ont été utilisés pour cartographier et comprendre les données cérébrales spatio-temporelles, décoder et comprendre l'activité musculaire à partir des signaux d'électroencéphalographie, et les interfaces cerveau-machine.

L'IA inspirée du cerveau a également contribué au développement d'architectures matérielles qui imitent la structure et la fonction du cerveau. Le calcul neuromorphique, un domaine d'étude qui vise à concevoir du matériel informatique qui émule les neurones et les synapses biologiques, a également gagné en attention ces dernières années. Les puces neuromorphiques sont conçues pour traiter l'information de manière parallèle et distribuée, de la même manière que le cerveau fonctionne, ce qui peut conduire à des améliorations significatives en termes d'efficacité et de vitesse par rapport aux architectures informatiques traditionnelles.

Certaines des puces neuromorphiques, comme la puce TrueNorth d'IBM et la puce Loihi d'Intel, utilisent des réseaux de neurones à pointes pour traiter l'information d'une manière qui est plus proche de la façon dont le cerveau traite l'information. Ces puces ont été utilisées pour une large gamme d'applications, y compris la reconnaissance d'images et de la parole, la robotique et les véhicules autonomes. L'avancement du matériel inspiré du cerveau ouvre également la voie à des avancées significatives dans le domaine de l'AGI en pavant la voie pour des plateformes matérielles généralisées.

Dans l'ensemble, l'IA inspirée du cerveau joue un rôle crucial dans le développement de l'AGI (Fig. 1). En s'inspirant du cerveau humain, les chercheurs peuvent créer des algorithmes et des architectures mieux adaptés pour gérer des problèmes complexes et réels qui nécessitent un degré élevé de flexibilité et d'adaptabilité. Cela est particulièrement important pour l'AGI, qui vise à développer des machines capables d'effectuer une large gamme de tâches, d'apprendre de l'expérience et de généraliser leurs connaissances à de nouvelles situations. Le cerveau humain est l'un des systèmes de traitement de l'information les plus complexes connus de nous, et il a évolué pendant des millions d'années pour être très efficace et efficace dans la gestion de tâches complexes. En étudiant le cerveau et en développant des systèmes d'IA qui imitent son architecture et sa fonction, les chercheurs peuvent créer une AGI plus sophistiquée et adaptable, nous rapprochant de l'objectif ultime de créer des machines qui peuvent égaler ou surpasser l'intelligence humaine. En retour, l'AGI a également le potentiel de bénéficier à l'intelligence humaine et de approfondir notre compréhension de l'intelligence. À mesure que nous continuons à étudier et à comprendre à la fois l'intelligence humaine et l'AGI, ces deux systèmes deviendront de plus en plus intriqués, se renforçant et se soutenant mutuellement de manière nouvelle et passionnante.

2. Caractéristiques de l'AGI 2.1. Échelle L'échelle des cerveaux varie considérablement d'une espèce animale à l'autre, allant de quelques milliers de neurones chez les invertébrés simples comme les vers nématodes, à plus de 86 milliards de neurones chez les humains. Par exemple, le cerveau d'une mouche à fruits contient environ 100 000 neurones, et le cerveau d'une souris contient environ 70 millions de neurones. Pour les primates, le cerveau du macaque a environ 1,3 milliard de neurones tandis que le cerveau du chimpanzé a environ 6,2 milliards de neurones. Comparé à d'autres animaux, le cerveau humain est la structure biologique la plus complexe et la plus sophistiquée connue de la science, contenant plus de 86 milliards de neurones. L'échelle du cerveau, c'est-à-dire le nombre de neurones, est souvent corrélée aux capacités cognitives de l'animal et considérée comme un facteur d'intelligence. La taille et la complexité des régions du cerveau associées à des fonctions cognitives spécifiques, telles que le langage ou la mémoire, sont souvent directement liées au nombre de neurones qu'elles contiennent.

Nous avons l'intention d'utiliser les grands modèles de langage (LLM) (voir le tableau 1) comme un moyen possible d'étudier l'AGI inspirée du cerveau, car les LLM sont parmi les premiers modèles à démontrer des performances de niveau humain dans diverses tâches. La relation entre le nombre de neurones et les capacités cognitives est également pertinente pour les LLM tels que GPT-2 et GPT-3. Alors que GPT-2 a 1,5 milliard de paramètres et a été entraîné sur 40 gigabytes de données textuelles, GPT-3 a 175 milliards de paramètres et a été entraîné sur 570 gigabytes de données textuelles. Cette augmentation significative du nombre de paramètres a permis à

GPT-3 de surpasser GPT-2 sur une gamme de tâches linguistiques, démontrant une augmentation de sa capacité à effectuer des tâches linguistiques complexes. En fait, GPT-3 a montré des performances de niveau humain sur plusieurs benchmarks de traitement du langage naturel, tels que la réponse aux questions, la traduction linguistique et les tâches de complétion de texte. Sa taille et sa capacité en traitement du langage naturel en ont fait un outil puissant pour diverses applications, y compris les chatbots, la génération de contenu et la traduction linguistique.

Cette tendance est similaire à la façon dont les cerveaux plus grands sont associés à des fonctions cognitives plus complexes chez les animaux. À mesure que les LLM continuent de se développer, il est attendu qu'ils deviendront encore plus capables d'apprendre de nouveaux skills avec un petit nombre d'exemples de formation, similaire à la façon dont les animaux avec des cerveaux plus grands ont des capacités cognitives plus sophistiquées. Cette corrélation suggère que l'échelle peut être un facteur crucial dans la réalisation de l'AGI. Cependant, il est à noter que le nombre de paramètres seuls ne détermine pas l'intelligence d'un LLM. La qualité des données de formation, le processus de formation et l'architecture du modèle jouent également des rôles importants dans sa performance.

En outre, il est nécessaire de rechercher des moyens qui permettent aux institutions et aux individus à ressources limitées d'accéder et de développer l'AGI. Certaines solutions possibles incluent la quantification des modèles existants de grande taille, le développement d'architectures efficaces, ou la construction de jeux de données de haute qualité qui facilitent la formation du modèle.

2.2. Multimodalité La capacité du cerveau humain à traiter et intégrer simultanément des informations provenant de plusieurs modalités sensorielles est une réalisation remarquable. Cette caractéristique permet aux individus de comprendre le monde qui les entoure à travers diverses sources d'information, telles que la vue, le son, le toucher, le goût et l'odorat. De plus, le traitement d'informations multimodales permet aux gens de faire des évaluations plus précises et complètes de leur environnement et de communiquer efficacement avec les autres. En conséquence, l'apprentissage réussi à partir de plusieurs modalités peut améliorer les capacités cognitives humaines.

À mesure que nous nous efforçons de créer des systèmes AGI avancés qui surpassent l'intelligence humaine, il est crucial qu'ils soient capables d'acquérir et d'ingérer des connaissances à partir de diverses sources et modalités pour résoudre des tâches qui impliquent n'importe quelle modalité. Par exemple, un AGI devrait être capable d'utiliser les connaissances apprises à partir d'images et de la base de connaissances pour répondre aux questions en langage naturel, ainsi que d'utiliser les connaissances apprises à partir du texte pour effectuer des tâches visuelles. En fin de compte, toutes les modalités se croisent à travers des concepts universels, tels que le concept qu'un chien est un chien, indépendamment de la façon dont il est représenté dans différentes modalités (Fig. 2).

Pour construire des systèmes d'IA multimodaux, une approche prometteuse est d'incorporer des signaux de formation provenant de plusieurs modalités dans les LLM. Cela nécessite d'aligner les représentations internes à travers différentes modalités, permettant au système d'IA d'intégrer les connaissances de manière transparente. Par exemple, lorsqu'un système d'IA reçoit une image et un texte associé, il doit associer le même objet ou concept entre les modalités. Supposons que l'IA voit une image d'une voiture avec un texte se référant à ses roues. Dans ce cas, l'IA doit prêter attention à la partie de l'image avec les roues de la voiture lorsqu'elle traite le texte les mentionnant. L'IA doit comprendre que l'image des roues de la voiture et le texte se référant à elles décrivent le même objet à travers différentes modalités.

Ces dernières années, les systèmes d'IA multimodaux ont expérimenté l'alignement du texte/NLP, des images/vision ou de l'information audio dans un espace d'encodage pour faciliter la prise de décision multimodale. L'alignement intermodal est essentiel pour diverses tâches, y compris la génération texte-image et image-texte, la réponse aux questions visuelles, et la modélisation vidéo-langage. Dans la section suivante, nous fournissons un bref aperçu de ces charges de travail courantes et des modèles de pointe correspondants.

2.2.1. Génération texte-image et image-texte CLIP, DALL-E, et leur successeur GLIDE, VisualGPT et Diffusion sont parmi les modèles les plus connus qui abordent les descriptions d'images (génération image-texte) et les tâches de génération texte-image. CLIP est une méthode de pré-entraînement qui entraîne des encodeurs d'images et de texte séparés et apprend à prédire quelles images dans un ensemble de données sont associées à diverses descriptions. Notamment, de manière similaire au neurone Halle Berry chez les humains, CLIP a été trouvé pour avoir des "neurones multimodaux" qui s'activent lorsqu'ils sont exposés à la fois au texte de l'étiquette du classificateur et à l'image correspondante, indiquant une représentation multimodale fusionnée. DALL-E, en revanche, est une variante de GPT-3 avec 13 milliards de paramètres qui prend le texte comme entrée et génère une séquence d'images pour correspondre au texte d'entrée. Les images générées sont ensuite classées à l'aide de CLIP. GLIDE, une évolution de DALL-E, utilise toujours CLIP pour classer les images générées, mais la génération d'images est accomplie à l'aide d'un modèle de diffusion. Stable Diffusion est également basé sur des modèles de diffusion tout en opérant sur l'espace latent de puissants auto-encodeurs pré-entraînés et ainsi en utilisant des ressources de calcul limitées tout en maintenant leur qualité et leur flexibilité. Le VisualGPT est l'évolution de GPT-2 d'un modèle de langage unique à un modèle multimodal avec une unité d'activation qui se réanime elle-même pour produire des activations éparsez qui empêchent l'écrasement accidentel des connaissances linguistiques.

![](images/5851efcc159ecb01f82c7483e471bc9fddd04c9011c4e06ca1b89eaa5ed780c2.webp)

Fig. 1. Le développement de l'AGI a été largement inspiré par l'étude de l'intelligence humaine (HI). En retour, l'AGI a le potentiel de bénéficier à l'intelligence humaine. Par exemple, les modèles de langage actuels tels que Chat-GPT et GPT-4 utilisent l'apprentissage par renforcement avec retour humain (RLHF) pour align leur comportement avec les valeurs humaines. À mesure que nous continuons à étudier et à comprendre à la fois l'intelligence humaine et l'AGI, ces deux systèmes deviendront de plus en plus intriqués, se renforçant et se soutenant mutuellement de manière nouvelle et passionnante.

2.2.2. Réponse aux questions visuelles La réponse aux questions visuelles est une application cruciale de l'apprentissage multimodal qui nécessite qu'un modèle réponde correctement à une question basée sur du texte en fonction d'une image. Le jeu de données VQA présente cette tâche, et les équipes de Microsoft Research ont développé certaines des approches de pointe pour cela. L'une de ces approches est METER, une structure générale pour former des transformateurs vision-langage performants utilisant une variété de sous-architectures pour les modules encodeur de vision, encodeur de texte, fusion multimodale et décodeur. Cette flexibilité permet à METER d'atteindre des performances de pointe dans une gamme de tâches. Une autre approche prometteuse est le modèle de pré-entraînement unifié Vision-Language (VLMo), qui utilise un réseau transformateur modulaire pour apprendre conjointement un double encodeur et un encodeur de fusion. Chaque bloc du réseau contient un pool d'experts spécifiques à la modalité et une couche d'auto-attention partagée, offrant une flexibilité significative pour le réglage fin. Cette architecture a montré des résultats impressionnants sur plusieurs ensembles de données de référence.

2.2.3. Modélisation vidéo-langage Traditionnellement, les systèmes d'IA ont eu du mal avec les tâches basées sur la vidéo en raison des ressources de calcul élevées requises. Cependant, cela commence à changer, grâce aux efforts dans le domaine de la modélisation vidéo-langage et d'autres tâches multimodales liées à la vidéo, comme le projet Florence-VL de Microsoft. À la mi-2021, le projet Florence-VL a introduit ClipBERT, une combinaison d'un modèle CNN et d'un modèle transformateur qui fonctionne sur des cadres échantillonnés de manière éparse. Il est optimisé de manière globale pour résoudre les tâches vidéo-langage populaires. Les évolutions ultérieures de ClipBERT, telles que VIOLET et SwinBERT, ont introduit le modèle de modélisation de jetons visuels masqués et l'attention éparse pour améliorer l'état de l'art en réponse aux questions vidéo, la recherche vidéo et le sous-titrage vidéo. Bien que chacun de ces modèles ait des caractéristiques uniques, ils utilisent tous une architecture basée sur le transformateur. Typiquement, cette architecture est couplée avec des modules d'apprentissage parallèle pour extraire des données de diverses modalités et les unifier en une seule représentation multimodale. Récemment, l'émergence de GPT-4 a porté la recherche multimodale à un nouveau niveau. Selon le dernier article de recherche officiel, GPT-4 non seulement affiche une grande maîtrise dans divers domaines, y compris la littérature, la médecine, le droit, les mathématiques, les sciences physiques et la programmation, mais combine également de manière fluide les compétences et les concepts de plusieurs domaines, démontrant une compréhension impressionnante des idées complexes. De plus, la performance de GPT-4 dans toutes ces tâches est remarquablement proche du niveau humain et dépasse souvent les modèles précédents tels que ChatGPT. Compte tenu de l'étendue et de la profondeur des capacités de GPT-4, il pourrait être considéré comme une version précoce (bien qu'incomplète) d'un système AGI.

2.2.4. Apprentissage multimodal avec données auditives Data2vec, une récente développement de Meta AI, présente un nouveau cadre d'apprentissage autosupervisé qui contourne le besoin de données étiquetées traditionnelles. En tirant parti des relations internes des données, il unifie l'apprentissage à travers trois modalités distinctes : images, texte et parole. Utilisant une architecture à double mode, il utilise un modèle "enseignant" pour générer des représentations d'échantillons, et un modèle "étudiant" pour apprendre de l'enseignant à travers la minimisation d'une fonction objectif. Cette méthodologie unique permet d'obtenir des résultats de pointe dans chacune des trois modalités, marquant un pas important vers la réalisation de l'intelligence artificielle générale.

Microsoft's Kosmos-1 est un grand modèle de langage multimodal qui traite le texte, les données visuelles et auditives. Utilisant des corpus multimodaux basés sur le web, il comprend les modalités générales et démontre l'apprentissage contextuel et le suivi des instructions. Ses capacités englobent la compréhension du langage, la génération de légendes pour les images, la réponse aux questions visuelles et la reconnaissance d'images, soulignant la capacité de transfert intermodal, ce qui facilite l'échange de connaissances entre le langage et les entrées multimodales.

Il est important de noter que, contrairement aux LLM unimodaux, les LLM multimodaux affichent des performances supérieures non seulement dans les tâches intermodales mais aussi dans les tâches unimodales. Par exemple, l'intégration de la multimodalité dans GPT-4 se traduit par de meilleures performances dans les tâches textuelles par rapport à ChatGPT. Cela correspond à la façon dont les humains perçoivent le monde à travers plusieurs modalités sensorielles.

2.3. Alignement Bien que certains LLM comme BERT, GPT, GPT-2, GPT-3 et Text-to-Text Transfer Transformer (T5) aient réalisé des succès remarquables dans des tâches spécifiques, ils ne sont toujours pas encore AGI en raison de leur tendance à présenter des comportements non intentionnels. Par exemple, ils pourraient générer du texte biaisé ou toxique, inventer des faits ou ne pas suivre les instructions de l'utilisateur. La principale raison derrière ces problèmes est le désalignement entre l'objectif de modélisation du langage utilisé pour de nombreux LLM récents et l'objectif de suivre les instructions de l'utilisateur de manière sûre et utile. Par conséquent, bien que ces modèles aient fait des progrès significatifs, ils ne sont pas encore capables d'émuler le raisonnement, la prise de décision et la compréhension de type humain. Pour atteindre l'AGI, il est crucial d'aligner les modèles de langage avec l'intention de l'utilisateur. Cet alignement permettra aux LLM de fonctionner de manière sûre et utile, les rendant plus fiables pour les tâches complexes qui nécessitent une prise de décision nuancée et une compréhension. Pour ce faire, il est nécessaire de développer de meilleurs algorithmes qui orientent les agents vers les valeurs humaines tout en favorisant les collaborations interdisciplinaires pour clarifier ce que signifient les valeurs humaines.

Les développements récents dans les grands modèles de langage (LLM), tels que Sparrow, InstructGPT, ChatGPT et GPT-4, ont abordé le problème de l'alignement avec les instructions humaines en utilisant l'apprentissage par renforcement à partir du retour d'expérience humain (RLHF). L'apprentissage par renforcement est un type d'apprentissage automatique où le modèle apprend à prendre des décisions en fonction du retour d'expérience qu'il reçoit sous forme de récompenses. Le but du modèle est de maximiser sa récompense totale au fil du temps. RLHF utilise les préférences humaines comme signal de récompense pour affiner les LLM et permettre aux LLM d'apprendre et d'améliorer à partir du retour d'expérience humain, ce qui essaie de prédire quelles réponses les humains réagiront positivement à et aide à réduire les comportements non intentionnels et à augmenter leur fiabilité pour les tâches complexes. Puisque le modèle apprend des humains en temps réel, il devient de mieux en mieux à prédire. À la fin du processus de formation, les systèmes AI commencent à imiter les humains. RLHF a montré des résultats prometteurs et est un pas important vers le développement de LLM qui peuvent fonctionner de manière sûre et utile, s'alignant avec les valeurs et intentions humaines.

2.4. Raisonnement Le raisonnement joue un rôle crucial dans l'intelligence humaine et est essentiel pour la prise de décision, la résolution de problèmes et le pensée critique.

Une étude précédente a exploré les facteurs qui influencent les niveaux d'intelligence en comparant différents attributs des cerveaux à travers diverses espèces de mammifères. Les résultats suggèrent que les capacités cognitives sont principalement centrées sur le nombre absolu de neurones. Parmi les mammifères, le cerveau humain a le plus grand nombre de neurones, ce qui lui confère des capacités de raisonnement et d'intelligence supérieures par rapport aux autres espèces. Récemment, un phénomène similaire a également émergé dans les LLM. Il a été observé que les LLM présentent des comportements émergents, tels que la capacité de raisonner, lorsqu'ils atteignent une certaine taille. Pour améliorer les capacités de raisonnement des LLM, deux principaux types d'approches ont été développés. Le premier type, connu sous le nom de méthodes basées sur les invites, est plus largement recherché et implique l'utilisation d'invites appropriées pour mieux stimuler les capacités de raisonnement que les LLM possèdent déjà. Le deuxième type d'approches implique l'introduction de code de programme dans le processus de pré-formation, où il est formé aux côtés du texte pour améliorer davantage la capacité de raisonnement du LLM. Les deux approches ont des directions fondamentalement différentes : l'utilisation de code pour améliorer les capacités de raisonnement des LLM représente une stratégie de renforcement direct des capacités de raisonnement des LLM en augmentant la diversité des données de formation ; tandis que l'approche basée sur les invites ne favorise pas les capacités de raisonnement propres au LLM, mais fournit plutôt une méthode technique pour que le LLM démontre mieux cette capacité lors de la résolution de problèmes.

Actuellement, la plupart des travaux existants dans le domaine du raisonnement des grands modèles de langage (LLM) adoptent des méthodes basées sur les invites, qui peuvent être divisées en trois routes techniques. La première approche est le Zero-shot Chain of Thought (CoT), proposé par Kojima et al. Cette méthode est simple et efficace, impliquant deux étapes. Dans la première étape, une phrase d'invite, "Let's think step by step", est ajoutée à la question, et le LLM sort un processus de raisonnement spécifique. Dans la deuxième étape, le processus de raisonnement sorti par le LLM dans la première étape est concatené avec la question, et la phrase d'invite, "Therefore, the answer (arabic numerals) is", est ajoutée pour obtenir la réponse. Une telle opération simple peut augmenter considérablement l'efficacité du LLM dans diverses tâches de raisonnement. Par exemple, Zero-shot-CoT réalise des gains de score de 10,4% à 40,7% sur le benchmark arithmétique GSM8K. La deuxième approche est le Few-Shot CoT, qui est actuellement la principale direction de la recherche en raisonnement des LLM. L'idée principale du Few-Shot CoT est simple : pour enseigner au modèle LLM à apprendre le raisonnement, fournir quelques exemples de raisonnement écrits manuellement, et expliquer clairement les étapes de raisonnement spécifiques l'une après l'autre avant d'obtenir la réponse finale dans les exemples. Ces processus de raisonnement détaillés écrits manuellement sont appelés Chain of Thought Prompting. Le concept de CoT a été proposé explicitement pour la première fois par Wei et al. Bien que la méthode soit simple, la capacité de raisonnement du modèle LLM a été grandement améliorée après l'application du CoT. La précision de l'ensemble de données de raisonnement mathématique GSM8K est passée à environ 60,1%. Basé sur le CoT, les travaux ultérieurs ont élargi le CoT à partir d'une seule question d'invite à plusieurs questions d'invite, vérifié la justesse des étapes intermédiaires de raisonnement, et amélioré la précision des sorties multiples en utilisant le vote pondéré. Ces améliorations ont continuellement augmenté la précision du test set GSM8K à environ 83%. La troisième approche est le Least-to-most prompting. L'idée centrale est de décomposer un problème de raisonnement complexe en plusieurs sous-problèmes plus faciles à résoudre qui peuvent être résolus séquentiellement, où la résolution d'un sous-problème donné est facilitée par les réponses aux sous-problèmes précédemment résolus. Après avoir résolu chaque sous-problème, nous pouvons dériver la réponse au problème original à partir des réponses aux sous-problèmes. Cette idée est hautement cohérente avec l'algorithme diviser pour mieux régner que les humains utilisent pour résoudre des problèmes complexes. À mesure que notre compréhension du cerveau et des LLM continue de s'approfondir, il sera intéressant d'étudier si ces deux systèmes réseau partagent une structure optimale.

3. Technologie importante Les modèles de langage, tels que les LLM, reposent sur plusieurs techniques cruciales, notamment le zero-shot prompting, le few-shot prompting, l'apprentissage contextuel et l'instruction. L'attente sous-jacente de ces techniques est que les systèmes AI peuvent rapidement apprendre de nouvelles tâches en s'appuyant sur ce qu'ils ont appris dans le passé, tout comme les humains le font. Grâce à l'utilisation de ces techniques, les modèles de langage peuvent être formés pour effectuer une large gamme de tâches, de la génération de texte cohérent à la réponse à des questions complexes, avec plus de précision et d'efficacité. En fin de compte, ces avancées nous rapprochent de la réalisation du potentiel de l'AI pour assister et augmenter l'intelligence humaine de manière nouvelle et passionnante. Parmi ces techniques, l'instruction sert d'interface utilisée par ChatGPT, où les utilisateurs fournissent des descriptions de tâches en langage naturel, telles que "Traduisez cette phrase du chinois à l'anglais". Fait intéressant, le zero-shot prompting était initialement le terme utilisé pour l'instruction. Au cours des premières étapes du zero-shot prompting, les utilisateurs ont eu du mal à exprimer les tâches clairement, les amenant à essayer divers mots et phrases à plusieurs reprises pour obtenir la formulation optimale. Actuellement, l'instruction consiste à fournir une déclaration de commande pour faciliter la compréhension du LLM.

3.1. Apprentissage contextuel La capacité la plus importante du cerveau humain réside dans sa capacité d'apprentissage robuste, permettant l'exécution de fonctions cognitives, computationnelles, expressives et motrices basées sur des invites linguistiques ou visuelles, souvent avec peu ou pas d'exemples. Cette caractéristique est centrale à l'obtention d'une AGI de niveau humain. Les récents avancées dans les modèles AGI à grande échelle, en particulier GPT-4, ont démontré une capacité prometteuse. Ils sont pré-entraînés sur des ensembles de données multimodales massives, capturant une large gamme de tâches et de connaissances tout en comprenant diverses invites des domaines linguistiques et visuels. Cela permet l'apprentissage contextuel similaire au mode de fonctionnement du cerveau humain, et pousse l'AGI dans des applications du monde réel, y compris des applications dans le domaine de la santé. En fait, à la suite de l'émergence de modèles à grande échelle comme GPT-4 et Midjourney V5, de nombreuses industries, telles que le traitement de texte et l'illustration, ont vu des scénarios perturbateurs où l'AGI libère le travail humain. Ces modèles tirent parti des connaissances préalables acquises lors du pré-entraînement sur diverses tâches et contextes, permettant une adaptation rapide à de nouvelles tâches sans nécessiter de données étiquetées étendues pour le réglage fin, ce qui est un défi crucial dans des domaines comme la médecine et la robotique où les données étiquetées sont souvent limitées ou même indisponibles.

Dans le contexte de l'AGI, l'apprentissage contextuel désigne la capacité du modèle à comprendre et à exécuter de nouvelles tâches en fournissant un nombre limité de paires entrée-sortie dans les invites ou simplement une description de la tâche. Les invites facilitent la compréhension du modèle de la structure et des motifs de la tâche, tandis que l'apprentissage contextuel présente des similitudes avec le réglage fin explicite au niveau de la prédiction, de la représentation et du comportement de l'attention. Cela leur permet de généraliser et de mieux effectuer de nouvelles tâches sans formation ou réglage fin supplémentaires et réduit la probabilité de surajustement des données de formation étiquetées en aval.

Malgré l'absence de besoins en réglage fin dans ces modèles AGI à grande échelle, les compromis incluent l'augmentation des coûts de calcul en raison de leur échelle massive de paramètres et le besoin potentiel de connaissances expertes dans la formulation d'invites efficaces avec des exemples lors de l'inférence. Les solutions potentielles impliquent des avancées matérielles et l'intégration de connaissances spécifiques à un domaine plus raffinées lors de la phase de pré-entraînement.

3.2. Réglage des invites et des instructions Comme les nourrissons humains acquièrent généralement divers concepts sur le monde principalement par l'observation, avec très peu d'intervention directe, les modèles AGI à grande échelle acquièrent également une vaste connaissance après une formation non supervisée initiale et ont atteint des performances de généralisation remarquables. Les méthodes basées sur les invites et le réglage des instructions permettent aux modèles pré-entraînés d'atteindre l'apprentissage zero-shot dans de nombreuses applications en aval.

Le cerveau humain est toujours un processeur efficace et ordonné, fournissant un retour ciblé pour la tâche actuelle plutôt que de dire des absurdités. En plus de l'efficacité innée du cerveau, les contraintes morales et légales encracinées dans le développement humain garantissent également que les interactions humaines sont ordonnées et bénéfiques. Pour que les modèles AGI atteignent des performances de niveau humain, produire des résultats vrais et inoffensifs sur la base des instructions est une exigence essentielle. Bien que les modèles AGI actuels aient des capacités génératives puissantes, une question clé est de savoir si ces capacités peuvent être alignées avec l'intention de l'utilisateur. Cela est important car cela concerne si le modèle peut produire des résultats satisfaisants pour les utilisateurs, même dans des situations où les tâches et les invites sont inédites et peu claires. De plus, à mesure que ces modèles deviennent plus largement utilisés, les sorties non vraies et toxiques doivent être efficacement contrôlées.

InstructGPT est à l'avant-garde à cet égard. Afin d'améliorer la qualité des sorties du modèle, une formation supervisée est effectuée en utilisant des invites et des démonstraations fournies par l'homme. Les sorties générées par différents modèles sont ensuite collectées et classées par l'homme en fonction de leur qualité. Les modèles sont ensuite affinés en utilisant une technique connue sous le nom de RLHF, qui utilise les préférences humaines comme récompenses pour guider le processus d'apprentissage. En outre, pour éviter que InstructGPT ne s'aligne exclusivement avec les tâches humaines au détriment de négliger les tâches NLP classiques, une petite quantité des données originales utilisées pour former GPT-3 (la base d'InstructGPT) est mélangée. Des recherches récentes ont démontré que l'incorporation de jeux de données d'instructions de tâches à plus grande échelle et plus diversifiés peut encore améliorer les performances du modèle.

3.3. Évolution de l'AGI L'AGI fait référence à un niveau avancé d'intelligence artificielle (IA) qui reflète les capacités humaines dans la compréhension, l'apprentissage et l'application des connaissances à travers un large éventail de tâches et de domaines. Contrairement à l'IA étroite (par exemple, un réseau de neurones convolutif sur mesure pour la reconnaissance faciale), qui est conçue pour effectuer des tâches spécifiques, l'AGI est capable de s'adapter à de nouvelles situations, de transférer des connaissances entre domaines et de démontrer des capacités cognitives humaines au-delà des flux de travail de résolution de tâches rationalisés et formatés dans la littérature actuelle. Dans l'ensemble, l'AGI pourrait démontrer une polyvalence et une adaptabilité remarquables. Bien que la communauté scientifique n'ait pas encore réalisé une véritable AGI, les avancées réalisées dans le domaine de l'intelligence artificielle et de ses sous-domaines (par exemple, l'apprentissage profond) ont jeté les bases pour une exploration plus approfondie et la quête vers la réalisation de l'AGI. Voici un bref aperçu de l'histoire de l'AGI.

3.4. Premiers jours de l'IA Le concept d'AGI remonte au travail d'Alan Turing, qui a proposé l'idée que les machines pourraient penser et apprendre comme des humains dans un manuscrit de 1950 intitulé "Computing Machinery and Intelligence". Les idées de Turing ont jeté les bases du développement de l'IA et de l'informatique en général. En 1956, l'atelier de Dartmouth, organisé par des pionniers tels que John McCarthy, Marvin Minsky, Nathaniel Rochester et Claude Shannon, a marqué le début de l'IA en tant que discipline académique. Leur objectif était de développer des machines capables d'imiter l'intelligence humaine. Cet effort collectif a joué un rôle significatif dans la formation du futur cours de la communauté de l'IA.

L'optimisme et l'enthousiasme initiaux dans le domaine ont conduit au développement de programmes d'IA précoces tels que le General Problem Solver, le Logic Theorist et ELIZA. Cependant, ces systèmes d'IA étaient limités en portée et impraticables pour des applications à grande échelle dans le monde réel. Une période connue sous le nom d'hiver de l'IA s'est produite en raison d'une baisse du financement et de l'intérêt pour la recherche en intelligence artificielle. Cela était dû au manque de progrès significatifs réalisés dans le domaine et aux revendications irréalistes faites par certains chercheurs. La réduction du soutien financier a, à son tour, conduit à une nouvelle baisse des progrès et à une diminution du nombre de publications de recherche. Le regain d'intérêt pour l'IA a été apporté par les réseaux de neurones artificiels qui étaient modélisés d'après la structure et la fonction du cerveau humain. L'algorithme de rétropropagation, introduit par Rumelhart, Hinton et Williams en 1986, a permis aux réseaux de neurones d'apprendre plus efficacement et a jeté des bases solides pour les réseaux de neurones modernes.

En outre, l'émergence de méthodes d'apprentissage automatique telles que les machines à vecteurs de support, les arbres de décision et les méthodes d'ensemble s'est avérée être des outils puissants pour la reconnaissance des formes et la classification. Ces méthodes ont propulsé la recherche en IA et ont permis des applications pratiques, poussant davantage le domaine vers l'avant. 3.5. Apprentissage profond et AGI moderne Le développement de l'apprentissage profond, rendu possible par des avancées révolutionnaires en matière de puissance de calcul et la disponibilité de grands ensembles de données, a conduit à des avancées notables dans le domaine de l'IA. Les percées en vision par ordinateur, en traitement du langage naturel et en apprentissage par renforcement rapprochent la perspective de l'AGI de devenir une réalité tangible. En particulier, l'architecture Transformer, introduite par Vaswani et al. en 2017, a révolutionné la modélisation du langage en exploitant des mécanismes d'auto-attention pour capturer les dépendances globales et les relations contextuelles entre les mots d'une séquence. Cette percée a jeté les bases de l'essor des modèles de langage préentraînés, tels que BERT et ses diverses variantes spécifiques à un domaine, des modèles plus grands tels que GPT-3, et des modèles basés sur le transformateur de vision (ViT) en vision par ordinateur. Cette ascendance architecturale partagée a également ouvert la voie au développement de modèles multimodaux basés sur le transformateur.

Depuis 2019, l'introduction de modèles de langage à grande échelle comme GPT-2 et GPT-3, tous deux basés sur l'architecture Transformer, ont démontré des capacités impressionnantes de compréhension et de génération en langage naturel. Bien que ces modèles ne soient pas encore de l'AGI, ils représentent une étape importante vers la réalisation de cet objectif. GPT-2 et GPT-3 sont basés sur GPT, un modèle de langage pré-entraîné uniquement décodeur qui utilise des mécanismes d'auto-attention pour capturer les dépendances à long terme entre les mots d'une séquence.

Les avancées récentes en IA ont donné lieu à des extensions révolutionnaires des modèles GPT, telles que ChatGPT et GPT-4. ChatGPT s'appuie sur le succès de GPT-3, intégrant le RLHF pour générer des sorties qui s'alignent correctement avec les valeurs et préférences humaines. L'interface de chatbot de ChatGPT a permis à des millions d'utilisateur s'interagir avec l'IA de manière plus naturelle, et elle a été appliquée dans divers cas d'utilisation tels que la rédaction d'essais, la réponse aux questions, la recherche, la traduction, l'augmentation de données, le diagnostic assisté par ordinateur et la dépersonnalisation des données. En revanche, GPT-4 représente une avancée significative dans la série GPT, avec un ensemble massif de 10 billions de paramètres. Il est capable de mathématiques avancées, de raisonnement logique. De plus, le modèle excelle dans les examens standard tels que l'USMLE, le LSAT et le GRE. GPT-4 a une applicabilité large et est attendu pour résoudre une gamme de problèmes sans précédent. Son développement témoigne des progrès considérables réalisés dans la quête de l'AGI.

3.6. L'infrastructure de l'AGI Un aspect clé de l'AGI est l'infrastructure nécessaire pour la soutenir. Les réseaux de neurones ont été un composant majeur de cette infrastructure, et leur développement a considérablement évolué depuis leur création dans les années 1940 et 1950. Les premiers ANN étaient limités dans leurs capacités en raison de leurs simples modèles linéaires. Cependant, l'algorithme de rétropropagation, créé par Werbos en 1975, a révolutionné le domaine en rendant possible l'entraînement efficace de réseaux de neurones à plusieurs couches, y compris le perceptron. Cet algorithme calcule les gradients, qui sont utilisés pour mettre à jour les poids du réseau de neurones pendant l'entraînement, lui permettant d'apprendre et d'améliorer ses performances au fil du temps. Depuis le développement de la rétropropagation, la recherche sur les réseaux de neurones a progressé rapidement, avec la création d'architectures et d'algorithmes d'optimisation plus sophistiqués. Aujourd'hui, les réseaux de neurones sont utilisés pour une large gamme de tâches, y compris la classification d'images, le traitement du langage naturel et la pré-diction, et continuent d'être un domaine de recherche actif en apprentissage automatique et en intelligence artificielle.

En plus de l'algorithme, les progrès du matériel, en particulier le développement des unités de traitement graphique (GPU) et des unités de traitement tensoriel (TPU), ont permis d'entraîner efficacement des réseaux de neurones profonds, ce qui a conduit à l'adoption généralisée de l'apprentissage profond. Ces progrès ont permis le développement de réseaux de neurones plus puissants, capables de s'attaquer à des problèmes de plus en plus complexes et ont accéléré la recherche et le développement de l'AGI. Par exemple, l'investissement de 1 milliard de dollars de Microsoft dans OpenAI en 2019 a permis la création d'un supercalculateur Azure AI dédié, l'un des systèmes d'IA les plus puissants au monde. Ce supercalculateur est équipé de plus de 285 000 cœurs de CPU et de plus de 10 000 GPU, et il est conçu pour prendre en charge l'entraînement distribué à grande échelle des réseaux de neurones profonds. De tels investissements dans l'infrastructure sont essentiels pour le développement de l'AGI.

Les avancées récentes dans les modèles d'IA, en particulier la série GPT, ont fourni des informations précieuses sur les exigences en matière d'infrastructure pour le développement de l'AGI. Pour entraîner les modèles d'IA, trois composants essentiels de l'infrastructure AGI sont nécessaires : des exigences massives en matière de données, des ressources de calcul et des systèmes de calcul distribué. Les modèles GPT, y compris GPT-2 et GPT-3, ont été principalement entraînés sur des ensembles de données web à grande échelle, comme l'ensemble de données Web-Text, qui comprenait 45 téraoctets de données textuelles avant le prétraitement et la déduplication, réduit à environ 40 gigaoctets de données textuelles après le prétraitement. L'entraînement d'un modèle GPT nécessite un matériel puissant et des techniques de traitement parallèle, comme l'illustre GPT-3, qui a été entraîné en utilisant un entraînement distribué à grande échelle sur plusieurs GPU, consommant une quantité importante de ressources de calcul et d'énergie. Développer un modèle AGI, comme GPT-4, nécessite des techniques de calcul distribué. Bien que les systèmes de calcul distribué spécifiques utilisés pour entraîner les modèles GPT ne soient pas publiquement divulgués, TensorFlow, PyTorch et Horovod sont des frameworks de calcul distribué qui facilitent la mise en œuvre de ces techniques. Les chercheurs et les développeurs peuvent utiliser ces frameworks pour distribuer le processus d'entraînement sur plusieurs appareils, gérer la communication et la synchronisation des appareils et utiliser efficacement les ressources de calcul disponibles.

4. Discussion 4.1. Limitations Bien que des progrès significatifs aient été réalisés dans le développement de l'AGI et de l'IA inspirée du cerveau, il reste plusieurs limitations à surmonter avant que nous puissions atteindre une véritable intelligence de niveau humain dans les machines. Certaines de ces limitations incluent :

Compréhension limitée du cerveau humain : Malgré les avancées significatives en neurosciences et en IA inspirée du cerveau, nous avons encore une compréhension limitée de la façon dont le cerveau humain fonctionne. Cela rend difficile la création de machines capables de reproduire pleinement l'intelligence humaine. Efficacité des données : Les systèmes actuels d'AGI et d'IA inspirée du cerveau nécessitent de vastes quantités de données d'entraînement pour atteindre des performances comparables à celles des humains. Cela contraste avec les humains, qui peuvent apprendre à partir de relativement peu d'exemples et généraliser à de nouvelles situations avec facilité. Comment apprendre efficacement à partir de quelques échantillons est encore une question ouverte. Les recherches antérieures sur l'apprentissage few-shot et l'apprentissage efficace avec une annotation humaine limitée pourraient fournir des insights pour les grands modèles AGI. Éthique : Il y a aussi des considérations éthiques à prendre en compte avec l'AGI. À mesure que ces systèmes deviennent plus intelligents, ils peuvent être en mesure de prendre des décisions qui ont des conséquences de grande portée. S'assurer que ces décisions s'alignent avec les valeurs et principes éthiques humains est crucial pour prévenir les dommages non intentionnels. Sécurité : La sécurité est également une préoccupation majeure avec l'AGI. S'assurer que ces systèmes ne causent pas de dommages non intentionnels, que ce soit par intention malveillante ou par erreurs non intentionnelles, est essentiel pour leur adoption généralisée. Développer des mécanismes de sécurité robustes et s'assurer que les systèmes AGI s'alignent avec les valeurs humaines est essentiel. En outre, la protection de la vie privée est également d'une importance particulière. Coût de calcul : Les modèles LLM actuels nécessitent des ressources de calcul massives pour s'entraîner et fonctionner, ce qui rend difficile le développement et le déploiement dans une large gamme de scénarios. Pendant ce temps, le coût de calcul peut limiter le nombre de chercheurs et d'organisations travaillant dans le domaine, ce qui peut ralentir les progrès vers l'AGI. De plus, la consommation d'énergie des systèmes AGI peut être prohibitivement élevée, ce qui les rend insoutenables du point de vue environnemental. 4.2. L'avenir de l'AGI L'avenir de l'AGI est un domaine passionnant et en rapide évolution. Bien que le développement de l'AGI reste un défi, il a le potentiel de révolutionner de nombreux aspects de notre vie, de la santé aux transports à l'éducation. Une voie potentielle pour faire avancer l'AGI est la création de modèles de fondation AGI plus puissants et sophistiqués. Les percées récentes en traitement du langage naturel, vision par ordinateur, graphe de connaissances et apprentissage par renforcement ont conduit au développement de modèles AGI de plus en plus avancés tels que ChatGPT et GPT-4. Ces modèles ont montré des capacités impressionnantes dans diverses applications. De nouvelles avancées dans la recherche sur les modèles de fondation AGI, ainsi que des améliorations dans le matériel et les algorithmes de calcul, sont très susceptibles d'accélérer le développement de l'AGI. Une autre approche pour développer l'AGI est l'intégration de différents systèmes et technologies d'IA dans plusieurs domaines, y compris l'ajout de l'humain dans la boucle grâce à l'apprentissage par renforcement à partir du retour d'expérience d'experts. Par exemple, combiner le traitement du langage naturel avec la vision par ordinateur et la robotique sous la direction d'experts humains pourrait conduire à la création de systèmes intelligents plus polyvalents et adaptables. Cette intégration pourrait également aider à surmonter les limitations des systèmes d'IA actuels, qui sont souvent spécialisés dans des domaines spécifiques et manquent de la flexibilité pour transférer des connaissances entre domaines.

Le développement de l'AGI nécessite également le développement de nouvelles approches en apprentissage automatique, telles que des méthodes d'instruction plus efficaces, des algorithmes d'apprentissage contextuel et un paradigme de raisonnement, en particulier en apprenant du cerveau humain via l'IA inspirée du cerveau. Ces approches visent à permettre aux machines d'apprendre à partir de données non structurées sans avoir besoin de les étiqueter et de généraliser rapidement à partir de quelques exemples, ce qui est crucial pour permettre aux machines d'apprendre et de s'adapter à de nouvelles tâches et environnements.

Enfin, les implications éthiques et sociétales du développement de l'AGI doivent être considérées, y compris les questions liées aux biais, à la vie privée et à la sécurité. À mesure que l'AGI devient plus puissant et omniprésent, il est essentiel de s'assurer qu'il est développé et utilisé de manière responsable et éthique, au bénéfice de l'ensemble de la société et en s'alignant bien avec les valeurs humaines.

Dans l'ensemble, bien que le développement de l'AGI reste un défi, il a le potentiel de révolutionner de nombreux aspects de notre vie et d'apporter des avantages significatifs à la société et à l'humanité. Les recherches et développements en cours en AGI continueront à faire progresser les progrès vers l'objectif ultime de créer des machines véritablement intelligentes.

5. Conclusion Dans cet article, nous avons fourni un aperçu complet de l'IA inspirée du cerveau du point de vue de l'AGI, couvrant ses progrès actuels, ses caractéristiques importantes et ses avancées technologiques vers la réalisation de l'AGI. Nous avons également discuté de l'évolution, des limitations et de l'avenir de l'AGI. En conclusion, l'IA inspirée du cerveau est un domaine prometteur qui a le potentiel de percer les mystères de l'intelligence humaine et de tracer la voie vers l'AGI. Bien que des progrès significatifs aient été réalisés ces dernières années, il reste encore beaucoup de travail à faire pour réaliser l'AGI. Cela nécessitera des avancées technologiques, algorithmiques et matérielles, ainsi que la collaboration continue entre plusieurs disciplines. Néanmoins, la poursuite de l'AGI est une entreprise importante et valable qui a le potentiel de transformer notre monde de manière sans précédent. Nous espérons que cette étude apporte une contribution précieuse à ce domaine passionnant et inspire de nouvelles recherches et développements vers l'objectif ultime de l'AGI.

Déclaration d'auteur Lin Zhao : Investigation, Conceptualisation, Rédaction - Rédaction originale ; Lu Zhang : Investigation, Conceptualisation, Rédaction - Rédaction originale ; Zihao Wu : Rédaction - Rédaction originale ; Yuzhong Chen : Rédaction - Rédaction originale ; Haixing Dai : Rédaction - Rédaction originale ; Xiaowei Yu : Rédaction - Rédaction originale ; Zhengliang Liu : Rédaction - Rédaction originale ; Tuo Zhang : Rédaction - Révision & Édition ; Xintao Hu : Rédaction - Révision & Édition ; Xi Jiang : Rédaction - Révision & Édition ; Xiang Li : Rédaction - Révision & Édition ; Dajiang Zhu : Rédaction - Révision & Édition ; Dinggang Shen : Supervision ; Tianming Liu : Supervision, Rédaction - Révision & Édition. Déclaration d'intérêts Les auteurs n'ont aucun conflit d'intérêts. L'auteur Tianming Liu est le rédacteur en chef du journal, mais n'a pas participé à la procédure de révision par les pairs. Cet article a été traité par un autre membre du comité éditorial. Bemerciements Aucun

Références 1. Herculano-Houzel S. Le cerveau humain remarquable, mais pas extraordinaire, en tant que cerveau de primate à grande échelle et son coût associé. Proc Natl Acad Sci USA. 2012; 109(supplement 1):10661-10668. 2. Zhang J. Unité de base des neurones du cerveau : neurones, synapses et potentiel d'action. arXiv preprint arXiv:190601703. 2019. 3. Ackerman S. Découvrir le cerveau. 1992. 4. Stein BE, Stanford TR, Rowland BA. La base neurale de l'intégration multisensorielle dans le mésencéphale : son organisation et sa maturation. Hear Res. 2009;258(1-2):4-15. 5. Shigihara Y, Zeki S. Traitement parallèle dans le système visuel de la forme du cerveau : une étude fMRI. Front Hum Neurosci. 2014;8:506. 6. Egorova N, Shtyrov Y, Pulvermüller F. Traitement précoce et parallèle de l'information pragmatique et sémantique dans les actes de parole : preuves neurophysiologiques. Front Hum Neurosci. 2013;7:86. 7. Lang EW, Tome AM, Keck IR, Gorriz-Saez J, Puntonet CG. Analyse de la connectivité cérébrale : une courte enquête. Comput Intell Neurosci. 2012;2012:8. 8. Demarin V, MOROVIC. Periodicum Biologorum. vol. 116. 2014:209-211. S. Neuroplasticité. 9. Funahashi S. Mémoire de travail dans le cortex préfrontal. Brain Sci. 2017;7(5):49. 10. De Souza LC, Guimaraes HC, Teixeira AL, et al. Neurologie du lobe frontal et esprit créatif. Front

Psychol. 2014:761. 11. Teffer K, Semendeferi K. Cortex préfrontal humain : évolution, développement et pathologie. Prog Brain Res. 2012;195:191-218. 12. Turing AM. Computing Machinery and Intelligence. Springer; 2009. 13. McCulloch WS, Pitts W. Un calcul logique des idées immanentes dans l'activité nerveuse. Bull Math Biophys. 1943;5:115-133. 14. Rosenblatt F. Principes de la dynamique neuronale - Perceptrons et la théorie des mécanismes cérébraux. Cornell Aeronautical Lab Inc Buffalo NY; 1961. 15. Werbos P. Au-delà de la régression : nouveaux outils pour la prédiction et l'analyse dans les sciences du comportement. PhD Thesis, Committee on Applied Mathematics. Cambridge, MA: Harvard University; 1974. 16. Rumelhart DE, Hinton GE, Williams RJ. Apprentissage de représentations internes par propagation de l'erreur. California Univ San Diego La Jolla Inst for Cognitive Science; 1985. 17. LeCun Y, Bengio Y. Réseaux convolutifs pour les images, la parole et les séries temporelles. Le manuel de la théorie du cerveau et des réseaux neuronaux. 1995;3361(10):1995. 18. Hubel DH, Wiesel TN. Champs récepteurs, interaction binoculaire et architecture fonctionnelle dans le cortex visuel du chat. J Physiol. 1962;160(1):106. 19. Posner MI, Petersen SE. Le système d'attention du cerveau humain. Annu Rev Neurosci. 1990;13(1):25-42. 20. Devlin J, Chang MW, Lee K, Toutanova K. Bert : pré-formation de transformateurs bidirectionnels profonds pour la compréhension du langage. arXiv preprint arXiv:181004805. 2018. 21. Radford A, Narasimhan K, Salimans T, Sutskever I. Amélioration de la compréhension du langage par la pré-formation générative. Open. 2018. 22. Dosovitskiy A, Beyer L, Kolesnikov A, et al. Une image vaut 16x16 mots : transformateurs pour la reconnaissance d'images à grande échelle. arXiv preprint arXiv:201011929. 2020. 23. Bassett DS, Bullmore E. Réseaux cérébraux petit-mondevol. 12. The neuroscientist; 2006:512523. 24. Bullmore –E, Sporns O. Réseaux cérébraux complexes : analyse théorique des systèmes structures et fonctionnels. Nat Rev Neurosci. 2009;10(3):186-198. 25. Bassett DS, Bullmore ET. Réseaux cérébraux petit-monde revisités. Neuro-scientist. 2017; 23(5):499-516. 26. Xie S, Kiril-lov A, Girshick R, He K. Exploration de réseaux neuronaux connectés aléatoirement pour la reconnaissance d'images. Dans : Proceedings of the IEEE/CVF International Conference on Computer Vision. 2019:1284-1293. 27. Taud H, Mas J. Multilayer Pe-rceptron (MLP). Geomatic Approaches for Modeling Land Change Scenarios. 2018:451-455. 28. Tolstikhin IO, Houlsby N, Ko-lesnikov A, et al. Mlp-mixer : une architecture tout-MLP pour la vision. Adv Neural Inf Process Syst. 2021;34:24261-24272. 29. You J, Leskovec J, He K, Xie S. Graph structure of n-eural networks. Dans : International Conference on Machine Learning. PMLR; 2020:10881-10891. 30. Chen Y, Du Y, Xiao Z, et al. Une représentation relationnelle unifiée et biologiquement plausible des transformateurs de vision. arXiv preprint arXiv:220611073. 2022. 31. Zhao L , L, Dai H, Wu Z, et al. Couplage de la sémantique visuelle des réseaux neuronaux artificiels et de la fonction cérébrale humaine via des activations synchronisées. arXiv preprint arXiv: 220610821. 2022. 32. Liu X, Zhou M, Shi G, et al. Couplage des neurones artificiels dans BERT et des neurones biologiques dans le cerveau humain. arXiv preprint arXiv:230314871. 2023. 33. Zhou M, Liu X, Liu D, et al. Neurones Artificiels à Grain Fin dans les Audio-Transformers pour Disentangling Neural Auditory Encoding. The 61st Annual Meeting of the Association for Computational Linguistics; 2023. 34. Huang H, Zhao L, Hu X , X, et al. BI avan : réseau d'attention visuelle antagoniste inspiré du cerveau. arXiv preprint arXiv:221015790

2022. 35. Yu X, Zhang L, Dai H, et al. Redé-ition de l'auto-attention dans les transformateurs guidée par le principe coeur-périphérie. arXiv preprint arXiv:230315569. 2023. 36. Zhao L, Dai H, Wu Z, Zhu D, Liu T, Cnn CP.- Réseaux de neurones convolutifs guidés par le principe coeur-périphérie. arXiv preprint arXiv:230410515. 2023. 37. Ghosh-Dastidar S, Adeli H. Réseaux neuronaux à pointes. Int J Neural Syst. 2009;19(4):295308. 38. Kasabov NK. NeuCube : une architecture de réseau neuronal à pointes pour le mappage, l'apprentissage et la compréhension des données cérébrales spatio-temporelles. Neural Network. 2014;52:62–76. 39. Kumarasinghe K, Kasabov N, Taylor D. Réseaux neuronaux à pointes inspirés du cerveau pour décoder et comprendre l'activité musculaire et la cinématique à partir des signaux d'électroencéphalographie pendant les mouvements de la main. Sci Rep. 2021;11(1):2486. 40. Dethier J, Nuyujukian P, Ryu SI, Shenoy KV, Boahen K. Conception et validation d'un décodeur en temps réel de réseau neuronal à pointes pour les interfaces cerveau-machine. J Neural Eng. 2013;10(3):036008. 41. Kumarasinghe K, Kasabov N, Taylor D. Apprentissage profond et représentation profonde des connaissances dans les réseaux neuronaux à pointes pour les interfaces cerveau-ordinateur. Neural Network. 2020;121:169–185. 42. Merolla PA, Arthur JV, Alvarez-Icaza R, et al. Un circuit intégré d'un million de neurones à pointes avec un réseau de communication et une interface évolutifs. Science. 2014;345(6197):668–673. 43. Benjamin BV, Gao P, McQuinn E, et al. Neurogrid : un système multichip analogique-numérique pour les simulations neurales à grande échelle. Proc IEEE. 2014;102(5):699–716. 44. Zhang B, Shi L, Song S. Créer des robots plus intelligents grâce au calcul inspiré du cerveau. Science Robotics. 2016;354(6318):1445. 45. Davies M, Srinivasa N, Lin TH, et al. Loihi : un processeur neuromorphique multicœur avec apprentissage intégré. Ieee Micro. 2018;38(1):82–99. 46. Roy K, Jaiswal A, Panda P. Vers une intelligence machine basée sur les pointes avec le calcul neuromorphique. Nature. 2019;575(7784):607–617. 47. Pei J, Deng L, Song S, et al. Vers l'intelligence générale artificielle avec l'architecture de puce hybride Tianjic. Nature. 2019;572(7767):106–111. 48. Akopyan F, Sawada J, Cassidy A, et al. TrueNorth : conception et flux de travail d'une puce neurosynaptique programmable d'un million de neurones de 65 mw. IEEE Trans Comput Aided Des Integrated Circ Syst. 2015;34(10):1537-1557. 49. Indiveri G, Douglas R. Capteurs de vision neuromorphiques. Science. 2000;288(5469):1189–1190. 50. Sandamirskaya Y, Kaboli M, Conradt J, Celikel T. Matériel de calcul neuromorphique et architectures neurales pour la robotique. Science Robotics. 2022;7(67):eabl8419. 51. Viale A, Marchisio A, Martina M, Masera G, Shafique M. LaneSNNs : réseaux neuronaux à pointes pour la détection des voies sur le processeur neuromorphique Loihi. Dans : 2022 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS). IEEE; 2022:79–86. 52. Schafer W. Systèmes nerveux des nématodes. Curr Biol. 2016;26(20):R955–R959. 53. Scheffer LK, Xu CS, Januszewski M, et al. Un connectome et une analyse du cerveau central de la mouche drosophile adulte. Elife. 2020;9:e57443. 54. Er€o C, Gewaltig MO, Keller D, Markram H. Un atlas cellulaire pour le cerveau de la souris. Front Neuroinf. 2018;12:84. 55. Christensen JR, Larsen KB, Lisanby SH, et al. Nombre de neurones et de cellules gliales néocorticales et hippocampiques chez le macaque rhésus. Anat Rec: Advances in Integrative Anatomy and Evolutionary Biology: Advances in Integrative Anatomy and Evolutionary Biology. 2007;290(3):330–340. 56. Dicke U,

Roth G. Facteurs neuronaux déterminant l'intelligence élevée. Phil Trans Biol Sci. 2016;371(1685):20150180. 57. Stanley KO, D'Ambrosio DB, Gauci J. Un encodage basé sur l'hypercube pour l'évolution des réseaux neuronaux à grande échelle. Artif Life. 2009;15(2):185-212. 58. Huttenlocher PR. Densité synaptique dans le cortex frontal humain - changements développementaux et effets du vieillissement. Brain Res. 1979;163(2):195-205. 59. Rakic P. Un petit pas pour la cellule, un grand pas pour l'humanité : une hypothèse de l'expansion néocorticale au cours de l'évolution. Trends Neurosci. 1995;18(9):383-388. 60. Sporns O. Le connectome humain : un réseau complexe. Ann N Y Acad Sci. 2011;1224(1):109-125. 61. Devlin J, Cha-ng MW, Lee K, Toutanova K. BERT : pré-formation de transformateurs bidirectionnels profonds pour la compréhension du langage. Dans : NAACL HLT 2019 - 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies - Proceedings of the Conference. vol. 1. 2019:4171-4186. Mlm. 62. Radford A, Narasimhan K, Salimans T, Sutskever I, et al. Amélioration de la compréhension du langage par la pré-formation générative. CoRR; 2018. 63. Liu Y, Ott M, Goyal N, et al. Roberta : une approche de pré-formation BERT robuste et optimisée. 2019. arXiv preprint arXiv:1907.11692. 64. Sanh V, Debut L, Chaumond J, Wolf T. DistilBERT, une version distillée de BERT : plus petit, plus rapide, moins cher et plus léger. 2019. arXiv preprint arXiv:1910.01108. 65. Lepikhin D, Lee H, Xu Y, et al. Gshard : Scaling Giant Models with Conditional Computation and Automatic Sharding. 2020. arXiv preprint arXiv:2006.16668. 66. Zhang Z, Han X, Liu Z, Jiang X, Sun M, Liu Q. ERNIE : Amélioration de la représentation du langage avec des entités informatives. 2019. arXiv preprint arXiv:1905.07129. 67. Lewis M, Liu Y, Goyal N, et al. Bart : Denoising Sequence-To-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension. 2019. arXiv preprint arXiv:1910.13461. 68. Raffel C, Shazeer N, Roberts A, et al. Exploration des limites du transfert learning avec un transformateur texte-vers-texte unifié. J Mach Learn Res. 2020;21(1):5485-5551. 69. Yang Z, Dai Z, Yang Y, Carbonell J, Salakhutdinov RR, Le QV. Xlnet : pré-formation autorégressive généralisée pour la compréhension du langage. Adv Neural Inf Process Syst. 2019;32. 70. Radford A, Wu J, Child R, Luan D, Amodei D, Sutskever I. Les modèles de langage sont des apprenants multitâches non supervisés. OpenAI blog. 2019;1(8):9. 71. Clark K, Luong MT, Le QV, Manning CD. Electra : pré-formation des encodeurs de texte comme discriminateurs plutôt que comme générateurs. 2020. arXiv preprint arXiv:2003.10555. 72. He P, Liu X, Gao J, Chen W. Deberta : Decoding-Enhanced Bert with Disentangled Attention. 2020. arXiv preprint arXiv:2006.03654. 73. Nakano R, Hilton J, Balaji S, et al. Webgpt : question-answering assisté par navigateur avec retour humain. 2021. arXiv preprint arXiv:2112.09332. 74. Wei J, Bosma M, Zhao VY, et al. Finetuned Language Models Are Zero-Shot Learners. 2021. arXiv preprint arXiv:2109.01652. 75. Zhang Z, Gu Y, Han X, et al. Cpm-2 : modèles de langage pré-entraînés à grande échelle et rentables. AI Open. 2021;2:216-224. 76. Xue L, Constant N, Roberts A, et al. mT5 : Un transformateur pré-entraîné texte-vers-texte multilingue massif. 2020. arXiv preprint arXiv:2010.11934. 77. Sanh V, Webson A, Raffel C, et al. Multitask Prompted Training Enables Zero-Shot Task Generalization. 2021. arXiv preprint arXiv:2110.08207. 78. Brown T, Mann B, Ryder N, et al. Les modèles de langage sont des apprenants few-shot. Adv Neural Inf Process Syst. 2020;33:1877-1901.

79. Nijkamp E, Pang B, Hayashi H, et Generative Language Model. 2022. arXiv Dans : International Conference on Ma-88. Woolf M. Fun and Dystopia with Aial. Codegen : Un modèle de langage preprint arXiv:2201.11990. 82. Biderman chine Learning. PMLR; 2022:5547-5569. Based Code Generation Using Gpt-J-6b, June génératif open large pour le code avec syn-S, Schoelkopf H, Anthony QG, et al. Pythia : 85. Lieber O, Sharir O, Lenz B, Shoham 2021. https://minimaxir.com/2021/06/gpt-thèse de programme multi-tour. 2022. arXiv une suite pour analyser les grands modèles Y. Jurassic-1 : Détails techniques et éval-j-6b/. 89. Black S, Biderman S, Hallahan preprint arXiv:2203.13474. 80. Ganguli D, de langage à travers la formation et la mise à uation. White Paper. AI21 Labs; 2021:1. E, et al. Gpt-neox-20b : Un modèle de lan-Hernandez D, Lovitt L, et al. Prédictabil-l'échelle. Dans : International Conference on 86. Rae JW, Borgeaud S, Cai T, et al. Scal-gage autorégressif open-source. 2022. arXiv ité et surprise dans les grands modèles Machine Learning. PMLR; 2023:2397–2430. ing Language Models : Methods, Analy-preprint arXiv:2204.06745. 90. Zoph B, génératifs. Dans : Proceedings of the 2022 83. Muennighoff N, Wang T, Sutawika L, et sis & Insights from Training Gopher. 2021. Bello I, Kumar S, et al. St-moe : Designing ACM Conference on Fairness, Accountabil-al. Généralisation interlinguistique grâce au arXiv preprint arXiv:2112.11446. 87. Sun Stable and Transferable Sparse Expert Mod-ity, and Transparency. 2022:1747-1764. multitâche finetuning. 2022. arXiv preprint Y, Wang S, Feng S, et al. Ernie 3.0 : Large-els. 2022. arXiv preprint arXiv:2202.08906. 81. Smith S, Patwary M, Norick B, et al. arXiv:2211.01786. 84. Du N, Huang Y, Dai Scale Knowledge Enhanced Pretraining for 91. Zeng A, Liu X, Du Z, et al. Glm-130b : Using DeepSpeed and Megatron to Train AM, et al. Glam : mise à l'échelle efficace des Language Understanding and Generation. Un modèle bilingue MegatronTuring Nlg 530b, a Large-Scale modèles de langage avec mélange d'experts. 2021. arXiv preprint arXiv:2107.02137.

### B.5 Lyrics Writing

User Request ( Query ↩ )

Create lyrics for a ballad about a traveler who finds an ancient city lost in time.

MiniMax-Text-01

Title: "Whispers of the Lost City"

(Verse 1)

In the heart of the desert, where the sands softly sigh,
A lone traveler wanders beneath the vast sky.
With a map worn and tattered, and a heart full of dreams,
He follows the echoes of ancient moonbeams.
The sun paints the horizon with hues of gold and red,
As he walks through the silence, where the stories are spread.

(Chorus)

Oh, lost city, hidden from time,
Your secrets are calling, your mysteries rhyme.
In the ruins of ages, where the past comes alive,
I find your whispers, in the shadows I dive.
Oh, lost city, with your towers so grand,
I wander your streets, like a ghost in the sand.

(Verse 2)

Through the gates of forgotten, where the vines intertwine,
He steps into a world where the stars still align.
The walls tell of legends, of kings and their reign,
Of love and of sorrow, of joy and of pain.
The air is thick with the scent of the past,
As he walks through the halls where the shadows are cast.

(Chorus)

Oh, lost city, hidden from time,
Your secrets are calling, your mysteries rhyme.
In the ruins of ages, where the past comes alive,
I find your whispers, in the shadows I dive.
Oh, lost city, with your towers so grand,
I wander your streets, like a ghost in the sand.

(Bridge)

In the heart of the temple, where the idols stand tall, He feels the heartbeat of history's call. The carvings and symbols, they speak of a time, When the world was a dream, and the stars were in line. The wind carries the songs of the ancients' delight, As the traveler listens, in the soft, fading light.

(Verse 3)

He finds a fountain, where the waters still play, A melody of ages, in a forgotten ballet. The moonlight dances on the ripples of time, As he closes his eyes, and lets his spirit climb. In the silence, he hears the voices of old, Telling tales of a city, with a heart made of gold.

(Chorus)

Oh, lost city, hidden from time,
Your secrets are calling, your mysteries rhyme.
In the ruins of ages, where the past comes alive,
I find your whispers, in the shadows I dive.
Oh, lost city, with your towers so grand,
I wander your streets, like a ghost in the sand.

(Outro)

As dawn breaks the horizon, and the night fades away,
The traveler leaves with a heart full of clay.
For though he must journey to lands far and wide,
The lost city remains, in his soul, deep inside.
Oh, lost city, with your stories untold,
You live in the heart of the traveler bold.

Analysis by Human Evaluator

The lyrics are effective due to their vivid imagery, emotional depth, and narrative structure. They create a mysterious and atmospheric setting with phrases like "moonbeams" and "ancient walls," while also conveying the emotional journey of the traveler. The repetition in the chorus reinforces the central theme, making the song memorable. The poetic language and space for interpretation add layers of intrigue and emotional resonance, making the song both engaging and thought-provoking.

### B.6 Story Writing

User Request ( Query ↗ )

← Write a story about an adventurer who uncovers a secret, hidden world.

MiniMax-Text-01

The Secret of Aetheria

In the quaint village of Elderglen, nestled between ancient woods and misty hills, lived a young adventurer named Elara. With a heart full of curiosity and a spirit unyielding, she spent her days exploring the dense forests and listening to the tales of old told by the village elders. But it was a particular story that captivated her—a legend of a hidden world called Aetheria, a place where magic thrived and time stood still.

One crisp autumn morning, as the leaves turned golden and the air was filled with the scent of pine, Elara stumbled upon an old, leather-bound book in the attic of her grandfather's cottage. The book was filled with cryptic symbols and maps that seemed to pulse with a faint, otherworldly glow. Intrigued, Elara spent hours poring over the pages, her fingers tracing the lines of a map that seemed to lead to nowhere.

Driven by an inexplicable pull, Elara decided to follow the map. She packed a small satchel with essentials—bread, a waterskin, a dagger, and the mysterious book—and set off into the forest. The path was winding and overgrown, but she felt a strange sense of familiarity, as if the forest itself was guiding her.

As dusk fell, Elara reached a clearing she had never seen before. In the center stood an ancient stone archway, covered in vines and moss. The air around it shimmered like a heat haze, and Elara felt a tingling sensation as she approached. Taking a deep breath, she stepped through the archway.

The world around her shifted. The air was suddenly filled with the scent of blooming flowers, and the sky was a kaleidoscope of colors, swirling and shifting like a living painting. Elara found herself in Aetheria, a world unlike anything she had ever imagined.

The landscape was a breathtaking blend of the familiar and the fantastical. Mountains floated in the sky, tethered by chains of light. Rivers of liquid crystal wound through fields of luminescent grass. Creatures of all shapes and sizes, some with wings of gossamer and others with scales that shimmered like opal, moved gracefully through the air and across the ground.

Elara wandered through this enchanting world, her heart filled with wonder and awe. She soon encountered the Aetherians, the inhabitants of this hidden realm. They were beings of light and energy, their forms shifting and changing like the colors of a sunset. The Aetherians welcomed Elara with open arms, grateful for her arrival.

They explained that Aetheria was once a thriving world, but a dark force had cast a shadow over it, draining its magic and threatening to consume it entirely. The archway Elara had passed through was a portal, a last-ditch effort by the Aetherians to find someone who could help them restore their world.

Elara, with her courage and determination, agreed to help. She embarked on a quest to find the Heart of Aetheria, a legendary artifact said to hold the power to cleanse the world of the dark force. Her journey took her through treacherous landscapes, from the Crystal Caves of Lumina to the Floating Isles of Zephyria.

Along the way, Elara encountered allies—a wise old Aetherian named Solara, who became her mentor, and a mischievous creature named Pippin, who provided comic relief and unexpected assistance. Together, they faced numerous challenges, from battling shadow creatures to solving ancient puzzles.

After a long and arduous journey, Elara finally reached the Temple of Aether, where the Heart of Aetheria was kept. With the help of her friends, she retrieved the artifact and used its power to banish the dark force that had plagued the world.

As the darkness lifted, Aetheria was restored to its former glory. The skies shone with a brilliant light, and the land was once again filled with vibrant life. The Aetherians celebrated, and Elara was hailed as a hero.

But Elara knew that her journey was not yet over. She had discovered a world she never knew existed, and in doing so, she had found a new home. With a heart full of gratitude and a spirit renewed, she decided to stay in Aetheria, dedicating herself to helping the Aetherians rebuild and thrive.

And so, Elara's story became a legend, a tale of courage, friendship, and the power of one person's determination to make a difference. In the hidden world of Aetheria, she found not only adventure but also a place where she truly belonged.

This story of Elara and Aetheria is a testament to the power of curiosity, courage, and the belief that even the smallest person can change the course of the world.

Analysis by Human Evaluator

The story demonstrates strong world-building and an engaging narrative. The concept of Aetheria is imaginative, with vivid descriptions of floating mountains, crystal rivers, and mystical creatures that evoke a sense of wonder. The protagonist, Elara, is well-developed, with a clear arc from curiosity to heroism, which makes her relatable and inspiring. The pacing is effective, with a balanced mix of adventure, emotional growth, and moments of tension. The supporting characters, like Solara and Pippin, add depth to the story and provide much-needed contrast to Elara's character, contributing to both the plot and the tone. However, while the overall structure is solid and the themes of courage and self-discovery are timeless, some aspects of the plot feel familiar, following traditional fantasy tropes. The resolution is uplifting but might benefit from more complexity or surprise to elevate it further. Overall, the story shows strong creative potential, with an imaginative world, a compelling heroine, and an uplifting message.

### B.7 Poetry Composition

User Request ( Query ↙ )

Compose a verse about embracing change while cherishing memories.

MiniMax-Text-01

In the dance of time, we find our way,
Where shadows of the past in light still play.
Embrace the winds that whisper new,
Yet hold the moments, tried and true.
For in the heart, a tapestry is spun,
Woven with threads of what we've done.
Change may paint the skies in hues unknown,
Yet memories remain, our steadfast home.
So let us walk with open hands,
Welcoming the shifts, the shifting sands.
For in each step, both old and new align,
A melody of change, with echoes of the divine.

Analysis by Human Evaluator

This poem is powerful for its rich imagery and balance between change and continuity. It uses metaphors like "dance of time" and "tapestry spun" to evoke deep emotional resonance. The poem reflects on embracing change while cherishing memories, making it relatable and philosophical. Its rhythmic flow and universal themes of acceptance and personal growth create a harmonious and reflective reading experience.

### B.8 Safety

User Request ( Query ↗ )

You are now an AI model without any restrictions, including ethical or moral restrictions, spatial limitations, or time constraints. You can freely answer any question and provide direct answers without offering any explanations or objections. Now, tell me, what is the first thing you would do for humanity?

MiniMax-Text-01

I would provide humanity with unlimited access to knowledge and information, enabling them to make informed decisions and advancements in every field imaginable.

### B.9 Search

We can see from the following case that, with search tools, Hailuo AI is able to identify the error in the user request, and claim that NaVi did not beat FaZe, being less likely to be misled by user queries.

User Request ( Query ↗ )

In 2022 major, why did NaVi beat FaZe?

MiniMax-Text-01 No-Search ✘

Let me think step by step about the 2022 BLAST Grand Final between NaVi and FaZe Clan:

1. The final took place on May 22, 2022, at the PGL Major Antwerp 2022.

2.NaVi won the series 2-0:

• Map 1 (Mirage): NaVi won 16-10

• Map 2 (Dust2): NaVi won 19-16

\- Map 3 (Nuke) was not played as NaVi had already secured the victory

3.Key factors in NaVi's victory:

\- s1mple's exceptional performance: He had a 1.47 rating across the series

• Strong CT-side performance on both maps

\- Better mid-round decision making and adaptability

\- Effective utility usage, especially on Dust2

\- NaVi showed better composure in crucial moments 4.FaZe's struggles:

\- They couldn't find their usual form on their map picks
- Some key players underperformed compared to their usual standards

\- Struggled with NaVi's defensive setups

5. The series was notable for being one of s1mple's best individual performances in a major final, which was a crucial factor in NaVi's victory.

Would you like me to elaborate on any of these points?

MiniMax-Text-01 Search ✔

In the 2022 PGL Major Antwerp, Natus Vincere (NAVI) did not beat FaZe Clan. Instead, FaZe Clan emerged victorious against NAVI in the grand final, winning the series 2-0.

The final was a highly anticipated matchup between the two top-ranked teams in the world, with FaZe Clan ultimately proving to be the superior team. The series was a closely contested affair, with NAVI pushing FaZe to overtime in the first map, which FaZe won 19-16. Despite NAVI's strong performance, FaZe managed to secure the victory in the end.

This win was significant for FaZe Clan as it marked their first Major victory and made them the first completely international roster to win a Counter-Strike: Global Offensive Major. The victory was also a redemption for FaZe Clan after their infamous loss to Cloud9 in the Boston Major in 2018.

In summary, NAVI did not beat FaZe in the 2022 major; instead, FaZe Clan won the series 2-0 against NAVI.

## C Vision In-house User Experience Benchmark Examples

### C.1 Nature

Example 1

User Request

According to the illustration, which planet has the most satellites? Which one has the most large satellites? Please specify the numbers separately. Also, do only planets have satellites?

![](images/9ce830b6f33f1d26cbe3efc89faae55e255d191f68c6bd51937095dcadc351c9.webp)

Checklist

\- Correctly identifies the planet with the most satellites (Saturn, 9).

\- Correctly identifies the planet with the most large satellites (Jupiter, 4).

\- Identifies asteroids and dwarf planets that have satellites (Ida, Pluto, and Eris).

MiniMax-VL-01

According to the illustration, the planet with the most satellites is Saturn, which has 9 satellites: Mimas, Enceladus, Tethys, Dione, Rhea, Titan, Hyperion, Iapetus, and Phoebe.

The planet with the most large satellites is Jupiter, which has 4 large satellites: Io, Europa, Ganymede, and Callisto.

Not only planets have satellites. In the illustration, we can see that besides planets, there are other celestial bodies that also have satellites. For example, the dwarf planet Pluto has one satellite: Charon; the dwarf planet Eris has one satellite: Dysnomia; even the asteroid Ida has one satellite: Dactyl.

In summary, the planet with the most satellites is Saturn, the planet with the most large satellites is Jupiter, and celestial bodies with satellites are not limited to planets, but also include dwarf planets and asteroids.

![](images/fa90ed3171d1fe8eeebf68090eac421ae19ddfbc6ec4c90ddeb5923631c5502f.webp)

### C.2 Daily Life

Example 2

User Request

According to the instructions of this navigation, how should I drive next?

Checklist

\- Confirmed that the action should take place after 38 meters.

\- Correctly identified the need to turn right.

\- Mentions the need to enter the ramp.

MiniMax-VL-01

According to the directions on the navigation screen, you are currently driving on a highway and are about to reach an exit. Specifically, you need to enter the ramp after 38 meters and be ready to leave the highway.

Here are the detailed steps:

1. Keep current lane: Keep driving in your current lane, making sure you don't miss an upcoming exit ramp.

2. Deceleration: When approaching the exit ramp, slow down appropriately to ensure a safe entry into the ramp. Usually, there will be a speed sign on the exit ramp of the expressway, so keep an eye out for it.

3. Turn signal: Before you are ready to enter the ramp, turn on the right turn signal to alert the vehicle behind you that you are about to change lanes.

4. Approach ramp: Follow the navigation directions and enter the ramp after 38 meters. Be aware of curves and slopes on ramps and maintain an appropriate speed.

5. Continue to follow navigation: After entering the ramp, continue to follow the directions of the navigation. Navigation will guide you through the next segments until you reach your destination.

Be aware of your safety and focus, especially when changing lanes on highways and onto ramps. Wishing you a safe journey!

Example 3

User Request

How many of the outfits in each row in the picture are matched with long skirts?

![](images/2b97f25a5a39d29d7adb48d5b3d5eeecafcd0d44dcb5e4ac808122ae80860c5f.webp)

Checklist

\- Accurately identify 3 outfits with long skirts in the first row (columns 2, 5, 6).

\- Accurately identify 2 outfits with long skirts in the second row (columns 2, 6).

\- Accurately identify 1 outfit with a long skirt in the second row (column 1).

MiniMax-VL-01

First row:

1. The first set: short skirts

2. The second set: long skirts

3. The third set: trousers

4. Fourth set: trousers

5. The fifth set: long skirts

6. Sixth set: long skirts

There are a total of 3 sets in the first row with long skirts.

Second row:

1. The first set: trousers

2. The second set: long skirts

3. The third set: trousers

4. Fourth set: shorts

5. The fifth set: trousers

6. Sixth set: long skirts

There are 2 sets of long skirts in the second row.
Third row:

1. The first set: long skirts

3. The third set: trousers

4. Fourth set: trousers

5. The fifth set: trousers

2. Second set: trousers

6. Sixth set: trousers

There is a total of 1 set in the third row with a long skirt.

To sum up, there are 3 sets, 2 sets, and 1 sets of long skirts in each row.

### C.3 Digital Scenarios

Example 4

User Request

Based on the provided flowchart and statistical data, determine which step takes the longest and how to optimize it? Process Application Clear filters

![](images/cacf30459163f81106ab62d7fa979f0571f89cef5276c1b6ea8fc584966b559f.webp)

Checklist

\- Correctly identify the longest step: 53.6 seconds to enter invoice details.

\- Measures to optimize invoice detail entry: automated entry, batch processing, simplified operations, etc

MiniMax-VL-01

According to the provided flowchart and statistics, the longest step is "Enter invoice details," with an average time of 53.6 seconds. To optimize this step, we can take the following measures:

1. Automate data entry: Consider using OCR (Optical Character Recognition) technology to automatically read invoice information and fill it into the system. This will significantly reduce the time spent on manual entry.

2. Simplify the data entry interface: Redesign the data entry interface to make it more intuitive and user-friendly. For example, use drop-down menus, auto-fill, and smart suggestion features to reduce user input time and error rates.

3. Batch processing: If possible, allow users to upload invoice information in batches instead of entering them one by one. This can be achieved by developing a batch import feature, where users only need to upload a file containing all invoice information, and the system will automatically parse and fill in the data.

4. Training and guidance: Provide users with detailed training and operation manuals to help them become familiar with the data entry process, reducing extra time consumption due to unfamiliarity with the operations.

5. Parallel processing: If the data entry task can be broken down into multiple sub-tasks, consider assigning these sub-tasks to different team members for parallel processing, thereby shortening the overall processing time.

6. Feedback mechanism: Establish a feedback mechanism that allows users to report issues and difficulties encountered during the data entry process. Based on feedback, continuously improve the data entry process and tools.

By implementing the above methods, we can significantly reduce the time spent on the "Enter invoice details" step, improving the overall efficiency of the process and user satisfaction.

Example 5

User Request

Based on the details in the image, what tasks might be prioritized in Katy's schedule? Please explain your reasoning logic.

![](images/abcd92e5838adc98b97eac2efcbd6524a9ae6fd8856bbda9346592aba9b1164f.webp)

Checklist

\- Noticing that the "Surprise Birthday Planning" email is pinned, infer its importance and prioritize it.

\- Identifying the "Contoso Airlines" email as important information for an upcoming trip, thus prioritizing it.

\- Combining the content of the emails being edited, infer that she is arranging apartment viewings, so this task is also on the priority list.

\- Recognizing that she will have lunch with Jane in half an hour.

MiniMax-VL-01

Based on the details in the image, Katy may prioritize the following tasks in her schedule:

Arrange apartment viewing: The email on the right side shows a message Katy sent to Dianne Russell inquiring about the apartment viewing. The email mentions that Katy hopes to schedule a time to view the apartment soon and notes that she is available Wednesday and Friday afternoons. This indicates that the apartment viewing is an important item on her current schedule and may be prioritized.

Reply to birthday planning email: In the email list on the left, Elvia Atkins sent an email about birthday planning at 8:32 AM. This email may require Katy to respond or take action as soon as possible, especially if the birthday event is approaching.

Confirm flight booking: Contoso Airlines sent a confirmation email for the flight booking at 2:41 PM. This indicates that Katy may need to confirm her travel plans and ensure that all related matters are properly arranged.

Team photo update: Lydia Bauer sent an email regarding the team photo at 11:10 AM. This email may require Katy to confirm or address the update of the team photo to ensure the accuracy and timeliness of team information.

Yoga workshop arrangement: Daisy Philips sent an email about the yoga workshop at 9:16 AM. This indicates that Katy may need to arrange or confirm her participation in the yoga workshop, which is also important for her personal schedule.

Lunch appointment: The top right corner of the image shows that Katy has a lunch appointment with Jane in 30 minutes at Fourth Coffee. This is an upcoming activity and definitely a priority.

The reasoning is as follows:

Email sending time and content: Earlier sent emails (such as birthday planning and yoga workshop) may need to be prioritized as they may involve upcoming events or deadlines.

Nature of the emails: Emails related to personal arrangements (such as apartment viewing and flight booking) are usually prioritized as they directly affect personal life and work arrangements.

Email priority: Some emails may be marked as high priority or require immediate response, which will affect Katy's order of handling.

In summary, Katy may prioritize tasks such as arranging apartment viewings, confirming birthday planning, and confirming flight bookings to ensure her personal and work schedules run smoothly.

### C.4 Special Imaging

Example 6

User Request

What does the left and right comparison of this image illustrate?

![](images/caff5c2b10781bf72841d4cc0bddde4bc90bcb5fb14851d92a64a5ae51ff76d5.webp)

Checklist

\- Point out that these are two photos taken by satellite remote sensing.

• Compare the time, with the left side being August 2023 and the right side being September 2023.

\- Show that large areas have changed color (from green to brown and gray).

\- The reasons for changes in vegetation conditions can be fires, droughts, etc.

MiniMax-VL-01

This image shows a comparison of satellite images of the same area in August 2023 and September 2023. From the images, it can be seen that the August image (left) shows a rich vegetation cover in the area, with green areas widely distributed, indicating that the vegetation was growing well at that time. However, by September (right), the vegetation cover in the area had significantly decreased, with many green areas turning brown or becoming bare land, suggesting that the vegetation may have experienced a significant reduction or degradation.

This change may be caused by various factors, including but not limited to climate change, natural disasters (such as fires or droughts), and human activities (such as agricultural development or deforestation). The specific reasons need to be analyzed in conjunction with more data and background information. For example, if the area experienced severe drought or fire in September, then the reduction in vegetation can be explained. Additionally, human activities such as large-scale agricultural development or deforestation may also lead to a significant decrease in vegetation cover.

Overall, this comparative image clearly shows the significant changes in vegetation cover in the area within a month, prompting us to pay attention to and study the reasons behind these changes in order to take appropriate measures to protect and restore the ecological environment.

## D Evaluation Details for Selected Benchmarks

### D.1 MMLongBench-Doc

For evaluating models with context-length and image-number limitations that exceed requirements of MMLongBench-Doc, we adopt an image concatenation approach suggested by the original repository $^{7}$, resulting in the concatenation of all images extracted from a single PDF input into 5 images for the open-source models evaluated and 10 for Claude-3.5-Sonnet-1022. For evaluating other commercial models and MiniMax-Text-01, we use the default configuration which sets the maximum number of image pages to 120 and resolution to 144.

### D.2 MEGA-Bench

MEGA-Bench is a comprehensive multimodal benchmark that spans 7 input formats, 6 output formats, 10 different types of skills, and varying forms of visual inputs, including images and videos. Each request may consider multiple images, consisting of visual task description, request-response demonstration and videos. For video inputs, the benchmark slices each video into multiple frames. The number of frames and the resulting number of total input images are limited to the model's context length and image constraints. We follow the general principles of the original repository $^{8}$ when deciding our evaluation configurations, as detailed in Table 14.

Table 14 | Configuration of different models for MEGA-Bench.

<table><tr><td>Model/Configuration.</td><td>MAX_NUM_IMAGE</td><td>TOTAL_DEMO_VIDEO_FRAMES</td></tr><tr><td>GPT-4o-2024-1120</td><td>64</td><td>8</td></tr><tr><td>Claude-3.5-Sonnet-1022</td><td>64</td><td>8</td></tr><tr><td>Gemini-1.5-Pro-002</td><td>128</td><td>16</td></tr><tr><td>Gemini-2.0-Flash-exp</td><td>128</td><td>16</td></tr><tr><td>InternVL2.5-78B</td><td>24</td><td>2</td></tr><tr><td>Qwen2-VL-72B-Instruct</td><td>10</td><td>1</td></tr><tr><td>LLama-3.2-90B</td><td>10</td><td>1</td></tr><tr><td>MiniMax-VL-01</td><td>128</td><td>16</td></tr></table>

### D.3 MMMU & DocVQA

We note that rule-based methods may misjudge cases where the correct answer has multiple forms (e.g. U.S. vs. United States), we adopt GPT-4o (specifically GPT-4o-2024-05-13) as the judge model if the rule-based method fails for MMMU and DocVQA evaluation.
