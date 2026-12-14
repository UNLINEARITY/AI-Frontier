---
id: microsoft:phi-4-mini-flash-reasoning
title: Decoder-Hybrid-Decoder Architecture for Efficient Reasoning with Long Generation
source_url: https://arxiv.org/abs/2507.06607v3
source_sha256: c768852c3f2350a4cacdd506d99bf30a1b598920deed158010f47bd8dde5eb45
arxiv_id: 2507.06607
arxiv_version: v3
arxiv_eprint_sha256: d11a4bf96e12e856c2862670656d53692f48dc0bc9337dabaf6d8925d7445150
arxiv_main_tex: neurips_2023.tex
---
# Decoder-Hybrid-Decoder Architecture for Efficient Reasoning with Long Generation

**Liliang Ren**$^{1}$ **Congcong Chen**$^{1}$ **Haoran Xu**$^{1}$ **Young Jin Kim**$^{1}$\
**Adam Atkinson**$^{1}$ **Zheng Zhan**$^{1}$ **Jiankai Sun**$^{2}$ **Baolin Peng**$^{1}$\
**Liyuan Liu**$^{1}$ **Shuohang Wang**$^{1}$ **Hao Cheng**$^{1}$\
**Jianfeng Gao**$^{1}$ **Weizhu Chen**$^{1}$ **Yelong Shen**$^{1}$\
$^{1}$Microsoft $^{2}$Stanford University\
`{liliangren,yeshe}@microsoft.com`

**Abstract**

Recent advances in language modeling have demonstrated the effectiveness of State Space Models (SSMs) for efficient sequence modeling. While hybrid architectures such as Samba and the decoder-decoder architecture, YOCO, have shown promising performance gains over Transformers, prior works have not investigated the efficiency potential of representation sharing between SSM layers. In this paper, we introduce the Gated Memory Unit (GMU), a simple yet effective mechanism for efficient memory sharing across layers. We apply it to create SambaY, a decoder-hybrid-decoder architecture that incorporates GMUs in the cross-decoder to share memory readout states from a Samba-based self-decoder. SambaY significantly enhances decoding efficiency, preserves linear pre-filling time complexity, and boosts long-context performance, all while eliminating the need for explicit positional encoding. Through extensive scaling experiments, we demonstrate that our model exhibits a significantly lower irreducible loss compared to a strong YOCO baseline, indicating superior performance scalability under large-scale compute regimes. Our largest model enhanced with Differential Attention, Phi4-mini-Flash-Reasoning, achieves significantly better performance than Phi4-mini-Reasoning on reasoning tasks such as Math500, AIME24/25, and GPQA Diamond without any reinforcement learning, while delivering up to 10× higher decoding throughput on 2K-length prompts with 32K generation length under the vLLM inference framework. We release our training codebase on open-source data at <https://github.com/microsoft/ArchScale>.

# 1 Introduction

State Space Models (SSMs) \[30, 29, 28, 22\], including linear attention \[39, 78, 71, 103, 104, 102\] and modern Recurrent Neural Networks (RNNs) \[12, 11, 68, 31\], have recently shown promising results for more efficient sequence modeling over Transformers \[86\]. While pure SSMs/RNNs offer computational advantages with their linear complexity, they exhibit a theoretical expressiveness gap on the in-context retrieval capability relative to Transformers \[89\]. This gap can be bridged by hybrid architectures \[52, 24, 73, 88, 21, 59\], even with the inclusion of as few as a single full attention layer \[89\]. Recently, the decoder‑decoder architecture, YOCO \[79\], achieves linear complexity for long context processing through storing the Key‑Value (KV) pairs from a single self-attention layer and re‑using them across all subsequent layers through cross-attentions. In practice, YOCO has delivered substantial efficiency gains when processing user prompts with long sequences, but challenges remain; it does not mitigate the attention memory I/O cost for its cross-attentions during the generation stage of the model responses. This limitation becomes particularly pronounced for modern large language models (LLMs) \[67, 19\] that generate extensively long Chains-of-Thought (CoTs) \[94\] for hard reasoning tasks.

In this paper, we investigate the potential of representation sharing between SSM layers to enhance decoding efficiency. We introduce the Gated Memory Unit (GMU), a versatile, simple yet effective mechanism for efficient memory sharing across layers. Applying GMUs to the cross-decoder of YOCO, we create a novel model with our decoder-hybrid-decoder architecture named SambaY that uses Samba \[73\] for the self-decoder and replaces half of the cross-attention layers with GMUs to share the inner representations of the final SSM layer in the self-decoder. Since around 50% of expensive cross-attention layers are replaced with cheap element-wise gating, SambaY significantly improves decoding efficiency and maintains a linear pre-filling time complexity, all while removing the need for explicit positional encoding such as RoPE \[82\].

To enable a robust comparison of the scaling capabilities across different architectures, we first design a principled $\mu$P++ hyperparameter transfer scheme that accounts for both depth and width scaling, as well as the application of weight decay to vector-like parameters. We then conduct extensive experiments up to 3.4B parameters/600B tokens to verify the scaling behaviors of both our $\mu$P++ scaling laws and the SambaY architecture. Comparing to Samba+YOCO, an architecture that naively combines Samba with YOCO, we show that SambaY has significantly lower irreducible loss \[40\] on the validation set when scaling with the training FLOPs, indicating a better scaling potential with large-scale computes. We also conduct extensive experiments to verify the long-context retrieval capabilities of our architecture. Our results reveal that SambaY achieves superior performance on challenging long-context tasks like Phonebook and RULER \[41\] benchmark, even with a modest Sliding Window Attention (SWA) size of 256. To further explore the capabilities of hybrid models with a single set of full attention memory, we augment SambaY with Differential Attention \[100\], resulting in the Phi4-mini-Flash architecture. We pre-train our 3.8B-parameter model Phi4-mini-Flash with 5T tokens from the same Phi4-mini data corpus and further follow Phi4-mini-Reasoning \[97\] to conduct the multi-stage distillation with Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO) to produce our reasoning model, Phi4-mini-Flash-Reasoning. Our model achieves significantly better performance than the strong Phi4-mini-Reasoning baseline on challenging reasoning benchmarks such as Math500, AIME24/25, and GPQA Diamond, while excluding any stage of Reinforcement Learning (RL) that is used by Phi4-mini-Reasoning. Critically, our Phi4-mini-Flash-Reasoning delivers up to 10$\times$ higher decoding throughput on 2K-length prompts with 32K generation length under the vLLM \[46\] inference framework, showcasing its substantial and practical efficiency gains for the LLM reasoning paradigm of generating long Chain-of-Thoughts.

# 2 Decoder-Hybrid-Decoder Architecture

Inspired by the gating mechanism that broadly exists in Gated Linear Units \[81\], Gated Attention Units \[39\] and SSMs \[28, 103, 102\], we introduce our Gated Memory Unit (GMU) together with its application on YOCO, which produces our final decoder-hybrid-decoder architecture. We include a dedicated related works section in Section I, the limitation section in Section J and provide the background introduction of YOCO in Section A.

![](images/013ea280fb02d3992e726234697e43ba35b4b66813f055cf4d9dacc895bc351e.webp)

Figure 1: Our decoder-hybrid-decoder architecture taking Samba [73] as the self-decoder. Gated Memory Units (GMUs) are interleaved with the cross-attention layers in the cross-decoder to reduce the decoding complexity. As in YOCO [79], the full attention layer only need to compute the KV cache during prefilling with the self-decoder, leading to linear computation complexity for the prefill stage.

#### Token mixing as a matrix operator.

Both state-space models (SSMs) and self-attention layers perform token mixing through a linear operator that can be written as a matrix $A \in \mathbb{R}^{n \times n}$, where $n$ is the sequence length. In SSMs, $A$ is a highly structured matrix that captures the parallel form of an underlying recurrent update, whereas in self-attention $A$ is the row-aggregating attention matrix whose entries are the query-key softmax probabilities. For a given head at layer $l'$, the mixed representation is $$M^{(l')}   =  A^{(l')}   \, V^{(l')}   ,$$ where $V^{(l')}   \in \mathbb{R}^{n \times d_h}$ denotes either the SSM state inputs or the attention value vectors.

#### Gated Memory Unit (GMU).

From an inter-layer perspective, we define "memory" as hidden representations passed from preceding layers. Specifically, at a given layer $l$, GMU operates on two inputs: the current layer’s input hidden state, $X_l \in \mathbb{R}^{n \times d_m}$, and the mixed representation $M^{(l')}   \in \mathbb{R}^{n \times d_h}$ of a previous layer $l'$ (where $l' < l$). The GMU then produces an output $Y_l \in \mathbb{R}^{n \times d_m}$ through a gating mechanism modulated by learnable projections. Formally, the GMU can be expressed as: $$Y_l = (M^{(l')} \odot \sigma(X_l W_1^T )) W_2$$ where $\sigma(\cdot)$ is the SiLU \[26\] activation function, $\odot$ denotes element-wise multiplication, and $W_1, W_2\in \mathbb{R}^{d_h\times d_m}$ are learnable weight matrices. One can also apply an RMSNorm \[108\] layer after the element-wise multiplication, yielding the normalized GMU (nGMU). We show that this normalization is crucial when the memory originates from linear attention mechanisms \[22, 102\], as detailed in Section B and Section H. Intuitively, the GMU enables a dynamical and fine-grained recalibration of the token mixing performed in a previous layer, conditioned on the current layer’s input across each of the memory channels. Specifically, for each element $H_{ik}$ in the gated output $H = M^{(l')} \odot G^{(l)} \in \mathbb{R}^{n \times d_h} , G^{(l)} = \sigma(X_l W_1^T )$ , we have $$\begin{align*}
H_{ik}
      &= G^{(l)}_{ik}\!\sum_{j} A^{(l')}_{ij}\,V^{(l')}_{jk}
      =  \sum_{j} G^{(l)}_{ik}\,A^{(l')}_{ij}\,V^{(l')}_{jk} 
      = \sum_{j} \underbrace{A^{(l')}_{ij}\,G^{(l)}_{ik}}_{\displaystyle \tilde{A}_{ijk}}
         \,V^{(l')}_{jk},
\end{align*}$$ which shows that the gate $G^{(l)}$ effectively lifts the previous token mixing matrix $A^{(l')}$ into a third-order tensor with elements $\tilde{A}_{ijk}=G^{(l)}_{ik}A^{(l')}_{ij}$, yielding a learned, channel-specific reweighting of the original token-mixing operator while maintaining linearity on the original value matrix $V^{(l')}$ at a later layer $l$. The concept of the GMU generalizes beyond token-mixed memories. For instance, it can gate intermediate outputs from previous MLP layers, enabling retrieval from a projected representation of an earlier layer’s input. In all cases, GMUs reduce both parameter count and computational cost compared to standard SSM, attention, or MLP layers.

#### Model architecture.

In Figure 1, we illustrate the SambaY architecture, using our decoder-hybrid-decoder architecture with Samba \[73\] as the self-decoder. We apply GMUs to the cross-decoder of YOCO to replace half of its cross-attention layers. The GMUs share the representation from the last SSMs layers in the self-decoder so that the pre-filling time complexity is still linear. Compared to YOCO, our approach only requires caching an additional SSM kernel output state $\mathbf{m}\in \mathbb{R}^{d_h}, d_h=2d_m$ from the final Mamba layer, an overhead that is negligible in size, alongside the KV cache from the last full-attention layer during pre-filling. During decoding, we reduce the memory I/O complexity for half of the cross-attention layers from a linear cost of $O(d_{kv} N)$ to a constant $O(d_{h})$, where $N$ is the sequence length and $d_{kv}$ is the dimension of key/value vectors. This leads to significant efficiency gains when $N \gg d_{h} / d_{kv}$, a condition that is easily met in practice since the ratio $d_{h} / d_{kv}$ typically does not exceed 128.

# 3 Experiments and Results

Motivated by the theoretical efficiency of our SambaY architecture, we aim to address the following research questions: Does the architecture scale effectively? Does it compromise long-context performance? Can it support reasoning over long generations? Given that a neural architecture’s performance is tightly coupled with its optimization and initialization settings, we begin by establishing a generic scaling setup to encourage a fair comparison of scaling behavior across different architectures.

#### Baseline Architecture.

Apart from our proposed SambaY architecture, we consider the following baselines in this section: Transformer++ \[39\] (which uses SwiGLU \[81\] for MLP and RoPE \[82\] with the base frequency of 10,000), Samba+YOCO (which uses Samba as self-decoder for the original YOCO architecture), SWA+YOCO (the original YOCO with SWA layers as self-decoder), TransformerLS (interleaving SWA with full attention using a layer ratio of 3:1), and SambaY+DA (which uses Differential Attention (DA) \[100\] for all attention layers in SambaY). More architecture details are included in Section D. We standardize the sliding window size to 128 for all architectures with SWA while conducting extensive ablations on window size effects in Section 3.2. Following the studies in recent hybrid models \[52, 73\], we omit explicit positional encodings (NoPE) for all hybrid SSMs architectures, and demonstrate that NoPE enables zero-shot $2\times$ retrievable context extrapolation in Section F.

## 3.1 Scaling Experiments on Open-Source Data

#### Architecture scaling setup.

We use a simple linear rule from the previous works on Transformer models \[47, 84\] for scaling the architectural shape of our Transformer++ baseline, including model width $w$, model depth $d$, number of attention query heads $h_q$ and the MLP inner dimension $w_{mlp}$, *i.e.*, $$w= \alpha d, \quad   \alpha = \alpha_0 = 128, \quad h_q=d, \quad h_{kv}=d/4,  \quad w_{mlp} = 4w,$$ where the Transformer-specific aspect ratio $\alpha_{0}$ and the number of key-value heads $h_{kv}$ are computed based on the Llama-3-8B \[57\] architecture. The total number of non-embedding parameters $N(d)$ for the Transformer++ architecture can then be calculated as, $$N_{\text{attn}}(d) = 2.5d w^2, N_{\text{mlp}}(d) = 12d w^2,$$ $$N(d) = N_{\text{attn}}(d) + N_{\text{mlp}}(d) = 14.5dw^2= 237568d^3, \\
$$ where $N_{\text{attn}}, N_{\text{mlp}}$ means the total number of parameters for attention/MLP layers respectively.

#### Scaling transfer for hybrid architectures.

Since different token mixers have their own inner dimension expansion ratio, it is hard to balance the number of parameters between hybrid models and Transformers to make fair comparisons. Previous works \[17, 73, 102\] often adjust the model depth to tie the total number of parameters, but this could change the memory cache size significantly (e.g. adding two attention layers in a 12-layer Transformer resulting in a 16.7% increase of KV cache size), making unfair comparisons on the inference time cost. We propose a simple solution that (1) builds an iso-parametric equation with respect to the aspect ratio via aligning the total number of non-embedding parameters to the Transformer baseline, (2) solves the equation to obtain the specific aspect ratio for the hybrid architectures. We maintain consistent hyperparameter settings with a 4$\times$ MLP inner dimension expansion ratio and GQA \[1\] group size of 4 for self-attention layers, matching our Transformer++ baseline. We also fix the head dimension to be $\alpha_0 = 128$, and set the inner dimension of the attention layers to be $w_{\text{attn}} = \alpha_0d$ so that the number of key-value heads $h_{kv}$ is a valid integer. Specifically, for SambaY, we have $$N_{\text{attn}}(d) = 2.5d w \cdot w_{\text{attn}}/4 +2d w \cdot w_{\text{attn}}/4, \quad N_{\text{mamba}}(d) = 6 d w^2/4, \quad N_{\text{gmu}}(d) = 4 d w^2/ 4,$$ $$N(d) = N_{\text{attn}}(d)+  N_{\text{mamba}}(d) + N_{\text{mlp}}(d) + N_{\text{gmu}}(d) = 144 \alpha d^3+14.5\alpha^2 d^3 = 237568d^3, \\
$$ where $N_{\text{attn}}, N_{\text{mamba}}, N_{\text{mlp}}, N_{\text{gmu}}$ means the total number of parameters for attention/Mamba/MLP/GMU layers. Solving for $\alpha$, we get $\alpha_1 \approx 124$. For Samba+YOCO, we can similarly solve an iso-parametric equation to obtain $\alpha_2 \approx 126$, with more details in Section C.

#### Hyperparameter scaling with $\mu$P++.

To account for both width and depth scaling of model architectures, we propose $\mu$P++ hyperparameter scaling laws that integrate $\mu$P \[101\], Depth-$\mu$P \[105\], and apply zero weight decay to vector-like or scalar-like parameters[^1] for training stability. Since we use the AdamW optimizer \[51\], we apply batch-size-based scaling with $\eta \propto \sqrt{B}$. The learning rate is further scaled as $\eta \propto 1/\sqrt{d}$ following Depth-$\mu$P. For studying the FLOPs scaling behavior across model architectures, we adopt the Chinchilla scaling law \[38\] to scale the number of training tokens $T$ linearly with the number of model parameters. Formally, we have $$\eta =\eta_0 \sqrt{\frac{B d_0 }{B_0 d }},  \quad  B = B_0 , \quad T = T_0 \frac{N(d)}{N(d_0)},$$ where the base learning rate is set as $\eta_0 = 4\times10^{-4}$ and the base batch size $B_0 = 2^{21} = 2\text{M}$ number of tokens. We also explore scaling the batch size sub-linearly with respect to the training tokens \[60, 83, 54\], but find that it harms the data scaling behavior of the models, so we keep the batch size as a constant across scales. The base model depth is set as $d_0=16$ so that $N(d_0) \approx 10^9$ number of parameters. The base training token count $T_0$ is set to 100B, corresponding to 5$\times$ the Chinchilla-optimal ratio of tokens per parameter (approximately 20 based on \[38\]), in order to study scaling behaviors in a typical over-training regime. We summarize the differences between Standard Parametrization, $\mu$P and $\mu$P++ in Section D, while providing large scale ablation studies in Section E.

#### Scaling experiment setups.

A common concern with SSMs is that they are not theoretically more expressive than self-attention for in-context retrieval \[89\]. This raises the question of whether the better performance of hybrid SSM models is owing to their fast convergence from the recency bias, while Transformers could eventually match their performance given more training tokens. With the scaling laws we established in the previous paragraphs, we can now examine this hypothesis systematically. We first study the data scaling behavior across architectures through fixing the model size at 1B parameters with $d=16$ and scaling the number of training tokens $T$ from 100B to 600B. We also study the FLOPs scaling behaviors of the model architectures with up to 3.4B parameters and 342B tokens through varying the model depth $d=\{8,12,16,20,24\}$. We use a 4K training sequence length and the SlimPajama \[76\] dataset for all our scaling experiments. More experimental details are included in Section D.

#### Comparison of scaling behaviors.

To quantitatively compare the scaling trajectories, we fit the validation loss $L$ as a function of compute (FLOPs), denoted as $D_{\text{FLOPs}}$, to a power law \[40, 38\] of the form: $$L(D_{\text{FLOPs}}) = A \cdot D_{\text{FLOPs}}^{-b} + C$$ This model enables us to estimate the irreducible loss $C$ which represents the lower bound of achievable loss for a given architecture or parameterization under infinite compute, and the scaling exponent $b$ that reflects the learning efficiency with respect to compute. We fit the curves with least squares and the LMA algorithm \[50, 56\]. A similar power law model is employed for data scaling experiments, where loss is modeled as a function of the number of training tokens $D_{\text{tokens}}$.

Figure 2: Validation Loss v.s. FLOPs (left) or Training Tokens (right) on the SlimPajama dataset. Besides the architecture comparisons, we also compare our <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>μ</mi><annotation encoding="application/x-tex">\mu</annotation></semantics></math>P++ based scaling with the Standard Parametrization (SP).

In Figure 2, we present the results of both FLOPs scaling and data scaling experiments, showing validation loss on the SlimPajama dataset as a function of total training FLOPs or number of training tokens. We show both the original data points and the fitted power-law curves. The goodness of fit for each curve is assessed using the $R^2$ statistic and all plots have a fitness score $R^2\geq0.999$, indicating near-perfect fits. While larger values of the scaling exponent $b$ or the coefficient $A$ indicate that a model may converge more rapidly given a small-scale compute or data budget, these parameters alone do not necessarily predict superior performance at larger scales. Therefore, we emphasize the irreducible loss $C$ obtained from scaling law fitting as the primary metric for assessing an architecture’s long-term scaling potential. As illustrated in Figure 2a, the SambaY architecture exhibits the lowest irreducible loss ($C = 0.58$) for FLOPs scaling, suggesting that it can attain a superior validation loss when scaled further with substantially increased computational resources. However, under $\mu$P++, all architectures share the same compute efficiency exponent ($b = 0.07$), indicating that the hybrid architectures explored did not yield improvements in models’ learning efficiency with respect to compute. We also observe that $\mu$P++ yields a lower irreducible loss than SP under both data and compute scaling, indicating more favorable scaling potentials.

Notably in Figure 2b, the Transformer++ model trained with $\mu$P++ exhibits a large validation loss gap compared to SambaY and Samba+YOCO within the measured range of training tokens. However, its fitted irreducible loss ($C=1.82$) is nearly identical to those of the hybrid models, suggesting that with an infinite amount of data, Transformer++ can eventually catch up—albeit with slower convergence. This aligns with our expectation, as there is no theoretical expressiveness gap between Transformers and our hybrid models when the number of parameters is held constant. This can be because we use Mamba-1 as our SSM which falls into the same complexity class of $TC^0$ as Transformers \[62\]. Interestingly, this convergence no longer holds when both model size and data scale proportionally. As illustrated in Figure 2a, under the $\mu$P++ setting, Transformer++ exhibits the highest irreducible loss $C=0.64$, indicating that hybrid architectures could offer superior scalability under limited data regimes.

## 3.2 Efficient Long Context Retrieval

![image](images/00a608cada288526b7ffcb63fecaadf756cd345751dcb27d95ca57de1d75b1ca.webp)

Given the presence of full-attention layers, we aim to determine the minimal sliding window size required for our hybrid models to retain effective long-context retrieval capabilities—an essential property for supporting advanced reasoning behaviors that involve long generation with backtracking. Specifically, we pre-train 1.0B parameter models with $\mu$P++ and $d=16$ using TransformerLS, SambaY, SambaY+DA and Samba+YOCO architectures respectively on the ProLong-64k \[34\] dataset with 32K sequence length and 40B tokens, varying the window size of their Sliding Window Attention (SWA) in the range ${\{64, 128, \ldots, 2048\}}$. We align the number of parameters between different architectures through building the iso-parametric equations as in Section 3.1. We adopt variable-length training, where short documents are packed together and self-attended within the same segment. We evaluate the long-context retrieval capabilities of the models using a difficult Phonebook benchmark \[44\] with a 32K context length (containing 1,850 name-number pairs). We choose this benchmark because it is a realistic multi-key-value retrieval task with minimal instructions, which minimizes the confounding influence of instruction-following ability when evaluating long-context retrieval performance. We use a RoPE base of 640K for TransformerLS, Transformer++ and SWA+YOCO, following the lower bounds proposed in \[96\]. We also examine how the training corpus and methods affect the long context performance, with more details in Section F.

| **Model** | **SWA** | **MK-1** | **MK-2** | **MK-3** | **MQ** | **MV** | **S-1** | **S-2** | **S-3** | **Avg.** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Transformer++ | \- | 36.4 | 3.8 | 0.0 | <u>27.9</u> | <u>24.1</u> | 94.8 | 66.0 | 31.0 | 35.5 |
| TransformerLS | 256 | 42.8 | 6.0 | 0.0 | **29.8** | **27.5** | 91.8 | 49.6 | 23.4 | 33.9 |
| SWA+YOCO | 128 | 24.2 | 6.8 | 0.2 | 10.2 | 14.7 | 81.2 | 32.6 | 48.4 | 27.3 |
| Samba+YOCO | 1024 | 49.0 | **28.0** | **2.6** | 12.8 | 18.3 | **100.0** | 63.2 | 23.6 | 37.2 |
| SambaY | 256 | <u>54.6</u> | <u>27.8</u> | <u>0.4</u> | 12.7 | 19.4 | 83.2 | <u>81.2</u> | <u>63.8</u> | <u>42.9</u> |
| SambaY+DA | 512 | **64.6** | 27.6 | 0.2 | 12.8 | 19.9 | <u>99.8</u> | **86.4** | **69.6** | **47.6** |

Table 1: Retrieval accuracy on Needle-In-A-Haystack (NIAH) tasks with 32K context from the RULER \[41\] long context benchmark. MK: Multi-Key, MQ: Multi-Query, MV: Mutli-Value, S: Single-needle. We use the best Sliding Window Attention (SWA) size found on the Phonebook benchmark for each hybrid architecture. Best results are in bold, second best underlined.

As shown in Figure 3, which plots accuracy against SWA size on the Phonebook dataset (32K evaluation length), surprisingly, larger SWA sizes do not consistently provide better results. Since learned full attention involves both sliding window (local) patterns and non-local patterns like global retrieval or attention sinks, using small sliding window sizes, where models like SambaY and SambaY+DA show strong performance, could enable the model to focus on local patterns more easily and mitigate issues like attention sinks \[32\]. Moreover, shorter sliding windows can facilitate faster convergence, a crucial factor in long context training scenarios that are often characterized by limited high-quality data. The lower scores of SWA+YOCO, which consistently underperform the SambaY variants, could indicate that pure attention-based models require more substantial data for long-context training.

|  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | **SWA** | **Speed** | **Wiki.** | **LMB.** | **ARC-c** | **ARC-e** | **Hella.** | **PIQA** | **Wino.** | **Avg.** |
|  |  | mtps $\uparrow$ | ppl $\downarrow$ | acc $\uparrow$ | acc_n $\uparrow$ | acc $\uparrow$ | acc_n $\uparrow$ | acc $\uparrow$ | acc $\uparrow$ | acc $\uparrow$ |
| Transformer++ | \- | 0.89 | 19.75 | 45.45 | 27.56 | 54.17 | 43.86 | 68.77 | 50.28 | 48.35 |
| TransformerLS | 256 | **1.46** | 18.49 | 48.77 | <u>28.84</u> | 57.11 | 45.85 | 69.21 | <u>53.67</u> | 50.57 |
| SWA+YOCO | 128 | 1.24 | 18.01 | 49.80 | 28.58 | 57.79 | 46.48 | 70.46 | 51.85 | 50.69 |
| Samba+YOCO | 1024 | 0.99 | <u>16.73</u> | **50.53** | 28.50 | <u>60.02</u> | 48.85 | **71.55** | 52.57 | 52.00 |
| SambaY | 256 | <u>1.11</u> | 17.83 | <u>50.40</u> | **29.44** | 57.87 | <u>49.08</u> | 71.00 | **55.25** | **52.17** |
| SambaY+DA | 512 | 0.91 | **16.59** | 49.68 | 28.33 | **60.65** | **49.53** | <u>71.38</u> | 53.43 | **52.17** |

Table 2: Downstream short-context evaluation on language modeling and common-sense reasoning tasks in zero-shot for 1B-parameter models with the tuned sliding window size. The training speed is measured in MTPS (Million Tokens Per Second) with 64 A100-80GB GPUs. Best results are in bold, second best underlined.

Using the optimal sliding window size from the Phonebook benchmark, we evaluate our architectures on both long-context retrieval tasks (Table 1) and traditional downstream benchmarks (Table 2). Across both contexts, hybrid models with SSMs consistently outperform pure Transformer architectures. SambaY variants demonstrate notable advantages in long-context retrieval while maintaining strong performance on short-context tasks, despite using much smaller sliding window sizes than Samba+YOCO. The addition of DA further enhances multi-key and single-needle retrieval capabilities, while Transformer-based models show specific strengths in multi-query and multi-value scenarios. TransformerLS/SWA+YOCO outperforms Transformer++ on short-context tasks but falls behind on the RULER benchmark, highlighting the trade-off on long-context performance caused by introducing SWA to full attention models. Overall, our results suggest that GMUs facilitate efficient representation sharing across layers and enable strong performance with smaller SWA sizes.

## 3.3 Large-Scale Pre-training on High-quality Data

| **Benchmark**        | **Metric**  | **Phi4-mini** | **Phi4-mini-Flash** |
|:---------------------|:-----------:|:-------------:|:-------------------:|
| MMLU \[35\]          |   5-shot    |     67.3      |      **71.9**       |
| MMLU-Pro \[91\]      | 0-shot, CoT |     52.8      |      **54.7**       |
| Arena Hard \[49\]    |  Win Rate   |     32.8      |      **34.9**       |
| GSM8K \[16\]         | 0-shot, CoT |     88.6      |      **89.5**       |
| Qasper \[23\]        |     F1      |   **40.4**    |        40.2         |
| SummScreenFD \[15\]  |   ROUGE-L   |     16.0      |      **17.0**       |
| BigCodeBench \[109\] |   pass@1    |     43.0      |      **44.5**       |
| MBPP \[3\]           |   pass@1    |     65.3      |      **69.8**       |

Table 3: Downstream evaluation performance of post-trained models. We use the completion split for BigCodeBench evaluation. Bold indicates the best result per row.

We apply our SambaY+DA architecture to pre-train a larger-scale prototype model named Phi4-mini-Flash with 3.8B parameters. It uses an SWA size of 512 and GQA of group size 2. Compared to the configuration described in Section 3.1, this model uses a different aspect ratio $\alpha = 80$ and an attention head dimension of 64. It is trained with standard parameterization rather than $\mu$P++ due to resource constraints at the time of scaling study. We pre-train our model on 5T tokens from the data corpus used by Phi4-mini \[55\] on 1K A100-80GB GPUs for 14 days. During training, we encounter severe loss divergence, which we mitigate by introducing label smoothing of 0.1 and attention dropout of 0.05. The optimization setup here is by no means optimal, as the primary goal of this experiment is to evaluate the viability of our architecture at larger scales. Phi4-mini-Flash uses a 200K token vocabulary size consistent with Phi4-mini. Additional training and architectural details, including the mitigation of stability issues, are provided in Section D. Table 3 demonstrates that Phi4-mini-Flash outperforms the Phi4-mini baseline across a diverse range of tasks, with notable improvements on knowledge-intensive benchmarks like MMLU and coding tasks such as MBPP. The consistent performance advantage, winning on 7 out of 8 benchmarks, is particularly significant given that Phi4-mini-Flash achieves these gains while maintaining substantially higher computational efficiency during inference.

## 3.4 Efficient Reasoning with Long Generation

| **Model** | **AIME24** | **AIME25** | **Math500** | **GPQA Diamond** |
|:---|:--:|:--:|:--:|:--:|
| DeepSeek-R1-Distill-Qwen-1.5B | 29.58 | 20.78 | 84.50 | 37.69 |
| DeepSeek-R1-Distill-Qwen-7B | 53.70 | 35.94 | 93.03 | 47.85 |
| DeepSeek-R1-Distill-Llama-8B | 43.96 | 27.34 | 87.48 | 45.83 |
| Bespoke-Stratos-7B | 21.51 | 18.28 | 80.73 | 38.51 |
| OpenThinker-7B | 29.69 | 24.32 | 87.25 | 41.60 |
| Phi4-mini-Reasoning (3.8B) | 48.13 | 31.77 | 91.20 | 44.51 |
| Phi4-mini-Flash-Reasoning (3.8B) | **52.29** | **33.59** | **92.45** | **45.08** |

Table 4: Pass@1 performance of models on reasoning benchmarks measured with a maximum generation length of 32K. We report Pass@1 accuracy averaged over 64 samples for AIME24/25 and 8 samples for Math500 and GPQA Diamond to ensure evaluation robustness. We also evaluate popular open-source distilled reasoning models \[19, 7, 66\] as reference baselines.

Our Phi4-mini-Flash-Reasoning model is continually trained from the Phi4-mini-Flash model with the same multi-stage distillation data following Phi4-mini-Reasoning \[97\]. Due to the limited resources, we only conduct the distillation with SFT and DPO stages and leave RL for future works. As shown in Table 4 and Figure 4, our reasoning model achieves significantly better performance than Phi4-mini-Reasoning (which has a final RL training stage) on AIME24/25 \[4\], Math500 \[37\], and GPQA Diamond \[72\], while employing a substantially more efficient architecture, achieving up to 10$\times$ higher throughput in long-generation scenarios and 4.9$\times$ speedup in long-context processing. In Figure 4, we evaluate the throughput of our vLLM implementation[^2] using random model weights to eliminate the influence of potentially shorter generation lengths on speed measurements, ensuring a fair comparison across different architectures. The same hyperparameter configurations as Phi4-mini-Flash are applied for the YOCO and SambaY based baseline architectures. We observe that SambaY achieves the best throughput in both long-context and long-generation settings across various numbers of concurrent clients, highlighting the significant practical efficiency gains enabled by our GMU modules. Notably, our Differential Attention implementation relies on a naive four-pass of the FlashAttention \[20\] operator for vLLM compatibility, rather than the optimized custom kernel proposed in the original paper, leaving significant room for further speed optimization of Phi4-mini-Flash-Reasoning to catch up the efficiency of SambaY. More evaluation details and case studies on our model’s general reasoning ability are provided in Section G.

Figure 4: Throughput and latency of text generation with various architectures under the vLLM inference framework (using one A100-80GB GPU and no Tensor Parallelism). A normal distribution with 30% variance was applied to prompt and generation lengths with averages of 32000/2000 and 500/32000 respectively, following the setting in [43].

# 4 Ablation Study

![](images/16d4b0304494eca30c75099ef9d9e36e9aa5b7141752481b74d654588fe61c2d.webp)

Figure 5: Major architectural variants explored in this section. For GDNY, we use Gated DeltaNet [102] with normalization *after* output gate (GDN-A) for self-decoder, and apply normalized GMU (nGMU) in cross-decoder.

As illustrated in Figure 5, we systematically study the design choices in our decoder-hybrid-decoder architecture through the following architectural modifications of SambaY:

- SambaY-2 or S-GDNY substitutes Mamba layers with Mamba-2 or GDN-A (as detailed in Section B) respectively in the self-decoder; MambaY/MambaY-2/GDNY employs only Mamba/Mamba-2/GDN-A respectively in the self-decoder except the full attention layer. We find it is crucial to also use nGMU for Mamba-2/GDN-A based models to achieve strong long context performance, with ablation studies in Section H.

- SambaY-A applies GMUs to gate intermediate representations from the last full attention layer in the self-decoder rather than from Mamba.

- SambaY-AA entirely removes cross-attention in the cross-decoder and instead uses GMU to gate the intermediate representations from the middle full attention layer.

- SambaY-MLP uses GMUs to gate the intermediate representation from the linear projection branch of the SwiGLU right after the full attention layer.

All ablation models are trained with 1.0B parameters on the ProLong-64K dataset with 40B tokens and a maximum of 32K sequence length with variable length training, using a SWA size of 128 as in the scaling experiments. We leverage $\mu$P++ with depth $d=16$ and construct iso-parameter equations to maintain parameter count equivalence across all variants, with more details in Section D. We aim to answer the following research questions given the ablation results in Table 5.

|  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | **Speed** | **Wiki.** | **PB-32K** | **LMB.** | **ARC-c** | **ARC-e** | **Hella.** | **PIQA** | **Wino.** | **Avg.** |
|  | mtps $\uparrow$ | ppl $\downarrow$ | acc $\uparrow$ | acc $\uparrow$ | acc_n $\uparrow$ | acc $\uparrow$ | acc_n $\uparrow$ | acc $\uparrow$ | acc $\uparrow$ | acc $\uparrow$ |
| SambaY | 1.10 | <u>16.89</u> | 78.13 | 50.22 | 28.58 | 59.18 | **49.07** | 70.84 | **55.09** | 52.16 |
| MambaY | 0.94 | 17.29 | 12.50 | 50.24 | 28.84 | 59.64 | 48.27 | 71.44 | 52.80 | 51.87 |
| SambaY-2 | **1.43** | 17.17 | 40.63 | 48.96 | 28.84 | 59.18 | 48.01 | 70.18 | 50.83 | 51.00 |
| MambaY-2 | <u>1.38</u> | 18.63 | 50.78 | 49.58 | 28.24 | 58.75 | 48.29 | 70.13 | 51.07 | 51.01 |
| S-GDNY | 1.34 | **16.78** | <u>83.59</u> | **50.94** | 29.61 | 58.96 | <u>48.93</u> | <u>71.55</u> | 51.85 | 51.97 |
| GDNY | 1.22 | 16.92 | **89.84** | <u>50.38</u> | 28.84 | <u>60.61</u> | 48.01 | 71.27 | 51.38 | 51.75 |
| SambaY-A | 1.11 | 18.12 | 58.59 | 49.85 | <u>30.29</u> | 59.60 | 48.41 | 71.33 | 54.06 | <u>52.26</u> |
| SambaY-AA | 1.25 | 17.03 | 46.88 | 49.93 | 28.50 | 59.05 | 48.69 | **72.25** | 53.91 | 52.06 |
| SambaY-MLP | 1.15 | 18.70 | 64.84 | 50.16 | **30.38** | **60.69** | 48.46 | 71.44 | <u>54.78</u> | **52.65** |

Table 5: Downstream evaluation on Phonebook 32K (PB-32k), language modeling and common-sense reasoning tasks in zero-shot for 1B-parameter models with a sliding window size of 128. We measure the training speed in MTPS (Million Tokens Per Second) with 64 A100-80GB GPUs. The average accuracy excludes PB-32K due to its relatively high variability, with a standard deviation of around 5%. Best results in bold, second best underlined.

#### Alternative architectures for self-decoder in SambaY?

As shown in Table 5, while SambaY performs well on the PB-32K benchmark, replacing its Mamba layers with Mamba-2 leads to a significant drop in accuracy. This may be attributed to Mamba-2’s coarse, scalar-valued forget gates, which can reduce the self-decoder’s capacity to encode fine-grained positional information. The weaker PB-32K performance of MambaY compared to SambaY underscores the importance of local retrieval ability provided by SWA; recency bias alone appears insufficient for the self-decoder to support the cross-decoder in completing complex retrieval tasks. While GDN-based models achieve impressive PB-32K accuracy due to their enhanced retrieval capabilities with delta update rules, interleaving GDN with short-range SWA notably accelerates training without significantly degrading performance on either short or long-context tasks.

#### Is GMU effective for other memories beyond SSMs?

We examine SambaY-A and SambaY-AA, which gate attention inner representations, and SambaY-MLP, which gates MLP intermediate representations. As shown in Table 5, these variants achieve respectable performance on downstream tasks, with SambaY-MLP even surpassing the original SambaY on average accuracy for short-context tasks. However, for the long-context task, PB-32K, we observe a clear hierarchy: SambaY \> SambaY-MLP \> SambaY-A \> SambaY-AA. This pattern indicates that GMUs remain effective with alternative memory sources, but their performance on retrieval tasks depends significantly on the memory source’s inherent characteristics. Gating attention/MLP representations performs worse than the original SambaY on Phonebook because they lack the recency bias that SSMs naturally provide, which is beneficial for encoding contiguous local information. SambaY-AA, which completely removes cross-attention, shows significant degradation, highlighting the importance of having a sufficient number of cross-attention layers for the successful retrievals from a large pool of multiple key-value pairs.

# 5 Conclusion

In this work, we introduce the Gated Memory Unit (GMU), a simple yet effective mechanism for efficient memory sharing across layers in sequence models. Replacing expansive cross attention layers with GMUs, we propose SambaY, a decoder-hybrid-decoder architecture with Samba as the self-decoder, which achieves significant improvements in both computation efficiency and long-context performance. Our extensive scaling experiments demonstrated that SambaY exhibits a lower irreducible loss compared to strong baselines when fitted with power laws against training FLOPs, indicating superior scaling properties with increasing computational resources. Our largest model, Phi4-mini-Flash-Reasoning, outperforms Phi4-mini-Reasoning on challenging reasoning benchmarks while delivering substantially higher decoding throughput on long-context generations. Given that our architecture still retains a full attention layer with linear decoding complexity, future work could explore dynamic sparse attention mechanisms to further improve efficiency on extremely long sequence generation, particularly in agentic application scenarios.

# Acknowledgement

We want to thank Yutao Sun, Li Dong, Songlin Yang and Yang Liu for helpful discussions and insights. We also want to thank Yi Zhu for an early version of the vLLM implementation of YOCO.

ALTdJ23

## References

[1] J. Ainslie, J. Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebr’on, and Sumit K. Sanghai. Gqa: Training generalized multi-query transformer models from multi-head checkpoints. , 2023.

[2] Ibrahim M Alabdulmohsin, Behnam Neyshabur, and Xiaohua Zhai. Revisiting neural scaling laws in language and vision. , 35:22300–22312, 2022.

[3] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, and Charles Sutton. Program synthesis with large language models. , 2021.

[4] Art of Problem Solving. Aime problems and solutions. <https://artofproblemsolving.com/wiki/index.php/AIME_Problems_and_Solutions>. Accessed: 2025-04-20.

[5] Johan Bjorck, Alon Benhaim, Vishrav Chaudhary, Furu Wei, and Xia Song. Scaling optimal LR across token horizons. In *The Thirteenth International Conference on Learning Representations*, 2025.

[6] Yasaman Bahri, Ethan Dyer, Jared Kaplan, Jaehoon Lee, and Utkarsh Sharma. Explaining neural scaling laws. , 121(27):e2311878121, 2024.

[7] Bespoke Labs. Bespoke-stratos-7b. <https://huggingface.co/bespokelabs/Bespoke-Stratos-7B>. Accessed: 2025-06-18.

[8] Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E. Hinton. Layer normalization. , 2016.

[9] William Brandon, Mayank Mishra, Aniruddha Nrusimha, Rameswar Panda, and Jonathan Ragan Kelly. Reducing transformer key-value cache size with cross-layer attention. , 2024.

[10] Iz Beltagy, Matthew E. Peters, and Arman Cohan. Longformer: The long-document transformer. , 2020.

[11] Maximilian Beck, Korbinian Pöppel, Phillip Lippe, Richard Kurle, Patrick M. Blies, Günter Klambauer, Sebastian Böck, and Sepp Hochreiter. xlstm 7b: A recurrent llm for fast and efficient inference. , 2025.

[12] Maximilian Beck, Korbinian Poppel, M. Spanring, Andreas Auer, Oleksandra Prudnikova, Michael K Kopp, G. Klambauer, Johannes Brandstetter, and Sepp Hochreiter. xlstm: Extended long short-term memory. , 2024.

[13] Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. reasoning about physical commonsense in natural language. In *The Thirty-Fourth AAAI Conference on Artificial Intelligence, AAAI 2020, The Thirty-Second Innovative Applications of Artificial Intelligence Conference, IAAI 2020, The Tenth AAAI Symposium on Educational Advances in Artificial Intelligence, EAAI 2020, New York, NY, USA, February 7-12, 2020*, pages 7432–7439. AAAI Press, 2020.

[14] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the ai2 reasoning challenge. , 2018.

[15] Mingda Chen, Zewei Chu, Sam Wiseman, and Kevin Gimpel. ummScreen: A dataset for abstractive screenplay summarization. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 8602–8615, Dublin, Ireland, May 2022. Association for Computational Linguistics.

[16] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. , 2021.

[17] DeepSeek-AI. Deepseek-v2: A strong, economical, and efficient mixture-of-experts language model. , 2024.

[18] DeepSeek-AI. Deepseek-v3 technical report. , 2024.

[19] DeepSeek-AI. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. , 2025.

[20] Tri Dao. Flashattention-2: Faster attention with better parallelism and work partitioning. , 2023.

[21] Xin Dong, Yonggan Fu, Shizhe Diao, Wonmin Byeon, Zijia Chen, A. Mahabaleshwarkar, Shih-Yang Liu, Matthijs Van Keirsbilck, Min-Hung Chen, Yoshi Suhara, Yingyan Celine Lin, Jan Kautz, and Pavlo Molchanov. Hymba: A hybrid-head architecture for small language models. , 2025.

[22] Tri Dao and Albert Gu. Transformers are ssms: Generalized models and efficient algorithms through structured state space duality. In *Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024*. OpenReview.net, 2024.

[23] Pradeep Dasigi, Kyle Lo, Iz Beltagy, Arman Cohan, Noah A. Smith, and Matt Gardner. A dataset of information-seeking questions and answers anchored in research papers. In *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, page 4599–4610, Online, June 2021. Association for Computational Linguistics.

[24] Soham De, Samuel L. Smith, Anushan Fernando, Aleksandar Botev, George Cristian-Muraru, Albert Gu, Ruba Haroun, Leonard Berrada, Yutian Chen, Srivatsan Srinivasan, Guillaume Desjardins, Arnaud Doucet, David Budden, Yee Whye Teh, Razvan Pascanu, Nando De Freitas, and Caglar Gulcehre. Griffin: Mixing gated linear recurrences with local attention for efficient language models. , 2024.

[25] Haojie Duanmu, Zhihang Yuan, Xiuhong Li, Jiangfei Duan, Xingcheng Zhang, and Dahua Lin. Skvq: Sliding-window key and value cache quantization for large language models. , 2024.

[26] Stefan Elfwing, E. Uchibe, and K. Doya. Sigmoid-weighted linear units for neural network function approximation in reinforcement learning. , 2017.

[27] Daniel Y Fu, Tri Dao, Khaled K Saab, Armin W Thomas, Atri Rudra, and Christopher Ré. Hungry hungry hippos: Towards language modeling with state space models. , 2022.

[28] Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. , 2023.

[29] Albert Gu, Ankit Gupta, Karan Goel, and Christopher Ré. On the parameterization and initialization of diagonal state space models. , 2022.

[30] Albert Gu, Karan Goel, and Christopher R’e. Efficiently modeling long sequences with structured state spaces. , 2021.

[31] Daniel Goldstein, Fares Obeid, Eric Alcaide, Guangyu Song, and Eugene Cheah. Goldfinch: High performance rwkv/transformer hybrid with linear pre-fill and extreme kv-cache compression. , 2024.

[32] Xiangming Gu, Tianyu Pang, Chao Du, Qian Liu, Fengzhuo Zhang, Cunxiao Du, Ye Wang, and Min Lin. When attention sink emerges in language models: An empirical view. In *The Thirteenth International Conference on Learning Representations*, 2025.

[33] Riccardo Grazzi, Julien Siems, Jörg K.H. Franke, Arber Zela, Frank Hutter, and Massimiliano Pontil. Unlocking state-tracking in linear RNNs through negative eigenvalues. In *The Thirteenth International Conference on Learning Representations*, 2025.

[34] Tianyu Gao, Alexander Wettig, Howard Yen, and Danqi Chen. How to train long-context language models (effectively). , 2024.

[35] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *9th International Conference on Learning Representations, ICLR 2021, Virtual Event, Austria, May 3-7, 2021*. OpenReview.net, 2021.

[36] Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes, and Yejin Choi. The curious case of neural text degeneration. , 2019.

[37] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. , 2021.

[38] Jordan Hoffmann, Sebastian Borgeaud, A. Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, K. Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals, and L. Sifre. Training compute-optimal large language models. , 2022.

[39] Weizhe Hua, Zihang Dai, Hanxiao Liu, and Quoc V. Le. Transformer quality in linear time. , 2022.

[40] Joel Hestness, Sharan Narang, Newsha Ardalani, Gregory Diamos, Heewoo Jun, Hassan Kianinejad, Md. Mostofa Ali Patwary, Yang Yang, and Yanqi Zhou. Deep learning scaling is predictable, empirically. , 2017.

[41] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, and Boris Ginsburg. Ruler: What’s the real context size of your long-context language models? , 2024.

[42] Shengding Hu, Yuge Tu, Xu Han, Chaoqun He, Ganqu Cui, Xiang Long, Zhi Zheng, Yewei Fang, Yuxiang Huang, Weilin Zhao, Xinrong Zhang, Zheng Leng Thai, Kaihuo Zhang, Chongyi Wang, Yuan Yao, Chenyang Zhao, Jie Zhou, Jie Cai, Zhongwu Zhai, Ning Ding, Chao Jia, Guoyang Zeng, Dahai Li, Zhiyuan Liu, and Maosong Sun. Minicpm: Unveiling the potential of small language models with scalable training strategies. , 2024.

[43] Connor Holmes, Masahiro Tanaka, Michael Wyatt, Ammar Ahmad Awan, Jeff Rasley, Samyam Rajbhandari, Reza Yazdani Aminabadi, Heyang Qin, Arash Bakhtiari, Lev Kurilenko, and Yuxiong He. Deepspeed-fastgen: High-throughput text generation for llms via mii and deepspeed-inference. , 2024.

[44] Samy Jelassi, David Brandfonbrener, S. Kakade, and Eran Malach. Repeat after me: Transformers are better than state space models at copying. , 2024.

[45] Nikita Kitaev, Łukasz Kaiser, and Anselm Levskaya. Reformer: The efficient transformer. , 2020.

[46] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Haotong Zhang, and I. Stoica. Efficient memory management for large language model serving with pagedattention. , 2023.

[47] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. , 2020.

[48] Yann A. LeCun, Léon Bottou, Genevieve B. Orr, and Klaus-Robert Müller. , pages 9–48. Springer Berlin Heidelberg, 2012.

[49] Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E. Gonzalez, and Ion Stoica. From crowdsourced data to high-quality benchmarks: Arena-hard and benchbuilder pipeline. , 2024.

[50] KENNETH LEVENBERG. A method for the solution of certain non-linear problems in least squares. , 2(2):164–168, 1944.

[51] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In *International Conference on Learning Representations*, 2018.

[52] Opher Lieber, Barak Lenz, Hofit Bata, Gal Cohen, Jhonathan Osin, Itay Dalmedigos, Erez Safahi, Shaked Meirom, Yonatan Belinkov, Shai Shalev-Shwartz, Omri Abend, Raz Alon, Tomer Asida, Amir Bergman, Roman Glozman, Michael Gokhman, Avashalom Manevich, Nir Ratner, Noam Rozen, Erez Shwartz, Mor Zusman, and Yoav Shoham. Jamba: A hybrid transformer-mamba language model. , 2024.

[53] Wonbeom Lee, Jungi Lee, Junghwan Seo, and Jaewoong Sim. : Efficient generative inference of large language models with dynamic KV cache management. In *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)*, pages 155–172, Santa Clara, CA, July 2024. USENIX Association.

[54] Houyi Li, Wenzhen Zheng, Jingcheng Hu, Qiufeng Wang, Hanshan Zhang, Zili Wang, Shijie Xuyang, Yuantao Fan, Shuigeng Zhou, Xiangyu Zhang, and Daxin Jiang. Predictable scale: Part i - optimal hyperparameter scaling law in large language model pretraining. , 2025.

[55] Microsoft, Abdelrahman Abouelenin, Atabak Ashfaq, Adam Atkinson, Hany Awadalla, Nguyen Bach, Jianmin Bao, Alon Benhaim, Martin Cai, Vishrav Chaudhary, Congcong Chen, Dong Chen, Dongdong Chen, Junkun Chen, Weizhu Chen, Yen-Chun Chen, Yi ling Chen, Qi Dai, Xiyang Dai, Ruchao Fan, Mei Gao, Min Gao, Amit Garg, Abhishek Goswami, Junheng Hao, Amr Hendy, Yuxuan Hu, Xin Jin, Mahmoud Khademi, Dongwoo Kim, Young Jin Kim, Gina Lee, Jinyu Li, Yunsheng Li, Chen Liang, Xihui Lin, Zeqi Lin, Mengchen Liu, Yang Liu, Gilsinia Lopez, Chong Luo, Piyush Madan, Vadim Mazalov, Arindam Mitra, Ali Mousavi, Anh Nguyen, Jing Pan, Daniel Perez-Becker, Jacob Platin, Thomas Portet, Kai Qiu, Bo Ren, Liliang Ren, Sambuddha Roy, Ning Shang, Yelong Shen, Saksham Singhal, Subhojit Som, Xia Song, Tetyana Sych, Praneetha Vaddamanu, Shuohang Wang, Yiming Wang, Zhenghao Wang, Haibin Wu, Haoran Xu, Weijian Xu, Yifan Yang, Ziyi Yang, Donghan Yu, Ishmam Zabir, Jianwen Zhang, Li Lyna Zhang, Yunan Zhang, and Xiren Zhou. Phi-4-mini technical report: Compact yet powerful multimodal language models via mixture-of-loras, 2025.

[56] Donald W. Marquardt. An algorithm for least-squares estimation of nonlinear parameters. , 11(2):431–441, 1963.

[57] MetaAI. Introducing meta llama 3: The most capable openly available llm to date, 2024. URL: <https://ai.meta.com/blog/meta-llama-3/>.

[58] Tsendsuren Munkhdalai, Manaal Faruqui, and Siddharth Gopal. Leave no context behind: Efficient infinite context transformers with infini-attention. , 101, 2024.

[59] MiniMax. Minimax-01: Scaling foundation models with lightning attention. , 2025.

[60] Sam McCandlish, Jared Kaplan, Dario Amodei, and OpenAI Dota Team. An empirical model of large-batch training. , 2018.

[61] Sadhika Malladi, Kaifeng Lyu, Abhishek Panigrahi, and Sanjeev Arora. On the SDEs and scaling rules for adaptive gradient algorithms. In Alice H. Oh, Alekh Agarwal, Danielle Belgrave, and Kyunghyun Cho, editors, *Advances in Neural Information Processing Systems*, 2022.

[62] William Merrill, Jackson Petty, and Ashish Sabharwal. The illusion of state in state-space models. , 2024.

[63] Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer sentinel mixture models. , 2016.

[64] Xuezhe Ma, Xiaomeng Yang, Wenhan Xiong, Beidi Chen, Lili Yu, Hao Zhang, Jonathan May, Luke Zettlemoyer, Omer Levy, and Chunting Zhou. Megalodon: Efficient llm pretraining and inference with unlimited context length. , 37:71831–71854, 2024.

[65] Xuezhe Ma, Chunting Zhou, Xiang Kong, Junxian He, Liangke Gui, Graham Neubig, Jonathan May, and Luke Zettlemoyer. Mega: Moving average equipped gated attention. , 2022.

[66] Open Thoughts. Openthinker-7b. <https://huggingface.co/open-thoughts/OpenThinker-7B>. Accessed: 2025-06-18.

[67] OpenAI. Openai o1 system card. , 2024.

[68] Bo Peng, Eric Alcaide, Quentin G. Anthony, Alon Albalak, Samuel Arcadinho, Stella Biderman, Huanqi Cao, Xin Cheng, Michael Chung, Matteo Grella, G. Kranthikiran, Xuming He, Haowen Hou, Przemyslaw Kazienko, Jan Kocoń, Jiaming Kong, Bartlomiej Koptyra, Hayden Lau, Krishna Sri Ipsit Mantri, Ferdinand Mom, Atsushi Saito, Xiangru Tang, Bolun Wang, J. S. Wind, Stansilaw Wozniak, Ruichong Zhang, Zhenyuan Zhang, Qihang Zhao, P. Zhou, Jian Zhu, and Rui Zhu. Rwkv: Reinventing rnns for the transformer era. , 2023.

[69] Jonathan Pilault, Mahan Fathi, Orhan Firat, Chris Pal, Pierre-Luc Bacon, and Ross Goroshin. Block-state transformers. , 36:7311–7329, 2023.

[70] Denis Paperno, Germán Kruszewski, Angeliki Lazaridou, Q. N. Pham, R. Bernardi, Sandro Pezzelle, Marco Baroni, Gemma Boleda, and R. Fernández. The lambada dataset: Word prediction requiring a broad discourse context. , 2016.

[71] Zhen Qin, Xiaodong Han, Weixuan Sun, Dongxu Li, Lingpeng Kong, Nick Barnes, and Yiran Zhong. The devil in linear transformer. , 2022.

[72] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. Gpqa: A graduate-level google-proof q&a benchmark. , 2023.

[73] Liliang Ren, Yang Liu, Yadong Lu, Yelong Shen, Chen Liang, and Weizhu Chen. Samba: Simple hybrid state space models for efficient unlimited context language modeling. In *The Thirteenth International Conference on Learning Representations*, 2025.

[74] Liliang Ren, Yang Liu, Shuohang Wang, Yichong Xu, Chenguang Zhu, and ChengXiang Zhai. Sparse modular activation for efficient sequence modeling. , 2023.

[75] Alec Radford, Jeff Wu, Rewon Child, David Luan, Dario Amodei, and Ilya Sutskever. Language models are unsupervised multitask learners. , 2019.

[76] Daria Soboleva, Faisal Al-Khateeb, Robert Myers, Jacob R Steeves, Joel Hestness, and Nolan Dey. Slimpajama: A 627b token cleaned and deduplicated version of redpajama, 2023. URL: <https://www.cerebras.net/blog/slimpajama-a-627b-token-cleaned-and-deduplicated-version-of-redpajama>.

[77] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. Winogrande: An adversarial winograd schema challenge at scale. , 64(9):99–106, 2021.

[78] Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, and Furu Wei. Retentive network: A successor to transformer for large language models. , 2023.

[79] Yutao Sun, Li Dong, Yi Zhu, Shaohan Huang, Wenhui Wang, Shuming Ma, Quanlu Zhang, Jianyong Wang, and Furu Wei. You only cache once: Decoder-decoder architectures for language models. , 2024.

[80] Noam Shazeer. Fast transformer decoding: One write-head is all you need. , 2019.

[81] Noam Shazeer. Glu variants improve transformer. , 2020.

[82] Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. , 2021.

[83] Xian Shuai, Yiding Wang, Yimeng Wu, Xin Jiang, and Xiaozhe Ren. Scaling law for language models training considering batch size. , 2024.

[84] Keyu Tian, Yi Jiang, Zehuan Yuan, Bingyue Peng, and Liwei Wang. Visual autoregressive modeling: Scalable image generation via next-scale prediction. , 2024.

[85] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, Dan Bikel, Lukas Blecher, Cristian Canton Ferrer, Moya Chen, Guillem Cucurull, David Esiobu, Jude Fernandes, Jeremy Fu, Wenyin Fu, Brian Fuller, Cynthia Gao, Vedanuj Goswami, Naman Goyal, Anthony Hartshorn, Saghar Hosseini, Rui Hou, Hakan Inan, Marcin Kardas, Viktor Kerkez, Madian Khabsa, Isabel Kloumann, Artem Korenev, Punit Singh Koura, Marie-Anne Lachaux, Thibaut Lavril, Jenya Lee, Diana Liskovich, Yinghai Lu, Yuning Mao, Xavier Martinet, Todor Mihaylov, Pushkar Mishra, Igor Molybog, Yixin Nie, Andrew Poulton, Jeremy Reizenstein, Rashi Rungta, Kalyan Saladi, Alan Schelten, Ruan Silva, Eric Michael Smith, Ranjan Subramanian, Xiaoqing Ellen Tan, Binh Tang, Ross Taylor, Adina Williams, Jian Xiang Kuan, Puxin Xu, Zheng Yan, Iliyan Zarov, Yuchen Zhang, Angela Fan, Melanie Kambadur, Sharan Narang, Aurelien Rodriguez, Robert Stojnic, Sergey Edunov, and Thomas Scialom. Llama 2: Open foundation and fine-tuned chat models. , 2023.

[86] Ashish Vaswani, Noam M. Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. , 2017.

[87] Xi Wang and Laurence Aitchison. How to set adamw’s weight decay as you scale model and dataset size. , 2024.

[88] Roger Waleffe, Wonmin Byeon, Duncan Riach, Brandon Norick, Vijay Korthikanti, Tri Dao, Albert Gu, Ali Hatamizadeh, Sudhakar Singh, Deepak Narayanan, Garvit Kulshreshtha, Vartika Singh, Jared Casper, Jan Kautz, Mohammad Shoeybi, and Bryan Catanzaro. An empirical study of mamba-based language models. , 2024.

[89] Kaiyue Wen, Xingyu Dang, and Kaifeng Lyu. Rnns are not transformers (yet): The key bottleneck on in-context retrieval. , 2024.

[90] Mitchell Wortsman, Peter J Liu, Lechao Xiao, Katie E Everett, Alexander A Alemi, Ben Adlam, John D Co-Reyes, Izzeddin Gur, Abhishek Kumar, Roman Novak, Jeffrey Pennington, Jascha Sohl-Dickstein, Kelvin Xu, Jaehoon Lee, Justin Gilmer, and Simon Kornblith. Small-scale proxies for large-scale transformer training instabilities. In *The Twelfth International Conference on Learning Representations*, 2024.

[91] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. , 2024.

[92] Yuhuai Wu, Markus N. Rabe, DeLesley S. Hutchins, and Christian Szegedy. Memorizing transformers. , 2022.

[93] Haoyi Wu and Kewei Tu. Layer-condensed kv cache for efficient inference of large language models. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 11175–11188, 2024.

[94] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, E. Chi, F. Xia, Quoc Le, and Denny Zhou. Chain-of-thought prompting elicits reasoning in large language models. , 2022.

[95] Jialong Wu, Zhenglin Wang, Linhai Zhang, Yilong Lai, Yulan He, and Deyu Zhou. Scope: Optimizing key-value cache compression in long-context generation. , 2024.

[96] Mingyu Xu, Xin Men, Bingning Wang, Qingyu Zhang, Hongyu Lin, Xianpei Han, and Weipeng Chen. Base of rope bounds context length. In Amir Globersons, Lester Mackey, Danielle Belgrave, Angela Fan, Ulrich Paquet, Jakub M. Tomczak, and Cheng Zhang, editors, *Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024*, 2024.

[97] Haoran Xu, Baolin Peng, Hany Awadalla, Dongdong Chen, Yen-Chun Chen, Mei Gao, Young Jin Kim, Yunsheng Li, Liliang Ren, Yelong Shen, Shuohang Wang, Weijian Xu, Jianfeng Gao, and Weizhu Chen. Phi-4-mini-reasoning: Exploring the limits of small reasoning language models in math. , 2025.

[98] Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing, Huishuai Zhang, Yanyan Lan, Liwei Wang, and Tie-Yan Liu. On layer normalization in the transformer architecture. In *Proceedings of the 37th International Conference on Machine Learning, ICML 2020, 13-18 July 2020, Virtual Event*, volume 119 of *Proceedings of Machine Learning Research*, pages 10524–10533. PMLR, 2020.

[99] Yu Yan, Jiusheng Chen, Weizhen Qi, Nikhil Bhendawade, Yeyun Gong, Nan Duan, and Ruofei Zhang. El-attention: Memory efficient lossless attention for generation. In *International Conference on Machine Learning*, pages 11648–11658. PMLR, 2021.

[100] Tianzhu Ye, Li Dong, Yuqing Xia, Yutao Sun, Yi Zhu, Gao Huang, and Furu Wei. Differential transformer. , 2024.

[101] Greg Yang, Edward J. Hu, Igor Babuschkin, Szymon Sidor, Xiaodong Liu, David Farhi, Nick Ryder, Jakub Pachocki, Weizhu Chen, and Jianfeng Gao. Tensor programs v: Tuning large neural networks via zero-shot hyperparameter transfer. , 2022.

[102] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving mamba2 with delta rule. In *The Thirteenth International Conference on Learning Representations*, 2025.

[103] Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. Gated linear attention transformers with hardware-efficient training. , 2023.

[104] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing linear transformers with the delta rule over sequence length. , 2024.

[105] Greg Yang, Dingli Yu, Chen Zhu, and Soufiane Hayou. Tensor programs vi: Feature learning in infinite-depth neural networks. , 2023.

[106] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. Hellaswag: Can a machine really finish your sentence? , 2019.

[107] Simiao Zuo, Xiaodong Liu, Jian Jiao, Denis Charles, Eren Manavoglu, Tuo Zhao, and Jianfeng Gao. Efficient long sequence modeling via state space augmented transformer. , 2022.

[108] Biao Zhang and Rico Sennrich. Root mean square layer normalization. , 2019.

[109] Terry Yue Zhuo, Minh Chien Vu, Jenny Chim, Han Hu, Wenhao Yu, Ratnadira Widyasari, Imam Nur Bani Yusuf, Haolan Zhan, Junda He, Indraneil Paul, Simon Brunner, Chen Gong, James Hoang, Armel Randy Zebaze, Xiaoheng Hong, Wen-Ding Li, Jean Kaddour, Ming Xu, Zhihan Zhang, Prateek Yadav, and et al. Bigcodebench: Benchmarking code generation with diverse function calls and complex instructions. In *The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025*. OpenReview.net, 2025.

# NeurIPS Paper Checklist

1.  **Claims**

2.  Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

3.  Answer:

4.  Justification: We explain method and summarize the contribution in introduction.

5.  Guidelines:

    - The answer NA means that the abstract and introduction do not include the claims made in the paper.

    - The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A No or NA answer to this question will not be perceived well by the reviewers.

    - The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

    - It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

6.  **Limitations**

7.  Question: Does the paper discuss the limitations of the work performed by the authors?

8.  Answer:

9.  Justification: The limitation is included in conclusion section.

10. Guidelines:

    - The answer NA means that the paper has no limitation while the answer No means that the paper has limitations, but those are not discussed in the paper.

    - The authors are encouraged to create a separate "Limitations" section in their paper.

    - The paper should point out any strong assumptions and how robust the results are to violations of these assumptions (e.g., independence assumptions, noiseless settings, model well-specification, asymptotic approximations only holding locally). The authors should reflect on how these assumptions might be violated in practice and what the implications would be.

    - The authors should reflect on the scope of the claims made, e.g., if the approach was only tested on a few datasets or with a few runs. In general, empirical results often depend on implicit assumptions, which should be articulated.

    - The authors should reflect on the factors that influence the performance of the approach. For example, a facial recognition algorithm may perform poorly when image resolution is low or images are taken in low lighting. Or a speech-to-text system might not be used reliably to provide closed captions for online lectures because it fails to handle technical jargon.

    - The authors should discuss the computational efficiency of the proposed algorithms and how they scale with dataset size.

    - If applicable, the authors should discuss possible limitations of their approach to address problems of privacy and fairness.

    - While the authors might fear that complete honesty about limitations might be used by reviewers as grounds for rejection, a worse outcome might be that reviewers discover limitations that aren’t acknowledged in the paper. The authors should use their best judgment and recognize that individual actions in favor of transparency play an important role in developing norms that preserve the integrity of the community. Reviewers will be specifically instructed to not penalize honesty concerning limitations.

11. **Theory Assumptions and Proofs**

12. Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

13. Answer:

14. Justification: Our paper does not include theoretical results.

15. Guidelines:

    - The answer NA means that the paper does not include theoretical results.

    - All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.

    - All assumptions should be clearly stated or referenced in the statement of any theorems.

    - The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

    - Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

    - Theorems and Lemmas that the proof relies upon should be properly referenced.

16. **Experimental Result Reproducibility**

17. Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

18. Answer:

19. Justification: This paper discloses the information needed to reproduce the main experimental results.

20. Guidelines:

    - The answer NA means that the paper does not include experiments.

    - If the paper includes experiments, a No answer to this question will not be perceived well by the reviewers: Making the paper reproducible is important, regardless of whether the code and data are provided or not.

    - If the contribution is a dataset and/or model, the authors should describe the steps taken to make their results reproducible or verifiable.

    - Depending on the contribution, reproducibility can be accomplished in various ways. For example, if the contribution is a novel architecture, describing the architecture fully might suffice, or if the contribution is a specific model and empirical evaluation, it may be necessary to either make it possible for others to replicate the model with the same dataset, or provide access to the model. In general. releasing code and data is often one good way to accomplish this, but reproducibility can also be provided via detailed instructions for how to replicate the results, access to a hosted model (e.g., in the case of a large language model), releasing of a model checkpoint, or other means that are appropriate to the research performed.

    - While NeurIPS does not require releasing code, the conference does require all submissions to provide some reasonable avenue for reproducibility, which may depend on the nature of the contribution. For example

      1.  If the contribution is primarily a new algorithm, the paper should make it clear how to reproduce that algorithm.

      2.  If the contribution is primarily a new model architecture, the paper should describe the architecture clearly and fully.

      3.  If the contribution is a new model (e.g., a large language model), then there should either be a way to access this model for reproducing the results or a way to reproduce the model (e.g., with an open-source dataset or instructions for how to construct the dataset).

      4.  We recognize that reproducibility may be tricky in some cases, in which case authors are welcome to describe the particular way they provide for reproducibility. In the case of closed-source models, it may be that access to the model is limited in some way (e.g., to registered users), but it should be possible for other researchers to have some path to reproducing or verifying the results.

21. **Open access to data and code**

22. Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

23. Answer:

24. Justification: The datasets we used are partially open-source, and we will provide our code in the footnote of page one.

25. Guidelines:

    - The answer NA means that paper does not include experiments requiring code.

    - Please see the NeurIPS code and data submission guidelines (<https://nips.cc/public/guides/CodeSubmissionPolicy>) for more details.

    - While we encourage the release of code and data, we understand that this might not be possible, so “No” is an acceptable answer. Papers cannot be rejected simply for not including code, unless this is central to the contribution (e.g., for a new open-source benchmark).

    - The instructions should contain the exact command and environment needed to run to reproduce the results. See the NeurIPS code and data submission guidelines (<https://nips.cc/public/guides/CodeSubmissionPolicy>) for more details.

    - The authors should provide instructions on data access and preparation, including how to access the raw data, preprocessed data, intermediate data, and generated data, etc.

    - The authors should provide scripts to reproduce all experimental results for the new proposed method and baselines. If only a subset of experiments are reproducible, they should state which ones are omitted from the script and why.

    - At submission time, to preserve anonymity, the authors should release anonymized versions (if applicable).

    - Providing as much information as possible in supplemental material (appended to the paper) is recommended, but including URLs to data and code is permitted.

26. **Experimental Setting/Details**

27. Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer, etc.) necessary to understand the results?

28. Answer:

29. Justification:We have specified all the training and test details necessary to understand the results

30. Guidelines:

    - The answer NA means that the paper does not include experiments.

    - The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

    - The full details can be provided either with the code, in appendix, or as supplemental material.

31. **Experiment Statistical Significance**

32. Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

33. Answer:

34. Justification: We report average results of multiple runs in our experimental section with error bars.

35. Guidelines:

    - The answer NA means that the paper does not include experiments.

    - The authors should answer "Yes" if the results are accompanied by error bars, confidence intervals, or statistical significance tests, at least for the experiments that support the main claims of the paper.

    - The factors of variability that the error bars are capturing should be clearly stated (for example, train/test split, initialization, random drawing of some parameter, or overall run with given experimental conditions).

    - The method for calculating the error bars should be explained (closed form formula, call to a library function, bootstrap, etc.)

    - The assumptions made should be given (e.g., Normally distributed errors).

    - It should be clear whether the error bar is the standard deviation or the standard error of the mean.

    - It is OK to report 1-sigma error bars, but one should state it. The authors should preferably report a 2-sigma error bar than state that they have a 96% CI, if the hypothesis of Normality of errors is not verified.

    - For asymmetric distributions, the authors should be careful not to show in tables or figures symmetric error bars that would yield results that are out of range (e.g. negative error rates).

    - If error bars are reported in tables or plots, The authors should explain in the text how they were calculated and reference the corresponding figures or tables in the text.

36. **Experiments Compute Resources**

37. Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments?

38. Answer:

39. Justification: We explain the computation resources in experiment section.

40. Guidelines:

    - The answer NA means that the paper does not include experiments.

    - The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

    - The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

    - The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

41. **Code Of Ethics**

42. Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics <https://neurips.cc/public/EthicsGuidelines>?

43. Answer:

44. Justification: Research is conducted in the paper conform with NeurIPS Code of Ethics.

45. Guidelines:

    - The answer NA means that the authors have not reviewed the NeurIPS Code of Ethics.

    - If the authors answer No, they should explain the special circumstances that require a deviation from the Code of Ethics.

    - The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

46. **Broader Impacts**

47. Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

48. Answer:

49. Justification: Our paper is not highly related to societal impacts.

50. Guidelines:

    - The answer NA means that there is no societal impact of the work performed.

    - If the authors answer NA or No, they should explain why their work has no societal impact or why the paper does not address societal impact.

    - Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

    - The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

    - The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

    - If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

51. **Safeguards**

52. Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pretrained language models, image generators, or scraped datasets)?

53. Answer:

54. Justification: Our paper poses no such risks. Our work does not release a new model.

55. Guidelines:

    - The answer NA means that the paper poses no such risks.

    - Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

    - Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

    - We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

56. **Licenses for existing assets**

57. Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

58. Answer:

59. Justification: CC-BY 4.0, and we referenced the works that we used to implement our code.

60. Guidelines:

    - The answer NA means that the paper does not use existing assets.

    - The authors should cite the original paper that produced the code package or dataset.

    - The authors should state which version of the asset is used and, if possible, include a URL.

    - The name of the license (e.g., CC-BY 4.0) should be included for each asset.

    - For scraped data from a particular source (e.g., website), the copyright and terms of service of that source should be provided.

    - If assets are released, the license, copyright information, and terms of use in the package should be provided. For popular datasets, <a href="paperswithcode.com/datasets" class="uri">paperswithcode.com/datasets</a> has curated licenses for some datasets. Their licensing guide can help determine the license of a dataset.

    - For existing datasets that are re-packaged, both the original license and the license of the derived asset (if it has changed) should be provided.

    - If this information is not available online, the authors are encouraged to reach out to the asset’s creators.

61. **New assets**

62. Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

63. Answer:

64. Justification: We will provide our code in the footnote of page one.

65. Guidelines:

    - The answer NA means that the paper does not release new assets.

    - Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

    - The paper should discuss whether and how consent was obtained from people whose asset is used.

    - At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

66. **Crowdsourcing and Research with Human Subjects**

67. Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

68. Answer:

69. Justification: This paper does not involve crowdsourcing nor research with human subjects.

70. Guidelines:

    - The answer NA means that the paper does not involve crowdsourcing nor research with human subjects.

    - Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

    - According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

71. **Institutional Review Board (IRB) Approvals or Equivalent for Research with Human Subjects**

72. Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

73. Answer:

74. Justification: This paper does not involve crowdsourcing nor research with human subjects.

75. Guidelines:

    - The answer NA means that the paper does not involve crowdsourcing nor research with human subjects.

    - Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

    - We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

    - For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

76. **Declaration of LLM usage**

77. Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigorousness, or originality of the research, declaration is not required.

78. Answer: .

79. Justification: LLM is used only for writing, editing, or formatting purposes.

80. Guidelines:

    - The answer NA means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

    - Please refer to our LLM policy (<https://neurips.cc/Conferences/2025/LLM>) for what should or should not be described.

# A Background

YOCO (You Only Cache Once) \[79\] is an inference-efficient decoder–decoder architecture with linear pre-filling complexity. It comprises a self-decoder, formed by the first half of the layers, which employ token mixers with linear computational complexity and include a final full-attention layer that generates Key-Value (KV) caches during pre-filling. And the second half of the layers forms the cross-decoder, which are cross-attention layers that attend to the KV caches produced by the self-decoder’s last full attention layer. Specifically, for an input sequence of hidden states $X_{mem} \in \mathbb{R}^{n \times d_m}$ of the final full-attention layer in the self-decoder, it pre-computes and caches a sequence of KV pairs during pre-filling: $$K_{c} = X_{mem}W_K, \quad V_{c} = X_{mem}W_V,$$ where $K_c, V_c \in \mathbb{R}^{n \times d_{kv}}$ are the cached matrices and $W_K, W_V$ are weight matrices. Subsequently, at the decoding stage, every cross-attention layer $l$ in the cross-decoder reuses this single set of KV cache. Given the input hidden state $X_{cross}^{(l-1)}$ to that layer, the cross-attention output is calculated by generating a new query, $Q_{cross}^{(l)}$, and attending to the shared cache: $$Q_{cross}^{(l)} = X_{cross}^{(l-1)}W_Q^{(l)},$$ $$H^{(l)} = \text{softmax}\left(\frac{Q_{cross}^{(l)} K_c^T}{\sqrt{d_{kv}}}\right) V_c.$$ During pre-filling, this approach (1) entirely avoids the computation of full attention and (2) requires inference through only the first half of the layers, substantially reducing the computational cost of processing user prompts for both short and long contexts. Our SambaY architecture further improves its efficiency by modifying the cross-decoder: we replace half of its memory I/O-expensive cross-attention layers with lightweight Gated Memory Units (GMUs), thereby enhancing decoding efficiency during response generation.

# B Additional Theoretical Analysis

#### Normalization placement in linear attention.

In linear attention architectures \[71, 78, 103\], including Gated DeltaNet (GDN) \[102\], a normalization operator is applied immediately after token mixing to stabilize training at layer $l'$: $$M^{(l')} = \mathrm{Norm} \bigl(A^{(l')}V^{(l')}\bigr), \qquad  
\mathbf{y}^{(l')} =
\bigl(M^{(l')} \odot G^{(l')} \bigr) W_2^{(l')}, \qquad  G^{(l')} = \sigma (W_1^{(l')}X^{(l')}),$$ where $\mathrm{Norm}$ is typically RMSNorm \[108\] and $X^{(l')}$ is the layer input and $Y^{(l')}$ is the layer output. Placing $\mathrm{Norm}$ *before* the output gating, however, breaks the associativity between the gating matrix $G^{(l')}$ and the token-mixing operator $A^{(l')}$, so the Gated Memory Unit (GMU) can no longer directly re-weight the token mixing based on the current layer input with $X^{(l)}$. To resolve this issue, we propose to postpone the $\mathrm{Norm}$ *after* output gating for GDN (denoted as GDN-A), following the design of Mamba-2 \[22\]. Concretely, for layer $l'$ we instead compute $$M^{(l')} = A^{(l')}V^{(l')},\qquad
Y^{(l')}  =
\mathrm{Norm} \bigl(M^{(l')} \odot G^{(l')}\bigr)\, W_2^{(l')} ,$$ and employ the normalized GMU (nGMU) at layer $l> l'$ in the cross-decoder to maintain training stability while allowing the gate to modulate $A^{(l')}$ directly, *i.e.* $$Y^{(l)}  =
\mathrm{Norm} \bigl(M^{(l')} \odot G^{(l)}\bigr)\, W_2^{(l)}.$$

This simple reordering preserves associative re-weighting and, as demonstrated empirically in Section H, substantially improves the long context performance when compared to the original normalization before gating design in GDN.

# C Additional Aspect Ratio Calculations

When solving for the aspect ratio through iso-parametric equations, we rounded it up to an even integer to guarantee the activation of Tensor Cores[^3]. Based on the Samba+YOCO architecture, we can derive the iso-parametric equation through calculating the number of non-embedding parameters as follows, $$N_{\text{attn}}(d) = 2.5d w \cdot w_{\text{attn}}/4  +2d w \cdot w_{\text{attn}}/2, \quad N_{\text{mamba}}(d) = 6 d w^2/4 ,$$ $$N(d) = N_{\text{attn}}(d)+  N_{\text{mamba}}(d) + N_{\text{mlp}}(d) = 208 \alpha d^3+13.5\alpha^2 d^3 = 237568d^3. \\
$$ Solving for $\alpha$, we get $\alpha_2 \approx 126$. For the SambaY+DA architecture, the aspect ratio is not changed because the number of extra parameters introduced by DA is negligible. For MambaY, we have $$N_{\text{attn}}(d) = 2dw \cdot w_{\text{attn}}/4, \quad N_{\text{mamba}}(d) = 6 d w^2/2, \quad N_{\text{gmu}}(d) = 4 d w^2/ 4,$$ $$N(d) = N_{\text{attn}}(d)+  N_{\text{mamba}}(d) + N_{\text{mlp}}(d) + N_{\text{gmu}}(d) = 64 \alpha d^3+16\alpha^2 d^3 = 237568d^3. \\
$$ Solving for $\alpha$, we get $\alpha_3 \approx 120$. For SambaY-MLP, we have $$N_{\text{attn}}(d) = 2.5d w \cdot w_{\text{attn}}/4 +2d w \cdot w_{\text{attn}}/4, \quad N_{\text{mamba}}(d) = 6 d w^2/4, \quad N_{\text{gmu}}(d) = 8 d w^2/ 4,$$ $$N(d) = N_{\text{attn}}(d)+  N_{\text{mamba}}(d) + N_{\text{mlp}}(d) + N_{\text{gmu}}(d) = 144 \alpha d^3+15.5\alpha^2 d^3 = 237568d^3. \\
$$ Solving for $\alpha$, we get $\alpha_4 \approx 120$. For SambaY-Attn, we have $$N_{\text{attn}}(d) = 2.5d w \cdot w_{\text{attn}}/4 +2d w \cdot w_{\text{attn}}/4, \quad N_{\text{mamba}}(d) = 6 d w^2/4, \quad N_{\text{gmu}}(d) = 2d w \cdot w_{\text{attn}}/4,$$ $$N(d) = N_{\text{attn}}(d)+  N_{\text{mamba}}(d) + N_{\text{mlp}}(d) + N_{\text{gmu}}(d) = 208 \alpha d^3+ 13.5\alpha^2 d^3 = 237568d^3. \\
$$ Solving for $\alpha$, we get $\alpha_5 \approx 126$, which is the same as Samba+YOCO. For SambaY-Attn-All, we similarly have $$N_{\text{attn}}(d) = 2.5d w \cdot w_{\text{attn}}/4, \quad N_{\text{mamba}}(d) = 6 d w^2/4, \quad N_{\text{gmu}}(d) = 2d w \cdot w_{\text{attn}}/2,$$ $$N(d) = N_{\text{attn}}(d)+  N_{\text{mamba}}(d) + N_{\text{mlp}}(d) + N_{\text{gmu}}(d) = 208 \alpha d^3+ 13.5\alpha^2 d^3 = 237568d^3. \\
$$ Solving for $\alpha$, we get $\alpha_6 \approx 126$. For the GDNY architecture, we use a fixed head dimension of 256 and SwiGLU output gating with the Gated DeltaNet layers. The query-key projections with a 0.75 expansion ratio are used, while the value, gating, and output projections are using a 1.5 expansion ratio with respect to the model width. We also allow negative eigenvalues for improved expressiveness of the transition matrices \[33\]. Specifically, we have $$N_{\text{attn}}(d) = 2dw \cdot w_{\text{attn}}/4, \quad N_{\text{GDN}}(d) = 6 d w^2/2, \quad N_{\text{gmu}}(d) = 3 d w^2/ 4,$$ $$N(d) = N_{\text{attn}}(d)+  N_{\text{GDN}}(d) + N_{\text{mlp}}(d) + N_{\text{gmu}}(d) = 64 \alpha d^3+15.75\alpha^2 d^3 = 237568d^3. \\
$$ Solving for $\alpha$, we get $\alpha_7 \approx 120$. As in SambaY, we can similarly solve for S-GDNY to get $\alpha_8 \approx 126$ and for SWA+YOCO to get $\alpha_9 \approx 130$.

| **Parameter** | **Scheme** | **LR mult.** | **Initialization** | **Res. mult.** | **Weight mult.** | **WD** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Embedding | SP | $\propto1$ | $\mathcal N(0,\sigma^{2} )$ | — | $\propto 1$ | $\propto 1$ |
|  | $\mu$P | $\propto1$ | $\mathcal N(0,\sigma^{2} )$ | — | $\propto 1$ | $\propto 1$ |
|  | $\mu$P++ | $\propto1$ | $\mathcal N(0,\sigma^{2} )$ | — | $\propto 1$ | 0 |
| Unembedding | SP | $\propto 1$ | 0 or tied | — | $\propto 1$ | $\propto 1$ |
|  | $\mu$P | $\propto 1$ | 0 or tied | — | $\propto 1/w$ | $\propto 1$ |
|  | $\mu$P++ | $\propto1$ | 0 or tied | — | $\propto 1/w$ | 0 |
| Hidden Weights | SP | $\propto 1$ | $\mathcal N(0,\tau^{2} )$ | $1$ | $\propto 1$ | $\propto 1$ |
|  | $\mu$P | $\propto1/w$ | $\mathcal U(\frac{-\beta}{\sqrt{\text{fan\_in}}},\frac{\beta}{\sqrt{\text{fan\_in}}})$ | $1$ | $\propto 1$ | $\propto 1$ |
|  | $\mu$P++ | $\propto1/w$ | $\mathcal U(\frac{-\beta}{\sqrt{\text{fan\_in}}},\frac{\beta}{\sqrt{\text{fan\_in}}})$ | $1/\!\sqrt{2d}$ | $\propto 1$ | $\propto 1$ |

Table 6: Key differences between $\mu$P, $\mu$P++ and Standard Parameterization (SP). *LR mult.* denotes the per-parameter multiplier applied on top of the global learning-rate ($\eta$), *Res. mult.* is the multiplier applied to the output of residual branches and *WD* denotes the weight decay. For $\mu$P++, $\eta \propto 1/\sqrt{d}$ and zero weight decay is also applied to other scalar or vector-like parameters such as RMSNorm weights. In this work, $\sigma = 10^{-4}$ for untied embedding and $\sigma = 0.02$ for tied embedding, and in both cases $\tau =0.02$ and $\beta = 1$. “fan_in” means the input dimension of weight matrices.

# D Implementation Details

#### Details on scaling comparisons.

Except for the learning rate, we fix other hyper-parameters of the AdamW optimizer with $\beta_1 = 0.9, \beta_2 = 0.95, \epsilon = 10^{-8}$ and a weight decay of 0.1. A learning rate schedule is applied with 1B warm-up tokens linearly increasing to the peak learning rate $\eta$, followed by a linear decay to zero. We use LeCun uniform initialization (*i.e.* PyTorch default initialization) \[48\] for the weight matrices following \[28\] and \[73\], and tie the input and output embedding matrices which are initialized from the normal distribution $\mathcal{N}(0,0.02^2)$. The attention logits scaler is set to $1/\sqrt{d_{kv}}$, where $d_{kv}$ is the head dimension. We summarize the key differences between $\mu$P, $\mu$P++ and Standard Parameterization (SP) in Table 6, with additional details as follows. For $\mu$P++, we scale the output logits and the learning rate of matrix-like parameters proportional to $1/w$. The output of each layer is divided by $\sqrt{2d}$ following Depth-$\mu$P.

For SP, we don’t apply any $\mu$P++ scaling laws, and since LeCun initialization already scales its initialization variance with respect to $1/d_{in}$ as the same as proposed in $\mu$P, where $d_{in}$ is the fan-in dimension of the weight matrix, we instead use normal initialization with a standard deviation of 0.02 for weight matrices to rule out this confounding effect. We divide the initialization standard deviation of the output projection of each layer by $\sqrt{2d}$, following \[75, 28, 73\]. The detailed architecture and optimization setups for each of the scales are shown in Table 7. Following \[28, 104, 73, 102\], our downstream evaluations are conducted on the following benchmarks: Wikitext \[63\], LAMBADA (LMB) \[70\], Arc-Easy/Challenge (ARC-e/ARC-c) \[14\], HellaSwag (Hella.) \[106\], WinoGrande (Wino.) \[77\] and PIQA \[13\], where we measure character normalized accuracy (acc_n) for Arc-Challenge and HellaSwag.

#### More details on architecture and large-scale pre-training.

We provide a comprehensive summary of the architectures explored in this work, along with the large-scale pre-training setup, in Table 7. In our architectures, Differential Attention uses a depth-dependent initialization factor, $\lambda_{\text{init}} = 0.8 - 0.6 \exp(-0.3 \times l )$, where $l$ is the depth index. For each attention head, it employs two sets of learnable parameters, $(\lambda_{q1}, \lambda_{k1})$ and $(\lambda_{q2}, \lambda_{k2})$, each of dimension equal to the head dimension and initialized with a normal distribution of zero mean and 0.1 standard deviation. RMSNorm \[108\] with learnable element-wise affine parameters is adopted for attention output normalization. For each of the intermediate layers, LayerNorm \[8\] is used with Pre-LN \[98\] for Phi4-mini-Flash architecture.

Figure 6: Adopted tricks for mitigating the large-scale pre-training instability of Phi4-mini-Flash.

#### Mitigation of instability in large scale pre-training.

During the pre-training stage of Phi4-mini-Flash, we meet severe loss divergence, which is mitigated with the following two tricks: (1) we up-cast the weight and the input to FP32 during chunk-wise matrix multiplication for our fused linear cross-entropy loss kernel which is modified from the Liger-Kernel[^4]. As shown in Figure 6a, with the FP32 up-casting, the gradient norm during the training process can be stabilized to closely track the naive no-fusion baseline, compared to the normal BF16 matrix multiplications with up-shooting trends that will finally blow up the training loss. Without fusion, the training speed is substantially slower because of our large 200K vocabulary size. (2) As shown in Figure 6b, we add 0.05 attention dropout at 310K steps for self-decoder and at 520K steps for cross-decoder, which are the last checkpoint steps before the loss divergences happen. As we can see from the figure, adding attention dropout doesn’t harm downstream performance on MMLU \[35\], but can successfully stabilize the whole training process until the end.

|  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Architecture** | **Depth** | **Model** | **Query** | **KV** | **Head** | **MLP** | **Non-Embed** | **Params** | **Learning** | **Training** |  |
|  | $d$ | **Width** | **Heads** | **Heads** | **Dim** | **Size** | **Params (M)** | **(M)** | **Rate** | **Tokens (B)** |  |
| Transformer++ | 8 | 1024 | 8 | 2 | 128 | 4096 | 121.6 | 154.4 | 5.66e-04 | 12.5 |  |
|  | 12 | 1536 | 12 | 3 | 128 | 6144 | 410.5 | 459.7 | 4.62e-04 | 42.2 |  |
|  | 16 | 2048 | 16 | 4 | 128 | 8192 | 973.1 | 1038.6 | 4.00e-04 | 100.0 |  |
|  | 20 | 2560 | 20 | 5 | 128 | 10240 | 1900.5 | 1982.5 | 3.58e-04 | 195.3 |  |
|  | 24 | 3072 | 24 | 6 | 128 | 12288 | 3284.1 | 3382.4 | 3.27e-04 | 337.5 |  |
| SambaY | 8 | 992 | 8 | 2 | 128 | 3968 | 123.3 | 155.0 | 5.66e-04 | 12.7 |  |
|  | 12 | 1488 | 12 | 3 | 128 | 5952 | 416.1 | 463.7 | 4.62e-04 | 42.8 |  |
|  | 16 | 1984 | 16 | 4 | 128 | 7936 | 986.3 | 1049.8 | 4.00e-04 | 101.4 |  |
|  | 20 | 2480 | 20 | 5 | 128 | 9920 | 1926.5 | 2005.8 | 3.58e-04 | 198.0 |  |
|  | 24 | 2976 | 24 | 6 | 128 | 11904 | 3328.9 | 3424.2 | 3.27e-04 | 342.1 |  |
| Samba+YOCO | 8 | 1008 | 8 | 2 | 128 | 4032 | 123.2 | 155.4 | 5.66e-04 | 12.7 |  |
|  | 12 | 1512 | 12 | 3 | 128 | 6048 | 415.6 | 464.0 | 4.62e-04 | 42.7 |  |
|  | 16 | 2016 | 16 | 4 | 128 | 8064 | 985.2 | 1049.7 | 4.00e-04 | 101.2 |  |
|  | 20 | 2520 | 20 | 5 | 128 | 10080 | 1924.3 | 2004.9 | 3.58e-04 | 197.8 |  |
|  | 24 | 3024 | 24 | 6 | 128 | 12096 | 3325.1 | 3421.9 | 3.27e-04 | 341.7 |  |
| SWA+YOCO | 16 | 2080 | 16 | 4 | 128 | 8320 | 984.0 | 1050.6 | 4.00e-04 | 40.0 |  |
| MambaY | 16 | 1920 | 16 | 4 | 128 | 7680 | 975.2 | 1036.6 | 4.00e-04 | 40.0 |  |
| GDNY | 16 | 1920 | 16 | 4 | 128 | 7680 | 960.4 | 1021.9 | 4.00e-04 | 40.0 |  |
| S-GDNY | 16 | 2016 | 16 | 4 | 128 | 7680 | 1001.0 | 1065.5 | 4.00e-04 | 40.0 |  |
| MambaY-2 | 16 | 1920 | 16 | 4 | 128 | 7680 | 975.2 | 1036.6 | 4.00e-04 | 40.0 |  |
| SambaY-2 | 16 | 1984 | 16 | 4 | 128 | 7936 | 986.3 | 1049.8 | 4.00e-04 | 40.0 |  |
| SambaY-A | 16 | 2016 | 16 | 4 | 128 | 8064 | 985.2 | 1049.7 | 4.00e-04 | 40.0 |  |
| SambaY-AA | 16 | 2016 | 16 | 4 | 128 | 8064 | 985.2 | 1049.7 | 4.00e-04 | 40.0 |  |
| SambaY-MLP | 16 | 1920 | 16 | 4 | 128 | 7680 | 985.0 | 1046.4 | 4.00e-04 | 40.0 |  |
| Phi4-mini | 32 | 3072 | 24 | 8 | 128 | 8192 | 3221.2 | 3835.8 | 5.00e-04 | 5000 |  |
| Pih4-mini-Flash | 32 | 2560 | 40 | 20 | 64 | 10240 | 3329.2 | 3841.4 | 5.00e-04 | 5000 |  |
| SambaY | 32 | 2560 | 40 | 20 | 64 | 10240 | 3329.2 | 3841.4 | \- | \- |  |
| Samba+YOCO | 32 | 2560 | 40 | 20 | 64 | 10240 | 3224.4 | 3736.5 | \- | \- |  |

Table 7: Model and training configurations for the architectures explored in this work. TransformerLS adopts the same architecture as Transformer++, with Sliding Window Attention (SWA) applied to all attention layers except every fourth layer, which uses full attention. MLP Size denotes the intermediate dimension of the MLP, *i.e.*, the input dimension of the output projection. Phi4-mini and Phi4-mini-Flash are trained with a batch size of 8M tokens, using a linear learning rate schedule with 3,000 warm-up steps. We allow the intermediate dimension of attention layers to be larger than the model width, so that the head dimension can be a power of 2. Variants enhanced with Differential Attention adopt the same architectural configurations as their respective baselines. All models use tied embeddings. The 3.8B-parameter SambaY and Samba+YOCO models are randomly initialized for benchmarking under the vLLM inference framework. Except for 3.8B-parameter models which use a vocabulary of 200K tokens, we apply Llama-2 \[85\] tokenizer with a 32K vocabulary for all other models.

# E Ablation Study on Hyper-parameter Scaling Laws 

Figure 7: Validation Loss v.s. Training Tokens on the SlimPajama dataset for Transformer++ trained with tied (left) or untied (right) embedding layers. For the training on 600B tokens with <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>μ</mi><annotation encoding="application/x-tex">\mu</annotation></semantics></math>P, the model encountered NaN losses after 204K gradient update steps. We report the last valid validation loss prior to divergence as its final performance.

We conduct a comprehensive ablation study of our $\mu$P++ scaling laws to validate their scaling behavior. All experiments are performed using Transformer++ trained with a 4K sequence length on the SlimPajama dataset. To ensure that the linear learning rate schedule fully decays to zero, we train six models at different training token budgets: $\{100\text{B}, 200\text{B}, \ldots, 600\text{B}\}$ for each of the scaling curves. We examine the scaling performance under both tied and untied embedding setups. For the untied setting, we follow RWKV \[68\] by applying normal initialization with zero mean and a standard deviation of $10^{-4}$. The unembedding layer is initialized to zero, following the zero-out trick proposed in $\mu$P \[101\]. As shown in Figure 7a, we observe that the original $\mu$P setup (which uses LeCun initialization and does not include Depth-$\mu$P or weight decay modifications as in $\mu$P++) can lead to severe training instability when scaling to 600B tokens. Since we observe increasing gradient norms with large spikes for vector-like parameters shortly before the model diverges, this highlights the importance of the $\mu$P++ strategy of applying zero weight decay to vector-like parameters to enhance training stability at large scales. We also explore batch size scaling with respect to training token size, following \[83, 54\], *i.e.* $$B = B_0 \sqrt{\frac{T}{T_0}}.$$

As in Figure 7a, $\mu$P++ (Batch Scaling) shows both worse learning efficiency and irreducible loss than $\mu$P++. Generally, we think the batch size mainly affects parallelism and the computation efficiency as long as the batch size is not too large, and the worse scaling behavior can be because (1) when scaling up, the batch size can surpass the critical batch size \[60\], which leads to worse model performance, (2) other optimizer hyper-parameters are not adjusted accordingly with batch size as in \[61\] and we leave it for future works to study the large batch size training with $\mu$P++. We also try using Normal Initialization with 0.02 standard deviation for the weight matrices, and scale the variance with respect to $1/d$. However, $\mu$P++ (Normal Init.) shows worse scaling than $\mu$P++, indicating that it is better to adjust the initialization multipliers based on each matrix’ dimension as adopted by LeCun initialization, rather than a global factor related to model width. We explore integrating the empirical scaling law of the learning rate $\eta$ scaling with respect to training tokens $T$ \[5\] to $\mu$P++, *i.e.*, $$\eta =\eta_0 \sqrt{\frac{B d_0 }{B_0 d }} \left (\frac{T_0}{T}\right)^\frac{1}{3},$$ and adjust weight decay to maintain the same regularization effect across different training tokens with the setup of Independent Weight Decay \[90\], *i.e.*,

$$\lambda = \lambda_0 \frac{\eta_0}{\eta},$$ where $\lambda$ is the weight decay in AdamW \[51\] and $\lambda_0 = 0.1$. We denote this scaling law as $\mu$P++ (LR scaling + Indep. WD). As in Figure 7b, while the irreducible loss is comparable, we observe a worse learning efficiency with smaller $b$ compared to $\mu$P++. We think that future work is needed to have an empirical study of the learning rate scaling with respect to dataset size under $\mu$P++, instead of transferring the empirical law directly to our theoretical laws. We also explore using the WSD \[42\] learning rate scheduler for $\mu$P++, where we set the final decay period to be $2/7$ of the total period following \[18\]. Unfortunately, it depicts worse scaling behavior than $\mu$P++ with a linear learning rate schedule, as shown in Figure 7b. Interestingly, when comparing the performance of $\mu$P++ with tied versus untied embeddings, we observe that $\mu$P++ with untied embeddings achieves a significantly lower validation loss with 100B training tokens, but its irreducible loss remains comparable to that of tied embeddings. This suggests that the additional parameters from untied embeddings primarily accelerate training convergence without improving the final model performance if a sufficient amount of data is given.

# F Additional Long-Context Retrieval Experiments

#### Long-context extrapolation with NoPE.

In Table 8, we directly measure the retrieval accuracy at 32K, 64K and 128K context length on the Phonebook benchmark for 1B parameter models trained with 32K sequence length in Section 3.2. We can see SambaY and its variants with NoPE can extrapolate their retrieval ability by $2\times$ in zero-shot, while RoPE-based models (Transformer++ and TransformerLS) have a substantial drop beyond 32K. We leave the explanations of why NoPE can enable limited extrapolations on retrieval tasks as an interesting future work.

| **Model** | **SWA Size** | **32K Acc. (%)** | **64K Acc. (%)** | **128K Acc. (%)** |
|:---|:--:|:--:|:--:|:--:|
| Transformer++ | – | $60.94 \pm 10.00$ | $0.00 \pm 0.00$ | $0.00 \pm 0.00$ |
| TransformerLS | 256 | $60.16 \pm 7.12$ | $17.19 \pm 5.63$ | $0.78 \pm 1.35$ |
| Samba+YOCO | 1024 | $82.81 \pm 6.44$ | $67.97 \pm 11.13$ | $20.31 \pm 8.41$ |
| SambaY | 256 | $92.19 \pm 1.56$ | $96.09 \pm 2.59$ | $0.00 \pm 0.00$ |
| SambaY+DA | 512 | $96.09 \pm 1.35$ | $84.38 \pm 3.12$ | $5.47 \pm 2.59$ |

Table 8: Long-context extrapolation accuracy (with standard deviations) on the Phonebook benchmark. The models are trained on the ProLong-64K dataset with 32K sequence length and 1B parameters.

Figure 8: Accuracy (with error bars) v.s. Sliding Window Size on Phonebook with 32K evaluation length using 40B training tokens from SlimPajama (left) or ProLong-64K (right). As an ablation to Figure 3, variable-length training is not applied for both setting.

#### Ablation on training data and methodologies.

Figure 8 illustrates how different model architectures perform on the Phonebook long-context task as the sliding window size increases, using either SlimPajama or ProLong-64K for pre-training with 32K sequence length and without variable-length training. Specifically, we concatenate the data samples with EOS tokens as separation to form 32K length training sequences. On SlimPajama, overall accuracy is modest, with SambaY+DA showing some initial promise at smaller window sizes (peaking at 128) before declining, while Samba+YOCO performs best at a moderate window size of 512. Transformer-based models generally struggle to achieve competitive accuracy across window sizes. Notably, reducing RoPE base from 640K to 10k for TransformerLS significantly harms the performance across window sizes. Switching to the ProLong-64K dataset leads to a notable performance boost across all architectures compared to SlimPajama, even without variable-length training. We can observe that SSM-based models enjoy larger boosts on accuracies than Transformer++. This indicates that SSM-based models can learn to switch contexts between different data samples within the packed sequences more easily than pure attention models. Notably, SambaY+DA achieves competitive accuracy using a smaller sliding window (512), matching the performance of Samba+YOCO at larger window sizes. While Samba+YOCO continues to benefit from increasing window sizes, reaching peak accuracy at 2048, SambaY+DA demonstrates greater efficiency by achieving strong results with a smaller sliding window size. Given that variable-length training on ProLong-64K generally yields better results as in Figure 3, these fixed-length training results indicate that while ProLong-64K benefits long-context performance, the full potential, especially for pure attention models that are sensitive to sliding window size (e.g. TransformerLS), can be further unlocked by training methodologies that explicitly account for varying sequence lengths of each data sample. The different optimal sliding window sizes and performance trajectories underscore that both the pre-training dataset and the training methodology significantly influence how effectively the training context length can be utilized for long-context pre-training.

# G Additional Details on Efficiency and Reasoning Results

![image](images/ae5ff1b42f65655263869cdbd8bd3623d73233a0f01e698c9890f17939af8ea4.webp)

Following Phi4-mini-Reasoning \[97\], the evaluation is conducted with a sampling temperature of 0.6, a top-p \[36\] value of 0.95, and a maximum sequence length of 32,768 tokens. We leverage the Math-Verify library[^5] (version 0.7.0) and Lighteval[^6] (version 0.10.0) to enable efficient and robust evaluation on reasoning tasks. We prepend the instruction: “Please reason step by step, and put your final answer within `\\boxed{{}}`.” for the evaluation on AIME24/25 and MATH500 and “Please reason step by step, and put your final choice of one letter from A/B/C/D within `\\boxed{{}}`.” for the evaluation on GPQA Diamond.

The data-points of latency and throughput in Figure 4 are measured by varying the concurrency levels of the requests sent to the vLLM server, ranging from $\{1, 2, 4, 8, 16\}$. We also compare the latency of our Phi4-mini-Flash architecture with Phi4-mini across various generation lengths in Figure 9. We can see that our model can achieve faster generation speeds starting from a generation length as small as 4K. Apart from the sub-optimal Differential Attention implementation, our vLLM implementation is also sub-optimal in calculating unnecessary full attention operations with the following MLP layer for the user prompt tokens during the prefill stage, leaving additional opportunities for optimizing the efficiency results in Figure 4 and Figure 9.

We conduct case studies for Phi4-mini-Flash-Reasoning in Example 1 and Example 2 for both mathematical reasoning and daily-life reasoning. Notably, while our model is only trained on distillation data with math problems, we can see our model exhibits advanced reasoning techniques such as double checking (*e.g. “Alternatively, maybe I could have completed the square instead?”, “Breaking it down:”*), reflection (*e.g. “That means there are no real solutions, right? ”, “Wait, maybe I miscounted.”*), and backtracking (*e.g. “But the problem might be expecting complex solutions.”, “Wait, maybe I’m overcomplicating.”*) in both cases. Surprisingly, in Example 2, our model will even guess the user intention (*e.g. “But wait, sometimes people might confuse the number of R’s in a double letter. ”*) to finally provide the correct answer.

**Query:** solve x^2+3x+4=1

*Model’s reasoning process:*

Okay, let’s see. I need to solve the equation x squared plus 3x plus 4 equals 1. Hmm, so first, maybe I should get all the terms on one side so that the equation equals zero. That usually makes it easier to solve quadratic equations. Let me subtract 1 from both sides. That would give me x² + 3x + 4 - 1 = 0. Simplifying that, 4 minus 1 is3, so the equation becomes x² + 3x + 3 = 0.

Alright, now I have a quadratic equation in standard form, which is ax² + bx + c = 0. Here, a is 1, b is 3, and c is 3. To solve this, I can use the quadratic formula, which is x equals negative b plus or minus the square root of b squared minus four ac all over 2a. Let me write that down: x = \[-b ± $\surd$(b² - 4ac)\] / (2a).

Plugging in the values from my equation, b is 3, so negative b would be -3. Then, b squared is 3 squared, which is 9.Then, 4ac is 4 times 1 times 3, which is 12. So the discriminant, which is the part under the square root, would be 9 - 12. That equals -3. Wait, so the discriminant is negative. That means there are no real solutions, right? Because you can’t take the square root of a negative number in the real number system.

But the problem might be expecting complex solutions. Let me check. If complex numbers are allowed, then the square root of -3 can be written as i times the square root of 3,where i is the imaginary unit. So, substituting back into the quadratic formula, we have x equals \[-3 ± $\surd$(-3)\] / (2\*1). Which simplifies to x = \[-3 ± i$\surd$3\]/2.

Let me double-check my steps to make sure I didn’t make a mistake. Starting equation: x² + 3x + 4 = 1. Subtract 1: x² + 3x + 3 = 0. Coefficients a=1, b=3, c=3. Discriminant: 3² - 4\*1\*3 = 9 - 12 = -3. Yep, that’s right. So the solutions are complex: (-3 ± i$\surd$3)/2.

Alternatively, maybe I could have completed the square instead? Let me try that method to verify. Starting with x² + 3x + 3 = 0. Move the constant term to the other side: x² + 3x = -3. To complete the square, take half of the coefficient of x, which is 3/2, square it to get (9/4). Add that to both sides: x²+ 3x + 9/4 = -3 + 9/4. The left side becomes (x + 3/2)². The right side: -3 is -12/4, so -12/4 + 9/4 is -3/4. So (x + 3/2)² = -3/4. Taking the square root of both sides gives x + 3/2 = ±$\surd$(-3/4) = ±i$\surd$(3/4) = ±i($\surd$3)/2. Subtract 3/2 from both sides: x = -3/2 ± (i$\surd$3)/2. Which is the same as (-3 ± i$\surd$3)/2. So that matches the quadratic formula result.

Therefore, both methods lead to the same complex solutions. Since the original equation has a negative discriminant, there are no real solutions, only complex ones. The answer should be expressed in terms of complex numbers.

Just to be thorough, let me plug one of the solutions back into the original equation to verify. Let’s take x = \[-3 + i$\surd$3\]/2. Plugging into x² + 3x + 4.

First, compute x²: \[(-3 + i$\surd$3)/2\]^2. Let’s expand that.

(-3 + i$\surd$3)^2 = (-3)^2 + 2\*(-3)\*(i$\surd$3) + (i$\surd$3)^2 = 9 - 6i$\surd$3 + (i²\*($\surd$3)^2) = 9 - 6i$\surd$3 + (-1)\*3 = 9 - 6i$\surd$3 -3 = 6 - 6i$\surd$3. Then divide by 4: (6 - 6i$\surd$3)/4 = (3 - 3i$\surd$3)/2.

Next, compute 3x: 3\*\[(-3 + i$\surd$3)/2\] = (-9 + 3i$\surd$3)/2.

Add x² + 3x + 4:

(3 - 3i$\surd$3)/2 + (-9 + 3i$\surd$3)/2 + 4. Combine the fractions: \[3 - 3i$\surd$3 -9 + 3i$\surd$3\]/2 + 4 = (-6)/2 + 4 = -3 + 4 = 1. Which matches the right side of the original equation. So the solution checks out.

Similarly, if I plug in the other solution x = \[-3 - i$\surd$3\]/2, the process would be the same, and the imaginary parts would cancel out as well, resulting in 1.

Therefore, the solutions are correct. So the final answer is two complex numbers: (-3 ± i$\surd$3)/2.

I think that’s all. The key steps were moving all terms to one side, calculating the discriminant, recognizing it’s negative, and proceeding with complex solutions. Both quadratic formula and completing the square worked, and verifying by substitution confirmed the answers are correct.

*To be continued...*

**Model’s Response (continued):**

To solve the equation $x^2 + 3x + 4 =1$:

1\. \*\*Rearrange the equation\*\* to standard quadratic form: $$x^2 + 3x + 4 - 1 = 0 \implies x^2 + 3x + 3 = 0$$

2\. \*\*Identify coefficients\*\*: $a = 1$, $b = 3$, $c = 3$.

3\. \*\*Calculate the discriminant\*\*: $$\Delta = b^2 - 4ac = 3^2 - 4(1)(3) = 9 - 12 = -3$$ Since the discriminant is negative, solutions are complex.

4\. \*\*Apply the quadratic formula\*\*: $$x = \frac{-b \pm \sqrt{\Delta}}{2a} = \frac{-3 \pm \sqrt{-3}}{2} = \frac{-3 \pm i\sqrt{3}}{2}$$

5\. \*\*Verify via completing the square\*\*: $$x^2 + 3x =-3 \implies \left(x + \frac{3}{2}\right)^2 = -\frac{3}{4}$$ Solving gives $x = -\frac{3}{2} \pm \frac{i\sqrt{3}}{2}$, confirming the solutions.

\*\*Final Answer\*\*: The solutions are $\boxed{-\frac{3}{2} \pm \frac{\sqrt{3}}{2}i}$.

**Query:** how many r’s in "strawberrry"?

*Model’s reasoning process:*

Okay, let’s see. The question is asking how many times the letter "r" appears in the word "strawberrry". Hmm, first I need to make sure I spell the word correctly. The user wrote "strawberrry". Let me check that. Normally, the plural of "strawberry" is "strawberries", but maybe they made a typo or a spelling mistake. Anyway, the word given here is "strawberrry". Let me count the letters one by one.

Breaking it down: s-t-r-a-w-b-e-r-r-r-y. Let’s write each letter separately:

S, T, R, A, W, B, E, R, R, R, Y.

Wait, so starting from the beginning: S (1), T (2), R (3), A (4), W (5), B (6), E (7), R (8), R (9), R (10), Y (11). So total letters are 11. Now, how many times does R appearhere?

Looking at the letters: positions 3, 8, 9, 10. That’s four R’s. Let me count again to be sure. S-T-R-A-W-B-E-R-R-R-Y. So after E comes R, then another R, another R, and then Y. So that’s three R’s in a row? Wait, no. Let’s see: after E is the first R, then the second R, third R, and then Y. Wait, no, the word is "strawberrry". So after E, there are three R’s in a row, right? Because it’s written as "berrry". So breaking down:

s-t-r-a-w-b-e-r-r-r-y. So after E, there are three R’s before Y. So that’s three R’s. Wait, but when I listed them earlier, I counted four R’s. Let me check again.

Wait, maybe I miscounted. Let’s write out each letter with their positions:

1\. S 2. T 3. R 4. A 5. W 6. B 7. E 8. R 9. R 10. R 11. Y

So positions 3,8,9,10 are R’s. That’s four R’s. But wait, the word is spelled as "strawberrry".

*To be continued...*

*Model’s reasoning process (continued):*

So after "straw" and "b", it’s "errry". So "e", then three R’s, then "y". So that’s three R’s. But according to the breakdown above, there are four R’s. Wait, maybe the user added an extra R by mistake? Let me check the exact spelling again. The user wrote "strawberrry". So "berrr". So "b", then "e", then three R’s, then "y". So that’s three R’s. But in my positional list, I have four R’s. Wait, maybe I made an error in counting.

Wait, let’s write the word step by step:

s (1) t (2) r (3) a (4) w (5) b (6) e (7) r (8) r (9) r (10) y (11)

So letters 3,8,9,10 are R’s. That’s four R’s. But the user wrote "strawberrry", which would be "berrr" at the end. So "b", "e", "rrr", "y". So three R’s. But according to the breakdown, it’s four. Wait, maybe the user intended "strawberry" but misspelled it as "strawberrry". Let me confirm. The correct plural of "strawberry" is "strawberries", which has two R’s. But the user wrote "strawberrry", which has three R’s in a row. So perhaps the answer is three? Or four?

Wait, maybe I’m overcomplicating. Let’s just take the word as given: "strawberrry". Let’s count each letter:

s, t, r, a, w, b, e, r, r, r, y. So that’s 11 letters. The R’s are at positions 3,8,9,10. So four R’s. Therefore, the answer should be 4. But wait, maybe the userintended "strawberry" with two R’s, but wrote "strawberrry" by accident. But the question is about the given word, so we have to go with that. So in "strawberrry", there are four R’s. Wait, but let me check again. Let’s write the word out:

s t r a w b e r r r y

Yes, after the E, there are three R’s. So that’s three R’s. Wait, but in the list above, positions 3,8,9,10. Wait, position 3 is the third letter, which is R. Then after E (position 7), positions 8,9,10 are R’s, and Yis 11. So that’s three R’s after the E. But position 3 is an R as well. So total R’s are four. Wait, but in the word "strawberrry", the first R is in "straw", then after "straw", there’s "b", "e", then three R’s. So total R’s would be 1 (from "straw") plus 3 (from "berrry") equals 4. So the answer is 4. But maybe I’m miscounting. Let me write it again:

s (1) t (2) r (3) a (4) w (5) b (6) e (7) r (8) r (9) r (10) y (11)

Yes, that’s four R’s. So the answer is4. But maybe the user intended a different count. Alternatively, maybe the word is spelled differently. Wait, "strawberry" is spelled s-t-r-a-w-b-e-r-r-y, which has two R’s. But the user wrote "strawberrry", which adds an extra R, making it three R’s in a row. Wait, no: "strawberrry" would be s-t-r-a-w-b-e-r-r-r-y, so after "ber" there are three R’s. So total R’s: in "straw" there’s one R, then "berrry" has three R’s. So total 1 + 3 = 4. Therefore, four R’s. So the answer is4. But I need to make sure. Let me check the exact spelling again. The user wrote "strawberrry". Let’s break it down:

straw + berry, but with rrrr instead of rr. So "straw" has one R, "berry" normally has two R’s, but here it’s written as "rrrr", which would be three R’s? Wait, no. Wait, "berry" is b-e-r-r-y. So two R’s. If it’s written as "berrry", that’s replacing the double R with triple R? Wait, no. Let me think. The correct plural is "strawberries", which is s-t-r-a-w-s-b-e-r-r-i-e-s. But perhaps the user made a typo. However, the question is about the given word "strawberrry". So regardless of the correct spelling, we have to count the R’s in that exact spelling.

So "strawberrry" is s-t-r-a-w-b-e-r-r-r-y. Let’s count the R’s:

1\. The R in "straw" (third letter) 2. The R in "ber" (eighth letter) 3. The next R (ninth) 4. The next R (tenth)

So four R’s. Therefore, the answer is 4. But maybe I’m missing something. Let me check oncemore. Let’s write each letter with its case, but the problem didn’t specify case sensitivity, so assuming all lowercase aswritten. So the letters are s, t, r, a, w, b, e, r, r, r, y. So R’s at positions 3,8,9,10. Four of them. So the answer should be 4. But wait, sometimes people might confuse the number of R’s in a double letter. For example, "berrry" might be considered as three R’s, but in this case, the word is "strawberrry" with three R’s after "ber". So yes, three R’s there. Plus the one in "straw" makes four. So the answer is 4. I think that’s correct.

**Model’s Response:**

The word "strawberrry" is spelled as s-t-r-a-w-b-e-r-r-r-y. Breaking it down:

1\. \*\*s\*\* 2. \*\*t\*\* 3. \*\*r\*\* 4. \*\*a\*\* 5. \*\*w\*\* 6. \*\*b\*\* 7. \*\*e\*\* 8. \*\*r\*\* 9. \*\*r\*\* 10. \*\*r\*\* 11. \*\*y\*\*

The letter \*\*r\*\* appears at positions 3, 8, 9, and 10, totaling \*\*4\*\* occurrences.

# H Additional Ablation Study

|  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | **Speed** | **Wiki.** | **PB-32K** | **LMB.** | **ARC-c** | **ARC-e** | **Hella.** | **PIQA** | **Wino.** | **Avg.** |
|  | mtps $\uparrow$ | ppl $\downarrow$ | acc $\uparrow$ | acc $\uparrow$ | acc_n $\uparrow$ | acc $\uparrow$ | acc_n $\uparrow$ | acc $\uparrow$ | acc $\uparrow$ | acc $\uparrow$ |
| SambaY-2 | 1.43 | 17.17 | 40.63 | 48.96 | 28.84 | 59.18 | 48.01 | 70.18 | 50.83 | 51.00 |
| w/ NB + GMU | 1.40 | 17.76 | 21.88 | 49.49 | 29.69 | 59.68 | 48.71 | 71.22 | 52.17 | 51.83 |
| MambaY-2 | 1.38 | 18.63 | 50.78 | 49.58 | 28.24 | 58.75 | 48.29 | 70.13 | 51.07 | 51.01 |
| w/ NB + GMU | 1.35 | 16.99 | 17.19 | 49.76 | 27.39 | 58.46 | 48.43 | 70.24 | 50.28 | 50.76 |
| S-GDNY | 1.34 | 16.78 | 83.59 | 50.94 | 29.61 | 58.96 | 48.93 | 71.55 | 51.85 | 51.97 |
| w/ GDN + GMU | 1.33 | 16.84 | 27.34 | 51.08 | 28.16 | 57.49 | 48.25 | 69.15 | 53.04 | 51.20 |
| GDNY | 1.22 | 16.92 | 89.84 | 50.38 | 28.84 | 60.61 | 48.01 | 71.27 | 51.38 | 51.75 |
| w/ GDN + GMU | 1.24 | 16.87 | 54.69 | 50.30 | 27.73 | 60.48 | 47.91 | 70.62 | 52.17 | 51.53 |

Table 9: Ablation study results on Phonebook 32K (PB-32k), language modeling and common-sense reasoning tasks in zero-shot for 1B-parameter models with a sliding window size of 128. The average accuracy does not include PB-32K. NB means applying normalization before output gating in the last Mamba-2 layer of self-decoder, GMU means replacing nGMU with GMU and using the memory after normalization but before output gating.

#### How does normalization placement and nGMU affect the model performances?

Table 9 reveals a consistent pattern: retaining the nGMU and applying RMSNorm *after* the output gating is critical for long-context retrieval performance. In contrast, shifting the normalization *before* the gate and replacing nGMU with the simpler GMU (“NB + GMU’’ rows) leaves short-context benchmarks largely unaffected but leads to severe performance degradation on PB-32K across all linear-attention variants. For example, PB-32K accuracy drops by 56.3 points for S-GDNY (from 83.6 to 27.3) and by 35.1 points for GDNY (from 89.8 to 54.7), despite minimal changes ($\leq$3%) in Wiki perplexity, zero-shot commonsense scores, and throughput. These results underscore the importance of maintaining the associativity between gating and token mixing by (1) normalizing *after* the output gating and (2) using memory before normalization with nGMU for achieving effective long-range retrieval performance with linear attention layers in self-decoder.

# I Related Work

#### KV Cache Sharing.

Efficient inference in transformer-based models has been significantly advanced through techniques that reduce memory consumption, particularly concerning key-value (KV) caching. Traditional approaches like Multi-Query Attention (MQA) \[80\] and Grouped-Query Attention (GQA) \[1\] have enabled multiple query heads to share a single key/value head within the same layer, effectively reducing the number of distinct key/value caches with minimal impact on accuracy. Apart from YOCO \[79\], Cross-Layer Attention (CLA) \[9\] extends KV sharing across adjacent layers, achieving up to two times reduction in KV cache size while maintaining performance. In contrast, our work studies representation sharing across SSM/RNN layers, and proposes to directly share the output from the SSM kernel to avoid materializing recurrent states, thereby preserving the parallel training efficiency of linear recurrent models.

#### Efficient Long Generation.

Efficient long-sequence generation in transformer models has been a focus of recent research on LLM efficiency, primarily due to the substantial memory demands associated with key-value (KV) caching during inference with long CoTs \[45, 95, 99, 25\]. To address these challenges, several techniques have been proposed to optimize memory usage without compromising model performance. One notable approach is the Layer-Condensed KV Cache (LCKV) \[93\], which computes and caches KV pairs for only a subset of layers, significantly reducing memory consumption and improving inference throughput. Another advancement is InfiniGen \[53\], a dynamic KV cache management framework that selectively prefetches essential KV cache entries, thereby mitigating fetch overhead from host memory in offloading-based LLM serving systems. These methods collectively contribute to more efficient long-sequence generation by optimizing KV cache usage, and are orthogonal to our work, as we can also apply these techniques to improve the memory I/O efficiency of our full attention layer.

#### Hybrid Neural Architectures.

Recent hybrid models have explored combining different types of token mixing operators—including Sliding Window Attention (SWA) \[10\], full self-attention \[86\] and SSMs/RNNs—either in an inter-layer \[27, 24, 52, 73, 59\] or an intra-layer manner \[65, 74, 69, 64, 58, 21\]. As a typical design of intra-layer hybridization, the efficiency of hybrid-head architecture \[92, 107, 58, 21\] is bottlenecked by the slowest token-mixing head, resulting in theoretically lower GPU utilization than inter-layer hybridization. Samba \[73\], an inter-layer hybrid model that interleaves Mamba with SWA, achieves improved extrapolation perplexity on extremely long sequences while maintaining linear complexity. However, its zero-shot retrievable context length remains limited to its sliding window size. The decoder-decoder architecture, YOCO \[79\], proposes to use linear complexity modules (either SSMs or SWA) in the first half of the layers with a single full attention in the middle, and reuse the kv cache of the middle full attention layers for the second half of the attention layers. It shows comparable performance on retrievable context length as the full attention models while providing much more efficient linear pre-filling complexity. This design also offers a unique advantage that allows skipping inference computation in half of the total layers at the prefill stage, yielding substantial efficiency gains—even for short sequences, where MLPs dominate the computational cost. Our proposed GMU module opens up new opportunities for the pure RNN-based models to be YOCO-compatible, potentially mitigating the significant overhead that linear RNNs typically incur on short sequences.

#### Neural Scaling Laws.

Understanding how model performance scales with size and data is crucial for efficient and effective large-scale training. Empirical studies have shown that Transformer models exhibit predictable scaling behaviors, where performance improves with increased model parameters and training data \[40, 47, 6, 2, 38\]. Numerous works have also investigated scaling laws for hyper-parameters, based on either empirical studies \[5, 90\] or theoretical analyses \[61, 101, 105, 87\]. In this work, we focus on theoretical hyper-parameter scaling laws since they are not over-tuned for the Transformer architectures, and fairer comparisons can be made for the emerging neural architectures. We also conduct extensive scaling experiments with large-scale compute to verify the empirical effectiveness of these theoretical scaling laws. In doing so, we find an improved version of the original $\mu$P \[101\] that accounts for scaling of depth, width, and training stability, and demonstrate that it provides better scaling behavior in both data and compute scaling scenarios. More importantly, we introduce a principled approach for comparing the scaling behaviors of different neural architectures by solving iso-parametric equations, providing a solid foundation for evaluating the scaling potential of future architectures.

# J Limitation

We validate our model’s reasoning capability using distillation-based Supervised Fine-Tuning (SFT), but Reinforcement Learning (RL) remains under-explored in the context of hybrid architectures. Due to resource constraints, we do not perform an exhaustive hyperparameter search for each architecture. Instead, we adopt a generic optimization setup based on Transformer++ for learning rate, initializer range, weight decay, warm-up schedule, batch size, AdamW betas and epsilon, and other parameters. It is likely that aggressive tuning of these optimization settings could yield improved results. We leave a more comprehensive study of the interplay between optimization setups and architecture designs for future work. Lastly, our architecture still includes a full-attention layer, which leads to linear per-token computation complexity during decoding. This underscores a future research direction on designing models for extremely long sequence generation that can maintain constant decoding complexity while effectively leveraging long-context memory.

[^1]: Following the definition in $\mu$P, parameters are vector-like when exactly one dimension scales with model width (e.g., embedding and unembedding layers), and scalar-like when no dimension scales with width.

[^2]: We customize the official vLLM framework with the version 0.7.3 to support our Phi4-mini-Flash architecture.

[^3]: <https://developer.nvidia.com/blog/optimizing-gpu-performance-tensor-cores/>

[^4]: <https://github.com/linkedin/Liger-Kernel>

[^5]: <https://github.com/huggingface/Math-Verify>

[^6]: <https://github.com/huggingface/lighteval>
