---
id: deepseek:mhc-manifold-constrained-hyper-connections--arxiv-v2--source-d849f470
title: mHC: Manifold-Constrained Hyper-Connections
source_url: https://arxiv.org/abs/2512.24880v2
source_sha256: d849f4709ed29bfb2751f51e24dc836403f31271d1764dddfba0768d326a75d9
arxiv_id: 2512.24880
arxiv_version: v2
arxiv_eprint_sha256: 647f85fcb7627bf68c3cdebcd901f4b7a4ce6bbd4372af24509ddbba260c6fbb
arxiv_main_tex: main.tex
---
# mHC: Manifold-Constrained Hyper-Connections

Zhenda Xie\*$^\dag$, Yixuan Wei\*, Huanqi Cao\*,\
Chenggang Zhao, Chengqi Deng, Jiashi Li, Damai Dai, Huazuo Gao, Jiang Chang,\
Kuai Yu, Liang Zhao, Shangyan Zhou, Zhean Xu, Zhengyan Zhang, Wangding Zeng,\
Shengding Hu, Yuqing Wang, Jingyang Yuan, Lean Wang, Wenfeng Liang\
DeepSeek-AI

![](images/3d433c36daa4a4e8a56b5c969fca22570ff6f192cb6c86a2a4a797b2b4192577.webp)

Figure 1: **Illustrations of Residual Connection Paradigms.** This figure compares the structural design of (a) standard Residual Connection, (b) Hyper-Connections (HC), and (c) our proposed **Manifold-Constrained Hyper-Connections** (***m*HC**). Unlike the unconstrained HC, *m*HC focuses on optimizing the residual connection space by projecting the matrices onto a constrained manifold to ensure stability.

0.9

# 1 Introduction

Deep neural network architectures have undergone rapid evolution since the introduction of ResNets \[13\]. As illustrated in Fig. 1(a), the structure of a single-layer can be formulated as follows: $$\begin{equation}
    \mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l, \mathcal{W}_l),
\end{equation}$$ where $\mathbf{x}_l$ and $\mathbf{x}_{l+1}$ denote the $C$-dimensional input and output of the $l$-th layer, respectively, and $\mathcal{F}$ represents the residual function. Although the residual function $\mathcal{F}$ has evolved over the past decade to include various operations such as convolution, attention mechanisms, and feed forward networks, the paradigm of the residual connection has maintained its original form. Accompanying the progression of Transformer \[36\] architecture, this paradigm has currently established itself as a fundamental design element in large language models (LLMs) \[5, 35, 23\].

This success is primarily attributed to the concise form of the residual connection. More importantly, early research \[14\] revealed that the identity mapping property of the residual connection maintains stability and efficiency during large-scale training. By recursively extending the residual connection across multiple layers, Eq. (1) yields: $$\begin{equation}
    \mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i),
\end{equation}$$ where $L$ and $l$ correspond to deeper and shallower layers, respectively. The term identity mapping refers to the component $\mathbf{x}_l$ itself, which emphasizes the property that the signal from the shallower layer maps directly to the deeper layer without any modification.

Recently, studies exemplified by Hyper-Connections (HC) \[44\] have introduced a new dimension to the residual connection and empirically demonstrated its performance potential. The single-layer architecture of HC is illustrated in Fig. 1(b). By expanding the width of the residual stream and enhancing connection complexity, HC significantly increases topological complexity without altering the computational overhead of individual units regarding FLOPs. Formally, single-layer propagation in HC is defined as: $$\begin{equation}
    \mathbf{x}_{l+1} = \mathcal{H}_{l}^{\mathrm{res}}\mathbf{x}_l + \mathcal{H}_{l}^{\mathrm{post}\, \top}\mathcal{F}(\mathcal{H}_{l}^{\mathrm{pre}}\mathbf{x}_l, \mathcal{W}_l),
\end{equation}$$ where $\mathbf{x}_{l}$ and $\mathbf{x}_{l+1}$ denote the input and output of the $l$-th layer, respectively. Unlike the formulation in Eq. (1), the feature dimension of $\mathbf{x}_{l}$ and $\mathbf{x}_{l+1}$ is expanded from $C$ to $n \times C$, where $n$ is the expansion rate. The term $\mathcal{H}_{l}^{\mathrm{res}} \in \mathbb{R}^{n \times n}$ represents a learnable mapping that mixes features within the residual stream. Also as a learnable mapping, $\mathcal{H}_{l}^{\mathrm{pre}} \in \mathbb{R}^{1 \times n}$ aggregates features from the $nC$-dim stream into a $C$-dim layer input, and conversely, $\mathcal{H}_{l}^{\mathrm{post}} \in \mathbb{R}^{1 \times n}$ maps the layer output back onto the stream.

However, as the training scale increases, HC introduces potential risks of instability. The primary concern is that the unconstrained nature of HC compromises the identity mapping property when the architecture extends across multiple layers. In architectures comprising multiple parallel streams, an ideal identity mapping serves as a conservation mechanism. It ensures that the average signal intensity across streams remains invariant during both forward and backward propagation. Recursively extending HC to multiple layers via Eq. (3) yields: $$\begin{equation}
    \mathbf{x}_{L} = \left(\prod_{i=1}^{L-l}\mathcal{H}_{L-i}^{\mathrm{res}}\right)\mathbf{x}_l + \sum_{i=l}^{L-1}\left(\prod_{j=1}^{L-1-i}\mathcal{H}_{L-j}^{\mathrm{res}}\right)\mathcal{H}_{i}^{\mathrm{post}\, \top}\mathcal{F}(\mathcal{H}_{i}^{\mathrm{pre}}\mathbf{x}_i, \mathcal{W}_i),
\end{equation}$$ where $L$ and $l$ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping $\prod_{i=1}^{L-l}\mathcal{H}_{L-i}^{\mathrm{res}}$ in HC fails to preserve the global mean of the features. This discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training.

To address these challenges, we propose **Manifold-Constrained Hyper-Connections** (***m*HC**), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, *m*HC utilizes the Sinkhorn-Knopp algorithm \[33\] to entropically project $\mathcal{H}_{l}^{\mathrm{res}}$ onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to $1$, the operation $\mathcal{H}_{l}^{\mathrm{res}}\mathbf{x}_l$ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature mean is conserved, and the signal norm is strictly regularized, effectively mitigating the risk of vanishing or exploding signals. Furthermore, due to the closure of matrix multiplication for doubly stochastic matrices, the composite mapping $\prod_{i=1}^{L-l}\mathcal{H}_{L-i}^{\mathrm{res}}$ retains this conservation property. Consequently, *m*HC effectively maintains the stability of identity mappings between arbitrary depths. To ensure efficiency, we employ kernel fusion and develop mixed precision kernels utilizing TileLang \[38\]. Furthermore, we mitigate the memory footprint through selective recomputing and carefully overlap communication within the DualPipe schedule \[23\].

Extensive experiments on language model pretraining demonstrate that *m*HC exhibits exceptional stability and scalability while maintaining the performance advantages of HC. In-house large-scale training indicates that *m*HC supports training at scale and introduces only a 6.7% additional time overhead when expansion rate $n=4$.

# 2 Related Works

Architectural advancements in deep learning can be primarily classified into *micro-design* and *macro-design*. Micro-design concerns the internal architecture of computational blocks, specifying how features are processed across spatial, temporal, and channel dimensions. In contrast, macro-design establishes the inter-block topological structure, thereby dictating how feature representations are propagated, routed, and merged across distinct layers.

## 2.1 Micro Design

Driven by parameter sharing and translation invariance, convolution initially dominated the processing of structured signals. While subsequent variations such as depthwise separable \[7\] and grouped convolutions \[40\] optimized efficiency, the advent of Transformers \[36\] established Attention and Feed-Forward Networks (FFNs) as the fundamental building blocks of modern architecture. Attention mechanisms facilitate global information propagation, while FFNs enhance the representational capacity of individual features. To balance performance with the computational demands of LLMs, attention mechanisms have evolved towards efficient variants such as Multi-Query Attention (MQA) \[32\], Grouped-Query Attention (GQA) \[3\], and Multi-Head Latent Attention (MLA) \[22\]. Simultaneously, FFNs have been generalized into sparse computing paradigms via Mixture-of-Experts (MoE) \[31, 21, 11\], allowing for massive parameter scaling without proportional computational costs.

## 2.2 Macro Design

Macro-design governs the global topology of the network \[2\]. Following ResNet \[13\], architectures such as DenseNet \[18\] and FractalNet \[20\] aimed to enhance performance by increasing topological complexity through dense connectivity and multi-path structures, respectively. Deep Layer Aggregation (DLA) \[42\] further extended this paradigm by recursively aggregating features across various depths and resolutions.

More recently, the focus of macro-design has shifted toward expanding the width of the residual stream \[6, 10, 41, 28, 26, 15, 44, 25, 39\]. Hyper-Connections (HC) \[44\] introduced learnable matrices to modulate connection strengths among features at varying depths, while the Residual Matrix Transformer (RMT) \[25\] replaced the standard residual stream with an outer-product memory matrix to facilitate feature storage. Similarly, MUDDFormer \[39\] employs multiway dynamic dense connections to optimize cross-layer information flow. Despite their potential, these approaches compromise the inherent identity mapping property of the residual connection, thereby introducing instability and hindering scalability. Furthermore, they incur significant memory access overhead due to expanded feature widths. Building upon HC, the proposed *m*HC restricts the residual connection space onto a specific manifold to restore the identity mapping property, while also incorporating rigorous infrastructure optimizations to ensure efficiency. This approach enhances stability and scalability while maintaining the topological benefits of expanded connections.

# 3 Preliminary

We first establish the notation used in this work. In the HC formulation, the input to the $l$-th layer, $\textbf{x}_l\in \mathbb{R}^{1\times C}$, is expanded by a factor of $n$ to construct a hidden matrix $\textbf{x}_l = (\textbf{x}^\top_{l,0}, \ldots, \textbf{x}^\top_{l,n-1})^\top \in \mathbb{R}^{n \times C}$ which can be viewed as $n$-stream residual. This operation effectively broadens the width of the residual stream. To govern the read-out, write-in, and updating processes of this stream, HC introduces three learnable linear mappings—$\ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}, \ensuremath{\mathcal{H}^{\mathrm{post}}_{l}}\in \mathbb{R}^{1\times n}$, and $\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}\in \mathbb{R}^{n\times n}$. These mappings modify the standard residual connection shown in Eq. (1), resulting in the formulation given in Eq. (3).

In the HC formulation, learnable mappings are composed of two parts of coefficients: the input-dependent one and the global one, referred to as dynamic mappings and static mappings, respectively. Formally, HC computes the coefficients as follows: $$\begin{equation}
    \begin{cases}
        \tilde{\mathbf{x}}_l = \text{RMSNorm}(\mathbf{x}_l) \\
        \ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}} = \alpha_l^\mathrm{pre} \cdot \tanh(\theta^\mathrm{pre}_l \tilde{\mathbf{x}}^\top_l) + \mathbf{b}_l^\mathrm{pre} \\
        \ensuremath{\mathcal{H}^{\mathrm{post}}_{l}} = \alpha_l^\mathrm{post} \cdot \tanh(\theta^\mathrm{post}_l \tilde{\mathbf{x}}^\top_l) + \mathbf{b}_l^\mathrm{post} \\
        \ensuremath{\mathcal{H}^{\mathrm{res}}_{l}} = \alpha_l^\mathrm{res} \cdot \tanh(\theta^\mathrm{res}_l \tilde{\mathbf{x}}^\top_l) + \mathbf{b}_l^\mathrm{res}, \\
    \end{cases}
\end{equation}$$ where $\text{RMSNorm}(\cdot)$ \[43\] is applied to the last dimension, and the scalars $\alpha_l^\mathrm{pre}, \alpha_l^\mathrm{post}$ and $\alpha_l^\mathrm{res} \in \mathbb{R}$ are learnable gating factors initialized to small values. The dynamic mappings are derived via linear projections parameterized by $\theta^\mathrm{pre}_l, \theta^\mathrm{post}_l \in \mathbb{R}^{1 \times C}$ and $\theta^\mathrm{res}_l \in \mathbb{R}^{n \times C}$, while the static mappings are represented by learnable biases $\mathbf{b}_l^\mathrm{pre}, \mathbf{b}_l^\mathrm{post} \in \mathbb{R}^{1\times n}$ and $\mathbf{b}_l^\mathrm{res} \in \mathbb{R}^{n\times n}$.

It is worth noting that the introduction of these mappings—$\ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}$, $\ensuremath{\mathcal{H}^{\mathrm{post}}_{l}}$, and $\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}$—incurs negligible computational overhead, as the typical expansion rate $n$, e.g. 4, is much smaller than the input dimension $C$. With this design, HC effectively decouples the information capacity of the residual stream from the layer’s input dimension, which is strongly correlated with the model’s computational complexity (FLOPs). Consequently, HC offers a new avenue for scaling by adjusting the residual stream width, complementing the traditional scaling dimensions of model FLOPs and training data size discussed in pre-training scaling laws \[1\].

Although HC necessitates three mappings to manage the dimensional mismatch between the residual stream and the layer input, preliminary experiments presented in Tab. 1 indicate that the residual mapping $\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}$ yields the most significant performance gain. This finding underscores the critical importance of effective information exchange within the residual stream.

| $\mathcal{H}^{\mathrm{res}}_{l}$ | $\mathcal{H}^{\mathrm{pre}}_{l}$ | $\mathcal{H}^{\mathrm{post}}_{l}$ | Absolute Loss Gap |
|:--:|:--:|:--:|:--:|
|  |  |  | $\phantom{-\ }0.0\phantom{00}$ |
|  |  |  | $-\ 0.022$ |
|  |  |  | $-\ 0.025$ |
|  |  |  | $-\ 0.027$ |

Table 1: **Ablation Study of HC Components.** When a specific mapping ($\ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}$, $\ensuremath{\mathcal{H}^{\mathrm{post}}_{l}}$, or $\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}$) is disabled, we employ a fixed mapping to maintain dimensional consistency: uniform weights of $1/n$ for $\ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}$, uniform weights of ones for $\ensuremath{\mathcal{H}^{\mathrm{post}}_{l}}$, and the identity matrix for $\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}$.

## 3.1 Numerical Instability

While the residual mapping $\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}$ is instrumental for performance, its sequential application poses a significant risk to numerical stability. As detailed in Eq. (4), when HC is extended across multiple layers, the effective signal propagation from layer $l$ to $L$ is governed by the composite mapping $\prod_{i=1}^{L-l}\mathcal{H}_{L-i}^{\mathrm{res}}$. Since the learnable mapping $\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}$ is unconstrained, this composite mapping inevitably deviates from the identity mapping. Consequently, the signal magnitude is prone to explosion or vanishing during both the forward pass and backpropagation. This phenomenon undermines the fundamental premise of residual learning, which relies on unimpeded signal flow, thereby destabilizing the training process in deeper or larger-scale models.

Empirical evidence supports this analysis. We observe unstable loss behavior in large-scale experiments, as illustrated in Fig. 2. Taking *m*HC as the baseline, HC exhibits an unexpected loss surge around the 12k step, which is highly correlated with the instability in the gradient norm. Furthermore, the analysis on $\mathcal{H}^{\mathrm{res}}_{l}$ validates the mechanism of this instability. To quantify how the composite mapping $\prod_{i=1}^{L-l}\mathcal{H}_{L-i}^{\mathrm{res}}$ amplifies signals along the residual stream, we utilize two metrics. The first, based on the maximum absolute value of the row sums of the composite mapping, captures the worst-case expansion in the forward pass. The second, based on the maximum absolute column sum, corresponds to the backward pass. We refer to these metrics as the *Amax Gain Magnitude* of the composite mapping. As shown in Fig. 3 (b), the Amax Gain Magnitude yields extreme values with peaks of 3000, a stark divergence from 1 that confirms the presence of exploding residual streams.

![](images/06e580dbb684fcf1d9b708acfee9f28a6af17d56457cd8bd07dcdb8ed9935bc4.webp)

Figure 2: **Training Instability of Hyper-Connections (HC).** This figure illustrates (a) the absolute loss gap of HC relative to *m*HC, and (b) the comparisons of gradient norms. All results are based on 27B models.

![](images/de8e99415c43a390266ca98786aecde663388765d1267cc66c984b9c4308137e.webp)

Figure 3: **Propagation Instability of Hyper-Connections (HC).** This figure illustrates the propagation dynamics of (a) the single-layer mapping <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi mathvariant="script">ℋ</mi><mi>l</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">s</mi></mrow></msubsup><annotation encoding="application/x-tex">\mathcal{H}^{\mathrm{res}}_l</annotation></semantics></math> and (b) the composite mapping <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msubsup><mo>∏</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mrow><mi>L</mi><mo>−</mo><mi>l</mi></mrow></msubsup><msubsup><mi mathvariant="script">ℋ</mi><mrow><mi>L</mi><mo>−</mo><mi>i</mi></mrow><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">s</mi></mrow></msubsup></mrow><annotation encoding="application/x-tex">\prod_{i=1}^{L-l}\mathcal{H}_{L-i}^{\mathrm{res}}</annotation></semantics></math> within the 27B model. The layer index <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>l</mi><annotation encoding="application/x-tex">l</annotation></semantics></math> (x-axis) unrolls each standard Transformer block into two independent layers (Attention and FFN). The Amax Gain Magnitude (y-axis) is calculated as the maximum absolute row sum (for the forward signal) and column sum (for the backward gradient), averaged over all tokens in a selected sequence.

## 3.2 System Overhead

While the computational complexity of HC remains manageable due to the linearity of the additional mappings, the system-level overhead prevents a non-negligible challenge. Specifically, memory access (I/O) costs often constitute one of the primary bottlenecks in modern model architectures, which is widely referred to as the “memory wall” \[8\]. This bottleneck is frequently overlooked in architectural design, yet it decisively impacts runtime efficiency.

<table>
<caption>Table 2: <strong>Comparison of Memory Access Costs Per Token.</strong> This analysis accounts for the overhead introduced by the residual stream maintenance in the forward pass, excluding the internal I/O of the layer function <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">ℱ</mi><annotation encoding="application/x-tex">\mathcal{F}</annotation></semantics></math>.</caption>
<thead>
<tr>
<th style="text-align: center;">Method</th>
<th style="text-align: center;">Operation</th>
<th style="text-align: center;">Read (Elements)</th>
<th style="text-align: center;">Write (Elements)</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 2: <strong>Comparison of Memory Access Costs Per Token.</strong> This analysis accounts for the overhead introduced by the residual stream maintenance in the forward pass, excluding the internal I/O of the layer function <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">ℱ</mi><annotation encoding="application/x-tex">\mathcal{F}</annotation></semantics></math>.</caption>
<tbody>
<tr>
<td style="text-align: center;">Residual</td>
</tr>
<tr>
<td style="text-align: center;">Connection</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">Residual Merge</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2</mn><mi>C</mi></mrow><annotation encoding="application/x-tex">2C</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>C</mi><annotation encoding="application/x-tex">C</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: center;"><span>2-4</span></td>
<td style="text-align: center;"><strong>Total I/O</strong></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn mathvariant="bold">𝟐</mn><mi mathvariant="bold-italic">𝑪</mi></mrow><annotation encoding="application/x-tex">\mathbf{2C}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝑪</mi><annotation encoding="application/x-tex">\mathbf{C}</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 2: <strong>Comparison of Memory Access Costs Per Token.</strong> This analysis accounts for the overhead introduced by the residual stream maintenance in the forward pass, excluding the internal I/O of the layer function <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">ℱ</mi><annotation encoding="application/x-tex">\mathcal{F}</annotation></semantics></math>.</caption>
<tbody>
<tr>
<td style="text-align: center;">Hyper-</td>
</tr>
<tr>
<td style="text-align: center;">Connections</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">Calculate <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi mathvariant="script">ℋ</mi><mi>l</mi><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi></mrow></msubsup><annotation encoding="application/x-tex">\ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi mathvariant="script">ℋ</mi><mi>l</mi><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi></mrow></msubsup><annotation encoding="application/x-tex">\ensuremath{\mathcal{H}^{\mathrm{post}}_{l}}</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi mathvariant="script">ℋ</mi><mi>l</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">s</mi></mrow></msubsup><annotation encoding="application/x-tex">\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mi>C</mi></mrow><annotation encoding="application/x-tex">nC</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>n</mi><mn>2</mn></msup><mo>+</mo><mn>2</mn><mi>n</mi></mrow><annotation encoding="application/x-tex">n^2+2n</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi mathvariant="script">ℋ</mi><mi>l</mi><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi></mrow></msubsup><annotation encoding="application/x-tex">\ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mi>C</mi><mo>+</mo><mi>n</mi></mrow><annotation encoding="application/x-tex">nC+n</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>C</mi><annotation encoding="application/x-tex">C</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi mathvariant="script">ℋ</mi><mi>l</mi><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi></mrow></msubsup><annotation encoding="application/x-tex">\ensuremath{\mathcal{H}^{\mathrm{post}}_{l}}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>C</mi><mo>+</mo><mi>n</mi></mrow><annotation encoding="application/x-tex">C+n</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mi>C</mi></mrow><annotation encoding="application/x-tex">nC</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi mathvariant="script">ℋ</mi><mi>l</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">s</mi></mrow></msubsup><annotation encoding="application/x-tex">\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mi>C</mi><mo>+</mo><msup><mi>n</mi><mn>2</mn></msup></mrow><annotation encoding="application/x-tex">nC+n^2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mi>C</mi></mrow><annotation encoding="application/x-tex">nC</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: center;">Residual Merge</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2</mn><mi>n</mi><mi>C</mi></mrow><annotation encoding="application/x-tex">2nC</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mi>C</mi></mrow><annotation encoding="application/x-tex">nC</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: center;"><span>2-4</span></td>
<td style="text-align: center;"><strong>Total I/O</strong></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix" mathvariant="bold">(</mo><mn mathvariant="bold">𝟓</mn><mi mathvariant="bold-italic">𝒏</mi><mo mathvariant="bold">+</mo><mn mathvariant="bold">𝟏</mn><mo stretchy="false" form="postfix" mathvariant="bold">)</mo><mi mathvariant="bold-italic">𝑪</mi><mo mathvariant="bold">+</mo><msup><mi mathvariant="bold-italic">𝒏</mi><mn mathvariant="bold">𝟐</mn></msup><mo mathvariant="bold">+</mo><mn mathvariant="bold">𝟐</mn><mi mathvariant="bold-italic">𝒏</mi></mrow><annotation encoding="application/x-tex">\mathbf{(5n+1)C+n^2+2n}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix" mathvariant="bold">(</mo><mn mathvariant="bold">𝟑</mn><mi mathvariant="bold-italic">𝒏</mi><mo mathvariant="bold">+</mo><mn mathvariant="bold">𝟏</mn><mo stretchy="false" form="postfix" mathvariant="bold">)</mo><mi mathvariant="bold-italic">𝑪</mi><mo mathvariant="bold">+</mo><msup><mi mathvariant="bold-italic">𝒏</mi><mn mathvariant="bold">𝟐</mn></msup><mo mathvariant="bold">+</mo><mn mathvariant="bold">𝟐</mn><mi mathvariant="bold-italic">𝒏</mi></mrow><annotation encoding="application/x-tex">\mathbf{(3n+1)C+n^2+2n}</annotation></semantics></math></td>
</tr>
</tbody>
</table>

Focusing on the widely adopted pre-norm Transformer \[36\] architecture, we analyze the I/O patterns inherent to HC. Tab. 2 summarizes the per token memory access overhead in a single residual layer introduced by the $n$-stream residual design. The analysis reveals that HC increases the memory access cost by a factor approximately proportional to $n$. This excessive I/O demand significantly degrades training throughput without the mitigation of fused kernels. Besides, since $\ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}$, $\ensuremath{\mathcal{H}^{\mathrm{post}}_{l}}$, and $\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}$ involve learnable parameters, their intermediate activations are required for backpropagation. This results in a substantial increase in the GPU memory footprint, often necessitating gradient checkpointing to maintain feasible memory usage. Furthermore, HC requires $n$-fold more communication cost in pipeline parallelism \[30\], leading to larger bubbles and decreasing the training throughput.

# 4 Method

## 4.1 Manifold-Constrained Hyper-Connections

Drawing inspiration from the identity mapping principle \[14\], the core premise of *m*HC is to constrain the residual mapping $\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}$ onto a specific manifold. While the original identity mapping ensures stability by enforcing $\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}} = \mathbf{I}$, it fundamentally precludes information exchange within the residual stream, which is critical for maximizing the potential of multi-stream architectures. Therefore, we propose projecting the residual mapping onto a manifold that simultaneously maintains the stability of signal propagation across layers and facilitates mutual interaction among residual streams to preserve the model’s expressivity. To this end, we restrict $\mathcal{H}^{\mathrm{res}}_{l}$ to be a doubly stochastic matrix, which has non-negative entries where both the rows and columns sum to 1. Formally, let $\mathcal{M}^\mathrm{res}$ denote the manifold of doubly stochastic matrices (also known as the Birkhoff polytope). We constrain $\mathcal{H}^{\mathrm{res}}_{l}$ to $\mathcal{P}_{\mathcal{M}^\mathrm{res}}(\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}})$, defined as: $$\begin{equation}
    \mathcal{P}_{\mathcal{M}^\mathrm{res}}(\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}) \coloneq \left\{ \ensuremath{\mathcal{H}^{\mathrm{res}}_{l}} \in \mathbb{R}^{n \times n} \mid \ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}\mathbf{1}_n = \mathbf{1}_n, \ \mathbf{1}^\top_n\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}} = \mathbf{1}^\top_n, \ \ensuremath{\mathcal{H}^{\mathrm{res}}_{l}} \geqslant 0 \right\},
\end{equation}$$ where $\mathbf{1}_n$ represents the $n$-dimensional vector of all ones.

It is worth noting that when $n=1$, the doubly stochastic condition degenerates to the scalar $1$, thereby recovering the original identity mapping. The choice of double stochasticity confers several rigorous theoretical properties beneficial for large-scale model training:

1.  **Norm Preservation:** The spectral norm of a doubly stochastic matrix is bounded by 1 (i.e., $\|\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}\|_2 \le 1$). This implies that the learnable mapping is non-expansive, effectively mitigating the gradient explosion problem.

2.  **Compositional Closure:** The set of doubly stochastic matrices is closed under matrix multiplication. This ensures that the composite residual mapping across multiple layers, $\prod_{i=1}^{L-l}\mathcal{H}_{L-i}^{\mathrm{res}}$, remains doubly stochastic, thereby preserving stability throughout the entire depth of the model.

3.  **Geometric Interpretation via the Birkhoff Polytope:** The set $\mathcal{M}^\mathrm{res}$ forms the Birkhoff polytope, which is the convex hull of the set of permutation matrices. This provides a clear geometric interpretation: the residual mapping acts as a convex combination of permutations. Mathematically, the repeated application of such matrices tends to increase the mixing of information across streams monotonically, effectively functioning as a robust feature fusion mechanism.

Additionally, we impose non-negativity constraints on the input mappings $\ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}$ and output mappings $\ensuremath{\mathcal{H}^{\mathrm{post}}_{l}}$. This constrain prevents signal cancellation arising from the composition of positive and negative coefficients, which can also be considered as a special manifold projection.

## 4.2 Parameterization and Manifold Projection

In this section, we detail the calculation process of $\ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}, \ensuremath{\mathcal{H}^{\mathrm{post}}_{l}}, \text{and } \ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}$ in *m*HC. Given the input hidden matrix $\mathbf{x}_l \in \mathbb{R}^{n \times C}$ at the $l$-th layer, we first flatten it into a vector $\vec{\mathbf{x}}_l = \text{vec}(\mathbf{x}_l) \in \mathbb{R}^{1\times nC}$ to preserve full context information. Then, we follow the original HC formulation to get the dynamic mappings and the static mappings as follows: $$\begin{equation}
    \begin{cases}
        \vec{\mathbf{x}}'_l = \text{RMSNorm}(\vec{\mathbf{x}}_l) \\
        \ensuremath{\tilde{\mathcal{H}}^{\mathrm{pre}}_{l}} = \alpha_l^\mathrm{pre} \cdot (\vec{\mathbf{x}}'_l\varphi^\mathrm{pre}_l) + \mathbf{b}_l^\mathrm{pre} \\
        \ensuremath{\tilde{\mathcal{H}}^{\mathrm{post}}_{l}} = \alpha_l^\mathrm{post} \cdot (\vec{\mathbf{x}}'_l\varphi^\mathrm{post}_l) + \mathbf{b}_l^\mathrm{post} \\
        \ensuremath{\tilde{\mathcal{H}}^{\mathrm{res}}_{l}} = \alpha_l^\mathrm{res} \cdot \text{mat}(\vec{\mathbf{x}}'_l\varphi^\mathrm{res}_l) + \mathbf{b}_l^\mathrm{res}, \\
    \end{cases}
\end{equation}$$ where $\varphi^\mathrm{pre}_l, \varphi^\mathrm{post}_l \in \mathbb{R}^{nC \times n}$ and $\varphi^\mathrm{res}_l \in \mathbb{R}^{nC \times n^2}$ are linear projections for dynamic mappings and $\text{mat}(\cdot)$ is a reshape function from $\mathbb{R}^{1\times n^2}$ to $\mathbb{R}^{n\times n}$.

Then, the final constrained mappings are obtained via: $$\begin{equation}
    \begin{cases}
        \ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}} = \sigma(\ensuremath{\tilde{\mathcal{H}}^{\mathrm{pre}}_{l}}) \\
        \ensuremath{\mathcal{H}^{\mathrm{post}}_{l}} = 2\sigma(\ensuremath{\tilde{\mathcal{H}}^{\mathrm{post}}_{l}}) \\
        \ensuremath{\mathcal{H}^{\mathrm{res}}_{l}} = \text{Sinkhorn-Knopp}(\ensuremath{\tilde{\mathcal{H}}^{\mathrm{res}}_{l}}),
    \end{cases}
\end{equation}$$ where $\sigma(\cdot)$ denotes the Sigmoid function. The $\text{Sinkhorn-Knopp}(\cdot)$ operator firstly makes all elements to be positive via an exponent operator and then conducts iterative normalization process that alternately rescales rows and columns to sum to 1. Specifically, given a positive matrix $\mathbf{M}^{(0)} = \exp(\ensuremath{\tilde{\mathcal{H}}^{\mathrm{res}}_{l}})$ as the start point, the normalization iteration proceeds as: $$\begin{equation}
    \mathbf{M}^{(t)} = \mathcal{T}_r\left(\mathcal{T}_c(\mathbf{M}^{(t-1)})\right),
\end{equation}$$ where $\mathcal{T}_r$ and $\mathcal{T}_c$ denote row and column normalization, respectively. This process converges to a doubly stochastic matrix $\ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}=\mathbf{M}^{(t_{\text{max}})}$ as $t_{\text{max}} \to \infty$. We choose $t_{\text{max}}=20$ as a practical value in our experiments.

## 4.3 Efficient Infrastructure Design

In this section, we detail the infrastructure design tailored for *m*HC. Through rigorous optimization, we implement *m*HC (with $n = 4$) in large-scale models with a marginal training overhead of only 6.7%.

### 4.3.1 Kernel Fusion

Observing that RMSNorm in *m*HC imposes significant latency when operating on the high-dimensional hidden state $\vec{\mathbf{x}}_l \in \mathbb{R}^{1\times nC}$, we reorder the dividing-by-norm operation to follow the matrix multiplication. This optimization maintains mathematical equivalence while improving efficiency. Furthermore, we employ mixed-precision strategies to maximize numerical accuracy without compromising speed, and fuse multiple operations with shared memory access into unified compute kernels to reduce memory bandwidth bottlenecks. Based on the inputs and parameters detailed in Eq. (10) to  (13), we implement three specialized *m*HC kernels to compute $\mathcal{H}^{\mathrm{pre}}_{l}$, $\mathcal{H}^{\mathrm{post}}_{l}$, and $\mathcal{H}^{\mathrm{res}}_{l}$. In these kernels, the biases and linear projections are consolidated into $\mathbf{b}_l$ and $\varphi_l$, and the RMSNorm weight is also absorbed in $\varphi_l$.

- Eq. (14) to (15): We develop a unified kernel that fuses two scans on $\vec{\mathbf{x}}_l$, leveraging matrix multiplication units to maximize memory bandwidth utilization. The backward pass—comprising two matrix multiplications—is similarly consolidated into a single kernel, eliminating redundant reloading of $\vec{\mathbf{x}}_l$. Both kernels feature a finely tuned pipeline (load, cast, compute, store) to efficiently handle mixed-precision processing.

- Eq. (16) to  (18): These lightweight operations on small coefficients are opportunistically fused into a single kernel, significantly reducing kernel launch overhead.

- Eq. (19): We implement the Sinkhorn-Knopp iteration within a single kernel. For the backward pass, we derive a custom backward kernel that recomputes the intermediate results on-chip and traverses the entire iteration.

$$\begin{align}
    \varphi_l                                                                      &: \text{tfloat32}          &&[nC, n^2+2n]                                                              \\
    \vec{\mathbf{x}}_l                                                                      &: \text{bfloat16}          &&[1, nC]                                                                      \\
    \alpha_l^\mathrm{pre}, \alpha_l^\mathrm{post}, \alpha_l^\mathrm{res}                                                    &: \text{float32}           &&\text{Scalars}                                                          \\
    \mathbf{b}_l                                                                      &: \text{float32}           &&[1, n^2+2n]                                                                  \\
    \left[{\ensuremath{\tilde{\tilde{\mathcal{H}}}^{\mathrm{pre}}_{l}}}, {\ensuremath{\tilde{\tilde{\mathcal{H}}}^{\mathrm{post}}_{l}}}, {\ensuremath{\tilde{\tilde{\mathcal{H}}}^{\mathrm{res}}_{l}}}\right]   &: \text{float32}           &&= \vec{\mathbf{x}}_l\varphi_l                                                  \\
    r                                                                               &: \text{float32}           &&= \left\|\vec{\mathbf{x}}_l\right\|_2 / \sqrt{nC}                                                       \\
    \left[\ensuremath{\tilde{\mathcal{H}}^{\mathrm{pre}}_{l}}, \ensuremath{\tilde{\mathcal{H}}^{\mathrm{post}}_{l}}, \ensuremath{\tilde{\mathcal{H}}^{\mathrm{res}}_{l}}\right]         &: \text{float32}           &&= 1/r \left[\alpha_l^\mathrm{pre}{\ensuremath{\tilde{\tilde{\mathcal{H}}}^{\mathrm{pre}}_{l}}}, \alpha_l^\mathrm{post}{\ensuremath{\tilde{\tilde{\mathcal{H}}}^{\mathrm{post}}_{l}}}, \alpha_l^\mathrm{res}{\ensuremath{\tilde{\tilde{\mathcal{H}}}^{\mathrm{res}}_{l}}}\right] + \mathbf{b}_l \\
    \ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}                                                                      &: \text{float32}           &&= \sigma\left(\ensuremath{\tilde{\mathcal{H}}^{\mathrm{pre}}_{l}}\right)                                   \\
    \ensuremath{\mathcal{H}^{\mathrm{post}}_{l}}                                                                      &: \text{float32}           &&= 2\sigma\left(\ensuremath{\tilde{\mathcal{H}}^{\mathrm{post}}_{l}}\right)                                  \\
    \ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}                                                                      &: \text{float32}           &&= \text{Sinkhorn-Knopp}\left(\ensuremath{\tilde{\mathcal{H}}^{\mathrm{res}}_{l}}\right)
\end{align}$$

Using the coefficients derived from the aforementioned kernels, we introduce two additional kernels to apply these mappings: one for $\mathcal{F}_{\mathrm{pre}}\coloneq \ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}\mathbf{x}_l$ and another for $\mathcal{F}_{\mathrm{post,res}}\coloneq \ensuremath{\mathcal{H}^{\mathrm{res}}_{l}}\mathbf{x}_l+\mathcal{H}_{l}^{\mathrm{post}\, \top}\mathcal{F}(\cdot,\cdot)$. Through fusing the application of $\mathcal{H}^{\mathrm{post}}_{l}$ and $\mathcal{H}^{\mathrm{res}}_{l}$ with residual merging, we reduce the number of elements read from $(3n+1)C$ to $(n+1)C$ and the number of elements written from $3nC$ to $nC$ for this kernel. We efficiently implement the majority of kernels (excluding Eq. (14) to  (15)) using TileLang \[38\]. This framework streamlines the implementation of kernels with complex calculation process and allows us to fully utilize the memory bandwidth with minimal engineering effort.

### 4.3.2 Recomputing

The $n$-stream residual design introduces substantial memory overhead during training. To mitigate this, we discard the intermediate activations of the *m*HC kernels after the forward pass and recompute them on-the-fly in the backward pass, through re-executing the *m*HC kernels without the heavy layer function $\mathcal{F}$. Consequently, for a block of $L_r$ consecutive layers, we need only store the input $\mathbf{x}_{l_0}$ to the first layer. Excluding lightweight coefficients while accounting for the pre-norm with in $\mathcal{F}$, Tab.  3 summarizes the intermediate activations preserved for the backward pass.

| Activations | $\mathbf{x}_{l_0}$ | $\mathcal{F}(\ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}\mathbf{x}_l, \mathcal{W}_l)$ | $\mathbf{x}_{l}$ | $\ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}\mathbf{x}_l$ | $\text{RMSNorm}(\ensuremath{\mathcal{H}^{\mathrm{pre}}_{l}}\mathbf{x}_l)$ |
|:--:|:--:|:--:|:--:|:--:|:--:|
| Size (Elements) | $nC$ | $C$ | $nC$ | $C$ | $C$ |
| Stored Method | Every $L_r$ layers | Every layer | Transient inside $L_r$ layers |  |  |

Table 3: **Stored and Recomputed Intermediate Activations** We list per token activation preserved for the backward pass and the transient activation recomputed in $L_r$ consecutive layers. Layer $l_0$ represents the first layer in $L_r$ layers and layer $l$ is in $[l_0, l_0+L_r-1]$.

Since *m*HC kernels recomputation is performed for blocks of $L_r$ consecutive layers, given a total of $L$ layers, we must persistently store the first layer input $\mathbf{x}_{l_0}$ for all $\lceil\tfrac{L}{L_r}\rceil$ blocks for the backward pass. In addition to this resident memory, the recomputation process introduces a transient memory overhead of $(n+2)C\times L_r$ elements for the active block, which determines the peak memory usage during backpropagation. Consequently, we determine the optimal block size $L_r^*$ by minimizing the total memory footprint corresponded to $L_r$: $$\begin{equation}
L_r^* = \arg\min_{L_r} \left[ nC\times \left\lceil\frac{L}{L_r}\right\rceil + (n+2)C\times L_r \right] \approx \sqrt{\frac{nL}{n+2}}.
\end{equation}$$

Furthermore, pipeline parallelism in large-scale training imposes a constraint: recomputation blocks must not cross pipeline stage boundaries. Observing that the theoretical optimum $L_r^*$ typically aligns with the number of layers per pipeline stage, we choose to synchronize the recomputation boundaries with the pipeline stages.

### 4.3.3 Overlapping Communication in DualPipe

In large-scale training, pipeline parallelism is the standard practice for mitigating parameter and gradient memory footprints. Specifically, we adopt the DualPipe schedule \[23\], which effectively overlaps scale-out interconnected communication traffic, such as those in expert and pipeline parallelism. However, compared to the single-stream design, the proposed $n$-stream residual in *m*HC incurs substantial communication latency across pipeline stages. Furthermore, at stage boundaries, the recomputation of *m*HC kernels for all $L_r$ layers introduces non-negligible computational overhead. To address these bottlenecks, we extend the DualPipe schedule (see Fig. 4) to facilitate improved overlapping of communication and computation at pipeline stage boundaries.

![](images/4d8afc4a98c0559b917c51ca7a6060b352b84617d7e5e99ed47c14fcf8f657c7.webp)

Figure 4: **Communication-Computation Overlapping for *m*HC.** We extend the DualPipe schedule to handle the overhead introduced by *m*HC. Lengths of each block are illustrative only and do not represent actual duration. (F), (B), (W) refers to forward pass, backward pass, weight gradient computation, respectively. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi mathvariant="script">ℱ</mi><mi mathvariant="normal">A</mi></msup><mspace width="0.222em"></mspace><mtext mathvariant="normal">and</mtext><mspace width="0.222em"></mspace><msup><mi mathvariant="script">ℱ</mi><mi mathvariant="normal">M</mi></msup></mrow><annotation encoding="application/x-tex">\mathcal{F}^{\mathrm{A}}\ \text{and}\ \mathcal{F}^{\mathrm{M}}</annotation></semantics></math> represents kernels corresponded to Attention and MLP, respectively.

Notably, to prevent blocking the communication stream, we execute the $\mathcal{F}_{\mathrm{post,res}}$ kernels of MLP (i.e. FFN) layers on a dedicated high-priority compute stream. We further refrain from employing persistent kernels for long-running operations in attention layers, thereby preventing extended stalls. This design enables the preemption of overlapped attention computations, allowing for flexible scheduling while maintaining high utilization of the compute device’s processing units. Furthermore, the recomputation process is decoupled from pipeline communication dependencies, as the initial activation of each stage $\mathbf{x}_{l_0}$ is already cached locally.

# 5 Experiments

## 5.1 Experimental Setup

We validate the proposed method via language model pre-training, conducting a comparative analysis between the baseline, HC, and our proposed *m*HC. Utilizing MoE architectures inspired by DeepSeek-V3 \[23\], we train four distinct model variants to cover different evaluation regimes. Specifically, the expansion rate $n$ for both HC and *m*HC is set to 4. Our primary focus is a 27B model trained with a dataset size proportional to its parameters, which serves as the subject for our system-level main results. Expanding on this, we analyze the compute scaling behavior by incorporating smaller 3B and 9B models trained with proportional data, which allows us to observe performance trends across varying compute. Additionally, to specifically investigate the token scaling behavior, we train a separate 3B model on a fixed corpus of 1 trillion tokens. Detailed model configurations and training hyper-parameters are provided in Appendix A.1.

## 5.2 Main Results

![](images/eece5b28d12ffa4a2551f166a12d5d82510a4ed35af0a5ef904261c8bd96156f.webp)

Figure 5: **Training Stability of Manifold-Constrained Hyper-Connections (*m*HC).** This figure illustrates (a) the absolute training loss gap of *m*HC and HC relative to the baseline, and (b) the gradient norm of the three methods. All experiments utilize the 27B model. The results demonstrate that *m*HC exhibits improved stability in terms of both loss and gradient norm.

l \| Y Y Y Y Y Y Y Y **Benchmark** & BBH & DROP & GSM8K & HellaSwag & MATH & MMLU & PIQA & TriviaQA\
**(Metric)** & (EM) & (F1) & (EM) & (Acc.) & (EM) & (Acc.) & (Acc.) & (EM)\
**\# Shots** & 3-shot & 3-shot & 8-shot & 10-shot & 4-shot & 5-shot & 0-shot & 5-shot\
**27B Baseline** & 43.8 & 47.0 & 46.7 & 73.7 & 22.0 & 59.0 & 78.5 & 54.3\
**27B w/ HC** & 48.9 & 51.6 & 53.2 & 74.3 & **26.4** & 63.0 & 79.9 & 56.3\
**27B w/ *m*HC** & **51.0** & **53.9** & **53.8** & **74.7** & 26.0 & **63.4** & **80.5** & **57.6**\

We begin by examining the training stability and convergence of the 27B models. As illustrated in Fig. 5 (a), *m*HC effectively mitigates the training instability observed in HC, achieving a final loss reduction of 0.021 compared to the baseline. This improved stability is further corroborated by the gradient norm analysis in Fig. 5 (b), where *m*HC exhibits significantly better behavior than HC, maintaining a stable profile comparable to the baseline.

Tab. 4 presents the downstream performance across a diverse set of benchmarks \[27, 12, 16, 17, 29, 19\]. *m*HC yields comprehensive improvements, consistently outperforming the baseline and surpassing HC on the majority of tasks. Notably, compared to HC, *m*HC further enhances the model’s reasoning capabilities, delivering performance gains of 2.1% on BBH \[4\] and 2.3% on DROP \[9\].

## 5.3 Scaling Experiments

![](images/e94fb6d5269371a8de1677d4ed8653efbb03ac0bacca1a5a20fecc492686b2ee.webp)

Figure 6: **Scaling properties of *m*HC compared to the Baseline.** **(a) Compute Scaling Curve.** Solid lines depict the performance gap across different compute budgets. Each point represents a specific compute-optimal configuration of model size and dataset size, scaling from 3B and 9B to 27B parameters. **(b) Token Scaling Curve.** Trajectory of the 3B model during training. Each point represents the model’s performance at different training tokens. Detailed architectures and training configurations are provided in Appendix A.1.

To assess the scalability of our approach, we report the relative loss improvement of *m*HC against the baseline across different scales. In Fig. 6 (a), we plot the compute scaling curve spanning 3B, 9B, and 27B parameters. The trajectory indicates that the performance advantage is robustly maintained even at higher computational budgets, showing only marginal attenuation. Furthermore, we examine the within-run dynamics in Fig. 6 (b), which presents the token scaling curve for the 3B model. Collectively, these findings validate the effectiveness of *m*HC in large-scale scenarios. This conclusion is further corroborated by our in-house large-scale training experiments.

## 5.4 Stability Analysis

![](images/6b66556edfa4eba1d5e70208cfc496b3c782bc223c4c12bd092d8900ef8c4ff0.webp)

Figure 7: **Propagation Stability of Manifold-Constrained Hyper-Connections (*m*HC).** This figure illustrates the propagation dynamics of (a) the single-layer mapping <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="script">𝒫</mi><msup><mi mathvariant="script">ℳ</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">s</mi></mrow></msup></msub><mo stretchy="false" form="prefix">(</mo><msubsup><mi mathvariant="script">ℋ</mi><mi>l</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">s</mi></mrow></msubsup><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\mathcal{P}_{\mathcal{M}^{\mathrm{res}}}(\mathcal{H}^{\mathrm{res}}_l)</annotation></semantics></math> and (b) the composite mapping <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msubsup><mo>∏</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mrow><mi>L</mi><mo>−</mo><mi>l</mi></mrow></msubsup><msub><mi mathvariant="script">𝒫</mi><msup><mi mathvariant="script">ℳ</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">s</mi></mrow></msup></msub><mo stretchy="false" form="prefix">(</mo><msubsup><mi mathvariant="script">ℋ</mi><mrow><mi>L</mi><mo>−</mo><mi>i</mi></mrow><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">s</mi></mrow></msubsup><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\prod_{i=1}^{L-l}\mathcal{P}_{\mathcal{M}^{\mathrm{res}}}(\mathcal{H}_{L-i}^{\mathrm{res}})</annotation></semantics></math> within the 27B model. The results demonstrate that *m*HC significantly enhances propagation stability compared to HC.

![](images/3b0739261cb92f0a34052b040775cea6633e16e6d4d7e554ec91585e94f695eb.webp)

Figure 8: **Visualizations of Learnable Mappings.** This figure displays representative single-layer and composite mappings for HC (first row) and *m*HC (second row). Each matrix is computed by averaging over all tokens within a selected sequence. The labels annotated along the y-axis and x-axis indicate the forward signal gain (row sum) and the backward gradient gain (column sum), respectively.

Similar to Fig. 3, Fig. 7 illustrates the propagation stability of *m*HC. Ideally, the single-layer mapping satisfies the doubly stochastic constraint, implying that both the forward signal gain and the backward gradient gain should equal to 1. However, practice implementations utilizing the Sinkhorn-Knopp algorithm must limit the number of iterations to achieve computational efficiency. In our settings, we use 20 iterations to obtain an approximate solution. Consequently, as shown in Fig. 7(a), the backward gradient gain deviates slightly from 1. In the composite case shown in Fig. 7(b), the deviation increases but remains bounded, reaching a maximum value of approximately 1.6. Notably, compared to the maximum gain magnitude of nearly 3000 in HC, *m*HC significantly reduces it by three orders of magnitude. These results demonstrate that *m*HC significantly enhances propagation stability compared to HC, ensuring stable forward signal and backward gradient flows. Additionally, Fig. 8 displays representative mappings. We observe that for HC, when the maximum gain is large, other values also tend to be significant, which indicates general instability across all propagation paths. In contrast, *m*HC consistently yields stable results.

# 6 Conclusion and Outlook

In this paper, we identify that while expanding the width of residual stream and diversifying connections yields performance gains as proposed in Hyper-Connections (HC), the unconstrained nature of these connections leads to signal divergence. This disruption compromises the conservation of signal energy across layers, inducing training instability and hindering the scalability of deep networks. To address these challenges, we introduce **Manifold-Constrained Hyper-Connections** (***m*HC**), a generalized framework that projects the residual connection space onto a specific manifold. By employing the Sinkhorn-Knopp algorithm to enforce a doubly stochastic constraint on residual mappings, *m*HC transforms signal propagation into a convex combination of features. Empirical results confirm that *m*HC effectively restores the identity mapping property, enabling stable large-scale training with superior scalability compared to conventional HC. Crucially, through efficient infrastructure-level optimizations, *m*HC delivers these improvements with negligible computational overhead.

As a generalized extension of the HC paradigm, *m*HC opens several promising avenues for future research. Although this work utilizes doubly stochastic matrices to ensure stability, the framework accommodates the exploration of diverse manifold constraints tailored to specific learning objectives. We anticipate that further investigation into distinct geometric constraints could yield novel methods that better optimize the trade-off between plasticity and stability. Furthermore, we hope *m*HC rejuvenates community interest in macro-architecture design. By deepening the understanding of how topological structures influence optimization and representation learning, *m*HC will help address current limitations and potentially illuminate new pathways for the evolution of next-generation foundational architectures.

## References

[1] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Thomas Hennigan, Eric Noland, Katherine Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karén Simonyan, Erich Elsen, Oriol Vinyals, Jack Rae, and Laurent Sifre. An empirical analysis of compute-optimal large language model training. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh, editors, *Advances in Neural Information Processing Systems*, volume 35, pages 30016–30030. Curran Associates, Inc., 2022.

[2] Rupesh K Srivastava, Klaus Greff, and Jürgen Schmidhuber. Training very deep networks. In C. Cortes, N. Lawrence, D. Lee, M. Sugiyama, and R. Garnett, editors, *Advances in Neural Information Processing Systems*, volume 28. Curran Associates, Inc., 2015.

[3] Joshua Ainslie, James Lee-Thorp, Michiel De Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. Gqa: Training generalized multi-query transformer models from multi-head checkpoints. , 2023.

[4] Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V Le, Ed H Chi, Denny Zhou, et al. Challenging big-bench tasks and whether chain-of-thought can solve them. , 2022.

[5] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. , 33:1877–1901, 2020.

[6] Yekun Chai, Shuo Jin, and Xinwen Hou. Highway transformer: Self-gating enhanced self-attentive networks. In Dan Jurafsky, Joyce Chai, Natalie Schluter, and Joel Tetreault, editors, *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pages 6887–6900, Online, July 2020. Association for Computational Linguistics.

[7] François Chollet. Xception: Deep learning with depthwise separable convolutions. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 1251–1258, 2017.

[8] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2022.

[9] Dheeru Dua, Yizhong Wang, Pradeep Dasigi, Gabriel Stanovsky, Sameer Singh, and Matt Gardner. A reading comprehension benchmark requiring discrete reasoning over paragraphs. In Jill Burstein, Christy Doran, and Thamar Solorio, editors, *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, NAACL-HLT 2019, Minneapolis, MN, USA, June 2-7, 2019, Volume 1 (Long and Short Papers)*, pages 2368–2378. Association for Computational Linguistics, 2019.

[10] Yanwen Fang, Yuxi CAI, Jintai Chen, Jingyu Zhao, Guangjian Tian, and Guodong Li. Cross-layer retrospective retrieving via layer attention. In *The Eleventh International Conference on Learning Representations*, 2023.

[11] William Fedus, Barret Zoph, and Noam Shazeer. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. , 23(120):1–39, 2022.

[12] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. , 2021.

[13] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 770–778, 2016.

[14] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Identity mappings in deep residual networks. In *European conference on computer vision*, pages 630–645. Springer, 2016.

[15] Mike Heddes, Adel Javanmard, Kyriakos Axiotis, Gang Fu, Mohammadhossein Bateni, and Vahab Mirrokni. Deepcrossattention: Supercharging transformer residual connections. In *Forty-second International Conference on Machine Learning*, 2025.

[16] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. : Can a machine really finish your sentence? In Anna Korhonen, David R. Traum, and Lluı́s Màrquez, editors, *Proceedings of the 57th Conference of the Association for Computational Linguistics, ACL 2019, Florence, Italy, July 28- August 2, 2019, Volume 1: Long Papers*, pages 4791–4800. Association for Computational Linguistics, 2019.

[17] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. , 2021.

[18] Gao Huang, Zhuang Liu, Laurens Van Der Maaten, and Kilian Q Weinberger. Densely connected convolutional networks. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 4700–4708, 2017.

[19] Mandar Joshi, Eunsol Choi, Daniel Weld, and Luke Zettlemoyer. riviaQA: A large scale distantly supervised challenge dataset for reading comprehension. In Regina Barzilay and Min-Yen Kan, editors, *Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 1601–1611, Vancouver, Canada, July 2017. Association for Computational Linguistics.

[20] Gustav Larsson, Michael Maire, and Gregory Shakhnarovich. Fractalnet: Ultra-deep neural networks without residuals. , 2016.

[21] Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. Gshard: Scaling giant models with conditional computation and automatic sharding. , 2020.

[22] Aixin Liu, Bei Feng, Bin Wang, Bingxuan Wang, Bo Liu, Chenggang Zhao, Chengqi Dengr, Chong Ruan, Damai Dai, Daya Guo, et al. Deepseek-v2: A strong, economical, and efficient mixture-of-experts language model. , 2024.

[23] Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. , 2024.

[24] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. , 2017.

[25] Brian Mak and Jeffrey Flanigan. Residual matrix transformers: Scaling the size of the residual stream. , 2025.

[26] Gaurav Menghani, Ravi Kumar, and Sanjiv Kumar. urel: Learned augmented residual layer. In *Forty-second International Conference on Machine Learning*, 2025.

[27] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. , 2020.

[28] Matteo Pagliardini, Amirkeivan Mohtashami, François Fleuret, and Martin Jaggi. Denseformer: Enhancing information flow in transformers via depth weighted averaging. In *The Thirty-eighth Annual Conference on Neural Information Processing Systems*, 2024.

[29] Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. reasoning about physical commonsense in natural language. In *The Thirty-Fourth AAAI Conference on Artificial Intelligence, AAAI 2020, The Thirty-Second Innovative Applications of Artificial Intelligence Conference, IAAI 2020, The Tenth AAAI Symposium on Educational Advances in Artificial Intelligence, EAAI 2020, New York, NY, USA, February 7-12, 2020*, pages 7432–7439. AAAI Press, 2020.

[30] Penghui Qi, Xinyi Wan, Guangxing Huang, and Min Lin. Zero bubble (almost) pipeline parallelism. In *The Twelfth International Conference on Learning Representations*, 2024.

[31] Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. , 2017.

[32] Noam Shazeer. Fast transformer decoding: One write-head is all you need. , 2019.

[33] Richard Sinkhorn and Paul Knopp. Concerning nonnegative matrices and doubly stochastic matrices. , 21(2):343–348, 1967.

[34] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. , 568:127063, 2024.

[35] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. Llama: Open and efficient foundation language models. , 2023.

[36] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. , 30, 2017.

[37] Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, and Damai Dai. Auxiliary-loss-free load balancing strategy for mixture-of-experts. , 2024.

[38] Lei Wang, Yu Cheng, Yining Shi, Zhengju Tang, Zhiwen Mo, Wenhao Xie, Lingxiao Ma, Yuqing Xia, Jilong Xue, Fan Yang, et al. Tilelang: A composable tiled programming model for ai systems. , 2025.

[39] Da Xiao, Qingye Meng, Shengping Li, and Xingyuan Yuan. Muddformer: Breaking residual bottlenecks in transformers via multiway dynamic dense connections. , 2025.

[40] Saining Xie, Ross Girshick, Piotr Dollár, Zhuowen Tu, and Kaiming He. Aggregated residual transformations for deep neural networks. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 1492–1500, 2017.

[41] Shufang Xie, Huishuai Zhang, Junliang Guo, Xu Tan, Jiang Bian, Hany Hassan Awadalla, Arul Menezes, Tao Qin, and Rui Yan. Residual: Transformer with dual residual connections, 2023.

[42] Fisher Yu, Dequan Wang, Evan Shelhamer, and Trevor Darrell. Deep layer aggregation. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 2403–2412, 2018.

[43] Biao Zhang and Rico Sennrich. Root mean square layer normalization. , 32, 2019.

[44] Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, and Xun Zhou. Hyper-connections. , 2024.

# A Appendix

## A.1 Detailed Model Specifications and Hyper-parameters.

l \| Y Y Y \| Y **Attribute** & 3B & 9B & 27B & 3B\
& & & & 1T Tokens\
Vocab Params & 331M & 496M & 662M & 331M\
Active Params & 612M & 1.66B & 4.14B & 612M\
Total Params & 2.97B & 9.18B & 27.0B & 2.97B\
Layers & 12 & 18 & 30 & 12\
Leading Dense Layers & 1 & 1\
Routed Experts & 64 & 64 & 72 & 64\
Active Experts & 6 & 6\
Shared Experts & 2 & 2\
Dimension & 1280 & 1920 & 2560 & 1280\
FFN Dimension & 896 & 1280 & 1536 & 896\
Load Balancing Method & Loss-Free \[37\] & Loss-Free\
Attention Heads & 16 & 24 & 32 & 16\
Attention Dimension & 128 & 128\
Attention Variant & MLA \[22\] & MLA\
KV Rank & 512 & 512\
Position Embedding & RoPE \[34\] & RoPE\
RoPE Dimension & 64 & 64\
RoPE $\theta$ & 10000 & 10000\
Layer Norm Type & RMSNorm \[43\] & RMSNorm\
Layer Norm $\varepsilon$ & 1e-20 & 1e-20\
*m*HC/HC Expansion Rate $n$ & 4 & 4\
*m*HC/HC Gating Factor Init $\alpha$ & 0.01 & 0.01\
*m*HC Sinkhorn-Knopp $t_{\text{max}}$ & 20 & 20\
Sequence Length & 4096 & 4096\
Vocab Size & 129280 & 129280\
Batch Size & 320 & 512 & 1280 & 2560\
Training Steps & 30000 & 50000 & 50000 & 100000\
Training Tokens & 39.3B & 105B & 262B & 1.05T\
Warmup Steps & 2000 & 2000\
Optimizer & AdamW \[24\] & AdamW\
AdamW Betas & (0.9, 0.95) & (0.9, 0.95)\
AdamW $\varepsilon$ & 1e-20 & 1e-20\
Base Learning Rate & 8.6e-4 & 5.9e-4 & 4.0e-4 & 9.0e-4\
Lr Scheduler & Step & Step\
Lr Decay Step Ratio & \[0.8 $\times$, 0.9 $\times$\] & \[0.8 $\times$, 0.9 $\times$\]\
Lr Decay Rate & \[0.316, 0.1\] & \[0.316, 0.1\]\
Weight Decay & 0.1 & 0.1\
