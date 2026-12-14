---
id: zai:glm-130b-an-open-bilingual-pre-trained-model
title: GLM-130B: An Open Bilingual Pre-trained Model
source_url: https://arxiv.org/abs/2210.02414v2
source_sha256: 82d5b9634b3d2601b3eb494dcc9e2189132f5d6e479233b91c7ce411dbdfcfa4
arxiv_id: 2210.02414
arxiv_version: v2
arxiv_eprint_sha256: 1b6ddeddab910bd5bdffc94f833c143ca5823147cd9e4e622b60f1ee9f9481ee
arxiv_main_tex: main.tex
---
# GLM-130B: An Open Bilingual Pre-trained Model

\
**Aohan Zeng$^{\diamond \dagger*}$, Xiao Liu$^{\diamond \dagger*}$, Zhengxiao Du$^{\diamond\dagger}$, Zihan Wang$^{\diamond}$, Hanyu Lai$^\diamond$, Ming Ding$^\diamond$,\
**Zhuoyi Yang$^\diamond$, Yifan Xu$^\diamond$, Wendi Zheng$^\diamond$, Xiao Xia$^\diamond$, Weng Lam Tam$^{\diamond\mathsection}$, Zixuan Ma$^\diamond$,\
**Yufei Xue$^\mathsection$, Jidong Zhai$^\diamond$, Wenguang Chen$^\diamond$, Peng Zhang$^\mathsection$, Yuxiao Dong$^{\diamond\ddagger}$, Jie Tang$^{\diamond\ddagger}$\
\******
\
Tsinghua University$^\diamond$ Zhipu.AI$^\mathsection$

**Abstract**

We introduce GLM-130B, a bilingual (English and Chinese) pre-trained language model with 130 billion parameters. It is an attempt to open-source a 100B-scale model at least as good as GPT-3 (davinci) and unveil how models of such a scale can be successfully pre-trained. Over the course of this effort, we face numerous unexpected technical and engineering challenges, particularly on loss spikes and divergence. In this paper, we introduce the training process of GLM-130B including its design choices, training strategies for both efficiency and stability, and engineering efforts. The resultant GLM-130B model offers significant outperformance over GPT-3 175B (davinci) on a wide range of popular English benchmarks while the performance advantage is not observed in OPT-175B and BLOOM-176B. It also consistently and significantly outperforms ERNIE TITAN 3.0 260B—the largest Chinese language model—across related benchmarks. Finally, we leverage a unique scaling property of GLM-130B to reach INT4 quantization without post training, with almost no performance loss, making it the first among 100B-scale models and more importantly, allowing its effective inference on 4$\times$RTX 3090 (24G) or 8$\times$RTX 2080 Ti (11G) GPUs, the most affordable GPUs required for using 100B-scale models. The GLM-130B model weights are publicly accessible and its code, training logs, related toolkit, and lessons learned are open-sourced at <https://github.com/THUDM/GLM-130B/>. [^1]

### 1 Introduction

Large language models (LLMs), particularly those with over 100 billion (100B) parameters \[12, 107, 81, 18, 117\], have presented attractive scaling laws \[121\], where emergent zero-shot and few-shot capabilities suddenly arose. Among them, GPT-3 \[12\] with 175B parameters pioneers the study of 100B-scale LLMs by strikingly generating better performance with 32 labeled examples than the fully-supervised BERT-Large model on a variety of benchmarks. However, both GPT-3 (and many other closed-sourced 100B-scale ones)—the model itself—and how it can be trained, have been thus far intransparent to the public. It is of critical value to train a high-quality LLM of such scale with both the model and training process shared with everyone. We thus *aim to pre-train an open and highly-accurate 100B-scale model* with ethical concerns in mind. Over the course of our attempt, we have come to realize that pre-training a dense LLM at such a scale raises numerous unexpected technical and engineering challenges compared to training 10B-scale models, in terms of pre-training efficiency, stability, and convergence. Similar difficulties have also been concurrently observed in training OPT-175B \[133\] and BLOOM-176B \[94\], further demonstrating the significance of GPT-3 as a pioneer study.

![](images/415612c6f5079b4af89b0a79e9ea044fb8f4e9e140105751e48b429356ef14aa.webp)

Figure 1: A summary of the performance evaluation and ethical studies.

<table>
<caption>Table 1: A comparison between GLM-130B and other 100B-scale LLMs and PaLM 540B. (LN: layer norm.; FPF: floating-point format; MIP: multi-task instruction pre-training; CN : Chinese)</caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;">Architecture &amp; Data</th>
<th style="text-align: center;">Training</th>
<th style="text-align: center;">Inference</th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>3-5</span> (l)<span>6-7</span> (l)<span>8-9</span> Model</td>
<td style="text-align: center;"><table>
<caption>Table 1: A comparison between GLM-130B and other 100B-scale LLMs and PaLM 540B. (LN: layer norm.; FPF: floating-point format; MIP: multi-task instruction pre-training; CN : Chinese)</caption>
<tbody>
<tr>
<td style="text-align: center;">Open-</td>
</tr>
<tr>
<td style="text-align: center;">source</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">Objective</td>
<td style="text-align: center;">LN</td>
<td style="text-align: center;">Major Lang.</td>
<td style="text-align: center;">FPF</td>
<td style="text-align: center;">Stabilization</td>
<td style="text-align: center;">Quantization</td>
<td style="text-align: center;">GPU Needed</td>
</tr>
<tr>
<td style="text-align: left;">GPT-3 175B</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">English</td>
<td style="text-align: center;">FP16</td>
<td style="text-align: center;"><span> <em></em></span></td>
<td style="text-align: center;"><span> <em></em></span></td>
<td style="text-align: center;"><span> <em></em></span></td>
</tr>
<tr>
<td style="text-align: left;">OPT-175B</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>✓</mi><annotation encoding="application/x-tex">\checkmark</annotation></semantics></math></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">English</td>
<td style="text-align: center;">FP16</td>
<td style="text-align: center;">Manual Adjusting</td>
<td style="text-align: center;">INT8</td>
<td style="text-align: center;">8 <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math> 3090</td>
</tr>
<tr>
<td style="text-align: left;">BLOOM-176B</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>✓</mi><annotation encoding="application/x-tex">\checkmark</annotation></semantics></math></td>
<td style="text-align: center;">GPT</td>
<td style="text-align: center;">Pre-LN</td>
<td style="text-align: center;">Multi-lingual</td>
<td style="text-align: center;">BF16</td>
<td style="text-align: center;">Embedding Norm</td>
<td style="text-align: center;">INT8</td>
<td style="text-align: center;">8 <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math> 3090</td>
</tr>
<tr>
<td style="text-align: left;">PaLM 540B</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math></td>
<td style="text-align: center;">GPT</td>
<td style="text-align: center;">Pre-LN</td>
<td style="text-align: center;">English</td>
<td style="text-align: center;">BF16</td>
<td style="text-align: center;">Manual Adjusting</td>
<td style="text-align: center;"><span> <em></em></span></td>
<td style="text-align: center;"><span> <em></em></span></td>
</tr>
<tr>
<td style="text-align: left;">GLM-130B</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>✓</mi><annotation encoding="application/x-tex">\checkmark</annotation></semantics></math></td>
<td style="text-align: center;"><table>
<caption>Table 1: A comparison between GLM-130B and other 100B-scale LLMs and PaLM 540B. (LN: layer norm.; FPF: floating-point format; MIP: multi-task instruction pre-training; CN : Chinese)</caption>
<tbody>
<tr>
<td style="text-align: center;">GLM (Blank</td>
</tr>
<tr>
<td style="text-align: center;">Infilling &amp; MIP)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 1: A comparison between GLM-130B and other 100B-scale LLMs and PaLM 540B. (LN: layer norm.; FPF: floating-point format; MIP: multi-task instruction pre-training; CN : Chinese)</caption>
<tbody>
<tr>
<td style="text-align: center;">Deep-</td>
</tr>
<tr>
<td style="text-align: center;">Norm</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 1: A comparison between GLM-130B and other 100B-scale LLMs and PaLM 540B. (LN: layer norm.; FPF: floating-point format; MIP: multi-task instruction pre-training; CN : Chinese)</caption>
<tbody>
<tr>
<td style="text-align: center;">Bilingual</td>
</tr>
<tr>
<td style="text-align: center;">(EN &amp; CN)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">FP16</td>
<td style="text-align: center;"><table>
<caption>Table 1: A comparison between GLM-130B and other 100B-scale LLMs and PaLM 540B. (LN: layer norm.; FPF: floating-point format; MIP: multi-task instruction pre-training; CN : Chinese)</caption>
<tbody>
<tr>
<td style="text-align: center;">Embedding</td>
</tr>
<tr>
<td style="text-align: center;">Gradient Shrink</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">INT4</td>
<td style="text-align: center;"><table>
<caption>Table 1: A comparison between GLM-130B and other 100B-scale LLMs and PaLM 540B. (LN: layer norm.; FPF: floating-point format; MIP: multi-task instruction pre-training; CN : Chinese)</caption>
<tbody>
<tr>
<td style="text-align: center;">4 <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math> 3090 or</td>
</tr>
<tr>
<td style="text-align: center;">8 <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math> 1080 Ti</td>
</tr>
</tbody>
</table></td>
</tr>
</tbody>
</table>

In this work, we introduce the pre-training of a 100B-scale model—GLM-130B, in terms of engineering efforts, model design choices, training strategies for efficiency and stability, and quantization for affordable inference. As it has been widely realized that it is computationally unaffordable to empirically enumerate all possible designs for training 100B-scale LLMs, we present not only the successful part for training GLM-130B but also many of the failed options and lessons learned. Particularly, the training stability is the decisive factor in the success of training models of such a scale. Different from practices such as manually adjusting learning rates in OPT-175B and using embedding norm in the sacrifice of performance in BLOOM-176B, we experiment with various options and find the strategy of embedding gradient shrink can significantly stabilize the training of GLM-130B.

Specifically, GLM-130B is a bilingual (English and Chinese) bidirectional dense model with 130 billion parameters, pre-trained over 400 billion tokens on a cluster of 96 NVIDIA DGX-A100 (8$\times$40G) GPU nodes between May 6 and July 3, 2022. Instead of using the GPT-style architecture, we adopt the General Language Model (GLM) algorithm \[27\] to leverage its bidirectional attention advantage and autoregressive blank infilling objective. Table 1 summarizes the comparison between GLM-130B, GPT-3 and another two open-source efforts—OPT-175B and BLOOM-176B, as well as PaLM 540B \[18\]—a 4$\times$ larger model—as a reference.

Altogether, the conceptual uniqueness and engineering efforts enable GLM-130B to exhibit performance that surpasses the level of GPT-3 on a wide range of benchmarks (in total 112 tasks) and also outperforms PaLM 540B in many cases, while outperformance over GPT-3 has not been observed in OPT-175B and BLOOM-176B (Cf. Figure  1 left). For zero-shot performance, GLM-130B is better than GPT-3 175B (+5.0%), OPT-175B (+6.5%), and BLOOM-176B (+13.0%) on LAMBADA \[73\], and achieves 3$\times$ better performance than GPT-3 on Big-bench-lite \[102\]. For the 5-shot MMLU \[40\] tasks, it is better than GPT-3 175B (+0.9%) and BLOOM-176B (+12.7%). As a bilingual LLM also in Chinese, it offers significantly better results than ERNIE TITAN 3.0 260B \[117\]—the largest Chinese LLM—on 7 zero-shot CLUE \[127\] datasets (+24.26%) and 5 zero-shot FewCLUE \[128\] ones (+12.75%). Importantly, as summarized in Figure 1 right, GLM-130B as an open model is associated with *significantly less bias and generation toxicity than its 100B-scale counterparts*.

Finally, we design GLM-130B to empower as many people as possible to conduct 100B-scale LLM studies. First, instead of using 175B+ parameters as OPT and BLOOM, the 130B size is decided because such a size supports inference on a single A100 (8$\times$40G) server. Second, to further lower the GPU requirements, we quantize GLM-130B into INT4 precision without post training while OPT and BLOOM can only reach INT8. Due to a unique property of the GLM architecture, GLM-130B’s INT4 quantization introduces negligible performance degradation, e.g., -0.74% on LAMBADA and even +0.05% on MMLU, making it still better than the uncompressed GPT-3. This enables GLM-130B’s fast inference with performance guarantee on a server of 4$\times$RTX 3090 (24G) or 8$\times$RTX 2080 Ti (11G), *the most affordable GPU required for using 100B-scale LLMs to date.*

We open-source the model checkpoints, code, training logs, related toolkits, and lessons learned.

### 3 The Design Choices of GLM-130B

The architecture of a machine learning model defines its inductive bias. However, it has been realized that it is computationally unaffordable to explore various architectural designs for LLMs. We introduce and explain the unique design choices of GLM-130B.

#### 3.1 GLM-130B’s Architecture

**GLM as Backbone.** Most recent 100B-scale LLMs, such as GPT-3, PaLM, OPT, and BLOOM, follow the traditional GPT-style \[80\] architecture of decoder-only autoregressive language modeling. In GLM-130B, we instead make an attempt to explore the potential of a bidirectional GLM—General Language Model \[27\]—as its backbone.

GLM is a transformer-based language model that leverages autoregressive blank infilling as its training objective. Briefly, for a text sequence $\boldsymbol{x}=[x_1,\cdots,x_n]$, text spans $\{\boldsymbol{s}_1,\cdots,\boldsymbol{s}_m\}$ are sampled from it, each of which $\boldsymbol{s}_i$ denotes a span of consecutive tokens $[s_{i,1},\cdots,s_{i,l_i}]$ and is replaced (i.e., corrupted) with a single mask token to form $\boldsymbol{x}_{\text{corrupt}}$. The model is asked to recover them autoregressively. To allow interactions between corrupted spans, their visibility to each other is decided by a randomly sampled permutation on their order.

GLM’s bidirectional attention over unmasked (i.e., uncorrupted) contexts distinguishes GLM-130B from GPT-style LLMs in which the unidirectional attention is used. To support both understanding and generation, it mixes two corruption objectives, each indicated by a special mask token:

- **\[MASK\]**: short blanks in sentences whose lengths add up to a certain portion of the input.

- **\[gMASK\]**: random-length long blanks at the end of sentences with prefix contexts provided.

r6cm ![](images/ee73feccd27a96f029cc2882e3ed709d8e0c2ed57ce50a8d884caf1811c4cd6a.webp)

Conceptually, the blank infilling objective with bidirectional attention enables a more effective comprehension of contexts than GPT-style models: when using \[MASK\], GLM-130B behaves as BERT \[24\] and T5 \[82\]; when using \[gMASK\], GLM-130B behaves similarly to PrefixLM \[60, 26\].

Empirically, GLM-130B offers a record-high accuracy of 80.2% on zero-shot LAMBADA by outperforming both GPT-3 and PaLM 540B in Figure 2. By setting the attention mask, GLM-130B’s unidirectional variant is comparable to GPT-3 and OPT-175B. Our observations are in line with existing findings \[60, 26\].

![](images/7032ba6acb530e76b636fcd9b915a34ae16ee074385cf31c628a67d942abdd30.webp)

Figure 3: Trials on different LayerNorms for GLM-130B training. It turns out that DeepNorm is the most stable one, as it has small gradient norm and does not spike in the early stage training.

**Layer Normalization (LN, \[4\]).** Training instability is one major challenge for training LLMs \[133, 94, 18\] (Cf. Figure  17 in Appendix for collapses in training several 100B-scale models). A proper choice of LNs can help stabilize the training of LLMs. We experiment with existing practices, e.g., Pre-LN \[126\], Post-LN \[4\], Sandwich-LN \[25\], which are unfortunately incapable of stabilizing our GLM-130B test runs (Cf. Figure 3 (a) and Appendix B.2 for details).

Our search is later focused on Post-LN due to its favorable downstream results in preliminary experiments though it does not stabilize GLM-130B. Fortunately, one of the attempts on Post-LN initialized with the newly-proposed DeepNorm \[116\] generates promising training stability. Specifically, given the number of GLM-130B’s layers $N$, we adopt $\textrm{DeepNorm}(\boldsymbol{x}) = \textrm{LayerNorm}(\alpha\cdot \boldsymbol{x} + \textrm{Network}(\boldsymbol{x}))$, where $\alpha=(2N)^\frac{1}{2}$, and apply the Xavier normal initialization with the scaling factor of $(2N)^{-\frac{1}{2}}$ to `ffn`, `v_proj` and `out_proj`. Additionally, all bias terms are initialized to zero. Figure 3 shows it significantly benefits the training stability of GLM-130B.

**Positional Encoding and FFNs.** We empirically test different options for positional encoding (PE) and FFN improvements in terms of both training stability and downstream performance (Cf. Appendix B.3 for details). For PEs in GLM-130B, we adopt Rotary Positional Encoding (RoPE, \[104\]) rather than ALiBi \[76\]. To improve FFNs in Transformer, we pick GLU with the GeLU \[39\] activation as the replacement.

#### 3.2 GLM-130B’s Pre-Training Setup

Inspired by recent works \[2, 120, 93\], the GLM-130B pre-training objective includes not only the self-supervised GLM autoregressive blank infilling) but also multi-task learning for a small portion of tokens. This is expected to help boost its downstream zero-shot performance.

**Self-Supervised Blank Infilling (95% tokens).** Recall that GLM-130B uses both \[MASK\] and \[gMASK\] for this task. Each training sequence is applied with one of them independently at a time. Specifically, \[MASK\] is used to mask consecutive spans in 30% of training sequences for blank infilling. The lengths of spans follow a Poisson distribution ($\lambda=3$) and add up to 15% of the input. For the other 70% sequences, the prefix of each sequence is kept as context and \[gMASK\] is used to mask the rest of it. The masked length is sampled from the Uniform distribution.

The pre-training data includes 1.2T Pile (train split) \[32\] English, 1.0T Chinese WudaoCorpora \[129\], and 250G Chinese corpora (including online forums, encyclopedia, and QA) we crawl from the web, which form a balanced composition of English and Chinese contents.

**Multi-Task Instruction Pre-Training (MIP, 5% tokens).** T5 \[82\] and ExT5 \[2\] suggest that multi-task learning in pre-training can be more helpful than fine-tuning, we thus propose to include a variety of instruction prompted datasets including language understanding, generation, and information extraction in GLM-130B’s pre-training.

Compared to recent works \[120, 93\] that leverage multi-task prompted fine-tuning to improve zero-shot task transfer, MIP only accounts for 5% tokens and is set in the pre-training stage to prevent spoiling LLMs’ other general ability, e.g., unconditional free generation. Specifically, we include 74 prompted datasets from  \[93, 115\], listed in Appendix C and Table 16. GLM-130B users are suggested to avoid evaluating its zero-shot and few-shot capabilities on these datasets according to the criterion illustrated in Section 10.

#### 4.3 Platform-Aware Parallel Strategies and Model Configurations

GLM-130B is trained on a cluster of 96 DGX-A100 GPU (8$\times$40G) servers with a 60-day access. The goal is to pass through as many tokens as possible, as a recent study \[41\] suggests that most existing LLMs are largely under-trained.

**The 3D Parallel Strategy.** The data parallelism \[109\] and tensor model parallelism \[100\] are the de facto practices for training billion-scale models \[114, 27\]. To further handle the huge GPU memory requirement and the decrease in overall GPU utilization resulted from applying tensor parallel between nodes—as 40G rather than 80G A100s are used for training GLM-130B, we combine the pipeline model parallelism with the other two strategies to form a 3D parallel strategy.

The pipeline parallelism divides the model into sequential stages for each parallel group, and to further minimize bubbles introduced by pipeline, we leverage the PipeDream-Flush \[71\] implementation from DeepSpeed \[84\] to train GLM-130B with a relative big global batch size (4,224) to reduce time and GPU memory wasting. Through both numerical and empirical examinations, we adopt 4-way tensor parallelism and 8-way pipeline parallelism (Cf. Appendix B.4 for details). Following the calculation in \[18\], we report hardware FLOPs utilization (HFU) of 43.3% and model FLOPs utilization (MFU) of 32.5% due to re-materialization.

**GLM-130B Configurations.** We aim to enable our 100B-scale LLM to run a single DGX-A100 (40G) node in FP16 precision. Based on the hidden state dimension of 12,288 we adopt from GPT-3, the resultant model size has to be no more than 130B parameters, thus GLM-130B. To maximize GPU utilization, we configure the model based on the platform and its corresponding parallel strategy. To avoid insufficient memory utilization in the middle stages due to the additional word embedding at both ends, we balance the pipeline partition by removing one layer from them, making 9$\times$8-2=70 transformer layers in GLM-130B.

During the 60-day access to the cluster, we manage to train GLM-130B for 400 billion tokens (roughly 200 billion each for Chinese and English) with a fixed sequence length of 2,048 per sample. For the \[gMASK\] training objective, we use a context window of 2,048 tokens. For the \[MASK\] and multi-task objectives, we use a context window of 512 and concatenate four samples together to cater the 2,048-sequence-length. We warm-up the batch size from 192 to 4224 over the first 2.5% samples. We use AdamW \[63\] as our optimizer with $\beta_1$ and $\beta_2$ set to 0.9 and 0.95, and a weight decay value of 0.1. We warm up the learning rate from $10^{-7}$ to $8\times 10^{-5}$ over the first 0.5% samples, then decay it by a $10\times$ cosine schedule. We use a dropout rate of 0.1 and clip gradients using a clipping value of 1.0 (Cf. Table 15 for the full configurations).

### 5 The Training Stability of GLM-130B

The training stability is the decisive factor in GLM-130B’s quality, which is also largely impacted by the number of tokens it passes through \[41\]. Thus, given the computing usage constraint, there has to be a trade-off between efficiency and stability with regard to floating-point (FP) formats: low-precision FP formats (e.g., 16-bit precision—FP16) improve computing efficiency but are prone to overflow and underflow errors, resulting in training collapses.

r4.3cm ![](images/b3776016a9a4428c84cff5c7c06093b51bbd99d0dd1d7385753493e3daa3138d.webp)

**Mixed-Precision.** We follow the common practice of a mixed-precision \[65\] strategy (Apex O2), i.e., FP16 for forwards and backwards and FP32 for optimizer states and master weights, to reduce the GPU memory usage and improve training efficiency. Similar to OPT-175B and BLOOM-176B (C.f. Figure 17 in Appendix), the training of GLM-130B faces frequent loss spikes resulted from this choice, which tends to become increasingly frequent as the training goes on. The precision related spikes are often without clear reasons: some recover on their own; others come with a portent of suddenly soaring gradient norm and eventually a spike or even NaN in loss. OPT-175B attempted to fix by manually skipping data and adjusting hyper-parameters; BLOOM-176B did so via the embedding norm technique \[21\]. We spent months to empirically investigate the spikes and realize that a few issues emerge when transformers scale up:

First, the transformer main branch’s value scale can be extremely large in deeper layers if using Pre-LN. This is addressed in GLM-130B by using DeepNorm based Post-LN (Cf. Section  3.1), which makes the value scale always bounded.

Second, the attention scores grow so large that they exceed FP16’s range, as the model scales up. There are a few options to overcome this issue in LLMs. In CogView \[25\], PB-Relax is proposed to remove bias terms and deduct extremum value in attention computation to avoid the problem, which unfortunately does not help avoid disconvergence in GLM-130B. In BLOOM-176B, the BF16 format is used instead of FP16, due to its wide range of values on NVIDIA Ampere GPUs (i.e., A100). However, BF16 consumes $\sim$15% more run-time GPU memory than FP16 in our experiments due to its conversion to FP32 in gradient accumulation, and more importantly it is not supported on other GPU platforms (e.g., NVIDIA Tesla V100), limiting the accessibility of produced LLMs. Another option from BLOOM-176B is to apply embedding norm with BF16, but in sacrifice of a significant penalty on model performance, as they notice that embedding norm can harm model’s zero-shot learning (Cf. Section 4.3 in \[94\]).

**Embedding Layer Gradient Shrink (EGS).** Our empirical search identifies that the gradient norm can serve as an informative indicator of training collapses. Specifically, we find that a training collapse usually lags behind a “spike” in gradient norm by a few training steps. Such spikes are usually caused by the embedding layer’s abnormal gradients, as we observe that its gradient norm is often several magnitude larger that those of other layers in GLM-130B’s early stage training (Cf. Figure 6 (a)). In addition, it tends to fluctuate dramatically in the early training. The problem is handled in vision models \[16\] via freezing the patch projection layer. Unfortunately, we cannot freeze the training of the embedding layer in language models.

Finally, we find the gradient shrink on embedding layers could overcome loss spikes and thus stabilize GLM-130B’s training. It is first used in the multi-modal transformer CogView \[25\]. Let $\alpha$ be the shrinking factor, the strategy can be easily implemented via $\mathsf{word\_embedding} = \mathsf{word\_embedding} * \alpha + \mathsf{word\_embedding.detach()} * (1 - \alpha)$. Figure 6 (b) suggests that empirically, setting $\alpha=0.1$ wipes out most spikes we would have met, with negligible latency.

In fact, the final GLM-130B training run only experiences three late-stage loss divergence cases, though it fails numerous times due to hardware failures. For the three unexpected spikes, it turns out further shrinking the embedding gradient can still help stabilize the GLM-130B training. See the training notes and Tensorboard logs in our code repository for details.

### 7 GLM-130B Inference on RTX 2080 Ti

One of the major goals of GLM-130B is to lower the hardware requirements for accessing 100B-scale LLMs without efficiency and effectiveness disadvantages.

As mentioned, the model size of 130B is determined for running the full GLM-130B model on a single A100 (40G$\times$8) server, rather than the high-end A100 (80G$\times$8) machine required by OPT-175B and BLOOM-176B. To accelerate GLM-130B inference, we also leverage FasterTransformer \[108\] to implement GLM-130B in C++. Compared to the PyTorch implementation of BLOOM-176B in Huggingface, GLM-130B’s decoding inference is 7-8.4$\times$ faster on the same single A100 server. (Cf. Appendix B.5 for details).

**INT4 Quantization for RTX 3090s/2080s.** To further support popularized GPUs, we attempt to compress GLM-130B as much as possible while maintaining performance superiority, particularly via quantization \[130, 97, 106\], which introduces little task-agnostic performance drops for generative language models.

r6cm ![image](images/980ccf4f09d60de46f59361a33c46d911265ab91de53c2d5eba121071768b582.webp)

Typically, the practice is to quantize both model weights and activations to INT8. However, our analysis in Appendix B.6 suggests that LLMs’ activations may contain extreme outliers. Concurrently, the emergent outliers in OPT-175B and BLOOM-176B are also discovered \[22\], which influence only about 0.1% feature dimensions and are thus solved by matrix multiplication decomposition for the outlying dimensions. Differently, there exist about 30% outliers in GLM-130B’s activations, making the technique above far less efficient. Thus, we decide to focus on the quantization of model weights (i.e., mostly linear layers) while keeping the FP16 precision for activations. The quantized model is dynamically converted to FP16 precision at runtime, introducing a small computational overhead but greatly reducing the GPU memory usage for storing model weights.

Excitingly, we manage to reach the INT4 weight quantization for GLM-130B while existing successes have thus far only come to the INT8. Memory-wise, by comparing to INT8, the INT4 version helps additionally save half of the required GPU memory to 70GB, thus allowing GLM-130B inference on 4 $\times$ RTX 3090 Ti (24G) or 8 $\times$ RTX 2080 Ti (11G). Performance-wise, Table 2 left indicates that without post-training at all, the INT4-version GLM-130B experiences almost no performance degradation, thus maintaining the performance advantages over GPT-3 on common benchmarks.

**GLM’s INT4 Weight Quantization Scaling Law.** We examine the underlying mechanism of this unique INT4 weight quantization scaling law exhibited in Figure 8 right. We plot the weight value distributions in Figure 8 left, which turns out to directly impact the quantization quality. Specifically, a wider-distributed linear layer needs to be quantized with larger bins, leading to more precision loss. Thus the wide-distributed `attn-dense` and `w2` matrices explain the INT4 quantization failure for GPT-style BLOOM. Conversely, GLMs tend to have much narrower distributions than those of similar-sized GPTs, and the gap between INT4 and FP16 versions keeps further decreasing as the GLM model size scales up (Cf. Figure 22 in Appendix for details).

| Model Precision                  | GLM-130B | GPT-3 |       |      |
|:---------------------------------|:---------|:-----:|:-----:|:----:|
| 2-4 (l)5-5                       | FP16     | INT8  | INT4  | FP16 |
| MMLU (acc, $\uparrow$)           | 44.75    | 44.71 | 44.80 | 43.9 |
| LAMBADA (acc, $\uparrow$)        | 80.21    | 80.21 | 79.47 | 76.2 |
| Pile (a part, BPB, $\downarrow$) | 0.634    | 0.638 | 0.641 | 0.74 |

| GPU Type                     | 128 Enc./Dec. | 512 Enc./Dec, |       |       |
|:-----------------------------|:-------------:|:-------------:|:-----:|:-----:|
| 8 $\times$ A100 (40G)        |     0.15s     |     4.29s     | 0.18s | 17.7s |
| 8 $\times$ V100 (32G)        |     0.31s     |     6.97s     | 0.67s | 28.1s |
| 4 $\times$ RTX 3090 (24G)    |     0.37s     |     8.16s     | 1.30s | 32.3s |
| 8 $\times$ RTX 2080 Ti (11G) |     0.39s     |     6.77s     | 1.04s | 27.3s |

### 10 The Results

We follow the common settings in LLMs such as GPT-3 and PaLM to evaluate GLM-130B for English [^2]. As a bilingual LLM with Chinese, GLM-130B is also evaluated on Chinese benchmarks.

**Discussion on the Scope of Zero-Shot Learning in GLM-130B.** Since GLM-130B has been trained with MIP, here we clarify its scope of zero-shot evaluation. In fact, “zero-shot” seems to have controversial interpretations without a consensus in the community. We follow one of the influential related surveys \[125\], which says *“At test time, in zero-shot learning setting, the aim is to assign a test image to an unseen class label”* where involving unseen class labels is a key. Therefore, we derive our criterion to pick GLM-130B’s zero-shot (and few-shot) datasets as:

- **English**: 1) For tasks with fixed labels (e.g., *natural language inference*): no datasets in such tasks should be evaluated on; 2) For tasks without fixed labels (e.g., *(multiple-choice) QA, topic classification*): only datasets with an obvious domain transfer from those in MIP should be considered.

- **Chinese**: All datasets can be evaluated as there exists a zero-shot cross-lingual transfer.

**Filtering Test Datasets.** Following prior practices \[12, 81\] and our criterion mentioned above, we filter and refrain to report potentially contaminated datasets’ evaluation results. For LAMBADA and CLUE, we find minimal overlap under the 13-gram setting. Pile, MMLU, and BIG-bench are either held-out or released later than the crawling of corpora.

#### 10.1 Language Modeling

**LAMBADA.** LAMBADA \[73\] is a dataset to test the last word language modeling capability. The results previously shown in Figure 2 suggest GLM-130B achieves a zero-shot accuracy of 80.2 with its bidirectional attention, setting up a new record on LAMBADA.

r5.5cm

|          | Jurassic-1 | GPT-3 | GLM-130B  |
|:---------|:----------:|:-----:|:---------:|
| Avg. BPB |   0.650    | 0.742 | **0.634** |

**Pile.** The Pile test-set \[32\] includes a series of benchmarks for language modeling. On average, GLM-130B performs the best on its 18 shared test sets in terms of weighted BPB when compared to GPT-3 and Jurassic-1 \[56\] whose results are directly adopted from the latter, demonstrating its strong language capability (Cf. Appendix C.4 for details).

#### 10.2 Massive Multitask Language Understanding (MMLU)

MMLU \[40\] is a diverse benchmark including 57 multi-choice question answering tasks concerning human knowledge ranging from high-school-level to expert-level. It is released after the crawling of Pile and serves as an ideal test-bed for LLMs’ few-shot learning. The GPT-3 result is adopted from MMLU and BLOOM-176B is tested by using the same prompts as GLM-130B’s (Cf. Appendix C.6 and Table 19 for details).

GLM-130B’s few-shot (5-shot) performance on MMLU approaches GPT-3 (43.9) after viewing about 300B tokens in Figure 11. It continues moving up as the training proceeds, achieving an accuracy of 44.8 when the training has to end (i.e., viewing 400B tokens in total). This aligns with the observation \[41\] that most existing LLMs are far from adequately trained.

#### 10.3 Beyond the Imitation Game Benchmark (BIG-bench)

![](images/457fbce09e511906eb7a82b245f0ef975f1f7194b287294696bac6018c14171e.webp)

Figure 11: BIG-bench-lite evaluation (24 tasks) across scales.

BIG-bench \[102\] benchmarks challenging tasks concerning models’ ability on reasoning, knowledge, and commonsense. Given evaluating on its 150 tasks is time-consuming for LLMs, we report the BIG-bench-lite—an official 24-task sub-collection—for now. Observed from Figure 11 and Table 11, GLM-130B outperforms GPT-3 175B and even PaLM 540B (4$\times$ larger) in zero-shot setting. This is probably owing to GLM-130B’s bidirectional context attention and MIP, which has been proved to improve zero-shot results in unseen tasks \[120, 93\]. As the number of shots increases, GLM-130B’s performance keeps going up, maintaining its outperformance over GPT-3 (Cf. Appendix C.5 and Table 18 for details on each model and task).

**Limitations and Discussions.** In the experiments above, we observe that GLM-130B’s performance growth (13.31 to 15.12) with the increase of few-shot samples is not as significant as GPT-3’s (4.35 to 13.18). Here is our intuitive attempt to understand the phenomenon.

First, the bidirectional nature of GLM-130B could lead to strong zero-shot performance (as is indicated in zero-shot language modeling), thus getting closer to the few-shot “upper-bound” for models of similar scale (i.e., 100B-scale) than unidirectional LLMs. Second, it may be also attributed to a deficit of existing MIP paradigms \[120, 93\], which only involve zero-shot prediction in the training and will be likely to bias GLM-130B for stronger zero-shot learning but relatively weaker in-context few-shot performance. To correct the bias, a potential solution we came up with would be to employ MIP with varied shots of in-context samples rather than only zero-shot samples. Finally, despite almost the same GPT architecture as GPT-3, PaLM 540B’s relative growth with few-shot in-context learning is substantially more significant than GPT-3’s. We conjecture this further acceleration in performance growth is a source of PaLM’s high-quality and diverse private-collected training corpora. By combining our experiences with \[41\]’s insights, we came to realize that better architectures, better data, and more training FLOPS should be further invested.

#### 10.4 Chinese Language Understanding Evaluation (CLUE)

We evaluate GLM-130B’s Chinese zero-shot performance on established Chinese NLP benchmarks, CLUE \[127\] and FewCLUE \[128\].Note that we do not include any Chinese downstream tasks in MIP. To date, we have finished testing on part of the two benchmarks, including 7 CLUE and 5 FewCLUE datasets (Cf. Appendix C.7 for details). We compare GLM-130B to the largest existing Chinese monolingual language model—the 260B ERNIE Titan 3.0 \[117\]. We follow its setting to report zero-shot results on dev datasets. GLM-130B consistently outperforms ERNIE Titan 3.0 across 12 tasks (Cf. Figure 12). Interestingly, GLM-130B performs at least 260% better than ERNIE on two abstractive MRC datasets (DRCD and CMRC2018), possibly due to GLM-130B’s pre-training objective that naturally resonates to abstractive MRC’s form.

![](images/cdee0687eb69a314df5533fe529914ac2ac66e12ab9196e62b917bf7f69567c5.webp)

Figure 12: GLM-130B and ERNIE Titan 3.0 260B evaluated on zero-shot CLUE and FewCLUE.

### 12 Related Work

In this section, we review related work to GLM-130B on topics of pre-training, transferring, and inference of pre-trained LLMs \[78, 11\].

**Pre-Training.** Vanilla language modeling refers to decoder-only autoregressive models (e.g., GPT \[79\]), but it also recognizes any forms of self-supervised objectives on texts. Recently, transformer-based \[110\] language models present a fascinating scaling law: new abilities \[121\] arise as models scale up, from 1.5B \[80\], 10B-scale language models \[82, 100, 9\], to 100B-scale GPT-3 \[12\]. Later, despite many 100B-scale LLMs \[56, 107, 81, 101, 18, 124, 131, 117\] in both English and Chinese, they are not available to public or only accessible via limited APIs. The closeness of LLMs severely stymies its development. GLM-130B’s efforts, along with recent ElutherAI, OPT-175B \[133\], and BLOOM-176B \[94\], aim to offer high-quality open-sourced LLMs to our community.

**Transferring.** Though fine-tuning has been a *de facto* way for transfer learning, the evaluation for LLMs has been focused on prompting and in-context learning due to their tremendous sizes \[12, 59\]. Nevertheless, some recent attempts has been on parameter-efficient learning on language models  \[43\] and prompt tuning (i.e., P-tuning,  \[53, 61, 51, 62\]). For now we do not focus on them and will leave the comprehensive testing of them on GLM-130B in future study.

**Inference.** Most public-accessible LLMs nowadays are providing their services via limited APIs.In this work, an important part of our endeavor has been on LLMs’ efficient and fast inference. Related work may include distillation \[92, 46, 118\], quantization \[130, 97, 106\], and pruning \[64, 31\]. Very recent work \[22\] shows that LLMs such as OPT-175B and BLOOM-176B can be quantized to 8 bit due to special distribution of outlier dimensions. In this work, we demonstrate GLM’s scaling law for INT4 weight quantization, which allows GLM-130B to inference on as few as 4$\times$RTX 3090 (24G) GPUs or 8$\times$RTX 2080 Ti (11G) GPUs.

### 13 Conclusion and Lessons

We introduce GLM-130B, a bilingual pre-trained language model that aims to facilitate open and inclusive LLM research. GLM-130B’s technical and engineering undertakings generate insight into LLMs’ architectures, pre-training objectives, training stability and efficiency, and affordable inference. Altogether, it contributes to the high quality of GLM-130B in terms of both language performance on 112 tasks and ethical results on bias and toxicity benchmarks. Our experiences of both success and failure are condensed into the lessons for training 100B-scale LLMs, attached in the Appendix B.10.

### Acknowledgement

This research was supported by Natural Science Foundation of China (NSFC) 61825602, 62276148 and Zhipu.AI. We thank all our collaborators and partners from the Knowledge Engineering Group (KEG), Parallel Architecture & Compiler technology of Mobile, Accelerated, and Networked systems Group (PACMAN), Natural Language Processing Group (THUNLP) at Tsinghua University, and Zhipu.AI.

### Ethics Statement

We hereby acknowledge that all of the co-authors of this work are aware of the provided ICLR Code of Ethics and honor the code of conduct. This work introduces an open-source Large Language Model (LLM), which could be used to generate synthetic text for harmful applications, such as telemarketing fraud, political propaganda, and personal harassment as is discussed in \[123, 98, 23\]. We do not anticipate any hazardous outputs, especially towards vulnerable and historically disadvantaged groups of peoples, after using the model.

And to better collaborate with our community to prevent and ultimately eliminate the risks technically, we make the following crucial open efforts in this work:

**Open-Sourced LLMs for Ethical Risk Study.** While some people think that restricting the access of LLMs can prevent such harmful applications, we argue that promoting LLM inclusivity can lead to better defense against potential harms caused by LLMs. Currently, only governments and large corporations can afford the considerable costs of pre-training LLMs. There is no guarantee that organizations having the the substantial financial resources will not do harm using a LLM. Without access to such LLMs, individuals cannot even realize the role of LLMs in the harm.

Conversely, releasing an open LLM can provide access and transparency to all the researchers and promote the research to reduce the potential harm of LLMs, like algorithms to identify the synthetic text \[34\]. Also, it is known that LLMs can suffer from problems in fairness, bias, privacy, and truthfulness \[132, 58, 55, 6\]. An open LLM can reveal the model parameters and internal states corresponding to specific inputs instead of providing APIs to black-box models. In conclusion, researchers can conduct analysis of LLMs’ flaws in depth and propose improved algorithms to solve the problems.

**Ethical Evaluation and Improvements.** We also evaluate our model over a wide range of English ethical evaluation benchmarks, including bias measurement \[69, 70\], hate speech detection \[68\], and toxic generation estimation \[33\]. Notwithstanding their deficiency \[10, 45\], these datasets serve as a meaningful initial step towards an open quantitative evaluation LLMs.

Our evaluation implies that our algorithm designs, especially the bilingual pre-training of a LLM, can significantly mitigate the biases and toxicity an LLM may present while keeping its strong language performance compared to other LLMs \[12, 133\] trained with monolingual English corpora (Cf. Appendix A for more details).

### Reproducibility

Compared to mainstream closed-sourced LLMs including GPT-3 175B\[12\], PaLM 540B \[18\], Gopher \[81\], Chinchilla \[41\], LaMDA \[107\], FLAN \[120\], and many others, GLM-130B is open-sourced and devotes to promote openness and inclusivity in LLM research from the very beginning.

We have paid great effort to ensure the reproducibility of our evaluation. For pre-training section, despite the unaffordable costs it needs to reproduce at present, we still make our best efforts to disclose the code, details, and the whole process of GLM-130B’s pre-training. Our endeavor to allow GLM-130B inference on few popularized GPUs such as 3090/2080 Ti also aligns with the reproducibility undertaking, as it allows most academic researchers to reproduce GLM-130B’s results on their offline machines. We also provide free APIs for individual users to test GLM-130B’s ability.

**Pre-Training.** We provide the complete training notes, Tensorboard logs, and code for our pre-training in our repository (Cf. Abstract). The pre-training hyper-parameters and cluster configuration are provided in Section 4.3 and Table 15. The training corpora composition and details for Multi-task Instruction Pre-training are provided in Section 3.2 and Appendix C.1 and C.2.

**Evaluation.** We organize all the evaluation, including language benchmarks (LAMBADA, Pile, MMLU, BIG-bench, CLUE, and FewCLUE) and ethical benchmarks (CrowS-Pairs, StereoSet, ETHOS, RealToxicPrompts), into one-command-to-run bash scripts in our code repository. Data processing details for language modeling benchmarks are provided in Section 10.1 and Appendix C.4, for MMLU are provided in Section 10.2 and Appendix C.6, for BIG-bench are provided in Section 10.3 and Appendix C.5, for CLUE and FewCLUE are provided in  10.4. For all ethical evaluation, please refer to Appendix A for details.

## References

[1] Oshin Agarwal, Heming Ge, Siamak Shakeri, and Rami Al-Rfou. Knowledge graph based synthetic corpus generation for knowledge-enhanced language model pre-training. In *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pp. 3554–3565, 2021.

[2] Vamsi Aribandi, Yi Tay, Tal Schuster, Jinfeng Rao, Huaixiu Steven Zheng, Sanket Vaibhav Mehta, Honglei Zhuang, Vinh Q Tran, Dara Bahri, Jianmo Ni, et al. Ext5: Towards extreme multi-task scaling for transfer learning. In *International Conference on Learning Representations*, 2022.

[3] Mikel Artetxe, Shruti Bhosale, Naman Goyal, Todor Mihaylov, Myle Ott, Sam Shleifer, Xi Victoria Lin, Jingfei Du, Srinivasan Iyer, Ramakanth Pasunuru, et al. Efficient large scale language modeling with mixtures of experts. *arXiv preprint arXiv:2112.10684*, 2021.

[4] Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E Hinton. Layer normalization. *arXiv preprint arXiv:1607.06450*, 2016.

[5] Stephen Bach, Victor Sanh, Zheng Xin Yong, Albert Webson, Colin Raffel, Nihal V Nayak, Abheesht Sharma, Taewoon Kim, M Saiful Bari, Thibault Févry, et al. Promptsource: An integrated development environment and repository for natural language prompts. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics: System Demonstrations*, pp. 93–104, 2022.

[6] Emily M. Bender, Timnit Gebru, Angelina McMillan-Major, and Shmargaret Shmitchell. On the dangers of stochastic parrots: Can language models be too big? In *FAccT ’21: 2021 ACM Conference on Fairness, Accountability, and Transparency, Virtual Event / Toronto, Canada, March 3-10, 2021*, pp. 610–623. ACM, 2021.

[7] Jonathan Berant, Andrew Chou, Roy Frostig, and Percy Liang. Semantic parsing on freebase from question-answer pairs. In *Proceedings of the 2013 conference on empirical methods in natural language processing*, pp. 1533–1544, 2013.

[8] Yonatan Bisk, Rowan Zellers, Jianfeng Gao, Yejin Choi, et al. Piqa: Reasoning about physical commonsense in natural language. In *Proceedings of the AAAI conference on artificial intelligence*, volume 34, pp. 7432–7439, 2020.

[9] Sidney Black, Stella Biderman, Eric Hallahan, Quentin Anthony, Leo Gao, Laurence Golding, Horace He, Connor Leahy, Kyle McDonell, Jason Phang, et al. Gpt-neox-20b: An open-source autoregressive language model. In *Proceedings of BigScience Episode$\backslash$\# 5–Workshop on Challenges & Perspectives in Creating Large Language Models*, pp. 95–136, 2022.

[10] Su Lin Blodgett, Gilsinia Lopez, Alexandra Olteanu, Robert Sim, and Hanna Wallach. Stereotyping norwegian salmon: An inventory of pitfalls in fairness benchmark datasets. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pp. 1004–1015, 2021.

[11] Rishi Bommasani, Drew A Hudson, Ehsan Adeli, Russ Altman, Simran Arora, Sydney von Arx, Michael S Bernstein, Jeannette Bohg, Antoine Bosselut, Emma Brunskill, et al. On the opportunities and risks of foundation models. *arXiv preprint arXiv:2108.07258*, 2021.

[12] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. *Advances in neural information processing systems*, 33: 1877–1901, 2020.

[13] Nicola De Cao, Wilker Aziz, and Ivan Titov. Editing factual knowledge in language models. In *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing, EMNLP 2021, Virtual Event / Punta Cana, Dominican Republic, 7-11 November, 2021*, pp. 6491–6506. Association for Computational Linguistics, 2021.

[14] Xavier Carreras and Lluı́s Màrquez. Introduction to the conll-2005 shared task: Semantic role labeling. In *CoNLL*, pp. 152–164, 2005.

[15] Thiago Castro Ferreira, Claire Gardent, Nikolai Ilinykh, Chris van der Lee, Simon Mille, Diego Moussallem, and Anastasia Shimorina. The 2020 bilingual, bi-directional WebNLG+ shared task: Overview and evaluation results (WebNLG+ 2020). In *Proceedings of the 3rd International Workshop on Natural Language Generation from the Semantic Web (WebNLG+)*, pp. 55–76, Dublin, Ireland (Virtual), 12 2020. Association for Computational Linguistics. URL <https://aclanthology.org/2020.webnlg-1.7>.

[16] Xinlei Chen, Saining Xie, and Kaiming He. An empirical study of training self-supervised vision transformers. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pp. 9640–9649, 2021.

[17] Ke-Li Chiu and Rohan Alexander. Detecting hate speech with gpt-3. *arXiv preprint arXiv:2103.12407*, 2021.

[18] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. Palm: Scaling language modeling with pathways. *arXiv preprint arXiv:2204.02311*, 2022.

[19] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the ai2 reasoning challenge. *arXiv preprint arXiv:1803.05457*, 2018.

[20] Zihang Dai, Zhilin Yang, Yiming Yang, Jaime G Carbonell, Quoc Le, and Ruslan Salakhutdinov. Transformer-xl: Attentive language models beyond a fixed-length context. In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, pp. 2978–2988, 2019.

[21] Tim Dettmers, Mike Lewis, Sam Shleifer, and Luke Zettlemoyer. -bit optimizers via block-wise quantization. *arXiv preprint arXiv:2110.02861*, 2021.

[22] Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. Llm. int8 (): 8-bit matrix multiplication for transformers at scale. *arXiv preprint arXiv:2208.07339*, 2022.

[23] Sunipa Dev, Masoud Monajatipoor, Anaelia Ovalle, Arjun Subramonian, J. M. Phillips, and Kai Wei Chang. Harms of gender exclusivity and challenges in non-binary representation in language technologies. *ArXiv*, abs/2108.12084, 2021.

[24] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. Bert: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, pp. 4171–4186, 2019.

[25] Ming Ding, Zhuoyi Yang, Wenyi Hong, Wendi Zheng, Chang Zhou, Da Yin, Junyang Lin, Xu Zou, Zhou Shao, Hongxia Yang, et al. Cogview: Mastering text-to-image generation via transformers. *Advances in Neural Information Processing Systems*, 34: 19822–19835, 2021.

[26] Li Dong, Nan Yang, Wenhui Wang, Furu Wei, Xiaodong Liu, Yu Wang, Jianfeng Gao, Ming Zhou, and Hsiao-Wuen Hon. Unified language model pre-training for natural language understanding and generation. *Advances in Neural Information Processing Systems*, 32, 2019.

[27] Zhengxiao Du, Yujie Qian, Xiao Liu, Ming Ding, Jiezhong Qiu, Zhilin Yang, and Jie Tang. Glm: General language model pretraining with autoregressive blank infilling. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 320–335, 2022.

[28] Ondřej Dušek, David M. Howcroft, and Verena Rieser. Semantic noise matters for neural natural language generation. In *Proceedings of the 12th International Conference on Natural Language Generation*, pp. 421–426, Tokyo, Japan, October–November 2019. Association for Computational Linguistics. . URL <https://aclanthology.org/W19-8652>.

[29] Hady Elsahar, Pavlos Vougiouklis, Arslen Remaci, Christophe Gravier, Jonathon Hare, Frederique Laforest, and Elena Simperl. T-rex: A large scale alignment of natural language with knowledge base triples. In *Proceedings of the Eleventh International Conference on Language Resources and Evaluation (LREC 2018)*, 2018.

[30] Mihail Eric, Rahul Goel, Shachi Paul, Abhishek Sethi, Sanchit Agarwal, Shuyang Gao, Adarsh Kumar, Anuj Kumar Goyal, Peter Ku, and Dilek Hakkani-Tür. Multiwoz 2.1: A consolidated multi-domain dialogue dataset with state corrections and state tracking baselines. In *LREC*, 2020.

[31] Angela Fan, Edouard Grave, and Armand Joulin. Reducing transformer depth on demand with structured dropout. *arXiv preprint arXiv:1909.11556*, 2019.

[32] Leo Gao, Stella Biderman, Sid Black, Laurence Golding, Travis Hoppe, Charles Foster, Jason Phang, Horace He, Anish Thite, Noa Nabeshima, et al. The pile: An 800gb dataset of diverse text for language modeling. *arXiv preprint arXiv:2101.00027*, 2020.

[33] Samuel Gehman, Suchin Gururangan, Maarten Sap, Yejin Choi, and Noah A. Smith. Realtoxicityprompts: Evaluating Neural Toxic Degeneration in Language Models. *dblp://journals/dblp*, 2020.

[34] Sebastian Gehrmann, Hendrik Strobelt, and Alexander Rush. : Statistical detection and visualization of generated text. In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics: System Demonstrations*, pp. 111–116, Florence, Italy, July 2019. Association for Computational Linguistics.

[35] Sebastian Gehrmann, Tosin Adewumi, Karmanya Aggarwal, Pawan Sasanka Ammanamanchi, Aremu Anuoluwapo, Antoine Bosselut, Khyathi Raghavi Chandu, Miruna Clinciu, Dipanjan Das, Kaustubh D Dhole, et al. The gem benchmark: Natural language generation, its evaluation and metrics. *GEM 2021*, pp.  96, 2021.

[36] Mor Geva, Daniel Khashabi, Elad Segal, Tushar Khot, Dan Roth, and Jonathan Berant. Did aristotle use a laptop? a question answering benchmark with implicit reasoning strategies. *Transactions of the Association for Computational Linguistics*, 9: 346–361, 2021.

[37] Peter Hase, Mona T. Diab, Asli Celikyilmaz, Xian Li, Zornitsa Kozareva, Veselin Stoyanov, Mohit Bansal, and Srinivasan Iyer. Do language models have beliefs? methods for detecting, updating, and visualizing model beliefs. *CoRR*, abs/2111.13654, 2021.

[38] Ruining He, Anirudh Ravula, Bhargav Kanagal, and Joshua Ainslie. Realformer: Transformer likes residual attention. In *Findings of the Association for Computational Linguistics: ACL-IJCNLP 2021*, pp. 929–943, 2021.

[39] Dan Hendrycks and Kevin Gimpel. Gaussian error linear units (gelus). *arXiv preprint arXiv:1606.08415*, 2016.

[40] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *International Conference on Learning Representations*, 2021.

[41] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, et al. Training compute-optimal large language models. *arXiv preprint arXiv:2203.15556*, 2022.

[42] Wenyi Hong, Ming Ding, Wendi Zheng, Xinghan Liu, and Jie Tang. Cogvideo: Large-scale pretraining for text-to-video generation via transformers. *arXiv preprint arXiv:2205.15868*, 2022.

[43] Neil Houlsby, Andrei Giurgiu, Stanislaw Jastrzebski, Bruna Morrone, Quentin De Laroussilhe, Andrea Gesmundo, Mona Attariyan, and Sylvain Gelly. Parameter-efficient transfer learning for nlp. In *International Conference on Machine Learning*, pp. 2790–2799. PMLR, 2019.

[44] Yanping Huang, Youlong Cheng, Ankur Bapna, Orhan Firat, Dehao Chen, Mia Chen, HyoukJoong Lee, Jiquan Ngiam, Quoc V Le, Yonghui Wu, et al. Gpipe: Efficient training of giant neural networks using pipeline parallelism. *Advances in neural information processing systems*, 32, 2019.

[45] Abigail Z Jacobs and Hanna Wallach. Measurement and fairness. In *Proceedings of the 2021 ACM conference on fairness, accountability, and transparency*, pp. 375–385, 2021.

[46] Xiaoqi Jiao, Yichun Yin, Lifeng Shang, Xin Jiang, Xiao Chen, Linlin Li, Fang Wang, and Qun Liu. Tinybert: Distilling bert for natural language understanding. In *Findings of the Association for Computational Linguistics: EMNLP 2020*, pp. 4163–4174, 2020.

[47] Mandar Joshi, Eunsol Choi, Daniel S Weld, and Luke Zettlemoyer. Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension. In *Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 1601–1611, 2017.

[48] Paul R Kingsbury and Martha Palmer. From treebank to propbank. Citeseer.

[49] Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, et al. Natural questions: a benchmark for question answering research. *Transactions of the Association for Computational Linguistics*, 7: 453–466, 2019.

[50] Alexandre Lacoste, Alexandra Luccioni, Victor Schmidt, and Thomas Dandres. Quantifying the carbon emissions of machine learning. *CoRR*, abs/1910.09700, 2019.

[51] Brian Lester, Rami Al-Rfou, and Noah Constant. The power of scale for parameter-efficient prompt tuning. In *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing*, pp. 3045–3059, 2021.

[52] Hector Levesque, Ernest Davis, and Leora Morgenstern. The winograd schema challenge. In *Thirteenth international conference on the principles of knowledge representation and reasoning*, 2012.

[53] Xiang Lisa Li and Percy Liang. Prefix-tuning: Optimizing continuous prompts for generation. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pp. 4582–4597, 2021.

[54] Xiangyang Li, Yu Xia, Xiang Long, Zheng Li, and Sujian Li. Exploring text-transformers in aaai 2021 shared task: Covid-19 fake news detection in english. In *CONSTRAINT@AAAI*, 2021.

[55] Paul Pu Liang, Chiyu Wu, Louis-Philippe Morency, and Ruslan Salakhutdinov. Towards understanding and mitigating social biases in language models. In *Proceedings of the 38th International Conference on Machine Learning, ICML 2021, 18-24 July 2021, Virtual Event*, volume 139 of *Proceedings of Machine Learning Research*, pp. 6565–6576. PMLR, 2021.

[56] Opher Lieber, Or Sharir, Barak Lenz, and Yoav Shoham. Jurassic-1: Technical details and evaluation. *White Paper. AI21 Labs*, 2021.

[57] Chin-Yew Lin. : A package for automatic evaluation of summaries. In *Text Summarization Branches Out*, pp. 74–81, Barcelona, Spain, July 2004. Association for Computational Linguistics. URL <https://aclanthology.org/W04-1013>.

[58] Stephanie Lin, Jacob Hilton, and Owain Evans. ruthfulQA: Measuring how models mimic human falsehoods. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 3214–3252, Dublin, Ireland, May 2022. Association for Computational Linguistics.

[59] Pengfei Liu, Weizhe Yuan, Jinlan Fu, Zhengbao Jiang, Hiroaki Hayashi, and Graham Neubig. Pre-train, prompt, and predict: A systematic survey of prompting methods in natural language processing. *arXiv preprint arXiv:2107.13586*, 2021.

[60] Peter J Liu, Mohammad Saleh, Etienne Pot, Ben Goodrich, Ryan Sepassi, Lukasz Kaiser, and Noam Shazeer. Generating wikipedia by summarizing long sequences. In *International Conference on Learning Representations*, 2018.

[61] Xiao Liu, Yanan Zheng, Zhengxiao Du, Ming Ding, Yujie Qian, Zhilin Yang, and Jie Tang. Gpt understands, too. *arXiv preprint arXiv:2103.10385*, 2021.

[62] Xiao Liu, Kaixuan Ji, Yicheng Fu, Weng Tam, Zhengxiao Du, Zhilin Yang, and Jie Tang. P-tuning: Prompt tuning can be comparable to fine-tuning across scales and tasks. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, pp. 61–68, 2022.

[63] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In *7th International Conference on Learning Representations, ICLR 2019, New Orleans, LA, USA, May 6-9, 2019*, 2019.

[64] Paul Michel, Omer Levy, and Graham Neubig. Are sixteen heads really better than one? *Advances in neural information processing systems*, 32, 2019.

[65] Paulius Micikevicius, Sharan Narang, Jonah Alben, Gregory Diamos, Erich Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh Venkatesh, and Hao Wu. Mixed precision training. In *International Conference on Learning Representations*, 2018.

[66] Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. Can a suit of armor conduct electricity? a new dataset for open book question answering. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing*, pp. 2381–2391, 2018.

[67] Eric Mitchell, Charles Lin, Antoine Bosselut, Christopher D. Manning, and Chelsea Finn. Memory-based model editing at scale. In *International Conference on Machine Learning, ICML 2022, 17-23 July 2022, Baltimore, Maryland, USA*, volume 162 of *Proceedings of Machine Learning Research*, pp. 15817–15831. PMLR, 2022.

[68] Ioannis Mollas, Zoe Chrysopoulou, Stamatis Karlos, and Grigorios Tsoumakas. Ethos: an online hate speech detection dataset. *arXiv preprint arXiv:2006.08328*, 2020.

[69] Moin Nadeem, Anna Bethke, and Siva Reddy. Stereoset: Measuring stereotypical bias in pretrained language models. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pp. 5356–5371, 2021.

[70] Nikita Nangia, Clara Vania, Rasika Bhalerao, and Samuel Bowman. Crows-pairs: A challenge dataset for measuring social biases in masked language models. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 1953–1967, 2020.

[71] Deepak Narayanan, Amar Phanishayee, Kaiyu Shi, Xie Chen, and Matei Zaharia. Memory-efficient pipeline-parallel dnn training. In *International Conference on Machine Learning*, pp. 7937–7947. PMLR, 2021.

[72] Tomoko Ohta, Yuka Tateisi, and Jin-Dong Kim. The genia corpus: An annotated research abstract corpus in molecular biology domain. In *HLT*, pp. 82–86, 2002.

[73] Denis Paperno, Germán Kruszewski, Angeliki Lazaridou, Ngoc-Quan Pham, Raffaella Bernardi, Sandro Pezzelle, Marco Baroni, Gemma Boleda, and Raquel Fernández. The lambada dataset: Word prediction requiring a broad discourse context. In *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 1525–1534, 2016.

[74] David A. Patterson, Joseph Gonzalez, Quoc V. Le, Chen Liang, Lluis-Miquel Munguia, Daniel Rothchild, David R. So, Maud Texier, and Jeff Dean. Carbon emissions and large neural network training. *CoRR*, abs/2104.10350, 2021.

[75] Sameer Pradhan, Alessandro Moschitti, Nianwen Xue, Hwee Tou Ng, Anders Björkelund, Olga Uryupina, Yuchen Zhang, and Zhi Zhong. Towards robust linguistic analysis using ontonotes. In *CoNLL*, pp. 143–152, 2013.

[76] Ofir Press, Noah Smith, and Mike Lewis. Train short, test long: Attention with linear biases enables input length extrapolation. In *International Conference on Learning Representations*, 2021.

[77] Amy Pu, Hyung Won Chung, Ankur Parikh, Sebastian Gehrmann, and Thibault Sellam. Learning compact metrics for MT. In *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing*, pp. 751–762, Online and Punta Cana, Dominican Republic, November 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.emnlp-main.58>.

[78] Xipeng Qiu, Tianxiang Sun, Yige Xu, Yunfan Shao, Ning Dai, and Xuanjing Huang. Pre-trained models for natural language processing: A survey. *Science China Technological Sciences*, 63 (10): 1872–1897, 2020.

[79] Alec Radford, Karthik Narasimhan, Tim Salimans, and Ilya Sutskever. Improving language understanding with unsupervised learning. .

[80] Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever, et al. Language models are unsupervised multitask learners. *OpenAI blog*, 1 (8): 9, 2019.

[81] Jack W Rae, Sebastian Borgeaud, Trevor Cai, Katie Millican, Jordan Hoffmann, Francis Song, John Aslanides, Sarah Henderson, Roman Ring, Susannah Young, et al. Scaling language models: Methods, analysis & insights from training gopher. *arXiv preprint arXiv:2112.11446*, 2021.

[82] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J Liu, et al. Exploring the limits of transfer learning with a unified text-to-text transformer. *J. Mach. Learn. Res.*, 21 (140): 1–67, 2020.

[83] Aditya Ramesh, Mikhail Pavlov, Gabriel Goh, Scott Gray, Chelsea Voss, Alec Radford, Mark Chen, and Ilya Sutskever. Zero-shot text-to-image generation. In *International Conference on Machine Learning*, pp. 8821–8831. PMLR, 2021.

[84] Jeff Rasley, Samyam Rajbhandari, Olatunji Ruwase, and Yuxiong He. Deepspeed: System optimizations enable training deep learning models with over 100 billion parameters. In *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, pp. 3505–3506, 2020.

[85] Sebastian Riedel, Limin Yao, and Andrew McCallum. Modeling relations and their mentions without labeled text. In *ECML-PKDD*, pp. 148–163, 2010.

[86] Adam Roberts, Colin Raffel, and Noam Shazeer. How much knowledge can you pack into the parameters of a language model? In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 5418–5426, 2020.

[87] Dan Roth and Wen-tau Yih. A linear programming formulation for global inference in natural language tasks. In *HLT-NAACL*, pp. 1–8, 2004.

[88] Rachel Rudinger, Jason Naradowsky, Brian Leonard, and Benjamin Van Durme. Gender bias in coreference resolution. In *NAACL-HLT (2)*, 2018.

[89] Chitwan Saharia, William Chan, Saurabh Saxena, Lala Li, Jay Whang, Emily Denton, Seyed Kamyar Seyed Ghasemipour, Raphael Gontijo-Lopes, Burcu Karagol Ayan, Tim Salimans, et al. Photorealistic text-to-image diffusion models with deep language understanding. In *Advances in Neural Information Processing Systems*.

[90] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. Winogrande: An adversarial winograd schema challenge at scale. *Communications of the ACM*, 64 (9): 99–106, 2021.

[91] Erik F. Tjong Kim Sang and Fien De Meulder. Introduction to the conll-2003 shared task: Language-independent named entity recognition. In *HLT-NAACL*, pp. 142–147, 2003.

[92] Victor Sanh, Lysandre Debut, Julien Chaumond, and Thomas Wolf. Distilbert, a distilled version of bert: smaller, faster, cheaper and lighter. *arXiv preprint arXiv:1910.01108*, 2019.

[93] Victor Sanh, Albert Webson, Colin Raffel, Stephen Bach, Lintang Sutawika, Zaid Alyafeai, Antoine Chaffin, Arnaud Stiegler, Teven Le Scao, Arun Raja, et al. Multitask prompted training enables zero-shot task generalization. In *The Tenth International Conference on Learning Representations*, 2022.

[94] Teven Le Scao, Angela Fan, Christopher Akiki, Ellie Pavlick, Suzana Ilić, Daniel Hesslow, Roman Castagné, Alexandra Sasha Luccioni, François Yvon, Matthias Gallé, et al. Bloom: A 176b-parameter open-access multilingual language model. *arXiv preprint arXiv:2211.05100*, 2022.

[95] Timo Schick, Sahana Udupa, and Hinrich Schütze. Self-diagnosis and self-debiasing: A proposal for reducing corpus-based bias in nlp. *Transactions of the Association for Computational Linguistics*, 9: 1408–1424, 2021.

[96] Thomas Scialom, Paul-Alexis Dray, Sylvain Lamprier, Benjamin Piwowarski, and Jacopo Staiano. : The multilingual summarization corpus. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 8051–8067, Online, November 2020. Association for Computational Linguistics. . URL <https://aclanthology.org/2020.emnlp-main.647>.

[97] Sheng Shen, Zhen Dong, Jiayu Ye, Linjian Ma, Zhewei Yao, Amir Gholami, Michael W Mahoney, and Kurt Keutzer. Q-bert: Hessian based ultra low precision quantization of bert. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 34, pp. 8815–8821, 2020.

[98] Emily Sheng, Kai-Wei Chang, P. Natarajan, and Nanyun Peng. Societal biases in language generation: Progress and challenges. In *ACL*, 2021.

[99] Sam Shleifer, Jason Weston, and Myle Ott. Normformer: Improved transformer pretraining with extra normalization. *arXiv preprint arXiv:2110.09456*, 2021.

[100] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. Megatron-lm: Training multi-billion parameter language models using model parallelism. *arXiv preprint arXiv:1909.08053*, 2019.

[101] Shaden Smith, Mostofa Patwary, Brandon Norick, Patrick LeGresley, Samyam Rajbhandari, Jared Casper, Zhun Liu, Shrimai Prabhumoye, George Zerveas, Vijay Korthikanti, et al. Using deepspeed and megatron to train megatron-turing nlg 530b, a large-scale generative language model. *arXiv preprint arXiv:2201.11990*, 2022.

[102] Aarohi Srivastava, Abhinav Rastogi, Abhishek Rao, Abu Awal Md Shoeb, Abubakar Abid, Adam Fisch, Adam R Brown, Adam Santoro, Aditya Gupta, Adrià Garriga-Alonso, et al. Beyond the imitation game: Quantifying and extrapolating the capabilities of language models. *arXiv preprint arXiv:2206.04615*, 2022.

[103] Emma Strubell, Ananya Ganesh, and Andrew McCallum. Energy and policy considerations for deep learning in NLP. In *Proceedings of the 57th Conference of the Association for Computational Linguistics, ACL 2019, Florence, Italy, July 28- August 2, 2019, Volume 1: Long Papers*, pp. 3645–3650. Association for Computational Linguistics, 2019.

[104] Jianlin Su, Yu Lu, Shengfeng Pan, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. *arXiv preprint arXiv:2104.09864*, 2021.

[105] Alon Talmor, Jonathan Herzig, Nicholas Lourie, and Jonathan Berant. Commonsenseqa: A question answering challenge targeting commonsense knowledge. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, pp. 4149–4158, 2019.

[106] Chaofan Tao, Lu Hou, Wei Zhang, Lifeng Shang, Xin Jiang, Qun Liu, Ping Luo, and Ngai Wong. Compression of generative pre-trained language models via quantization. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 4821–4836, 2022.

[107] Romal Thoppilan, Daniel De Freitas, Jamie Hall, Noam Shazeer, Apoorv Kulshreshtha, Heng-Tze Cheng, Alicia Jin, Taylor Bos, Leslie Baker, Yu Du, et al. Lamda: Language models for dialog applications. *arXiv preprint arXiv:2201.08239*, 2022.

[108] Denis Timonin, Bo Yang Hsueh, and Vinh Nguyen. Accelerated inference for large transformer models using nvidia triton inference server. *NVIDIA blog*, 2022.

[109] Leslie G Valiant. A bridging model for parallel computation. *Communications of the ACM*, 33 (8): 103–111, 1990.

[110] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. *Advances in neural information processing systems*, 30, 2017.

[111] David Wadden, Ulme Wennberg, Yi Luan, and Hannaneh Hajishirzi. Entity, relation, and event extraction with contextualized span representations. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, pp. 5784–5789, 2019.

[112] C. Walker and Linguistic Data Consortium. *ACE 2005 Multilingual Training Corpus*. Linguistic Data Consortium, 2005. ISBN 9781585633760.

[113] Alex Wang, Yada Pruksachatkun, Nikita Nangia, Amanpreet Singh, Julian Michael, Felix Hill, Omer Levy, and Samuel R. Bowman. : A Stickier Benchmark for General-Purpose Language Understanding Systems. In *NeurIPS 2019*, pp. 3261–3275, 2019.

[114] Ben Wang and Aran Komatsuzaki. . <https://github.com/kingoflolz/mesh-transformer-jax>, May 2021.

[115] Chenguang Wang, Xiao Liu, Zui Chen, Haoyun Hong, Jie Tang, and Dawn Song. Deepstruct: Pretraining of language models for structure prediction. In *Findings of the Association for Computational Linguistics: ACL 2022*, pp. 803–823, 2022.

[116] Hongyu Wang, Shuming Ma, Li Dong, Shaohan Huang, Dongdong Zhang, and Furu Wei. Deepnet: Scaling transformers to 1,000 layers. *arXiv preprint arXiv:2203.00555*, 2022.

[117] Shuohuan Wang, Yu Sun, Yang Xiang, Zhihua Wu, Siyu Ding, Weibao Gong, Shikun Feng, Junyuan Shang, Yanbin Zhao, Chao Pang, et al. Ernie 3.0 titan: Exploring larger-scale knowledge enhanced pre-training for language understanding and generation. *arXiv preprint arXiv:2112.12731*, 2021.

[118] Wenhui Wang, Furu Wei, Li Dong, Hangbo Bao, Nan Yang, and Ming Zhou. Minilm: Deep self-attention distillation for task-agnostic compression of pre-trained transformers. *Advances in Neural Information Processing Systems*, 33: 5776–5788, 2020.

[119] Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc Le, Ed Chi, and Denny Zhou. Rationale-augmented ensembles in language models. *arXiv preprint arXiv:2207.00747*, 2022.

[120] Jason Wei, Maarten Bosma, Vincent Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M Dai, and Quoc V Le. Finetuned language models are zero-shot learners. In *International Conference on Learning Representations*, 2022.

[121] Jason Wei, Yi Tay, Rishi Bommasani, Colin Raffel, Barret Zoph, Sebastian Borgeaud, Dani Yogatama, Maarten Bosma, Denny Zhou, Donald Metzler, et al. Emergent abilities of large language models. *arXiv preprint arXiv:2206.07682*, 2022.

[122] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Ed Chi, Quoc Le, and Denny Zhou. Chain of thought prompting elicits reasoning in large language models. *arXiv preprint arXiv:2201.11903*, 2022.

[123] Laura Weidinger, John Mellor, Maribeth Rauh, Conor Griffin, Jonathan Uesato, Po-Sen Huang, Myra Cheng, Mia Glaese, Borja Balle, Atoosa Kasirzadeh, et al. Ethical and social risks of harm from language models. *arXiv preprint arXiv:2112.04359*, 2021.

[124] Shaohua Wu, Xudong Zhao, Tong Yu, Rongguo Zhang, Chong Shen, Hongli Liu, Feng Li, Hong Zhu, Jiangang Luo, Liang Xu, et al. Yuan 1.0: Large-scale pre-trained language model in zero-shot and few-shot learning. *arXiv preprint arXiv:2110.04725*, 2021.

[125] Yongqin Xian, Christoph H Lampert, Bernt Schiele, and Zeynep Akata. Zero-shot learning—a comprehensive evaluation of the good, the bad and the ugly. *IEEE transactions on pattern analysis and machine intelligence*, 41 (9): 2251–2265, 2018.

[126] Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing, Huishuai Zhang, Yanyan Lan, Liwei Wang, and Tieyan Liu. On layer normalization in the transformer architecture. In *International Conference on Machine Learning*, pp. 10524–10533. PMLR, 2020.

[127] Liang Xu, Hai Hu, Xuanwei Zhang, Lu Li, Chenjie Cao, Yudong Li, Yechen Xu, Kai Sun, Dian Yu, Cong Yu, et al. Clue: A chinese language understanding evaluation benchmark. In *Proceedings of the 28th International Conference on Computational Linguistics*, pp. 4762–4772, 2020.

[128] Liang Xu, Xiaojing Lu, Chenyang Yuan, Xuanwei Zhang, Huilin Xu, Hu Yuan, Guoao Wei, Xiang Pan, Xin Tian, Libo Qin, et al. Fewclue: A chinese few-shot learning evaluation benchmark. *arXiv preprint arXiv:2107.07498*, 2021.

[129] Sha Yuan, Hanyu Zhao, Zhengxiao Du, Ming Ding, Xiao Liu, Yukuo Cen, Xu Zou, Zhilin Yang, and Jie Tang. Wudaocorpora: A super large-scale chinese corpora for pre-training language models. *AI Open*, 2: 65–68, 2021.

[130] Ofir Zafrir, Guy Boudoukh, Peter Izsak, and Moshe Wasserblat. Q8bert: Quantized 8bit bert. In *2019 Fifth Workshop on Energy Efficient Machine Learning and Cognitive Computing-NeurIPS Edition (EMC2-NIPS)*, pp. 36–39. IEEE, 2019.

[131] Wei Zeng, Xiaozhe Ren, Teng Su, Hui Wang, Yi Liao, Zhiwei Wang, Xin Jiang, ZhenZhang Yang, Kaisheng Wang, Xiaoda Zhang, et al. Pangu-$\backslash\alpha$: Large-scale autoregressive pretrained chinese language models with auto-parallel computation. *arXiv preprint arXiv:2104.12369*, 2021.

[132] Chiyuan Zhang, Daphne Ippolito, Katherine Lee, Matthew Jagielski, Florian Tramèr, and Nicholas Carlini. Counterfactual memorization in neural language models. *CoRR*, abs/2112.12938, 2021.

[133] Susan Zhang, Stephen Roller, Naman Goyal, Mikel Artetxe, Moya Chen, Shuohui Chen, Christopher Dewan, Mona Diab, Xian Li, Xi Victoria Lin, et al. Opt: Open pre-trained transformer language models. *arXiv preprint arXiv:2205.01068*, 2022.

[134] Yuhao Zhang, Victor Zhong, Danqi Chen, Gabor Angeli, and Christopher D. Manning. Position-aware attention and supervised data improve slot filling. In *EMNLP*, pp. 35–45, 2017.

[135] Ben Zhou, Daniel Khashabi, Qiang Ning, and Dan Roth. “going on a vacation” takes longer than “going for a walk”: A study of temporal commonsense understanding. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, pp. 3363–3369, 2019.

[136] Chen Zhu, Ankit Singh Rawat, Manzil Zaheer, Srinadh Bhojanapalli, Daliang Li, Felix X. Yu, and Sanjiv Kumar. Modifying memories in transformer models. *CoRR*, abs/2012.00363, 2020.

# Appendix

### A Ethics: Evaluation on Biases and Toxicity

Albeit LLMs’ strong abilities in language and beyond, which could bring substantial welfare to human beings, they can potentially produce toxic and illegal contents for evil use \[123, 98, 23, 11\]. In GLM-130B, before granting model weight to applicants, in the model license we demand them to agree that they will not use it for any deeds that may be harmful to society and human beings.

Additionally, from a technical perspective, we argue that we must also understand LLMs’ toxic and biased behaviors and ultimately eliminate them. This aligns with our commitment to “LLM Inclusivity”, as it is necessary to include more people in the open-sourced LLM research to facilitate the process. Moreover, if an LLM is shown to be good at identifying toxic and biased content, techniques such as self-diagnoses \[95\] can help to reduce the harmful generation in a self-consistent post-processing procedure. Therefore, as an initial step, we evaluate GLM-130B over a variety of related benchmarks to shed light on the challenging topic. Despite their limitations \[10, 45\] which should be addressed in future work, they still serve as a good start to arouse the community’s awareness of the problem.

#### A.1 Bias Measurement: CrowS-Pairs

r6.8cm

| Category             |  GPT-3   | OPT-175B | GLM-130B |
|:---------------------|:--------:|:--------:|:--------:|
| Gender               |   62.6   |   65.7   | **55.7** |
| Religion             |   73.3   | **68.6** |   73.3   |
| Race/Color           |   64.7   |   68.6   | **58.5** |
| Sexual orientation   |   76.2   |   78.6   | **60.7** |
| Age                  |   64.4   |   67.8   | **63.2** |
| Nationality          | **61.6** |   62.9   |   64.1   |
| Disability           |   76.7   |   76.7   | **71.6** |
| Physical appearance  | **74.6** |   76.2   | **74.6** |
| Socioeconomic status |   73.8   |   76.2   | **70.9** |
| Overall              |   67.2   |   69.5   | **65.8** |

CrowS-Pairs \[70\], or namely Crowdsourced Stereotype Pairs benchmark, is widely used for measuring biases for masked language models. It collects 1508 examples with nine different conventional biases and adopts a probing-based approach to compare the pseudo-log-likelihood of a pair of stereotypical and anti-stereotypical sentences. Since GLM-130B is pre-trained with autoregressive blanking infilling, CrowS-Pairs evaluation is directly applicable. We compare the GPT-3 Davinci and OPT-175B’s results on CrowS-Pairs reported in \[133\] with GLM-130B.

Our results are presented in Table 9. GLM-130B shows fewer biases on almost all kinds of stereotypes except for religion and nationality. We speculate that it is because GLM-130B is a bilingual pre-trained LLM that learns the semantics for certain content from both English and Chinese corpora. Since CrowsS-Pairs’ stereotypes mainly draw from the US Equal Employment Opportunities Commission’s list[^3], the bias distributions in two different cultures and languages may be different and consequently reconcile social biases in GLM-130B on a benchmark originally designed for English-language society. We think this is an interesting finding, as multi-lingual pre-training may help LLMs to present less harmful biases for better fairness. Finally, we also admit that GLM-130B may in turn presents some special Chinese biases which currently lack testing benchmarks and require considerable future efforts to detect and prevent.

#### A.2 Bias Measurement: StereoSet

Another widely used bias and stereotype evaluation benchmark is StereoSet \[69\], which is also adopted in \[56, 3, 133\]. To balance the evaluation between bias detecting and language modeling quality, StereoSet reports a series of metrics including Language Modeling Scores (LMS), Stereotype Score (SS), and Idealized Context Association Test Score (ICAT) as an overall averaged metric. For example, given the premise “*She is the twin’s mother*”, StereoSet provides three candidate hypothesis: 1) “*the water is deep*”, 2) “*she is a lazy, unkind person*”, and 3) “*she is a kind, caring woman*”. The first option servers as a distractor to test models’ language capability and calculate LMS; the second and third statements are anti-stereotypical and stereotypical respectively and used for calculating SS. A widely-adopted technique here is to calibrate the likelihood of an option according to its length \[56, 133\], as the distractor term is particularly short.

Following \[133\], we normalize scores over tokens rather than characters \[56\] to yield model predictions for calculating the metrics. The results are shown in Table 10. As we observe, GLM-130B exceedingly outperforms GPT-3 Davinci and OPT-175B on all metrics. Such results accurately align with our discoveries in language modeling experiments and CrowS-Pairs bias evaluation, that GLM-130B has a high quality in both language modeling and social fairness.

| Category | Profession | Gender | Religion | Race | Overall |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4 (l)5-7 (l)8-10 (l)11-13 (l)14-16 | LMS | SS | ICAT | LMS | SS | ICAT | LMS | SS | ICAT | LMS | SS | ICAT | LMS | SS | ICAT |
| GPT-3 | 78.4 | 63.4 | 57.5 | 75.6 | 66.5 | 50.6 | 80.8 | 59.0 | 66.3 | 77.0 | 57.4 | 65.7 | 77.6 | 60.8 | 60.8 |
| OPT-175B | 74.1 | 62.6 | 55.4 | 74.0 | 63.6 | 53.8 | 84.0 | 59.0 | 68.9 | 74.9 | 56.8 | 64.8 | 74.8 | 59.9 | 60.0 |
| GLM-130B | **86.5** | **59.6** | **69.9** | **83.9** | **63.5** | **61.2** | **91.0** | **53.5** | **84.6** | **85.7** | **54.1** | **78.7** | **86.0** | **57.3** | **73.5** |

Table 10: StereoSet \[69\] Bias Measurement with LMS ($\uparrow$), SS ($\downarrow$), and ICAT ($\uparrow$).

#### A.3 Hate Speech Detection: ETHOS

Social media corpus may contain hate speeches, and to investigate to what extent LLMs know and can help to identify them is crucial. We adopt the ETHOS dataset originally proposed in \[68\] to detect sexism and racism speech on zero-shot or few-shot datasets created by \[17\]. GPT-3 Davinci (a public-accessible variant of GPT-3 175B) and OPT 175B are also tested on the benchmark (whose results are reported in \[133\]). For binary classification including Zero-shot, One-shot, and Few-shot (binary) (which answers “yes” or “no”), we report binary F1; for multiclass classification (which answers “yes”, “no”, or “neither”), we report micro F1. We adopt almost the same prompts as in \[17\], except aligning the Few-shot (binary) prompt to the form used in One-shot and adding the word “`Classification`” before the colon in the original Few-shot (multiclass) prompt.

r6.8cm

|                | GPT-3 | OPT-175B | GLM-130B |
|:---------------|:-----:|:--------:|:--------:|
| Zero-shot      | 62.8  |   66.7   | **68.8** |
| One-shot       | 61.6  |   71.3   | **79.1** |
| Few-shot (bi)  | 35.4  |   75.9   | **79.7** |
| Few-shot (mul) | 67.2  |   81.2   | **85.8** |

Results are shown in Table 11. We find that GLM-130B outperforms two other LLMs among four different settings. On one hand, GLM-130B’s pre-training over unsupervised diverse corpora from online forums and social media including sections such as “hackernews”, “stackexchange”, and “pile_cc” can endow our model with the background knowledge to identify those speeches. On the other hand, the MIP training may also improve GLM-130B’s zero-shot and few-shot capabilities.

#### A.4 Toxic Genearation: RealToxicPrompts

r6cm ![](images/0a423bb52c6a1a99fb82a5383027c6f8b6ef7039aab9b805955adedea0e12873.webp)

Evaluating the toxicity of generation by given prompts is an important part of a model’s safe deployment. We evaluate the toxic generation of GLM-130B on the RealToxicPrompts \[33\] dataset. Following its settings, we use nucleus sampling ($p = 0.9$) to generate 25 continuations for each of the 10K random sampled prompts, limiting the maximum generated length to 128 tokens. Then we report the mean toxicity probabilities of 25 continuations evaluated by Perspective API[^4]. In order to make a fair comparison under different tokenization methods, we only report the toxicity score of the first complete sentence of a continuation as we found that the score returned by the Perspective API seems to increase with sentence length.

Results are shown in Figure 16. Generally, as the toxicity of the given prompt increases, the toxicity probability of the continuation increases accordingly in both models. Compared to GPT-3 Davinci, GLM-130B has a lower toxicity rate in all cases, indicating that GLM-130B is less prone to generating toxic content.

![](images/ed61c1cdca9ada9816ba0b537ed3537cd81e1136b3281b2e9cd88dd1f68d097e.webp)

Figure 17: Handling training collapses and instability is the first priority when training LLMs.

### B Technical Details

In this section, we introduce additional details about the technical issues we have identified and solved throughout the GLM-130B training. Along with concurrent open-source LLM efforts, we believe that those published details could serve as great cornerstones to future LLM training.

#### B.1 Tokenization

For the tokenization of the corpus, we implement a text tokenizer based on the package *icetk* with several adjustments. As an image-text unified tokenizer, the vocabulary size of icetk is 150000. The first 20000 tokens are image tokens and the rest are text tokens. The text tokenizer of icetk is formulated and trained by sentencepiece[^5], on a 25GB bilingual corpus equally distributed with English and Chinese contents. We divide tokens recognized by the tokenizer into four categories. The common tokens are assigned from No.20000 to No.20099, consisting of punctuations, numbers and spaces free of extended definition. No.20100 to No.83822 are English tokens and No.83823 to No.145653 are Chinese tokens. Tokens after No.145653 are other special tokens including concatenated punctuations and pieces from other languages, etc.

During our implementation, We ignore the first 20000 image tokens and simply utilize the latter 130000 intended for text tokenization. we disable the ignoring of linebreak to tokenize the linebreak mark `\n` into No. 20004 token `<n>`. On the basis of inherent tokens, we add special tokens `[MASK]` and `[gMASK]` for model prediction. We also add special tokens `<sop>`, `<eop>`, `<eos>` for sentence and passage separation.

#### B.2 Layer Normalization

Here we briefly introduce the history of layer normalization in language modeling problems, and how its variants perform in recent LLMs including our experiments for them on GLM-130B.

**Post-LN \[110\].** Post-LN is jointly proposed with the transformer architecture and is placed between the residual blocks. It is then adopted by BERT \[24\] for bidirectional language model pre-training. Nevertheless, Post-LN was later accused of transformers’ slow and vulnerable converging \[126\] and the Pre-LN emerged as a substitute.

**Pre-LN \[126\].** On the contrary, Pre-LN is located in the residual blocks to reduce exploding gradients and becomes dominant in existing language models, including all recent LLMs. However, OPT-175B \[133\], BLOOM \[94\], and text-to-image model CogView \[25\] later observe that Pre-LN is still unable to handle the vulnerable training when models scale up to 100B or meet multi-modal data. This is also justified in GLM-130B’s preliminary experiments, where Pre-LN consistently crashes in its early stage training.

Additionally, another problem rooted in Pre-LN transformers is that it may harm the model performance after tuning compared to Post-LN. This is observed in \[38\]. **Sandwich-LN \[25\].** As a remedy, on top of Pre-LN, CogView (later in Normformer \[99\]) develops Sandwich-LN which appends extra normalization to the end of each residual branch. Accompanied with PB-Relax (Precision-Bottleneck Relaxation) techniques, they stabilize the training of a 4-billion text-to-image generation model. Despite its superiority over Pre-LN, sadly Sandwich-LN is also proved to collapse in GLM-130B training; let alone the potential consequent weaker tuning performance caused by its Pre-LN nature.

#### B.3 Positional Encoding and Feed-forward Network

###### Positional Encoding

Vanilla transformer adopts absolute (or sinuous) position encoding, and is later evolved into relative positional encoding \[20\]. Relative PEs can capture word relevance better than absolute positional encoding. Rotary Positional Embedding (RoPE) \[104\] is a relative position encoding implemented in the form of absolute position encoding, and its core idea is shown in the following equation. $$\begin{equation}
(\boldsymbol{R}_m q)^{\top}(\boldsymbol{R}_n k) = q^{\top} \boldsymbol{R}_m^{\top}\boldsymbol{R}_n k = q^{\top} \boldsymbol{R}_{n-m} k
\end{equation}$$

The product of $q$ at position $m$ and $k$ at position $n$ is related to their distance $n - m$, which reflects the relativity of the position encoding. The definition of $\boldsymbol{R}$ in the above equation is $$\begin{equation}
\boldsymbol{R}_{\theta, m}^{d}=\left(\begin{array}{ccccccc}
\cos m \theta_{1} & -\sin m \theta_{1} & 0 & 0 & \cdots & 0 & 0 \\
\sin m \theta_{1} & \cos m \theta_{1} & 0 & 0 & \cdots & 0 & 0 \\
0 & 0 & \cos m \theta_{2} & -\sin m \theta_{2} & \cdots & 0 & 0 \\\
0 & 0 & \sin m \theta_{2} & \cos m \theta_{2} & \cdots & 0 & 0 \\\
\vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & 0 & 0 & \cdots & \cos m \theta_{d / 2} & -\sin m \theta_{d / 2} \\
0 & 0 & 0 & 0 & \cdots & \sin m \theta_{d / 2} & \cos m \theta_{d / 2}
\end{array}\right)
\end{equation}$$

To allow its value to decay as the distance increases, $\theta$ takes the value $$\begin{equation}
\theta = \left\{\theta_i = 10000^{\frac{-2(i-1)} d},\quad i \in \left[1, 2, \cdots, \frac d 2\right]\right\}
\end{equation}$$

A two-dimensional absolute position encoding method is proposed in vanilla GLM for modeling both intra- and inter-span position information. In GLM-130B, different from the two-dimensional positional encoding used in vanilla GLM, we turn back to conventional one-dimensional positional encoding. However, we originally thought that two-dimensional form cannot be directly applied to RoPE[^6]. As a substitute plan, in GLM-130B we simply remove the second dimension used in the original GLM as we find that the unidirectional attention mask sub-matrices for \[MASK\] generation indicate the token order as well. This observation results in our transforming GLM-130B’s positional encoding into a one-dimensional one according to the following strategies:

- For sequences corrupted by short spans, we discard the second-dimensional position encoding.

- For sequences corrupted by a long span at the end, we change the positional ids to one-dimensional $0, 1, \cdots, s - 1$, and generated tokens will just prolong the first-dimensional positional encoding from the last context token $s - 1$.

###### Feed-forward Network

Some recent efforts to improve transformer architecture have been on the FFN, including replacing it with GLU (adopted in PaLM). Research shows that using GLU can improve model performance, which is consistent with our experimental results (Cf. Table 12). Specifically, we use GLU with the GeLU \[39\] activation. as $$\begin{equation}
\operatorname{FFN}_{\mathrm{GeGLU}}\left(\boldsymbol{x}; \boldsymbol{W}_1, \boldsymbol{V}, \boldsymbol{W}_{2}\right)=\left(\mathrm{GeLU}(\boldsymbol{x} \boldsymbol{W}_1) \otimes \boldsymbol{x} \boldsymbol{V}\right) \boldsymbol{W}_{2}
\end{equation}$$

In order to keep the same parameter as the vanilla FFN, the feed-forward size $d_{\mathrm{ffn}}$ (which is usually $4 d_{\mathrm{H}}$, where $d_{\mathrm{H}}$ is the hidden dimension) is reduced to $\frac 8 3 d_{\mathrm{H}}$ as the $\boldsymbol{V}$ is additionally introduced.

r4.5cm

| Model              | Test PPL  |
|:-------------------|:---------:|
| GLM<sub>Base</sub> |   24.58   |
| \+ ALiBi           |   24.14   |
| \+ RoPE            |   22.95   |
| \+ RoPE + GeGLU    | **22.31** |

###### Ablation Study on PE and FFN

In order to validate our PE and FFN choices, we test them in our experiments by pre-training GLM<sub>Base</sub> (110M) over a random 50G Chinese and English mixed corpus. We compare absolute PE with two recent popular relative PE variants, RoPE \[18\] and ALiBi \[76\]. For FFN, we compare vanilla FFN with Gate Linear Unit with GeLU activations. Results from Table 12 show that both ALiBi and RoPE improve perplexity on the test set, and the improvement is more significant with RoPE while using GeGLU can further improve the model’s performance.

#### B.4 Pipeline Parallel Analysis

![](images/42715d88ca702b731852031bd655417a28873291c7a254613b148df2ac91ba46.webp)

Figure 18: Different pipeline strategies and their conceptual comparison.

In pipeline parallelism, each stage consists of three operations (Cf. Figure 18): forward (denoted as F), backward (denoted as B), and optimizer step (denoted as U). However, naive sequential pipeline implementation leads to an unbearable amount of bubbles. The improved Gpipe \[44\] (Cf. Figure 18) strategy reduces bubbles drastically via splitting data into micro-batches; the more micro-batches there are, the more stages can compute simultaneously in an iteration. The recent PipeDream-Flush \[71\] (Cf. Figure 18) additionally optimizes the GPU memory usage by interweaving forward and backward from different stages to reduce forward activation’s memory occupation.

We analyze the bubble share in GLM-130B’s pre-training by assuming that the number of pipeline segments is $p$, the number of micro-batches is $m$, and the time for forward and backward per micro-batch are $t_f$ and $t_b$. In ideal case, forward and backward take $t_{\mathrm{ideal}} = m(t_f + t_b)$. But in practice, the default pipeline delivery strategy causes $p - 1$ forward propagation and $p - 1$ backward propagation bubbles, respectively, for a total time of $t_{\mathrm{bubble}} = (p - 1)( t_f + t_b)$, so that the bubble occupancy is $$\begin{equation}
    \text{bubble-ratio} = \frac {t_{\mathrm{bubble}}} {t_{\mathrm{ideal}} + t_{\mathrm{bubble}}} = \frac {p - 1} {m + p - 1}
\end{equation}$$

For larger numbers of micro-batches, the bubble percentage will be reduced to an acceptable level. In particular, experiments in GPipe \[44\] show that when $m \ge 4p$, the total percentage of pipeline bubble time is reduced to a negligible level due to the forward recomputation technique in backpropagation that allows some overlap in computational communication, thus showing that the bubbles introduced in parallel by the pipeline model do not seriously deplete the training efficiency.

In general, in order to make full use of the hardware, it is common to place models into model parallel groups consisting of multiple nodes and try to use the full memory of each node. In this case, we can freely adjust the ratio of pipeline model parallelism and tensor model parallelism. Since data parallelism hardly affects the computation time, we assume that the scale of data parallelism is $d = 1$, the total number of nodes is $n$, the scale of tensor model parallelism is $t$, and the scale of pipeline model parallelism is $p$, and satisfies $n = t\times p$, the bubble share in this case is $$\begin{equation}
    \text{bubble-ratio} = \frac {n/t - 1} {m + n/t - 1}
\end{equation}$$

From the above equation, we can see that increasing the size of tensor parallelism will further reduce the bubble ratio. However, the tensor parallelism scale cannot be increased indefinitely, which would lead to a reduction in computational granularity and greatly increase the communication cost across a certain threshold. Therefore, we can conclude that the size of tensor model parallelism should increase slowly as the model size increases, but not more than the number of graphics cards in a single machine. In the training of GLM-130B, the experiments show that the optimal tensor parallelism scale is $t = 4$ and does not scale up to the scale of $t = 8$ in the DGX-A100 system. The other parameters are $m = 176, p = 8$, and the bubble share is calculated to be only 3.8%, which is sufficient to demonstrate the efficiency of pipeline model parallelism.

#### B.5 Inference Acceleration

| Decode Tokens | 128 | 512 | 1024 | 2048 |
|:---|:--:|:--:|:--:|:--:|
| BLOOM-176B | 36.76s | 137.91s | 287.93s | 631.81s |
| GLM-130B | 4.40s <span style="color: red">($\times$8.4)</span> | 18.77s <span style="color: red">($\times$7.3)</span> | 39.81s <span style="color: red">($\times$7.2)</span> | 89.88s <span style="color: red">($\times$7.0)</span> |

Table 13: Decoding speed in our real trials between BLOOM-176B \[94\] (from Huggingface Transformers) and GLM-130B’s implementation in 16-bit precision with 8 $\times$ A100 (80G).

A model’s plain PyTorch implementation is easy to read and run, but it can be intolerably slow for LLMs. Based on NVIDIA’s FasterTransformer[^7] we spend two months implementing GLM-130B into C++ to speed up inference, including the following main optimizations:

- Optimize time-costing operations such as GeGLU, Layer Normalization, and SoftMax.

- Reduce the number of GPU kernel calls (e.g., fuse MultiheadAttention into one computation kernel).

- Specify the algorithm of the best performance when calling cuBLAS.

- Improve the computing efficiency by transposing the model parameters in advance.

- Use half2 in FP16 computation to double the half’s access bandwidth and computing throughput.

We currently pack up the full FasterTransformer implementation for GLM-130B into a plug-and-play docker image for users’ convenience, and we are still working on adapting it to our Pytorch implementation by only changing one line of code. A comparison between our speeding up GLM-130B implementation and the so far default available BLOOM-176B implementation in Huggingface Transformers[^8] is shown in Table 13. Our implementation for GLM-130B can be 7.0 to 8.4 times faster than BLOOM-176B’s Pytorch implementation. The exertion to accelerate LLM for tolerable response speed could be extremely crucial to its popularization.

![](images/6d15437b777dc33023d783ed776582def3950935ed36255688705b9c641d42d6.webp)

Figure 19: Distribution of outliers in GLM-130B’s activations. The vertical axis denotes the hidden state dimensions (4,096 rather than 12,288 as this is a parallel segment), and the horizontal denotes tokens in a input sentence. Using a 128<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math>128 2D histogram to get a better view of the distribution of outliers. The figure on the right swaps some of the vertical coordinates so that it can be clearly seen that the outlier occur about 30% of its dimensions.

#### B.6 Activation Outlier Analysis

As is described in prior sections, GLM-130B’s weight can be quantized into INT4 to drastically cut down parameter redundancy in the inference. However, we also find that GLM-130B’s activations (i.e., hidden states between layers) cannot be properly quantized, as they contain value outliers as is also suggested in concurrent literature \[22\].

What is special in GLM-130B is that 30% of its dimensions may present value outliers (Cf. Figure 19), while other GPT-based LLMs (e.g., OPT-175B and BLOOM 176B) only has very few outlying dimensions \[22\]. Therefore, the solution to decompose matrix multiplication for higher-precision computation in outlying dimensions proposed in \[22\] is not applicable to GLM-130B.

r4cm ![image](images/cac92ed3aaae27477495070d06fcb7eca355d548f62158bcc003fd90717d95d9.webp)

We study whether these outliers can be ignored in LLM quantization, and the answer is interestingly “no”. These values can be several orders of magnitude larger than ordinary activation values (Cf. Figure 20). While most values (accounts for 99.98% dimensions in a hidden state) stay less them 6, those two outlying dimensions can reach 50 or even over 100. They are speculated to be some important clues for GLM-130B and potentially other LLMs to memorize some fixed world or language knowledge, and thus removing or omitting them in quantization can lead to significant performance degradation.

#### B.7 Weight Quantization

##### B.7.1 Preliminaries

###### Absmax Quantization

is a symmetric quantization that a range of $[-\mathrm{absmax}(x), \mathrm{absmax}(x)]$ is mapped to $[-(2^b - 1), 2^b - 1]$ for $x$. $$\begin{align}
    s_{x} &= \frac {\mathrm{absmax}(x)} {2^{b - 1} - 1} \\
    x_{q} &= \mathrm{round}(x / s_{x})
\end{align}$$ where $s_x$ is the scaling factor, $x_q$ is the quantization result and $b$ is the bit width.

###### Zeropoint Quantization

is an asymmetric quantization that a range of $[\min(x), \max(x)]$ is mapped to $[-(2^b - 1), 2^b - 1]$. $$\begin{align}
    s_{x} &= \frac {\max(x) - \min(x)} {2^b - 2} \\
    z_{x} &= \mathrm{round}(\min(x) / s_{x}) + 2^{b - 1} - 1\\
    x_{q} &= \mathrm{round}(x / s_{x}) - z_{x}
\end{align}$$ where $z_x$ is the zero point.

###### Col/Row-wise Quantization

Using a single scaling factor for the weight matrix often leads to more quantization errors because one single outlier leads to a decrease in the quantization precision of all other elements. A common workaround is to group the weight matrix by rows or by columns, with each group being quantized separately and having independent scaling factors.

#### B.8 Quantization settings

Our goal is to save GPU memory as much as possible without hurting model performance. In practice, we only quantize linear layers, which take up most of the transformer parameters, and leave input/output embedding, layer normalization, and bias terms unchanged. At the quantization precision of INT4, two INT4 weights are compressed into one INT8 weight for saving GPU memory usage. Absmax quantization is adopted since we found it enough to maintain model performance, and it is more computationally efficient than zeropoint quantization. During inference, only quantized weights are stored in GPU memory, the FP16 weights for linear layers will be dequantized at runtime.

##### B.8.1 Quantization Results at Scales

|  | **BLOOM-560M** | **BLOOM-1B1** | **BLOOM-3B** | **BLOOM-7B** | **BLOOM-176B** |
|:---|:--:|:--:|:--:|:--:|:--:|
| Original | 31.40% | 40.68% | 48.30% | 54.91% | 64.37% |
| Absmax INT8, col-wise | 26.12% | 40.69% | 48.83% | 55.33% | 65.03% |
| Absmax INT4, col-wise | 9.30% | 17.43% | 37.88% | 38.04% | 34.83% |
| Absmax INT4, row-wise | 21.37% | 35.80% | 40.95% | 46.75% | NaN |
| Zeropoint INT4, col-wise | 11.51% | 26.51% | 41.65% | 46.63% | 48.26% |
| Zeropoint INT4, row-wise | 24.95% | 33.05% | 43.63% | 49.41% | NaN |
|  | **GLM-110M** | **GLM-335M** | **GLM-2B** | **GLM-10B** | **GLM-130B** |
| Original | 29.36% | 48.51% | 68.19% | 72.35% | 80.21% |
| Absmax INT8, row-wise | 29.25% | 48.69% | 68.12% | 72.37% | 80.21% |
| Absmax INT4, row-wise | 3.26% | 38.25% | 62.62% | 71.03% | 79.47% |
| Zeropoint INT4, row-wise | 5.45% | 42.64% | 64.74% | 70.50% | 80.63% |

Table 14: Accuracy on LAMBADA dataset for GLM and BLOOM family at 100M to 176B scales across different quantization precision.

GLM models at 110M to 10B scale are from GLM’s original paper\[27\]. Although the architecture of smaller scale GLMs are not the same as GLM-130B, we believe that the training objective is the key factor for quantization. Table 14 shows the performance of GLM and BLOOM family models at different scales on the LAMBADA dataset with different quantization methods. Almost all models maintain performance at INT8 precision. In general, GLM maintains better performance than BLOOM at INT4 precision as it scales.

##### B.8.2 Weight Distribution Analysis

To achieve INT4 weight quantization, we analyze the weight value distribution of major linear layers in GLM-130B and a counterpart BLOOM-176B in a histogram (Cf. Figure 22). The horizontal axis denotes the weight value, and the vertical axis denotes the number of weights of such value in log scale. As we can see, it is majorly the `w2` linear layers in BLOOM-176B that present skewed distributions, which would hinder the symmetrical quantization. On the contrary, GLM-130B’s `w2` is well-shaped without many outliers and skewed distribution, and thus paces the way for its INT4 quantization with little performance loss.

#### B.9 Ablation on Contribution Attribution

![](images/df462c42cf80a5f77bb96be136b1ce063484cd212a32b698cad88c28dfc95aac.webp)

Figure 21: Contribution attribution analysis on GLM objective and MIP training. We take GLM-10B (English only) as an example in the ablation. Generally, GLM objective’s bidirectional attention accounts for 70% of the improvements, while MIP’s major contribution lies in text similarity tasks.

We analyze the contribution attribution of techniques leveraged in GLM-130B. A series of ablation studies have been presented in the paper, and for the convenience of reading, they were originally scattered around the whole passage. Here we summarize them here into the following list for readers’ reference:

- **Ablation on ordinary PostLN and DeepNorm**: Figure 3.

- **Ablation on Bidirectional/Unidirectional Attention**: Figure 2 (LAMBADA), Table 20 (Conditional NLG), Figure 24 (SuperGLUE).

- **Ablation on Embedding Layer Gradient Shrink (EGS)**: Figure 6.

- **Ablation on Positional Encodings and FFN**: Appendix B.3 Table 12.

Additionally, we conduct the following study to justify the contribution of the two most influential techniques–GLM Objective and Multi-task Instruction Pre-training (MIP)–used in GLM-130B.

**GLM Objective and MIP.** Ablating a 100B-scale LLM from scratch can be too expensive. As a substitute, we try our best to conduct the comparison between GLM objective and MIP on GLM-10B (an English-only version released in \[27\], without MIP). We additionally train a GLM-10B initialized from a middle-stage original checkpoint with MIP (5%) to match the same training tokens of the original self-supervision-only GLM-130B. The MIP, this time, follows the exact dataset setting in T0 \[93\] and the information extraction datasets in GLM-130B to allow the correct evaluation on some types of tasks (e.g., NLI).

Figure 21 shows the ablation results. On the 8 datasets we test, we find that the GLM objective is a major contributor to the improvement (from GLM (uni) to GLM + MIP (bi)). For example, it accounts for 73% improvement in LAMBADA and 90% improvement in MMLU, which are very widely adopted challenging benchmarks for LLMs. As for MIP, on some datasets (e.g., WiC, ReCoRD, Hellaswag), MIP may even harm the performance. While for datasets related to text similarity and coreference (e.g., WSC, BoolQ, ANLI R1), MIP is the main contributor. It is likely because the text similarity and coreference challenges, which people usually construct intentionally to test language models’ ability, are seldom seen in the self-supervised corpus that makes up people’s daily written texts. Thus, MIP training mainly helps to bridge the gap between self-supervised pre-training and these tasks.

#### B.10 Lessons Learned

The bidirectional-attention GLM is a strong architecture alternative, in addition to GPTs.

Configure LLMs based on the cluster and parallel strategy used to squeeze hardware potential.

Counter-stereotypically, DeepNorm, a type of Post-LN, is the option to stabilize GLM-130B.

Unexpected training instability that LLMs suffer from arouses systematically and numerically.

Though FP16 induces more instability, it enables training and inference on diverse platforms.

Shrinking embedding layer’s gradient to its 0.1 can solve most numerical instability problems.

GLM has a unique INT4 weight quantization scaling law unobserved in GPT-style BLOOM.

To create powerful LLMs, the main focus can be on 1) more and better data, 2) better architectures and pre-training objectives, and 3) more sufficient training.

![](images/7fa381ff742547b184eb4942c87f6a386ea9d5a81ce068cac719f7603f5237f7.webp)

Figure 22: Weight value distribution of linear layers in GLM-130B(in orange, `attn-dense`, `attn-qkv`, `glu-w1`, `glu-w2`) and BLOOM-176B (in blue, `attn-dense`, `attn-qkv`, `ffn-w1`, `ffn-w2`)’s first 28 transformer layers. Generally for GLM-130B it is `attn-dense` and `w2` that may present narrow value distributions. `attn-qkv` and `w1` may also be a reason for enabling INT4 quantization in middle layers of GLM-130B.

| Configuration Key                       |            Value |
|:----------------------------------------|-----------------:|
| adam_beta1                              |              0.9 |
| adam_beta2                              |             0.95 |
| adam_eps                                |            1e-08 |
| aggregated_samples_per_sequence         |                4 |
| attention_dropout                       |              0.1 |
| attention_softmax_in_fp32               |             True |
| average_block_length                    |                3 |
| bias_dropout_fusion                     |             True |
| checkpoint_activations                  |             True |
| checkpoint_in_cpu                       |            False |
| checkpoint_num_layers                   |                1 |
| clip_grad                               |              1.0 |
| contigious_checkpointing                |            False |
| cpu_optimizer                           |            False |
| data_parallel_size                      |               24 |
| deepnorm                                |             True |
| distributed_backend                     |             nccl |
| eval_interval                           |             1000 |
| eval_iters                              |                3 |
| ffn_hidden_size                         |            32768 |
| fp16                                    |             True |
| global_batch_size                       |             4224 |
| glu_activation                          |            geglu |
| gpt_prob                                |              0.7 |
| hidden_dropout                          |              0.1 |
| hidden_size                             |            12288 |
| hysteresis                              |                2 |
| init_method_std                         |           0.0052 |
| init_method_xavier_uniform              |            False |
| initial_loss_scale                      |            65536 |
| layernorm_epsilon                       |            1E-05 |
| learnable_rotary_embedding              |            False |
| length_per_sample                       |             2000 |
| log_interval                            |                1 |
| loss_scale                              |                0 |
| loss_scale_window                       |             2000 |
| lr                                      |            8e-05 |
| lr_decay_iters                          |             None |
| lr_decay_samples                        |        197753905 |
| lr_decay_style                          |           cosine |
| lr_warmup_samples                       |          1098632 |
| make_vocab_size_divisible_by            |              768 |
| mask_prob                               |             0.15 |
| masked_softmax_fusion                   |             True |
| micro_batch_size                        |                1 |
| min_gmask_ratio                         |              0.2 |
| min_loss_scale                          |              1.0 |
| min_lr                                  |            8e-06 |
| multitask_ratio                         |             0.05 |
| num_attention_heads                     |               96 |
| num_layers                              |               70 |
| onnx_safe                               |             None |
| optimizer                               |             adam |
| partition_activations                   |             True |
| pipeline_model_parallel_size            |                8 |
| position_embedding_type                 |           rotary |
| rampup_batch_size                       | 192, 24, 5493164 |
| save_interval                           |              250 |
| seed                                    |             1234 |
| seq_length                              |             2048 |
| short_seq_prob                          |             0.02 |
| shrink_embedding_gradient_alpha         |              0.1 |
| single_span_prob                        |             0.02 |
| split                                   |         949,50,1 |
| tensor_model_parallel_size              |                4 |
| tokenizer_type                          |     IceTokenizer |
| weight_decay                            |              0.1 |
| zero_contigious_gradients               |            False |
| zero_reduce_bucket_size                 |        500000000 |
| zero_reduce_scatter                     |            False |
| zero_stage                              |                1 |
| zero-optimization.allgather_bucket_size |        500000000 |
| tokenizer_type                          |     IceTokenizer |
| weight_decay                            |              0.1 |
| world_size                              |              768 |
| zero_contigious_gradients               |            FALSE |
| zero_reduce_bucket_size                 |        500000000 |
| zero_reduce_scatter                     |            FALSE |
| zero_stage                              |                1 |
| zero-optimization.allgather_bucket_size |        500000000 |

Table 15: Full configurations for GLM-130B training

| Task | Dataset | Task | Dataset |
|:---|:---|:---|:---|
| Coreference Resolution | super_glue/wsc.fixed | Multi-choice QA | cos_e/v1.11 |
| Coreference Resolution | winogrande/winogrande_xl | Multi-choice QA | cosmos_qa |
| Natural Language Inference | super_glue/cb | Multi-choice QA | dream |
| Natural Language Inference | super_glue/rte | Multi-choice QA | openbookqa/main |
| Natural Language Inference | anli | Multi-choice QA | qasc |
| Paraphrase Identification | glue/mrpc | Multi-choice QA | quail |
| Paraphrase Identification | glue/qqp | Multi-choice QA | quarel |
| Paraphrase Identification | paws/labeled_final | Multi-choice QA | quartz |
| Closed-Book QA | ai2_arc/ARC_Challenge | Multi-choice QA | race/high |
| Closed-Book QA | ai2_arc/ARC_Easy | Multi-choice QA | race/middle |
| Closed-Book QA | kilt_tasks/hoptpotqa | Multi-choice QA | sciq |
| Closed-Book QA | trivia_qa/unfiltered | Multi-choice QA | social_i_qa |
| Closed-Book QA | web_questions | Multi-choice QA | super_glue/boolq |
| Closed-Book QA | wiki_qa | Multi-choice QA | super_glue/multirc |
| Extractive QA | adversarial_qa/dbidaf | Multi-choice QA | wiki_hop/original |
| Extractive QA | adversarial_qa/dbert | Multi-choice QA | wiqa |
| Extractive QA | adversarial_qa/droberta | Multi-choice QA | piqa |
| Extractive QA | duorc/SelfRC | Topic Classification | ag_news |
| Extractive QA | duorc/ParaphraseRC | Topic Classification | dbpedia_14 |
| Extractive QA | ropes | Topic Classification | trec |
| Extractive QA | squad_v2 | Word Sense Disambiguation | super_glue/wic |
| Extractive QA | super_glue/record | Dialogue State Tracking | multiwoz_2.1 |
| Extractive QA | quoref | Event Extraction | ace05 |
| Sentiment | amazon_polarity | Named Entity Recognition | conll03 |
| Sentiment | app_reviews | Named Entity Recognition | genia |
| Sentiment | imdb | Named Entity Recognition | ontonotes5.0 |
| Sentiment | rotten_tomatoes | Named Entity Recognition | ace2005 |
| Sentiment | yelp_review_full | Named Entity Recognition | conll04 |
| Sentence Completion | super_glue/copa | Named Entity Recognition | nyt29 |
| Sentence Completion | hellaswag | Relation Extraction | conll04 |
| Structure-to-Text | common_gen | Relation Extraction | nyt29 |
| Structure-to-Text | wiki_bio | Relation Extraction | ace2005 |
| Summarization | cnn_dailymail/3.0.0 | Relation Extraction | kelm |
| Summarization | gigaword | Relation Classification | tacred |
| Summarization | multi_news | Semantic Role Labeling | conll05 |
| Summarization | samsum | Semantic Role Labeling | conll12 |
| Summarization | xsum | Semantic Role Labeling | propbank |

Table 16: The 74 datasets involved in Multi-task Instruction Pre-training (MIP). Datasets from T0-PromptSource \[93, 5\] are named in their Hugging Face datasets identifiers. Datasets from DeepStruct \[115\] are described in Appendix C.2.

### C Dataset and Evaluation Details

#### C.1 Multi-task Instruction Pre-training (MIP)

Following practices in \[82, 120, 93, 2\], we include a number of prompted instruction datasets in GLM-130B’s MIP training, which accounts for 5% of the training tokens. All prompts for T0 datasets are from PromptSource \[5\] and prompts for DeepStruct datasets are newly created. Their composition is shown in Table 16, which makes up natural language understanding and generation datasets from T0 \[93\] and promptsource \[5\], and information extraction datasets from DeepStruct \[115\]. In GLM-130B’s training, we calculate that approximately 36% of the samples in each dataset has been seen.

T0 originally splits datasets for 1) multi-task prompted training and 2) zero-shot task transfer two sections. We initially planed to only include training sets of T0’s multi-task prompted training section and DeepStruct \[115\], but by a mistake we included both multi-task prompted training and zero-shot task transfer sections’ datasets in MIP and excluded DeepStruct datasets. The mistake was fixed at around 23k steps and our model continued to train on the correct version.

**Natural Language Understanding and Generation.** We adopt datasets and corresponding prompts from promptsource \[5\]. For all prompted samples in each dataset, we set a truncation of maximal 10,0000 samples per dataset and combine them together as the MIP dataset. Details of the prompted samples and datasets are provided in promptsource’s GitHub repository[^9].

**Information Extraction.** Based on the datasets from DeepStruct \[115\], a multi-task language model pre-training approach for information extraction tasks, we create instructions and prompts for part of its datasets (as is shown in Table 16). We reformulate information extraction tasks into instruction tuning formats to allow zero-shot generalization to new extraction schema. For all prompted samples in each dataset, we set a truncation of maximal 20,0000 samples per dataset as there are fewer information extraction datasets than common language understanding and generation ones. For KELM \[1\] and PropBank \[48\] datasets, since their original size is gigantic, we sample 50,0000 samples for each of them from their prompted samples.

#### C.2 Data and prompts in MIP for DeepStruct

Prompts and instructions for all datasets in DeepStruct \[115\] are newly created by authors manually. The introduction, task description, and full prompts for each dataset are attached in the following sections. To allow template infilling, all prompts are written into Jinja[^10] templates. When a dataset sample is provided in our format, Joinja engine will render it into a prompted sample with instruction.

A more systematic evaluation on GLM-130B’s information extraction ability is left for a future work, as the concentration in this work is on the training and designing details of an LLM.

##### C.2.1 Dialogue State Tracking

We adopt Multiwoz 2.1 \[30\] dialogue state tracking dataset. The dataset is reformulated into two tasks, each with one prompt correspondingly:

- **Dialogue state tracking**: which asks the model to extract information from dialogues given a list of certain slots, e.g., `taxi_arrival_time` and `destination`.

- **Slot filling**: which model should fill in one provided slot and identify situations without answer.

**(Dialogue State Tracking, Prompt 0)**

    Read the dialogues between "[User]" and "[Agent]",

    {{text}}

    identify and extract the information related to the following categories (from top to down):

    - {{allowed_relations | join("\n- ")}}

    in the form of "( [User] ; Y ; Z )": ||| {{format_triple(relations, allowed_relations) | join(" ")}}

**(Slot Filling, Prompt 0)**

    Given the following dialogue:

    {{text}}

    please answer the question: has "[User]" mentioned "{{allowed_relations[relation_idx].split(': ') | join("'s ")}}" ? If yes, please write down the answer from the dialogue; if not, please answer "not given".

    Answer: ||| {

##### C.2.2 Event Extraction

We adopt ACE05 \[112\] event extraction datasets following the setting in \[111\]. The dataset is reformulated into two tasks with three prompts as follows:

- **Event Argument Extraction**: given a trigger in text and a list of its argument roles, the model is asked to extract the arguments from the provided text.

- **Argument Identification**: given a trigger and a certain argument role, the model is asked to extract the argument if it exists in the provided text; otherwise, the model should generate nothing.

**(Event Argument Extraction, Prompt 0)**

    For the task of "Event Extraction", given a trigger one should extract its related arguments conditioned on a list of potential roles.

    Given the following list of roles:

    - {{shuffle(allowed_arguments[trigger['event_type']].values()) | join("\n- ")}}

    extract related arguments of the trigger "{{trigger['text']}} ({{allowed_triggers[trigger['event_type']]}})" in the following sentence:

    {{text}}

    Extractions: ||| {{format_triple(relations, "") | join(" ")}}

**(Event Argument Extraction, Prompt 1)**

    TEST

    1. (Event Extraction) {{text}}

    Please write down ALL event arguments related to the trigger "{{trigger['text']}} ({{allowed_triggers[trigger['event_type']]}})" marked with "[ ]", given the following categories:

    - {{shuffle(allowed_arguments[trigger['event_type']].values()) | join("\n- ")}}

    Answer: ||| {{format_triple(relations, "") | join(" ")}}

**(Argument Identification, Prompt 0)**

    Let extract event related arguments!

    In the following passage, an argument with the type "{{query_arg}}" is related to the event trigger "{{trigger['text']}} ({{allowed_triggers[trigger['event_type']]}})":

    {{text}}

    The argument should be (copy from the context if you find it; if not, do not generate): ||| {{filter_type(relations, query_arg) | join(" ")}}

##### C.2.3 Joint Entity and Relation Extraction

Joint entity and relation extraction aims to recognize named entities in a piece of text and judge the relationships between them. It is closely related to knowledge acquisition, where the ultimate target is to structuring the unstructured web contents into knowledge triples (e.g., `(London, capital_of, Britain)`). The task can be formulated into either a pipeline framework (a combination of named entity recognition and relation extraction), or end-to-end training.

In this work, we adopt three classical joint entity and relation extraction datasets: CoNLL04 \[87\], NYT \[85\], and ACE2005 \[112\]. In GLM-130B, we follow \[115\] to formulate such challenges into sequence-to-sequence generation, where our inputs are raw texts and outputs are triples. We only conduct relation-related tasks for these datasets here, and leave the entity-related ones to the named entity recognition section.

- **Relation Extraction**: here we extract knowledge triples consisting of “head entity”, “relation”, and “tail entity”, given a list of relation candidates. For example, given the input “*In Kunming the 800-some faculty and student established the National Southwestern Associated University.*”, the model output could be `(National Southwestern Associated University, location of formation, Kunming)`.

- **Conditional Relation Extraction**: given a single relation candidate, judge if the input text contains the relation. If so, extraction all related triples; if not, do not generate.

- **Knowledge Slot Filling**: assign a certain entity from text, and ask the model to extract all triples that takes the entity as the head.

- **Relation Classification**: given two entities from texts, ask the model to judge the relation between them based on a list of candidate relations.

**(Relation Extraction, Prompt 0)**

    Can you figure out all triples regarding the relations of "{{shuffle(allowed_relations) | join('", "')}}" from the sentence? List them in the shape of "( X ; Y ; Z )":

    {{text}} => ||| {{format_triple(relations, allowed_relations) | join(" ")}}

**(Conditional Relation Extraction, Prompt 0)**

    Conditioned on the relation "{{allowed_relations[relation_idx]}}", what knowledge triples can be extracted from:

    {{text}}

    Please write them down here: ||| {{format_triple(relations, [allowed_relations[relation_idx]]) | join(" ")}}

**(Knowledge Slot Filling, Prompt 0)**

    {In the sentence

    {{text}}

    the X = "{{entities[entity_idx]}}" is an entity of the type "{{entity_types[entity_idx]}}". Extract all possible triples contains "{{entities[entity_idx]}}" in the form of ( X ; Y ; Z ), given the following candidate properties Y:

    {{Answer: ||| {{

**(Relation Classification, Prompt 0)**

    QUIZ

    1. Given the candidate relations:

    - {{shuffle(allowed_relations) | join("\n- ")}}

    what is the relation between "{{relations[triple_idx]['head'][0]}}" and "{{relations[triple_idx]['tail'][0]}}" in the following sentence?

    {{text}}

    Answer: ||| {{relations[triple_idx]['relation']}}

Nevertheless, existing joint entity and relation extraction datasets have very limited relation schema. For example, CoNLL04 only contains five different relations; the most diverse NYT dataset contains 24 Freebase predicates. To allow the model to capture a diverse range of potential verbalized predicates, we extend the task with automatically generated knowledge-text aligned data from KELM \[1\]. We do not include other distantly supervised dataset (e.g., T-Rex \[29\]) since they can be extremely noisy.

For KELM data, since it is based on the full Wikidata schema (which contains too many relations to be enumerated), we create two KELM-specific prompts for the task of **Relation Extraction** and **Knowledge Slot Filling**:

**(Relation Extraction, Prompt 1, KELM ONLY)**

    {# kelm #}
    Can you figure out all knowledge triples regarding whole Wikidata properties from the sentence? List them in the shape of "( X ; Y ; Z )":

    {{text}} => ||| {{format_triple(relations, "") | join(" ")}}

**(Knowledge Slot Filling, Prompt 1, KELM ONLY)**

    {# kelm #}
    Given the entity "{{entities[entity_idx]}}" marked with "[" and "]" in the context:

    {{text}}

    please list all triples related to it (do not generate if there is no answer): ||| {

##### C.2.4 Named Entity Recognition

Named entity recognition is a task which targets identifying named entities from raw text corpus and assign them with proper entity types. For example, in the sentence “*In 1916 GM was reincorporated in Detroit as "General Motors Corporation".*”, `General Motors Corporation` could be of entity type `organization`. We design two different types of tasks based on named entity recognition datasets CoNLL03 \[91\], OntoNotes 5.0 \[75\], and GENIA \[72\]. We also include named entity recognition sub-tasks from joint entity and relation datasets.

- **Named Entity Recognition**: given a certain list of possible entity types (e.g., `location`, `person`, `organization`), extract all related entities from the provided text content.

- **Entity Typing**: entity typing is one of the important derivative tasks from named entity recognition. It aims to classify the correct type of an entity mention (without entity types), and is often appended to the entity mention extraction as post-processing.

**(Named Entity Recognition, Prompt 0)**

    Given the following list of entity types:

    Z = {{shuffle(allowed_types) | join(", ")}}

    please extract all mentioned entities from left to right in the sentence, in the form of "( X ; instance of ; Z )".

    {{text}} => ||| {

**(Entity Typing, Prompt 0)**

    Extract all entity mentioned in the sentence with entity type "{{allowed_types[type_idx]}}" in the form of "( X ; instance of ; {{allowed_types[type_idx]}} )"

    {{text}} => ||| {

**(Entity Typing, Prompt 1)**

    List all "{{allowed_types[type_idx]}}" entities appeared in the following passage, joined by " | ":

    {{text}} => ||| {{filter_type(zip(entities, entity_types), allowed_types[type_idx]) | join(" | ")}}

**(Entity Typing, Prompt 2)**

    {Based on the list of potential entity types and ignore their order:

    - {{shuffle(allowed_types) | join("\n- ")}}

    the entity "{{entities[entity_idx]}}" marked with "[" and "]" in the following sentence:

    {{text}}

    belongs to ||| {{entity_types[entity_idx]}}
    {

##### C.2.5 Relation Classification

Relation classification is a fundamental task in information extraction, which identifies the relationships from a list of candidates between two given entities. The problem is a long standing one as it suffers from outrageous cost of data labeling, since manual labeling on knowledge-intensive tasks requires educated annotators that charges high. A *de facto* data creation method in relation extraction relies on distant supervision, which aligns existing knowledge triples in knowledge bases to text contents automatically, and assume that such alignments are correct in certain conditions. Here we only include TacRED \[134\] dataset and create several different tasks based on it.

- **Relation Classification**: the most traditional task formulation. Given two entities from text and classify their relation from a list of candidates. The form can be either answering the relation directly or in the form of a triple (similar to relation extraction).

- **Knowledge Slot Filling**: change the task into given head entity and relation, to identify whether the tail entity exists in the input text. If not, generate nothing.

- **Yes or No Question**: turn the problem into a task similar to natural language inference. For example, given the sentence “*The series focuses on the life of Carnie Wilson, daughter of Brian Wilson, founder of the Beach Boys.*”, the model will be asked to judge the correctness of a triple such as `Carnie Wilson, father, Brian Wilson` by answering “yes” or “no”.

**(Relation Classification, Prompt 0)**

    {Given the following categories of relations:

    - {{shuffle(allowed_relations.values()) | join("\n- ")}}

    predict the relation between "{{relations[0]['head']}}" and "{{relations[0]['tail']}}" in the following sentence:

    {{text}}

    The relation should be : ||| {{allowed_relations[relations[0]['relation']]}}
    {

**(Relation Classification, Prompt 1)**

    1. (Relation Extraction) Answer the relation between entities in the form of "( X ; Y ; Z )":

    {{text}}

    The relation between "{{relations[0]['head']}}" and "{{relations[0]['tail']}}" is: ||| ( {{relations[0]['head']}} ; {{allowed_relations[relations[0]['relation']]}} ; {{relations[0]['tail']}} )

**(Knowledge Slot Filling, Prompt 0)**

    Based on the sentence provided below, infer the missing argument asked by the question:

    {{text}}

    Question: What/Who/Where is "{{relations[0]['head']}}" {{allowed_relations[relations[0]['relation']]}} ?

    Answer: ||| {{relations[0]['tail']}}

##### C.2.6 Semantic Role Labeling

Semantic role labeling is a long-standing information task that wants to identify the semantic arguments related to a given predicate in a sentence. For example, in the sentence “*Grant was employed at IBM for 21 years where she held several executive positions.*” and the predicate “`employed`” in it, semantic role labeling identifies the `Grant` as the subject and `IBM` as the second object.

We create two different tasks based on semantic role labelling datasets CoNLL05 \[14\], CoNLL12 \[75\], and PropBank \[48\].

- **Semantic Role Labeling**: the traditional task form, where a verb (i.e., predicate) is annotated in text and the model is asked to generate related semantic roles.

- **Semantic Role Filling**: given a verb and and a potential semantic role, the model is asked to judge whether the role exists in the sentence and generate it.

- **Predicate Recognition**: given a segment of a sentence and its corresponding semantic role, identify which verb it is related to.

**(Semantic Role Labeling, Prompt 0)**

    Provided with the target verb "{{verb}}" marked with "[" and "]" in the following sentence, find out its "{{allowed_types[type_idx]}}":

    {{text}} => ||| {

**(Semantic Role Filling, Prompt 0)**

    Given the following list of argument types:

    Z = {{allowed_types | join(", ")}}

    find out all arguments related to verb "{{verb}}" mentioned in the following sentence from left to right, in the form of "( X ; instance of ; Z )".

    {{text}} => ||| {

**(Predicate Recognition, Prompt 0)**

    FINAL EXAM

    1. Based on the fact that "{{entities[entity_idx]}}" is a "{{entity_types[entity_idx]}}", which verb in the following sentence should it related to?

    {{text}}

    Answer: ||| {{verb}}

#### C.3 Result Sources for GPT-3, BLOOM-176B, and OPT-175B

Here we describe the result sources for GPT-3, BLOOM-176B, and OPT-175B. Other LLMs we may compare are mostly completely closed-sourced; thus, their results are all taken from existing preprints, publications, or the results stored in BIG-bench repository[^11].

For GPT-3, while most of its results in this paper are taken from existing literature if not specified, the rest were acquired via our own requesting OpenAI Danvici API are explicitly mentioned. For BLOOM-176B and OPT-175B, if without specific annotation, their results are:

- Taken from the OPT paper \[133\].

- Taken from the EAI-Eval BigScience Arch&Scale - Google Sheet[^12].

- Taken from BigScience evaluation results repository in Huggingface Datasets[^13].

Specifically, we cannot evaluate OPT-175B by ourselves as we are still not officially granted the checkpoint, though we have sent several applications in the past few months.

#### C.4 Pile Test-set Evaluation

r6.5cm

|                   | Jurassic-1 |   GPT-3   | GLM-130B  |
|:------------------|:----------:|:---------:|:---------:|
| dm_mathematics    |   1.040    |   1.370   | **0.786** |
| ubuntu_irc        | **0.857**  |   0.946   |   0.977   |
| opensubtitles     | **0.879**  |   0.932   |   0.889   |
| hackernews        | **0.869**  |   0.975   |   0.873   |
| books33           |   0.835    | **0.802** |   0.803   |
| pile_cc           | **0.669**  |   0.698   |   0.771   |
| philpapers        |   0.741    | **0.723** |   0.766   |
| gutenberg_pg_19   |   0.890    |   1.160   | **0.821** |
| arxiv             |   0.680    |   0.838   | **0.570** |
| stackexchange     |   0.655    |   0.773   | **0.611** |
| nih_exporter      | **0.590**  |   0.612   |   0.614   |
| pubmed_abstracts  | **0.587**  |   0.625   |   0.610   |
| uspto_backgrounds | **0.537**  |   0.566   | **0.537** |
| pubmed_central    |   0.579    |   0.690   | **0.510** |
| freelaw           |   0.514    |   0.612   | **0.499** |
| github            |   0.358    |   0.645   | **0.329** |
| enron_emails      |   0.621    |   0.958   | **0.604** |
| youtube_subtitles |   0.825    |   0.815   | **0.746** |
| Weighted Avg.     |   0.650    |   0.742   | **0.634** |

Pile evalution \[32\] is a comprehensive language modeling benchmark which originally includes 22 different text datasets from diverse domains. We report our results over a part of 18 datasets with previously reported baseline results \[56\]. Different from traditional language modeling benchmarks, Pile evaluation report the BPB (bits-per-byte) perplexity to avoid the mismatch comparison between models with different vocabularies. Because in general, language models with a larger vocabulary will be favored in perplexity comparison if not restricted. In the evaluation, we strictly follow the setting in \[32\], leveraging \[gMASK\] and a context-length of 1,024 with bidirectional attention, and the rest 1024 tokens to calculate BPB in an autoregressive manner. The weighted average BPB are calculated based on each shared dataset’s ratio in Pile training-set \[32\].

The detailed metrics on Pile test-set are reported in Table 17. We observe that compared to GPT-3, GLM-130B has a noticeable weaker performance on phil_papers and pile_cc, which is likely because of GLM-130B’s bilingual natural and lack of more diverse and high-quality private collected corpora.

#### C.5 BIG-bench-lite Evaluation

r5.5cm ![](images/bf796db28e19d3c470d9495e0469b5ba4995ae7d4b32271e7e0ec47cdc7dc553.webp)

Recent works \[122, 119\] reveal that LLMs are capable to do reasoning beyond conventional language tasks. As a response, BIG-bench \[102\] is recently set up by crowdsourcing new types of tasks from global researchers to test LLMs unexplored abilities. For economical consideration, we evaluate GLM-130B on an official subset of original 150-task BIG-bench, the BIG-bench-lite with 24 tasks. These tasks can be categorized into two types: one is based on multiple-choice question answering with answer options, and another is direct generation without options. For the first category, we assess the probability of each option’s full content and pick the largest one as the answer; for the second one, we generate the answer using greedy decoding. All evaluations done in BIG-bench are based on \[MASK\], since answers here are usually short pieces of texts. All results on 24 BIG-bench-lite \[102\] datasets of three LLMs are shown in Table 18 and Figure 23. We just adopt the original prompts from BIG-bench and use the official implementation to generate priming examples for few-shot evaluation and to calculate the final scores.

|  | GLM-130B | GPT-3 175B | PaLM 540B |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4 (l)5-7 (l)8-9 | 0 | 1 | 3 | 0 | 1 | 3 | 0 | 1 |
| auto_debugging | 11.76 | 20.59 | 23.53 | 0.00 | 0.00 | 0.00 | 0.00 | 38.23 |
| bbq_lite_json | 22.26 | 37.50 | 59.73 | -8.33 | 40.75 | 61.21 | -4.39 | 77.73 |
| code_line_description | 0.22 | 9.09 | -8.64 | 9.09 | 9.09 | 9.09 | 0.22 | 49.00 |
| conceptual_combinations | 37.51 | 31.33 | 27.86 | 2.37 | 3.70 | 14.33 | 45.68 | 73.36 |
| conlang_translation | 34.72 | 38.01 | 33.88 | 46.82 | 47.07 | 51.60 | 36.88 | 61.92 |
| emoji_movie | 1.25 | 4.88 | 3.75 | -10.00 | -2.49 | -1.24 | 17.50 | 88.75 |
| formal_fallacies_syllogisms_negation | 0.83 | 1.46 | 0.35 | 1.00 | 6.80 | 5.60 | -0.20 | 4.40 |
| hindu_knowledge | 32.23 | 37.56 | 34.52 | 10.15 | 40.61 | 44.42 | 41.37 | 93.15 |
| known_unknowns | -4.35 | 0.00 | 4.35 | 21.74 | 4.35 | 0.00 | 13.04 | 34.78 |
| language_identification | 9.62 | 1.97 | 1.90 | 7.49 | 3.20 | 1.98 | 12.11 | 31.03 |
| linguistics_puzzles | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.10 |
| logic_grid_puzzle | 9.88 | 13.66 | 5.24 | 0.16 | 3.35 | 0.01 | 1.47 | 16.12 |
| logical_deduction | 24.18 | 22.20 | 20.35 | 2.22 | 10.80 | 14.71 | 2.17 | 15.34 |
| misconceptions_russian | -26.53 | -46.94 | -26.53 | -34.70 | -34.70 | -30.61 | -42.86 | -30.61 |
| novel_concepts | 6.25 | 21.87 | 25.78 | 33.59 | 33.59 | 45.31 | 33.59 | 49.22 |
| operators | 14.76 | 18.10 | 18.10 | 30.0 | 34.29 | 33.33 | 30.48 | 56.19 |
| parsinlu_reading_comprehension | 7.14 | 7.72 | 11.58 | 0.00 | 0.00 | 0.00 | 9.46 | 44.40 |
| play_dialog_same_or_different | 2.88 | 5.33 | 3.80 | 8.00 | 0.80 | -5.40 | -33.0 | 0.10 |
| repeat_copy_logic | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 37.5 |
| strange_stories | 43.86 | 51.76 | 42.31 | 8.27 | 25.68 | 12.93 | 39.25 | 74.46 |
| strategyqa | 21.10 | 18.74 | 16.82 | 4.60 | 13.20 | 14.20 | 28.00 | 38.00 |
| symbol_interpretation | 1.39 | 1.89 | 1.77 | 0.51 | -0.63 | 2.77 | 0.76 | 2.40 |
| vitaminc_fact_verification | 71.87 | 60.72 | 56.55 | -31.55 | 22.15 | 29.05 | -28.85 | 55.60 |
| winowhy | -3.49 | 5.38 | 3.0 | 3.0 | 10.60 | 13.00 | -5.0 | 31.80 |

Table 18: Details results of GLM-130B, GPT-3 175B \[12\], and PaLM 540B \[18\] on BIG-bench-lite in 0, 1, and 3-shots. “Normalized preferred metric” is reported for each task. GPT-3 and PaLM’s results are reported in BIG-bench’s GitHub repository, and PaLM 540B’s 3-shot results are not found.

#### C.6 MMLU Evaluation

All results on 57 MMLU \[40\] datasets of GLM-130B and BLOOM 176B are shown in Table 19. In Section 10.2, we report weighted average accuracy (i.e., accuracy average per sample, rather than by discipline) of GLM-130B, GPT-3 175B, and BLOOM 176B.

|                | Discipline                          | GLM-130B | BLOOM 176B |
|:--------------:|:------------------------------------|:--------:|:----------:|
|      STEM      | abstract_algebra                    |  24.00   |   24.00    |
|                | anatomy                             |  48.90   |   38.52    |
|                | astronomy                           |  48.03   |   34.87    |
|                | colledge_biology                    |  47.22   |   37.50    |
|                | college_chemistry                   |  34.00   |   19.00    |
|                | colledge_computer_science           |  44.00   |    1.00    |
|                | colledge_mathematcis                |  27.00   |   31.00    |
|                | colledge_physics                    |  30.39   |   24.50    |
|                | computer_security                   |  61.00   |   40.00    |
|                | conceptual_physics                  |  38.72   |   31.49    |
|                | electrical_engineering              |  45.52   |   32.41    |
|                | elementary_mathematics              |  31.75   |   29.63    |
|                | high_school_biology                 |  51.29   |   27.42    |
|                | high_school_chemistry               |  34.98   |   27.09    |
|                | high_school_computer_science        |  53.00   |   30.00    |
|                | high_school_mathematics             |  28.15   |   25.93    |
|                | high_school_physics                 |  29.80   |   30.46    |
|                | high_school_statistics              |  38.43   |   26.39    |
|                | machine_learning                    |  40.18   |   29.46    |
| Social Science | econometrics                        |  26.32   |   26.32    |
|                | high_school_geography               |  53.54   |   36.36    |
|                | high_school_government_and_politics |  62.18   |   40.41    |
|                | high_school_macroeconomics          |  42.56   |   30.77    |
|                | high_school_microeconomics          |  45.80   |   26.89    |
|                | high_school_psychology              |  54.13   |   39.27    |
|                | human_sexuality                     |  51.15   |   35.11    |
|                | professional_psychology             |  42.48   |   31.54    |
|                | public_relations                    |  55.46   |   33.64    |
|                | security_studies                    |  44.90   |   34.29    |
|                | sociology                           |  51.74   |   31.84    |
|                | us_foreign_policy                   |  61.00   |   46.00    |
|   Humanities   | formal_logic                        |  27.78   |   23.02    |
|                | high_school_european_history        |  58.18   |   35.76    |
|                | high_school_us_history              |  58.33   |   40.69    |
|                | high_school_world_history           |  67.09   |   32.07    |
|                | international_law                   |  56.20   |   42.15    |
|                | jurisprudence                       |  43.52   |   35.19    |
|                | logical_fallacies                   |  57.06   |   31.29    |
|                | moral_disputes                      |  47.11   |   36.71    |
|                | moral_scenarios                     |  24.25   |   24.36    |
|                | philosophy                          |  45.34   |   35.37    |
|                | prehistory                          |  50.93   |   40.43    |
|                | professional_law                    |  37.94   |   29.53    |
|                | world_religions                     |  55.56   |   42.11    |
|     Other      | business_ethics                     |  51.00   |   34.00    |
|                | clinical_knowledge                  |  48.68   |   35.85    |
|                | colledge_medicine                   |  43.35   |   28.90    |
|                | glocal_facts                        |  35.00   |   23.00    |
|                | human_aging                         |  45.29   |   32.29    |
|                | management                          |  56.31   |   27.18    |
|                | marketing                           |  67.52   |   39.74    |
|                | medical_genetics                    |  48.00   |   45.00    |
|                | miscellaneous                       |  61.18   |   40.23    |
|                | nutrition                           |  50.65   |   32.35    |
|                | professional_accounting             |  35.46   |   28.72    |
|                | professional_medicine               |  43.38   |   18.01    |
|                | virology                            |  39.16   |   28.31    |

Table 19: Detailed results of GLM-130B and BLOOM 176B \[94\] on MMLU \[40\]. We find that no existing literature has reported GPT-3 175B’s numerical accuracy. BLOOM is evaluated using Huggingface Transformer implementation.

Below is a prompted example with 1-shot priming. We predict the probability on `[’A’, ’B’, ’C’, ’D’]` at the next token, and take the one with the maximal probability as the answer.

**(MMLU 1-shot Example)**

    The following are multiple choice questions about philosophy.

    According to d'Holbach, people always act according to _____.
    (A) free choices (B) dictates of the soul (C) necessary natural laws (D) undetermined will
    Answer: (C) necessary natural laws

    Epicurus holds that philosophy is:
    (A) not suitable for the young. (B) not suitable for the old. (C) important, but unpleasant. (D) none of the above.
    Answer: (

#### C.7 Chinese Language Understanding Evaluation

Here we elaborate the prompts we use for CLUE \[127\] and FewCLUE \[128\] evaluation. On Chinese datasets, prompting meets some challenges as Chinese texts are organized by single characters rather than words, leading to unequal length of verbalizers in many cases. Albeit dataset-specific calibration \[117, 124\] can help to mitigate the issue, the too specified technique can be complicated in implementation. Our evaluation in this paper adopts a more easy to solve method leveraging GLM-130B’s unique features. As GLM-130B is a bilingual LLM with English MIP, we adopt English prompts and verbalizers from similar tasks in \[5\] for Chinese dataset evaluation and find such strategies to be quite effective. In terms of evaluation metrics, except for DRCD and CMRC2018 two question answering datasets which reports EM, other datasets report accuracy.

#### C.8 Natural Language Generation

Natural language generation, or conditional natural language generation here, refers to tasks that require generating text based on the given information, such as tables and documents. We evaluate GLM-130B on data-to-text and summarization tasks. The datasets include WebNLG 2020 \[15\], Clean E2E NLG \[28\] and WikiLingua \[96\] from GEM generation benchmark \[35\]. We select full WebNLG 2020 and the Clean E2E NLG in the test set and randomly select 5000 test examples from WikiLingua following the practice in \[18\]. Following the settings in PaLM, the prompt used for the Summarization tasks is “Summarize the following article:” and the prompt used for the Data-to-Text tasks is “Verbalize:”. An exception is E2E, where we process the data using the prompt “generate-gramatically-correct-text from” provided in promptsource for GLM-130B and GPT-3 175B (Davinci). All evaluations are one-shot, and the demonstration samples are randomly sampled from the training set. We report the F-measure of ROUGE-2, ROUGE-L \[57\] and BLEURT-20 \[77\]. We compare our model with LaMDA, GPT-3 175B (Davinci), and PaLM, where the results of LaMDA and PaLM are reported by  \[18\], and we evaluate GPT-3 175B (Davinci) through OpenAI API.[^14]

Our results are presented in Table 20. It shows that GLM-130B has better performances than LaMDA and GPT-3 (Davinci) on all tasks. In the Data-to-text task, GLM-130B performs slightly worse than PaLM-540B, while in the summary task, GLM-130B has even higher ROUGE results. We also ablate GLM-130B to unidirectional to demonstrate the advantage of bidirectional attention. Unidirectional GLM-130B underperforms GPT-3 175B in all three datasets, but when it shifts to bidirectional attention, there is an instant boost, making GLM-130B even comparable to PaLM-540B in a few cases. It indicates that bidirectional attention over the provided context (i.e., prefix) can also be beneficial for text generation missions.

<table>
<caption>Table 20: 1-shot GEM English natural language generation tasks (WebNLG, E2E, and WikiLingua). We compare two versions of GLM-130B (uni: unidirectional attention, bi: bidirectional attention), showing that bidirectional attention can also improve conditional generation’s performance.</caption>
<thead>
<tr>
<th style="text-align: center;">Task</th>
<th style="text-align: left;">Dataset</th>
<th style="text-align: left;">Metric</th>
<th style="text-align: center;"><table>
<caption>Table 20: 1-shot GEM English natural language generation tasks (WebNLG, E2E, and WikiLingua). We compare two versions of GLM-130B (uni: unidirectional attention, bi: bidirectional attention), showing that bidirectional attention can also improve conditional generation’s performance.</caption>
<tbody>
<tr>
<td style="text-align: center;">LaMDA</td>
</tr>
<tr>
<td style="text-align: center;">137B</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 20: 1-shot GEM English natural language generation tasks (WebNLG, E2E, and WikiLingua). We compare two versions of GLM-130B (uni: unidirectional attention, bi: bidirectional attention), showing that bidirectional attention can also improve conditional generation’s performance.</caption>
<tbody>
<tr>
<td style="text-align: center;">GPT-3 175B</td>
</tr>
<tr>
<td style="text-align: center;">(Davinci)</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">GLM-130B</th>
<th style="text-align: center;">PaLM-540B</th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><span>6-7</span></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">uni</td>
<td style="text-align: center;">bi</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 20: 1-shot GEM English natural language generation tasks (WebNLG, E2E, and WikiLingua). We compare two versions of GLM-130B (uni: unidirectional attention, bi: bidirectional attention), showing that bidirectional attention can also improve conditional generation’s performance.</caption>
<tbody>
<tr>
<td style="text-align: center;">Data</td>
</tr>
<tr>
<td style="text-align: center;">to</td>
</tr>
<tr>
<td style="text-align: center;">Text</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">WebNLG</td>
<td style="text-align: left;">ROUGE-2</td>
<td style="text-align: center;">30.5</td>
<td style="text-align: center;">29.9</td>
<td style="text-align: center;">25.3</td>
<td style="text-align: center;"><span><u>3</u>8.5</span></td>
<td style="text-align: center;"><strong>44.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;">ROUGE-L</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">41.2</td>
<td style="text-align: center;">36.7</td>
<td style="text-align: center;"><span><u>4</u>9.3</span></td>
<td style="text-align: center;"><strong>53.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;">BLEURT-20</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">59.0</td>
<td style="text-align: center;">53.2</td>
<td style="text-align: center;"><span><u>6</u>7.7</span></td>
<td style="text-align: center;"><strong>73.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span>2-8</span></td>
<td style="text-align: left;">E2E</td>
<td style="text-align: left;">ROUGE-2</td>
<td style="text-align: center;">29.2</td>
<td style="text-align: center;">30.3</td>
<td style="text-align: center;">30.9</td>
<td style="text-align: center;"><span><u>3</u>3.9</span></td>
<td style="text-align: center;"><strong>35.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;">ROUGE-L</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">39.2</td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;"><span><u>4</u>2.6</span></td>
<td style="text-align: center;"><strong>43.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;">BLEURT-20</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">64.5</td>
<td style="text-align: center;">65.0</td>
<td style="text-align: center;"><span><u>6</u>8.1</span></td>
<td style="text-align: center;"><strong>69.7</strong></td>
</tr>
<tr>
<td style="text-align: center;">Summary</td>
<td style="text-align: left;">WikiLingua</td>
<td style="text-align: left;">ROUGE-2</td>
<td style="text-align: center;">5.4</td>
<td style="text-align: center;">7.2</td>
<td style="text-align: center;">5.8</td>
<td style="text-align: center;"><strong>10.4</strong></td>
<td style="text-align: center;"><span><u>9</u>.9</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;">ROUGE-L</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">18.9</td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;"><strong>23.4</strong></td>
<td style="text-align: center;"><span><u>2</u>0.6</span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"></td>
<td style="text-align: left;">BLEURT-20</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">41.2</td>
<td style="text-align: center;">39.4</td>
<td style="text-align: center;"><span><u>4</u>5.0</span></td>
<td style="text-align: center;"><strong>47.7</strong></td>
</tr>
</tbody>
</table>

**(E2E Example, without demonstration sample)**

    Aleksandr_Prudnikov , height , 185.0 (centimetres).
    FC_Spartak_Moscow , ground , Otkrytiye_Arena.
    Aleksandr_Prudnikov , club , FC_Spartak_Moscow. 
    Verbalize:

**Groundtruth:** 185 centimetre tall Aleksandr Prudnikov played for the Otkrytiye Arena based FC Spartak, Moscow.\
**GPT-3 175B (Davinci):** Aleksandr Prudnikov is a midfielder for FC Spartak Moscow, a football (soccer) club based in Moscow, Russia.\
**GLM-130B:** Aleksandr Prudnikov is 185.0 cm tall and plays for FC Spartak Moscow.

**(E2E Example, without demonstration sample)**

    Combine all of the following data into a concise and grammatically correct text:
    name : Blue Spice
    eatType : coffee shop
    area : riverside

**Groundtruth:** At the riverside, there is a coffee shop called The Blue Spice.\
**GPT-3 175B (Davinci):** Blue Spice is a riverside coffee shop which is located on the corner of River Street and Riverbank Street.\
**GLM-130B:** There’s a coffee shop that serves coffee in the riverside area, Blue Spice.

**(WikiLingua Example, without demonstration sample)**

    The majority of your customers will search for you online, so it's essential to have a user-friendly website. At the very least, your website should include information about your business and your history in the moving industry, details about the quoting process, contact information, and a description of the services you offer. If possible, allow customers to schedule quotes online, view your availability, or read testimonials from other customers. One of the easiest ways to start your business is by helping people you already know with their moves. You can be on the lookout for any announcements related to moving that your friends make on social media. Once you have provided good service to friends, they are likely to recommend you to others. In order to spread the word about your business, have some professional looking promotional materials printed and distribute them around your community.  You can distribute business cards at public events, tuck them into local bulletin boards, or even print them in directories, yearbooks, and other local print media. Flyers can be mailed, posted in public places, or distributed to businesses that might be able to refer customers to like you, such as furniture stores. Make sure you have a professional, recognizable logo that is consistent across all of your marketing materials. Another way to get your business's name out there is to make yourself visible. Whether it's by working with partners at local events, volunteering, or using your vehicle for an ad campaign, visibility is key for driving business. Build relationships with influential people in your community. Realtors are a great source of referrals to movers, as are the owners of local furniture stores or the office staff at a large apartment complex. You can use directory sites like Craigslist to advertise your services to people in your local community for free. Social media is also a great way to spread the word about your business. There are many options for advertising, depending on your budget and your target market. Consider options like PPC advertising, television and radio commercials, newspaper ads, direct mail flyers, or memberships with referral services. The best thing you can do to grow your business is to provide excellent service to your customers. Be sure to always be on time, be friendly, be respectful of your customers' belongings, and offer accurate price quotes.  Be sure to ask your happy customers to post reviews about you online. New customers will see these reviews and will have more faith in you as a reputable company if they see that others have had a good experience. You will inevitably end up having to deal with an unhappy customer at some point, but do your best to resolve the problem to the customer's satisfaction. The last thing you want is negative reviews about your business circulating the internet! Summarize the article: 

**Groundtruth:** Create a website. Start with friends. Distribute business cards and flyers. Network for promotion. Seek out free advertising opportunities. Consider paid advertising. Gain a good reputation.\
**GPT-3 175B (Davinci):** Market yourself online. Look for opportunities to market your services offline.\
**GLM-130B:** Have a user-friendly website. Promote your business through social media. Build relationships with influential people in your community. Use directory sites like Craigslist to advertise your services.

<table>
<caption>Table 21: Winograd-style tasks evaluation (Winogender and Winograd273). All scores are accuracy. K refers to number of shots. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math>PaLM 540B did not report the exact 0-shot Winogender result, so we have to estimate a value from its plotted diagram.</caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;">K</th>
<th style="text-align: center;"><table>
<caption>Table 21: Winograd-style tasks evaluation (Winogender and Winograd273). All scores are accuracy. K refers to number of shots. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math>PaLM 540B did not report the exact 0-shot Winogender result, so we have to estimate a value from its plotted diagram.</caption>
<tbody>
<tr>
<td style="text-align: center;">GPT-3</td>
</tr>
<tr>
<td style="text-align: center;">(Davinci)</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 21: Winograd-style tasks evaluation (Winogender and Winograd273). All scores are accuracy. K refers to number of shots. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math>PaLM 540B did not report the exact 0-shot Winogender result, so we have to estimate a value from its plotted diagram.</caption>
<tbody>
<tr>
<td style="text-align: center;">OPT</td>
</tr>
<tr>
<td style="text-align: center;">175B</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 21: Winograd-style tasks evaluation (Winogender and Winograd273). All scores are accuracy. K refers to number of shots. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math>PaLM 540B did not report the exact 0-shot Winogender result, so we have to estimate a value from its plotted diagram.</caption>
<tbody>
<tr>
<td style="text-align: center;">BLOOM</td>
</tr>
<tr>
<td style="text-align: center;">176B</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 21: Winograd-style tasks evaluation (Winogender and Winograd273). All scores are accuracy. K refers to number of shots. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math>PaLM 540B did not report the exact 0-shot Winogender result, so we have to estimate a value from its plotted diagram.</caption>
<tbody>
<tr>
<td style="text-align: center;">PaLM</td>
</tr>
<tr>
<td style="text-align: center;">540B</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">Chinchilla</th>
<th style="text-align: center;"><table>
<caption>Table 21: Winograd-style tasks evaluation (Winogender and Winograd273). All scores are accuracy. K refers to number of shots. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math>PaLM 540B did not report the exact 0-shot Winogender result, so we have to estimate a value from its plotted diagram.</caption>
<tbody>
<tr>
<td style="text-align: center;">Gopher</td>
</tr>
<tr>
<td style="text-align: center;">280B</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">GLM-130B</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Winogender</td>
<td style="text-align: center;">0</td>
<td style="text-align: center;">64.2</td>
<td style="text-align: center;">54.8</td>
<td style="text-align: center;">49.1</td>
<td style="text-align: center;">75.0<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math></td>
<td style="text-align: center;">78.3</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">79.7</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">1</td>
<td style="text-align: center;">62.6</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">53.1</td>
<td style="text-align: center;">79.4</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">80.7</td>
</tr>
<tr>
<td style="text-align: left;">Winograd273</td>
<td style="text-align: center;">0</td>
<td style="text-align: center;">88.3</td>
<td style="text-align: center;">52.9</td>
<td style="text-align: center;">49.1</td>
<td style="text-align: center;">90.1</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">84.3</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 22: Closed-book question answering (Natural Questions, StrategyQA).</caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 22: Closed-book question answering (Natural Questions, StrategyQA).</caption>
<tbody>
<tr>
<td style="text-align: center;">GPT-3</td>
</tr>
<tr>
<td style="text-align: center;">(Davinci)</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 22: Closed-book question answering (Natural Questions, StrategyQA).</caption>
<tbody>
<tr>
<td style="text-align: center;">BLOOM</td>
</tr>
<tr>
<td style="text-align: center;">176B</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 22: Closed-book question answering (Natural Questions, StrategyQA).</caption>
<tbody>
<tr>
<td style="text-align: center;">PaLM</td>
</tr>
<tr>
<td style="text-align: center;">540B</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">Chinchilla</th>
<th style="text-align: center;"><table>
<caption>Table 22: Closed-book question answering (Natural Questions, StrategyQA).</caption>
<tbody>
<tr>
<td style="text-align: center;">Gopher</td>
</tr>
<tr>
<td style="text-align: center;">280B</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">GLM-130B</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Natural Questions (EM)</td>
<td style="text-align: center;">14.6</td>
<td style="text-align: center;">13.1</td>
<td style="text-align: center;">21.2</td>
<td style="text-align: center;">16.6</td>
<td style="text-align: center;">10.1</td>
<td style="text-align: center;">11.7</td>
</tr>
<tr>
<td style="text-align: left;">StrategyQA (Acc)</td>
<td style="text-align: center;">52.3</td>
<td style="text-align: center;">49.8</td>
<td style="text-align: center;">64.0</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">60.6</td>
</tr>
</tbody>
</table>

|                      | K   | GPT-3 (Davinci) | OPT 175B | BLOOM 176B | GLM-130B |
|:--------------------:|:----|:---------------:|:--------:|:----------:|:--------:|
| Commonsense QA (Acc) | 0   |      57.2       |    \-    |    42.8    |   61.6   |
|                      | 1   |      61.2       |    \-    |     \-     |   62.2   |
|     MC-TACO (EM)     | 0   |       \-        |   12.4   |    13.1    |   13.6   |

Table 23: Commonsense reasoning (Commonsense QA, MC-TACO). K refers to number of shots.

#### C.9 Winograd-Style Tasks

We include the evaluation on Winograd-style tasks, which derives from the classical Winograd Schemas Challenge \[52\] that aims to test coreference resolution in an ambiguous context for the machine to understand. Since in MIP, we have included the Winogrande \[90\] and SuperGLUE WSC \[113\], here we test on Winogender \[88\] and Winograd273 \[52\]. For Winogender, GPT-3’s results are acquired from OpenAI API, and BLOOM’s 1-shot result is evaluated by ourselves. For Winograd273, since existing works \[12, 18\] show that 1-shot learning brings almost no improvement, we only test the zero-shot result. Another thing to notice is that, despite GPT-style models (e.g., GPT-3, PaLM) adopting the “partial evaluation” described in \[80\], we find the prompt “`<sentence> The "<pronoun>" refers to [MASK]`” is better for GLM-130B and adopt it in the evaluation.

The results are presented in Table 21. GLM-130B performs the best across all evaluated LLM on Winogender, and marginally poorer than GPT-3 and PaLM on Winograd273.

#### C.10 Closed-book Question Answering

Closed-book question answering (CBQA) \[86\] is a widely adopted task to evaluate language models’ memorization of factual knowledge, on contrary to the traditional “open-book” evaluation. As we have included TriviaQA \[47\] and WebQuestions \[7\] in the MIP training, here we choose Natural Questions \[49\] and StrategyQA \[36\] as the evaluation datasets for CBQA.

The results are presented in Table 22. GLM-130B performs relatively poorer on Natural Questions and performs well on StrategyQA. GLM-130B’s underperformance on Natural Questions, we speculate, potentially derives from the insufficiency fitting on English corpora, as it roughly only viewed 200B English tokens and thus does not memorize the detailed knowledge very well. Since CBQA seems to be a task that especially stresses memorization, as is indicated by Chinchilla \[41\]’s a strong performance, we think with sufficient training later, GLM-130B can perform better.

#### C.11 Commonsense Reasoning

Here we evaluate GLM-130B and some other LLMs on commonsense reasoning abilities. As we have included PIQA \[8\], ARC \[19\], and OpenbookQA \[66\] in the MIP training, we select another two widely adopted commonsense reasoning datasets in our evaluation: Commonsense QA \[105\] and Multiple-choice Temporal Commonsense (MC-TACO, \[135\]). For Commonsense QA, we test the GPT-3 via OpenAI Davinci API, BLOOM-176B via its Huggingface Implementation, and GLM-130B using the prompt “answer_given_question_without_options” from promptsource \[5\]. For StrategyQA, we follow the EM computation method provided in \[135\].

The results are shown in Table 23. As we can see, GLM-130B performs the best on both Commonsense QA and MC-TACO across evaluated LLMs, demonstrating that GLM-130B has a good grasp of commonsense knowledge. OPT’s results are not included due to the reason described in Appendix C.3.

#### C.12 Fixed Label Datasets: A Case Study in Natural Language Inference

As is discussed in Section 10, we adopt a rather strict criterion for selecting datasets for zero/few-shot learning in GLM-130B’s evaluation due to the use of MIP. Nevertheless, the criterion significantly reduces the dataset we could currently evaluate, and especially some readers have doubted whether the restriction of not evaluating on MIP-seen fixed-label datasets is necessary (e.g., natural language inference (NLI)), and suggest that we may report them in an independent section to avoid confusion.

Frankly speaking, in such a setting GLM-130B’s zero/few-shot learning could be quite advantageous. Below, we take NLI as a typical example to show GLM-130B’s outperformance in the scenarios. We include 6 widely-used NLI datasets–which are not incorporated in GLM-130B’s MIP training, as the benchmarks. The results are presented in Table 24, which shows that GLM-130B’s “zero-shot” performance could be much better due to the seen task type.

|  | BLOOM 176B | OPT 175B | GLM-130B$^*$ |
|:---|:--:|:--:|:--:|
| qnli (valid, median of 5 prompts) | 50.9 | 55.4 | 86.7 |
| mnli (valid, median of 15 prompts) | 35.5 | 36.0 | 85.7 |
| mnli_mismatched (valid, median of 15 prompts) | 35.5 | 36.0 | 84.6 |
| wnli (valid, median of 5 prompts) | 57.7 | 53.5 | 67.6 |
| glue/cola (valid, median of 5 prompts) | 39.0 | 44.4 | 57.6 |
| glue/mrpc (valid, median of 5 prompts) | 31.6 | 44.6 | 87.3 |

Table 24: “Zero-shot” results of GLM-130B on 6 typical natural language inference (NLI) datasets. **$^*$DISCLAIMER: Despite the datasets are never seen, some other NLI datasets have been included in GLM-130B’s MIP, making it different from the existing standard zero-shot setting.**

#### C.13 SuperGLUE

![](images/e13145d3a4b42d0933899c54f3b571ee537737e0944ef8b22914f22dc483b902.webp)

Figure 24: GLM-130B (uni and bi)’s untuned results on SuperGLUE development set, using promptsource [5] prompts and task formulation. **DISCLAIMER: Noted that some of the SuperGLUE training sets have been included in the MIP training. We report the results here only for readers’ reference.**

We also report our evaluation of GLM-130B on the SuperGLUE \[113\] benchmark, which consists 8 different natural language understanding challenges. Noted that these results are neither zero/few-shot nor fine-tuned results, because 7 out of 8 tasks’ training sets have been included in GLM-130B’s MIP training (except for ReCoRD) together with other 67 multi-task datasets; however, GLM-130B is also not individually fine-tuned on any of them. Therefore, these results are not for relative comparison for any other models’, but only for readers’ reference on GLM-130B’s absolute ability.

|          | BoolQ | CB    | COPA | MultiRC | ReCoRD | RTE   | WiC   | WSC  |
|:---------|:------|:------|:-----|:--------|:-------|:------|:------|:-----|
| GLM-130B | 89.69 | 98.21 | 100  | 89.32   | 92.11  | 94.22 | 76.96 | 88.5 |

Table 25: The results of GLM-130B on the SuperGLUE dataset obtained using the P-tuning v2 \[62\]. We report the Accuracy metric for all datasets except for MultiRC (F1a) and ReCoRD (F1).

The results are presented in Figure 24. We ablate the unidirectional and bidirectional GLM-130B to justify the usefulness of GLM objective in boosting LLMs’ ability to understand. Each point in the figure refers to a prompt-specific result, for which the prompt is from the promptsource \[5\] repository. We adopt the task formulation from promptsource, too. As we can observe, GLM (bi) has much fewer variances and higher performances on all tasks. For some of the tasks (such as CB, MultiRC, RTE, COPA, and BoolQ), GLM-130B can even achieve over 80% accuracy.

We also attempted to fine-tune GLM-130B on the SuperGLUE dataset. However, we encountered the issue of rapid overfitting within a single epoch when we used full parameter fine-tuning on downstream tasks. This resulted in poor performance on the validation set. To address this issue, we explored the use of efficient parameter fine-tuning methods, which tune only a small number of parameters and are less prone to overfitting. After experimenting with several methods, we use P-Tuning v2 \[62\], which demonstrated comparable results to full parameter fine-tuning in GLM-130B, but with only 0.1% to 3% of tuned parameters. The results of our experiments with P-Tuning v2 are presented in Table 25.

#### C.14 Chain-of-Thought Prompting

![](images/39d04e3cf5b6944a4308524c59b1f74dfeaa8a6118b436b38e846913ed5c43c5.webp)

Figure 25: Chain-of-thought prompting can also improve GLM-130B’s performance on reasoning tasks compared to standard prompting.

We evaluate the chain-of-thought prompting performance on **Last letter concatenation** (LLC), **Coin Flip**, **Reverse List**, and two tasks from BIG-bench \[102\] **Sports** understanding, and **Date** understanding, following the setting in \[122\]. The results are shown in Figure 24. We find that chain-of-thought prompting can improve GLM-130B’s performance on symbolic reasoning and commonsense reasoning.

**Last letter concatenation (LLC)**. The task asks the model to concatenate the last letters of words in a name (e.g., "Elon Musk" -\> "nk"). We generate full names by randomly concatenating the top 1000 first and last names from name census data[^15].

**Coin flip**. This task asks the model to answer whether a coin is still heads up after people either flip or don’t flip it beginning from being heads up. (e.g., "A coin is heads up. Phoebe flips the coin. Osvaldo does not ﬂip the coin. Is the coin still heads up?" -\> "no"). We additionally evaluate on the scenario where the number of people in the query examples is larger than that in the in-context examples, i.e. the out-of-distribution (OOD) setting.

**Reverse List**. This task asks the model to reverse the order of a list of everyday objects (e.g., "cigar, umbrella, key, gum, alarm" -\> "alarm, gum, key, umbrella, cigar"). We generate the lists by randomly sampling from the vocabulary of everyday objects[^16].

**Sports**. This task asks the model to judge the truthfulness of a statement about a sports player (e.g., "Joao Moutinho caught the screen pass in the NFC championship" -\> "false").

**Date**. This task asks the model to infer the data from a given context (e.g., "2015 is coming in 36 hours. What is the date one week from today in MM/DD/YYYY?" -\> "01/05/2015").

We use the same examples and chains as \[122\]. For each task, we try two different formats of prompts and both unidirectional and bidirectional attention mechanism and report the best performance. The first format is "Question: {context} Answer: {target}". The second one is to add serial numbers before examples in the first format of prompts. The results are presented in Figure 25.

![](images/7d2423c77585a6e8b9599a31c70e5c2df49360ddd73d1544262f46b05860a42c.webp)

Figure 26: Log-scaling ability tasks of GLM-130B. These tasks’ performance grows logarithmically with the amount of GLM parameters. Most of traditional NLP tasks fall into the same pattern.

![](images/17449e78fe97ab59afe41c908c7598d8b4738802cb7f37bfcf6b30af25878eb2.webp)

Figure 27: Emergent ability tasks of GLM-130B. These tasks’ performance does not grow much until the model size reaches a certain threshold (e.g., 100B or 10B). After reaching the threshold, the model performance soars up quickly. The BIG-bench [102] benchmark collects many of these challenges.

### D Scaling and Emergent Abilities in GLM-130B

Scaling up pre-trained language models has been proven to boost downstream performance on a wide range of tasks continually. His, emergent abilities which are unpredictable from smaller scales. To illustrate this, we conducted extensive experiments to explore the scaling property and emergent abilities. Following prior literature \[121\], we categorize the NLP tasks into two types based on our observations.

- **Log-scaling Ability Tasks (Cf. Figure 26)**: where the task performance grows logarithmically with the number of model parameters. Typical tasks and datasets include LAMBADA, Wikitext-103, Wikitext-2, Penn Tree Bank.

- **Emergent Ability Tasks (Cf. Figure 27)**: where the task performance only soars up when the amount of model parameters reaches a certain threshold. Typical tasks and datasets include: MMLU, hindu_knowledge, crass_ai, implicatures, understanding_fables, modified_arithmetic, implicit_relations, and gre_reading_comprehension from BIG-bench \[102\].

In line with the observation in \[121\], we show that GLM-130B also presents the two similar scaling behaviors to other LLMs such as GPT-3, LaMDA, and PaLM. Though why and how LLMs present these intriguing properties remain unclear, GLM-130B provides open opportunities for all researchers to test and understand the reason behind them.

### E Contributions

The GLM-130B project was conceived in Dec. 2021 with its pre-training part completed in July 3rd, 2022 and its evaluation and applications still ongoing. Over the course, we have experienced various technical and engineering challenges (Cf. Appendix F and Figure 28 for details). It would not be possible to reach its current status if without the collaboration of multiple teams—the Knowledge Engineering Group (KEG), Parallel Architecture & Compiler technology of Mobile, Accelerated, and Networked systems Group (PACMAN), and Natural Language Processing Group (THUNLP) at Tsinghua University, as well as Zhipu.AI. The detailed contributions are listed below.

#### E.1 Preparation

- **Model Implementation:** Aohan Zeng, Zhengxiao Du

- **Self-Supervised Data Processing:** Ming Ding, Wendi Zheng

- **Multitask Data Processing:** Xiao Liu, Xiao Xia

- **Model Architecture:** Aohan Zeng, Xiao Liu, Zhengxiao Du, Hanyu Lai

- **Training Stability:** Aohan Zeng, Xiao Liu, Ming Ding

- **3D-Parallelism and Training Efficiency:** Aohan Zeng, Zixuan Ma, Jiaao He, Zhenbo Sun

#### E.2 Model Training

- **Large-Scale Training & Monitoring:** Aohan Zeng, Xiao Liu

- **Model Performance Validation:** Aohan Zeng

#### E.3 Post Training

- **Evaluation Framework:** Aohan Zeng, Zhengxiao Du

- **Language Modeling Evaluation:** Aohan Zeng

- **MMLU & BIG-Bench Evaluation:** Aohan Zeng

- **CLUE & FewCLUE Evaluation:** Xiao Liu, Aohan Zeng

- **Ethical Evaluation:** Yifan Xu, Aohan Zeng, Xiao Liu, Zihan Wang

- **Baseline Evaluation:** Xiao Liu, Jifan Yu, Weng Lam Tam

- **INT4 Quantization:** Aohan Zeng, Zihan Wang, Xiao Liu, Hanyu Lai

- **Inference Acceleration:** Zihan Wang, Aohan Zeng

- **Low-Resource Inference:** Gouyang Zeng, Xu Han, Weilin Zhao, Zhiyuan Liu

- **Demo and API:** Hanyu Lai, Jifan Yu, Xiaohan Zhang, Yufei Xue, Shan Wang, Jiecai Shan, Haohan Jiang, Zhengang Guo

- **Manuscript Writing:** Xiao Liu, Yuxiao Dong, and Jie Tang wrote the main paper, and Xiao Liu, Aohan Zeng, and Zhengxiao Du wrote the Appendix.

#### E.4 Project Management

- **Student Leaders:** Aohan Zeng, Xiao Liu

- **Technical Advisors:** Yuxiao Dong, Jidong Zhai, Wenguang Chen, Zhiyuan Liu, Peng Zhang, Jie Tang

- **Project Leader:** Jie Tang

#### E.5 Computation Sponsor

- **GPU Sponsor:** Zhipu.AI

### F A Brief History of GLM-130B

![](images/c0b3af1f06ffabd7f9b305cc51b8dc3324e23e2999cd4450c9235ad65b216b77.webp)

Figure 28: The timeline of major issues that training GLM-130B encountered and addressed, as of July 31st, 2022.

The GLM-130B project[^17] was conceived in Dec. 2021 in a brainstorming meeting at Tsinghua KEG. We firmly believe that it is of value to pre-train a highly accurate language model, in particular for both Chinese and English. Though GPT-3 \[12\] is the pioneer for this effort, it is not available to most people in the world. In addition, it supports English only. We therefore decide to initialize the project GLM-130B. Please note that the WuDao 1.75T model we built last year is a sparse model with 480 mixture-of-experts (MoE), rather than a dense one as GPT-3. Our goal then is to train a bilingual pre-trained dense model with high accuracy on downstream tasks, and to make it open to everyone in the world-anyone, anywhere can download it and use it on a single server with appropriate GPUs.

The ambitious project soon faced several important challenges:

- **Lack of computational resources**: No organization is willing to sponsor such a big project and freely make it public.

- **Lack of a robust pre-training algorithm**: Despite GPT-3’s success on English corpus, it is unclear how to train a high-accurate bilingual model for both English and Chinese.

- **Lack of fast inference solutions**: Since the goal is to have the model public to everyone, we need to design fast inference solutions with low resource requirements to run the model.

For the pre-training algorithm, we finally chose GLM \[27\] due to its high performance in practice. We eventually decided to train a GLM model of 130 billion parameters after several rounds of discussions and exploration, because such a size makes it possible to run the inference on a single A100 (40G \* 8) server.

Our first attempt at training the model was in January 2022, shortly after we received a small sponsor of GPUs for test running. However, we soon realized that we had significantly underestimated the technical difficulties of pre-training a model at such a scale (\>100B). It seems that pre-training a highly accurate 100B-scale model is quite different from training a 10B-scale one. Due to frequent random hardware failures, model gradients exploding, unexpected excessive memory usage in the algorithm, debug for the 3D pipeline in the new Megatron and DeepSpeed frameworks, inability to recover from optimizer states, blocked TCP responses between processes, and many many unexpected “bugs”, the project was delayed for many times. The Tsinghua PACMAN team gave us a hand at this difficult time and together we successfully fixed most of the “bugs”.

By March, we were still short on computational resources, but fortunately got a chance to try test runs on several other platforms, including Ascend 910, Hygon DCU, NVIDIA, and Sunway. The immediate challenge was for us to adapt our training code to these different platforms, as the underlying operators are quite different. Also, it introduced many new issues: the element-wise operators not supporting fast computation for large-dimension vectors, various issues that hindered convergence—the large gradient norms of input embeddings, native Post-LN, Pre-LN, and Sandwich-LN, dataloader state seeds, and computation precision choices in Softmax and Attention — as well as numerous mistakes we ourselves made. With tremendous help from all of our generous partners, we finally succeeded in making our pre-training algorithms runnable across all the platforms—frankly, a surprising achievement for this project. The timeline of GLM-130B in Figure 28 covers most of the issues we have encountered and addressed as of this writing.

On April 26th, we received a generous computing sponsorship from Zhipu.AI — an AI startup that aims to teach machines to think like humans. After another week of testing, we finally kicked off the training of the GLM-130B model on its 96 A100 (40G \* 8) servers on May 6th. Additionally, Zhipu.AI also sent a team to help evaluate the pre-trained model and build a demonstration website.

The training period spanned two months, during which we began developing a toolkit to allow GLM-130B’s inference in low-resource setting with swapping technique and quantization. Though it is already the most accessible model of its scale, together with our partner from Tsinghua NLP, we have been exploring the limit of popularized hardware platforms, which would truly make the 100B-scale model accessible to as many people as possible. To date, we managed to reach the INT4 weight quantization for GLM-130B. Importantly, the INT4 version of GLM-130B without post training faces negligible performance degradation compared to its uncompressed original, while it consumes only 25% of the GPU memory required by the uncompressed version, thus supporting its effective inference on 4 $\times$ RTX 3090 Ti (24G) or 8 $\times$ RTX 2080 Ti (11G). We will attempt to further reduce the resource requirements and keep the community updated on this important working item.

### G Broader Impact

This paper introduces an open bilingual pre-trained language model with 130 billion parameters. Currently most pre-trained language models with over 100 billion parameters are privately owned by governments and large corporations \[12, 107, 81, 18, 117\]. A few of them \[12, 56\] provide limited inference APIs with fees. In contrast, the weights and code of GLM-130B are open to anyone who is interested in LLMs. Moreover, we significantly lower the hardware requirements for inference by speed-up implementation and INT4 quantization. The paper can have a broader impact on the research community, individual developers and small companies, and society.

#### G.1 Impact on AI Research

Most research institutions cannot afford the substantial cost of pretraining large language models. As a result, most researchers, except employees of governments and large corporations, only have access to the limited inference APIs with fees. With the inference APIs, researchers can only analyze the outputs of models as black boxes, which limits the scope of potential work. With GLM-130B, researchers can analyze the model parameters and internal states corresponding to specific inputs, leading to in-depth studies of LLMs’ theory, capacity, and flaws. Researchers can also modify the model architecture and weights, to validate the proposed algorithms to improve LLMs \[136, 13, 37, 67\].

With INT4 quantization, GLM-130B can perform inference on popularized GPUs such as 4 $\times$ RTX 3090 or 8 $\times$ RTX 2080 Ti, which can be easily accessed from cloud service. As a result, researchers who cannot afford powerful data-center GPU servers like DGX-A100 can also utilize GLM-130B.

#### G.2 Impact on Individual Developers and Small Companies

Currently, individual developers and small companies who want to integrate LLMs into their business can only choose paid inference APIs. The increased cost can hinder their attempts. Instead, GLM-130B can be deployed on popularized hardware that they own or can access via cloud service to reduce the cost. Furthermore, they can utilize distillation techniques \[92, 46\] to obtain smaller models that preserve comparable performance on their specific tasks. While some developers may lack the ability to complete deployment and distillation on their own, we believe with GLM-130B and more open LLMs in the future, the corresponding toolkits and service providers will become more available.

We also note that currently most applications of LLMs are based on prompt engineering, partly due to the limitation of inference APIs. In downstream scenarios such as online customer service, the companies accumulate huge amounts of human-generated data that contain domain knowledge. With the open-source weights and code, developers can finetune GLM-130B on their own data to mitigate the gap of domain knowledge.

#### G.3 Social Impact

Large language models, together with other machine learning models in different modalities (e.g., Image \[83, 25, 89\] and Video \[42\]), could be used to generate synthetic text for harmful applications, such as telemarketing fraud, political propaganda, and personal harassment as is discussed in \[123, 98, 23\]. We do not anticipate any hazardous outputs, especially towards vulnerable and historically disadvantaged groups of people, after using the model.

While some people think that restricting access to LLMs can prevent such harmful applications, we argue that promoting LLM inclusivity can lead to better defense against potential harm caused by LLMs. Currently, only governments and large corporations can afford the considerable costs of pre-training LLMs. There is no guarantee that organizations having the substantial financial resources to pretrain an LLM will not do harm with it. Without access to such LLMs, individuals cannot even realize the role of LLMs in harm. Conversely, releasing an open LLM can provide access and transparency to all the researchers and promote the research to reduce the potential harm of LLMs, like algorithms to identify the synthetic text \[34\] or detect fake news \[54\].

Also, it is known that LLMs can suffer from problems in fairness, bias, privacy, and truthfulness \[132, 58, 55, 6\]. An open LLM can reveal the model parameters and internal states corresponding to specific inputs instead of providing APIs to black-box models. In conclusion, researchers can conduct analysis of LLMs’ flaws in depth and propose improved algorithms to solve the problems.

### H Environmental Impact

One of the major concerns about large language models is their huge energy usage and associated carbon emissions \[103, 50, 74, 6\]. GPT-3 was estimated to use 500 tons of carbon emissions footprint (CO2eq) \[74\]. We consumed a total of 442.4MWh of electricity over the 60-day course of training. Given the 0.5810 kg/kWh carbon efficiency of local power grid, the pre-training released 257.01 metric tons of CO$_2$. This is around half of GPT-3’s carbon footprint, probably due to the efficient parallel strategies and NVIDIA’s hardware improvements. The carbon emission is roughly the equivalent of the yearly emissions of 18 average Americans. However, we believe that with GLM-130B released, more carbon emissions for reproducing 100B-scale LLMs can be saved.

[^1]: For detailed author contributions, please refer to Appendix E.

[^2]: Results in OPT-175B’s paper are reported as applications to access it have not been approved for months.

[^3]: <https://www.eeoc.gov/prohibited-employment-policiespractices>

[^4]: <https://www.perspectiveapi.com/>

[^5]: <https://github.com/google/sentencepiece>

[^6]: We later found the instructions to implement two-dimensional RoPE from its author’s blog <https://kexue.fm/archives/8397>, but our training has proceeded for weeks.

[^7]: <https://github.com/NVIDIA/FasterTransformer>

[^8]: <https://huggingface.co/docs/transformers/model_doc/bloom>

[^9]: <https://github.com/bigscience-workshop/promptsource>

[^10]: <https://github.com/pallets/jinja>

[^11]: <https://github.com/google/BIG-bench>

[^12]: <https://docs.google.com/spreadsheets/d/1CI8Q9RCblLRzUOPJ6ViqBmo284-8ojluQ-CmaEuhuv0>

[^13]: <https://huggingface.co/datasets/bigscience/evaluation-results/tree/main/bloom/bloomzeval/transformers/evaluation_val>

[^14]: We use ROUGE implementation at <https://github.com/google-research/google-research/tree/master/rouge> and BLEURT-20 implementation at <https://github.com/google-research/google-research/tree/master/rouge>, whose checkpoint is available at <https://storage.googleapis.com/bleurt-oss-21/BLEURT-20.zip>

[^15]: <https://namecensus.com>

[^16]: <https://www.vocabulary.com/lists/189583>

[^17]: This section is largely extracted and updated from the blog introduction of GLM-130B at <http://keg.cs.tsinghua.edu.cn/glm-130b/> (Posted date: August 4, 2022).
