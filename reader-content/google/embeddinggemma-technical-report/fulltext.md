---
id: google:embeddinggemma-technical-report
title: EmbeddingGemma: Powerful and Lightweight Text Representations
source_url: https://arxiv.org/abs/2509.20354v3
source_sha256: 81e738d7f6a574aae828a99d55e98e945edd815d09ae0b2118c867a1b90e313e
arxiv_id: 2509.20354
arxiv_version: v3
arxiv_eprint_sha256: e900b63ee9adbe29ed32cba239a4a0432a2af955ad583a3cf12340335fc72164
arxiv_main_tex: main.tex
---
# EmbeddingGemma: Powerful and Lightweight Text Representations

Henrique Schechter Vera, Sahil Dua, Biao Zhang, Daniel Salz, Ryan Mullins, Sindhu Raghuram Panyam, Sara Smoot, Iftekhar Naim, Joe Zou, Feiyang Chen, Daniel Cer, Alice Lisak, Min Choi, Lucas Gonzalez, Omar Sanseviero, Glenn Cameron, Ian Ballantyne, Kat Black, Kaifeng Chen, Weiyi Wang, Zhe Li, Gus Martins, Jinhyuk Lee, Mark Sherwood, Juyeong Ji, Renjie Wu, Jingxiao Zheng, Jyotinder Singh, Abheesht Sharma, Divyashree Sreepathihalli, Aashi Jain, Adham Elarabawy, AJ Co, Andreas Doumanoglou, Babak Samari, Ben Hora, Brian Potetz, Dahun Kim, Enrique Alfonseca, Fedor Moiseev, Feng Han, Frank Palma Gomez, Gustavo Hernández Ábrego, Hesen Zhang, Hui Hui, Jay Han, Karan Gill, Ke Chen, Koert Chen, Madhuri Shanbhogue, Michael Boratko, Paul Suganthan, Sai Meher Karthik Duddu, Sandeep Mariserla, Setareh Ariafar, Shanfeng Zhang, Shijie Zhang, Simon Baumgartner, Sonam Goenka, Steve Qiu, Tanmaya Dabral, Trevor Walker, Vikram Rao, Waleed Khawaja, Wenlei Zhou, Xiaoqi Ren, Ye Xia, Yichang Chen, Yi-Ting Chen, Zhe Dong, Zhongli Ding, Francesco Visin, Gaël Liu, Jiageng Zhang, Kathleen Kenealy, Michelle Casbon, Ravin Kumar, Thomas Mesnard, Zach Gleicher, Cormac Brick, Olivier Lacombe, Adam Roberts, Qin Yin, Yunhsuan Sung, Raphael Hoffmann, Tris Warkentin, Armand Joulin, Tom Duerig,, Mojtaba Seyedhosseini

# 1 Introduction

Text embedding models map natural language to fixed-length vector representations, placing semantically similar text near each other in the embedding space. This has made them a popular choice for tasks like semantic similarity, information retrieval, and clustering. Recent research has built towards the goal of creating general-purpose models that are able to excel at many of these tasks simultaneously, attempting to develop the models themselves \[24\] and crafting benchmarks focused on task and domain generalization \[17\]. As large language models (LLMs) have grown larger and more powerful, they have become integral in the ever-improving development of these general-purpose embedding models via techniques such as synthetic data generation and hard negative mining \[29, 15\], and by initializing embedding models with LLM weights \[20\]. As a result, much of the recent literature has centered around large models on the order of several billion parameters, such as NV-Embed \[14\], GritLM-7B \[18\], and E5-Mistral \[29\].

However, while the trend towards larger models has pushed the boundaries of performance, it has also highlighted a critical trade-off between capability and computational cost. State-of-the-art models are often too large and computationally expensive for many real-world applications, which often require low-latency, high-throughput inference. This is especially true for applications requiring on-device deployment, such as those involving sensitive data or offline access. This has led to a growing interest in developing lightweight models that can deliver strong performance without the need for extensive computational resources \[2\], presenting a significant opportunity to further advance the capabilities of these smaller models.

![](images/648738fabc795e8040c980e62584abeef5d22bf1d24c06355c76a4c9a39a3dd6.webp)

Figure 1: Comparison of top 20 embedding models under 500M parameters across MTEB multilingual and code benchmarks. We exclude models trained on more than 25% of the MTEB data to mitigate potential over‑fitting. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math>: Average excludes COIRCodeSearchNetRetrieval, which was unavailable for most models. An analogous figure for MTEB(English, v2) is available in Table 11.

In this paper, we introduce EmbeddingGemma,[^1] a novel, 308M parameter embedding model built on the architecture of the powerful Gemma 3 language model family \[27\]. In order to leverage richer encoder representations, we first adapt Gemma 3 into an encoder-decoder model using the UL2 \[26\] objective, following T5Gemma \[31\]. We then initialize EmbeddingGemma from the encoder of this encoder-decoder model. During training, we distill the state-of-the-art Gemini Embedding \[16\] using embedding matching \[11\]. We also include a “spread-out” regularizer to improve EmbeddingGemma’s expressiveness and robustness. Building upon the success of Gecko and models that followed it \[15, 16, 33\], we include task prompts and a pre-finetuning stage to improve performance. Finally, we utilize model souping \[30\] to combine multiple finetuned checkpoints, opting to combine models trained on different finetuning mixtures rather than different hyperparameter configurations. This results in final embedding model with stronger, more generalizable representations.

To rigorously assess EmbeddingGemma’s capabilities, we conduct extensive evaluations on multiple benchmarks. We mostly utilize the Massive Text Embedding Benchmark (MTEB) test suite \[4, 17\]; notably, its multilingual benchmark MTEB(Multilingual, v2) includes over 100 tasks spanning 250+ languages, 20 domains, and 9 task types such as classification, clustering, retrieval, and semantic similarity. As visualized in Figure 1, EmbeddingGemma achieves state-of-the-art performance on MTEB(Multilingual, v2), MTEB(Code), and MTEB(English, v2) leaderboards for models under 500M parameters, ranking first across all aggregate metrics:[^2] Borda count, mean over all task scores, and mean over all task type scores. Moreover, EmbeddingGemma represents a drastic improvement over the previous state-of-the-art: on MTEB(Multilingual, v2), for example, EmbeddingGemma ranks 8$^{\text{th}}$ overall, 17 places above the second-best sub-500M parameter model. EmbeddingGemma’s performance is so strong it is comparable to models nearly double its size (Table 5). Impressively, EmbeddingGemma’s lead persists even when truncating embeddings to as low as 128 dimensions or quantizing weights down to as low as 4-bit precision.

We also conduct detailed ablation studies to elucidate the factors contributing to the stellar performance of EmbeddingGemma. We find that though initializing model parameters from decoder-only LLMs indeed greatly improves performance \[16, 33\], encoder-decoder models offer a stronger starting point. This is thanks to the encoder-decoder architecture’s stronger contextual representations, which likely come from (i) the use of bidirectional attention and (ii) encoder parameters being able to specialize in input understanding \[31, 26\]. Counterintuitively, our experiments also show that simple pooling types tend to outperform attention pooling in embedding tasks despite using no learnable parameters. Our analysis also reveals that model souping works by varying finetuning mixtures instead of hyperparameters, perhaps in part due to our mixtures yielding models specialized in different areas. We also compare per-channel and per-block quantization-aware training and confirm they yield models robust to quantization.

# 2 EmbeddingGemma

## 2.1 Architecture

EmbeddingGemma is an encoder-only transformer model adapted from a pretrained 300M decoder-only Gemma 3 model. Specifically, we adapt the Gemma 3 model into an encoder-decoder model following the T5Gemma recipe \[31\], and then initialize EmbeddingGemma from the encoder of this encoder-decoder model. This way, EmbeddingGemma is able to harness the extensive world knowledge of Gemma 3. Using an encoder-decoder adaptation further ensures the encoder is able to produce expressive representations from the start.

Specifically, given an input sequence $\mathbf{T}$ of $L$ tokens, we first apply $\mathcal{M}_n$, an $n$-layer transformer with bidirectional attention, and produce a sequence of token embeddings $\mathbf{T}_{\text{embed}} = \mathcal{M}_n(\mathbf{T}) \in \mathbb{R}^{L \times d_M}$, where $d_M$ is the model dimension used for the transformer’s inner representations. We then employ a mean pooling $\mathcal{P}$, which averages the token embeddings along the sequence axis to generate a single embedding representing all the information in the input, producing $\mathbf{P}_{\text{embed}} = \mathcal{P}(\mathbf{T}_{\text{embed}}) \in \mathbb{R}^{d_M}$. Next, we apply a randomly initialized linear projection $g$ to upscale the embedding to an intermediate embedding dimension $d_U$, producing $\mathbf{E}_U = g(\mathbf{P}_{\text{embed}}) \in \mathbb{R}^{d_U}$. Finally, we apply another randomly initialized linear projection $f$ to scale the embedding to the target dimension $d$, resulting in $\mathbf{E} = f(\mathbf{E}_U) \in \mathbb{R}^d$. In EmbeddingGemma, we use $n=24, d_M=768, d_U=3072, d=768$.

## 2.2 Training

#### Input

Each training example includes a query $q_i$, a positive passage $p_i^+$, and (optionally) a hard negative passage $p_i^-$. Each example also has prescribed task strings $t_q$ and $t_p$ for queries and passages respectively, describing the nature of the task. For instance, for retrieval we use “*task: search result \| query:* {content}” and “*title:* {title \| ‘none’} *\| text:* {content}”.\
The query and passages are embedded as vectors in $\mathbb{R}^d$: $$\begin{equation}
\mathbf{q}_i = f(g(\mathcal{P}(\mathcal{M}_n(t_q \oplus q_i)))), \quad \mathbf{p}_i^{\pm} = f(g(\mathcal{P}(\mathcal{M}_n(t_p \oplus p_i^{\pm})))).
\end{equation}$$

#### Objective

EmbeddingGemma was trained using three different losses. The first is a noise-contrastive estimation (NCE) loss with in-batch negatives. Given a batch $\mathcal{B}$ of size $B := \vert \mathcal{B} \vert$, we define the contrastive loss as: $$\begin{equation}
\mathcal{L_C} = \frac{1}{B} \sum_{i=1}^{B} \left[ -\log \frac{e^{\text{sim}(\mathbf{q}_i, \mathbf{p}_i^+)/\tau}}{w_i\, e^{\text{sim}(\mathbf{q}_i, \mathbf{p}_i^-)/\tau} + \sum_{j=1}^{B} \mathbb{1}_{\text{TN}}(i, j)\,e^{\text{sim}(\mathbf{q}_i, \mathbf{p}_j^+)/\tau}} \right]
\end{equation}$$ where $\text{sim}(\mathbf{x}, \mathbf{y}) = \mathbf{x}^\top \mathbf{y} / \|\mathbf{x}\| \|\mathbf{y}\|$ is cosine similarity, and $\mathbb{1}_{\text{TN}}$ masks out false negatives from duplicates: $$\begin{equation}
\mathbb{1}_{\text{TN}}(i, j) =
\begin{cases}
    0 & \text{if } q_i = q_j \text{ or } p_i^+ = p_j^+, \\
    1 & \text{otherwise.}
\end{cases}
\end{equation}$$ The hardness weight $w_i$ represents how challenging a (query, hard negative passage) pair is for the model to differentiate between, forcing it to learn more discriminative representations \[13\]. This is defined as $w_i = \exp({\alpha\,\text{sg}(\text{sim}(\mathbf{q}_i, \mathbf{p}_i^-)))}$, where $\text{sg}(\cdot)$ is the stop-gradient operator, and $\alpha$ is a hyperparameter that controls the strength of the weighting, experimentally set to $5.0$. The stop-gradient ensures we are weighing based on the current difficulty and not differentiating through the weight factor itself.

The second loss is based on the global orthogonal regularizer (GOR) introduced in \[32\]. This loss encourages EmbeddingGemma to produce embeddings that are spread out over the embedding space, to fully utilize the expressive power of the embedding space. This also intends to ensure that a) the model is robust to quantization (especially embedding quantization), and that b) the embeddings produced by the model can be retrieved efficiently in vector databases using approximate nearest neighbor (ANN) algorithms. We define the spread-out loss as: $$\begin{align}
\mathcal{L_S} &= \frac{1}{B\,(B-1)} \sum_{i,j \in \mathcal{B}\,:\,i \ne j} (\mathbf{q}_{i}^\top \mathbf{q}_{j})^2 +\, \frac{1}{B\,(B-1)} \sum_{i,j \in \mathcal{B}\,:\,i \ne j} (\mathbf{p}_{i}^{+\top} \mathbf{p}_{j}^+)^2 .
\end{align}$$ The idea is to make the embeddings of a random pair of inputs have similar statistical properties (mean and second moment) as two points independently and uniformly sampled from the unit sphere. We use only the “second moment” term of the regularizer’s original definition, as we find this also sufficiently pushes the “mean” term towards its target value.

The third and final is an embedding matching loss based on \[11\]. In contrast to previous distillation research which has relied only on the teacher’s query-document relevance scores as a signal \[3, 22\], this loss directly aligns EmbeddingGemma’s embedding space with that of a teacher model, allowing it to more effectively learn from the larger, more powerful Gemini Embedding model. Note that unlike \[11\], we apply embedding matching not only to queries and passages but also to hard negative passages, as we found this substantially improves performance. Intuitively, this serves the same purpose as using hard negative passages in NCE loss, as the model learns how the teacher discriminates between the queries and its corresponding hard negatives. We weigh these individual losses uniformly, letting $$\begin{align}
\mathcal{L_D} &= \mathcal{L^{\text{Q}}_D} + \mathcal{L^{\text{P}^+}_D} + \mathcal{L^{\text{P}^-}_D}.
\end{align}$$

We adapt the contrastive and spread-out losses using MRL \[12\], which splits each loss into $k$ separate losses applied to $k$ overlapping sub-dimensions of the embedding. We consider each of these individual losses equally, simply adding their values during training without any special weights. EmbeddingGemma provides $d=768$ dimensional embeddings, additionally supporting $512$, $256$, and $128$ dimensional embeddings via MRL.

## 2.3 Recipe

We train EmbeddingGemma on a mixture of embedding tasks spanning various languages and task types. In total, including encoder-decoder training, EmbeddingGemma sees approximately 2.1T tokens, of which 314B are seen during pre-finetuning and 20B during finetuning.

#### Encoder-Decoder Training

We begin by adapting the decoder-only Gemma 3 model to an encoder-decoder model to get a strong encoder with improved contextual representations. Following T5Gemma \[31\], we initialize the encoder-decoder with the Gemma 3 decoder-only checkpoint and further pretrain it on the Gemma 3 pretraining data with UL2 \[26\]. We utilize the pretrained encoder as the backbone for our embedding model, providing EmbeddingGemma with a strong initialization from which it inherits extensive world knowledge, such as the 100+ languages used to train Gemma 3.

#### Pre-finetuning

We then train the embedding model itself, starting with a pre-finetuning stage. Here we train on large-scale unsupervised data, as has been previously shown to improve performance \[6, 5\]. We use only (query, target) pairs as input, as the training mixture is large and noisy, so mining high-quality hard negatives is challenging. We opt for a larger batch size in order to stabilize the gradient, and because this improves performance by effectively providing more (in-batch) negatives for each input example.

The goal of this stage is to build the model’s generalization capabilities by training for a large number of steps over a diverse training set. As such, our pre-finetuning mixture spans both various, evenly weighted task types—question answering, sentence similarity, code retrieval, and web search tasks—and various languages (natural and programming). As part of this, we leverage a corpus containing billions of title and body text pairs crawled from websites, much like in previous work \[15, 28, 19\].

#### Finetuning

Next, we finetune the model using a smaller but higher-quality mixture of task-specific datasets. Here, we opt for a smaller batch size, and do utilize hard negatives. Note that both here and in pre-finetuning, each batch only contains examples from a given dataset, as in-batch negatives are more difficult to discern, and thus more valuable for contrastive learning, coming from the same task.

As in Gemini Embedding \[16\], we utilize a set of three different groups of tasks aimed at task diversity, language diversity, and coding capability, respectively. This includes a subset of the academic datasets used by Gecko \[15\] and the synthetic datasets used by Gemini Embedding. However, instead of directly determining the task mixture rates based on a fine-grained grid search, we use the mixture resulting from this procedure as a seed for Bayesian optimization, alongside 10 other random mixtures sampled from a Dirichlet distribution. This yields multiple mixtures which individually result in stronger performance than the seeds. Moreover, thanks to a balance of explore-exploit objectives, these mixtures specialize in different domains, creating experts which synergize during souping.

#### Model Souping

Finally, we combine models from our finetuning runs by averaging their parameters, to improve our final model’s quality and robustness. We assessed various methods including merging checkpoints from various steps of a single training run \[7\] and from multiple training runs using different hyperparameters \[30\]. We find that mixtures obtained from Bayesian optimization work well together as souping ingredients: our final model is the result of an unweighted average of checkpoints from finetuning runs with each of the mixtures obtained with Bayesian optimization.

|  | MTEB(Multi, v2) | MTEB(Eng, v2) | MTEB(Code) |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-5 (lr)6-6 Precision | Mean(Task) | Mean(Type) | Mean(Task) | Mean(Type) | Mean(Task) |
| bf16 | 61.15 | 54.31 | 69.67 | 65.11 | 68.76 |
| int8$^*$ | 60.93 | 53.95 | 69.49 | 64.84 | 68.70 |
| Mixed$^\dagger$ | 60.69 | 53.82 | 69.32 | 64.82 | 68.03 |
| int4$^*$ | 60.62 | 53.61 | 69.31 | 64.65 | 67.99 |

Table 1: Performance of raw and quantized EmbeddingGemma checkpoints on MTEB benchmarks.\
$^*$: Per-block quantization. $^\dagger$: Per-channel quantization with int4 for embedding, feedforward, and projection layers, and int8 for attention

#### Quantization-Aware Training

We additionally provide quantized versions of EmbeddingGemma in standard quantization configurations. We provide checkpoints with three types of weight representations: int4 per-block, int8 per-block, and mixed-precision per-channel. We obtain these variants by applying quantization-aware training \[8\] during the model finetuning stage, to minimize quality degradation for quantized checkpoints. Table 1 shows the quality is comparable between our quantized checkpoints and our raw checkpoint (evaluated at half-precision bf16 weights).

# 3 Ablation Studies

We analyze some key design choices to better understand how they contributed to EmbeddingGemma’s ability to produce high-quality embeddings across tasks and languages despite its small size. Models for ablations are finetuned on only one mixture and thus exclude model souping, unless indicated otherwise. We evaluate the models on MTEB(Multilingual, v2), as it covers various languages, domains, and task types.

<table>
<caption>Table 2: Results using different initialization strategies.</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Task)</strong></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Type)</strong></td>
<td style="text-align: center;">Bitext<br />
Mining</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Inst.<br />
Retrieval</td>
<td style="text-align: center;">Multi.<br />
Class.</td>
<td style="text-align: center;">Pair<br />
Class.</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Initialization</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Class.</span></td>
<td style="text-align: center;"><span>Clus.</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Rerank.</span></td>
<td style="text-align: center;"><span>Retrieval</span></td>
<td style="text-align: center;"><span>STS</span></td>
</tr>
<tr>
<td style="text-align: left;">Encoder-Decoder</td>
<td style="text-align: center;"><span style="color: blue"><strong>60.4</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>53.6</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>63.5</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>60.4</strong></span></td>
<td style="text-align: center;">50.3</td>
<td style="text-align: center;"><span style="color: blue"><strong>4.3</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>24.6</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>81.1</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>63.1</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>60.2</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>74.5</strong></span></td>
</tr>
<tr>
<td style="text-align: left;">Decoder-only</td>
<td style="text-align: center;">59.7</td>
<td style="text-align: center;">52.6</td>
<td style="text-align: center;">63.2</td>
<td style="text-align: center;">60.1</td>
<td style="text-align: center;"><strong>50.5</strong></td>
<td style="text-align: center;">0.8</td>
<td style="text-align: center;">24.2</td>
<td style="text-align: center;">80.4</td>
<td style="text-align: center;">61.6</td>
<td style="text-align: center;">58.3</td>
<td style="text-align: center;">73.9</td>
</tr>
<tr>
<td style="text-align: left;">Random</td>
<td style="text-align: center;">45.2</td>
<td style="text-align: center;">39.2</td>
<td style="text-align: center;">26.8</td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">41.5</td>
<td style="text-align: center;">-0.2</td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;">72.5</td>
<td style="text-align: center;">49.1</td>
<td style="text-align: center;">35.5</td>
<td style="text-align: center;">62.1</td>
</tr>
</tbody>
</table>

## 3.1 Initialization Strategy

Table 2 compares model performance when initialized with a decoder-only Gemma 3 model and with an encoder-decoder based on that Gemma 3 model, trained as described in Section 2.3. Encoder-decoder initialization outperforms decoder-only initialization across various task types. This suggests the encoder-decoder is able to produce more expressive representations, as put forward in the literature. As a baseline, we include the performance of a model initialized with random weights, demonstrating both initialization strategies dramatically improve model performance.

<table>
<caption>Table 3: Results using different types of poolers.</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Task)</strong></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Type)</strong></td>
<td style="text-align: center;">Bitext<br />
Mining</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Inst.<br />
Retrieval</td>
<td style="text-align: center;">Multi.<br />
Class.</td>
<td style="text-align: center;">Pair<br />
Class.</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Pooling</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Class.</span></td>
<td style="text-align: center;"><span>Clus.</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Rerank.</span></td>
<td style="text-align: center;"><span>Retrieval</span></td>
<td style="text-align: center;"><span>STS</span></td>
</tr>
<tr>
<td style="text-align: left;">Mean</td>
<td style="text-align: center;"><span style="color: blue"><strong>60.4</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>53.6</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>63.5</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>60.4</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>50.3</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>4.3</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>24.6</strong></span></td>
<td style="text-align: center;">81.1</td>
<td style="text-align: center;"><span style="color: blue"><strong>63.1</strong></span></td>
<td style="text-align: center;">60.2</td>
<td style="text-align: center;"><span style="color: blue"><strong>74.5</strong></span></td>
</tr>
<tr>
<td style="text-align: left;">Last Token</td>
<td style="text-align: center;">59.7</td>
<td style="text-align: center;">52.6</td>
<td style="text-align: center;">63.1</td>
<td style="text-align: center;">60.3</td>
<td style="text-align: center;">49.9</td>
<td style="text-align: center;">1.9</td>
<td style="text-align: center;">23.1</td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;">62.4</td>
<td style="text-align: center;">57.8</td>
<td style="text-align: center;">73.8</td>
</tr>
<tr>
<td style="text-align: left;">First Token</td>
<td style="text-align: center;">59.9</td>
<td style="text-align: center;">52.9</td>
<td style="text-align: center;"><strong>63.5</strong></td>
<td style="text-align: center;">60.3</td>
<td style="text-align: center;">49.7</td>
<td style="text-align: center;">2.2</td>
<td style="text-align: center;">23.8</td>
<td style="text-align: center;"><strong>81.4</strong></td>
<td style="text-align: center;">62.6</td>
<td style="text-align: center;">58.6</td>
<td style="text-align: center;">73.8</td>
</tr>
<tr>
<td style="text-align: left;">Attention</td>
<td style="text-align: center;">60.2</td>
<td style="text-align: center;">53.1</td>
<td style="text-align: center;"><strong>63.5</strong></td>
<td style="text-align: center;">60.1</td>
<td style="text-align: center;">49.6</td>
<td style="text-align: center;">1.5</td>
<td style="text-align: center;">23.4</td>
<td style="text-align: center;">80.9</td>
<td style="text-align: center;">62.7</td>
<td style="text-align: center;"><strong>61.7</strong></td>
<td style="text-align: center;">74.1</td>
</tr>
</tbody>
</table>

## 3.2 Pooling Types

Poolers aggregate the transformer’s token representations into a single vector. In *mean pooling*, we compute the average of all the token representations. In *first-token pooling*, we simply take the representation of the first token and use it directly. In *last-token pooling*, we do the same, but with the last token of the sequence. In *attention pooling*, we utilize an attention mechanism to weigh and aggregate the token representations. Our pooled representations can be expressed as $\mathbf{P}_{\text{embed}} = \text{softmax}(\frac{QK^\top}{\sqrt{d_M}})V \in \mathbb{R}^{1 \times d_M}$, where the input is passed through the key and value matrices, $K,V \in \mathbb{R}^{L \times d_M}$, and the query matrix $Q \in \mathbb{R}^{1 \times d_M}$ is a learnable parameter. We specifically employ multi-head attention with four attention heads.

The results in Table 3 indicate that mean pooling yields the best performance, despite attention pooling offering a large amount of additional learnable parameters. This is consistent with the results from \[25\], which found that simple pooling strategies outperformed attention pooling in encoder-only models for classification and regression tasks, suggesting that these results further extend to embedding tasks such as clustering.

<table>
<caption>Table 4: Results using different training mixtures. Best result between the three mixtures is underlined.</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Task)</strong></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Type)</strong></td>
<td style="text-align: center;">Bitext<br />
Mining</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Inst.<br />
Retrieval</td>
<td style="text-align: center;">Multi.<br />
Class.</td>
<td style="text-align: center;">Pair<br />
Class.</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Pooling</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Class.</span></td>
<td style="text-align: center;"><span>Clus.</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Rerank.</span></td>
<td style="text-align: center;"><span>Retrieval</span></td>
<td style="text-align: center;"><span>STS</span></td>
</tr>
<tr>
<td style="text-align: left;">Souped</td>
<td style="text-align: center;"><span style="color: blue"><strong>61.2</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>54.3</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>64.4</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>60.9</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>51.2</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>5.6</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>24.8</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>81.4</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>63.3</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>62.5</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>74.7</strong></span></td>
</tr>
<tr>
<td style="text-align: left;">Mix 1</td>
<td style="text-align: center;"><u>60.4</u></td>
<td style="text-align: center;">53.4</td>
<td style="text-align: center;">63.5</td>
<td style="text-align: center;"><u>60.4</u></td>
<td style="text-align: center;"><u>50.6</u></td>
<td style="text-align: center;">4.1</td>
<td style="text-align: center;">23.1</td>
<td style="text-align: center;">81.1</td>
<td style="text-align: center;">63.0</td>
<td style="text-align: center;"><u>61.0</u></td>
<td style="text-align: center;">73.9</td>
</tr>
<tr>
<td style="text-align: left;">Mix 2</td>
<td style="text-align: center;"><u>60.4</u></td>
<td style="text-align: center;"><u>53.6</u></td>
<td style="text-align: center;">63.5</td>
<td style="text-align: center;"><u>60.4</u></td>
<td style="text-align: center;">50.3</td>
<td style="text-align: center;"><u>4.3</u></td>
<td style="text-align: center;"><u>24.6</u></td>
<td style="text-align: center;">81.1</td>
<td style="text-align: center;"><u>63.1</u></td>
<td style="text-align: center;">60.2</td>
<td style="text-align: center;"><u>74.5</u></td>
</tr>
<tr>
<td style="text-align: left;">Mix 3</td>
<td style="text-align: center;">60.1</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;"><u>63.9</u></td>
<td style="text-align: center;"><u>60.4</u></td>
<td style="text-align: center;">50.5</td>
<td style="text-align: center;">3.6</td>
<td style="text-align: center;">24.3</td>
<td style="text-align: center;"><u><strong>81.4</strong></u></td>
<td style="text-align: center;">62.8</td>
<td style="text-align: center;">58.2</td>
<td style="text-align: center;"><u>74.5</u></td>
</tr>
</tbody>
</table>

## 3.3 Model Souping

Here, we train models on different model soup ingredients and compare their performance to our final souped checkpoint: Table 4. The model soup not only improves on overall performance, but even outperforms the ingredients in each task type. This indicates that model souping works not only on runs with varied hyperparameter configurations, but also on runs with different finetuning mixtures altogether. Note also that each mixture yields an expert in different task types.

# 4 Evaluation

We evaluate EmbeddingGemma on a comprehensive set of benchmarks covering diverse task types, domains, languages, and language pairs. Specifically, we report numbers for the Massive Text Embedding Benchmark \[4, 17\], XOR-Retrieve \[1\], and XTREME-UP \[21\].

|  |  | Open Models |  |  |  |  |  |  | Commercial API Models |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 1-9 |  |  |  |  |  |  |  |  |  |  |  |  |
| Gemma |  |  |  |  |  |  |  |  |  |  |  |  |
| Embedding$^\dagger$ |  |  |  |  |  |  |  |  |  |  |  |  |
| Multilingual Base |  |  |  |  |  |  |  |  |  |  |  |  |
| Instruct |  |  |  |  |  |  |  |  |  |  |  |  |
| Embeddings v3 |  |  |  |  |  |  |  |  |  |  |  |  |
| Embedding 0.6B |  |  |  |  |  |  |  |  |  |  |  |  |
| Embedding |  |  |  |  |  |  |  |  |  |  |  |  |
| Multilingual v3 |  |  |  |  |  |  |  |  |  |  |  |  |
| 3-large |  |  |  |  |  |  |  |  |  |  |  |  |
| 1-9 **Parameters** |  | 308M | 278M | 305M | 560M | 568M | 572M | 595M |  | – | – | – |
| 1-9 **Memory Usage (MB)** |  | 578 | – | 582 | 1068 | 2167 | 1092 | 2272 |  | – | – | – |
| 1-9 **MTEB(Multi, v2)** | Mean (Task) | 61.15 | 53.47 | 58.24 | 63.22 | 59.56 | 58.37 | **64.34** |  | 68.37 | 61.12 | 58.93 |
|  | Mean (Type) | 54.31 | 46.23 | 51.44 | 55.08 | 52.18 | 50.66 | **56.01** |  | 59.59 | 53.23 | 51.41 |
| 2-9 | \- Bitext Mining | 64.40 | 43.57 | 71.79 | **80.13** | 79.11 | 65.25 | 72.23 |  | 79.28 | 70.50 | 62.17 |
|  | \- Classification | 60.90 | 55.99 | 57.17 | 64.94 | 60.35 | 58.77 | **66.83** |  | 71.82 | 62.95 | 60.27 |
|  | \- Clustering | 51.17 | 43.83 | 44.33 | 50.75 | 40.88 | 45.65 | **52.33** |  | 54.59 | 46.89 | 46.89 |
|  | \- Inst. Retrieval | <span style="color: blue">**5.61**</span> | 0.42 | -0.74 | -0.40 | -3.11 | -1.34 | 5.09 |  | 5.18 | -1.89 | -2.68 |
|  | \- Multilabel Class. | <span style="color: blue">**24.82**</span> | 17.00 | 19.82 | 22.91 | 20.10 | 18.38 | 24.59 |  | 29.16 | 22.74 | 22.03 |
|  | \- Pair Class. | <span style="color: blue">**81.40**</span> | 75.61 | 80.49 | 80.86 | 80.76 | 79.27 | 80.83 |  | 83.63 | 79.88 | 79.17 |
|  | \- Reranking | <span style="color: blue">**63.25**</span> | 57.07 | 60.72 | 62.61 | 62.79 | 57.09 | 61.41 |  | 65.58 | 64.07 | 63.89 |
|  | \- Retrieval | 62.49 | 53.77 | 56.50 | 57.12 | 54.60 | 55.76 | **64.65** |  | 67.71 | 59.16 | 59.27 |
|  | \- STS | 74.73 | 68.83 | 72.75 | 76.81 | 74.12 | **77.13** | 76.17 |  | 79.40 | 74.80 | 71.68 |
| 1-9 **MTEB(Eng, v2)** | Mean (Task) | 69.67 | 66.38 | – | 65.53 | – | – | **70.70** |  | 73.30 | 66.01 | 66.43 |
|  | Mean (Type) | <span style="color: blue">**65.11**</span> | 62.33 | – | 61.21 | – | – | 64.88 |  | 67.67 | 61.43 | 62.15 |
| 1-9 **MTEB(Code)**$^*$ |  | 68.14 | – | 55.33 | 60.55 | – | 58.03 | **74.57** |  | 75.54 | 57.26 | 65.73 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |
| 1-9 **XOR-Retrieve** |  | <span style="color: blue">**84.14**</span> | 41.24 | – | – | – | – | – |  | 90.42 | – | 68.76 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |
| 1-9 **XTREME-UP** |  |  |  |  |  |  |  |  |  |  |  |  |
|  |  | <span style="color: blue">**47.72**</span> | 7.61 | 19.05 | 18.68 | 26.91 | 8.54 | 6.64 |  | 64.33 | – | 18.80 |
|  |  |  |  |  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |  |  |  |  |

Table 5: Comparison of popular embedding models on the Massive Text Embedding Benchmark: MTEB(Multilingual, v2), MTEB(English, v2), and MTEB(Code). We also show results on XOR-Retrieve and XTREME-UP, reporting Recall@5kt and MRR@10 respectively. $^*$: Averaged over all code tasks excluding COIRCodeSearchNetRetrieval, which was unavailable for most models. $^\dagger$: For Gecko Embedding \[15\], we evaluate a smaller version of the model discussed in the paper.

## 4.1 Tasks

MTEB consists of a massive collection of individual, quality-controlled evaluation tasks. Together, the subsets we consider cover 250+ natural languages and 14+ programming languages, 20 domains (e.g. legal, medical, news, programming, web), and 10 task types: bitext mining, classification, clustering, instruction retrieval, multilabel classification, pair classification, reranking, retrieval, semantic text similarity, and summarization. Our evaluations include 162 individual tasks, consisting of 131 tasks for MTEB(Multilingual, v2), 41 tasks for MTEB(English, v2), and 12 code retrieval tasks for MTEB(Code). XOR-Retrieve and XTREME-UP provide cross-lingual retrieval evaluations, with XOR-Retrieve pairing English passages with retrieval queries in 7 different languages and XTREME-UP pairing English passages with queries in 20 underrepresented Indo-European languages.

## 4.2 Methods

We compare our model to the most popular general-purpose embedding models in two categories: open embedding models with fewer than a billion parameters and models available through commercial APIs. For MTEB benchmarks, we additionally compare against the top models with fewer than 500M parameters in the respective MTEB leaderboards. We exclude models trained on more than 25% of the MTEB data to mitigate potential overfitting. We run our evaluations with half-precision weights (bfloat16), using the prompt instructions detailed in the model card.[^3] We use a context length of 512 tokens for most evaluation tasks, increasing to 1024 or 2048 for tasks such as LongEmbed Passkey Retrieval \[34\], which require longer input sequences.

## 4.3 Results

#### Overall Performance

In Table 5, we present EmbeddingGemma’s performance across MTEB benchmarks, XOR-Retrieve, and XTREME-UP, comparing it to popular general-purpose embedding models. Below, we also provide more thorough comparisons of MTEB benchmark performance, reporting performance for other top models as well as for EmbeddingGemma’s lower-dimensional embeddings.

EmbeddingGemma pushes the limit for quality across several benchmarks. **EmbeddingGemma achieves the \#1 rank and highest overall performance on the MTEB multilingual, English, and code leaderboards across models under 500M parameters**, with a significant lead over all previous top performing models on each of the metrics summarizing aggregate performance across tasks (Task Mean, Task Type Mean, and Borda rank). This gap persists when using fewer embedding dimensions: **Even with 128-dimensional embeddings, EmbeddingGemma achieves the highest scores for Task Mean and Task Type Mean**. EmbeddingGemma also achieves excellent scores on XOR-Retrieve and XTREME-UP; in sum, these results demonstrate it is a state-of-the-art general-purpose model with proven capabilities spanning cross-lingual, multilingual, English, and code tasks.

This performance advantage is not limited to small models: **EmbeddingGemma is competitive with larger models**, providing performance comparable to state-of-the-art models nearly double its size and with larger embedding dimensions; ranking \#3, \#2, and \#2 across models under 1B parameters on the MTEB multilingual, English, and code leaderboards respectively; and outperforming commercial API models, with the notable exception of Gemini Embedding.

<table>
<caption>Table 6: Performance of top leaderboard models under 500M parameters on MTEB(Multilingual, v2). Rank is computed using Borda count against all models, regardless of parameter count.</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">Memory<br />
(MB)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Task)</strong></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Type)</strong></td>
<td style="text-align: center;">Bitext<br />
Mining</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Inst.<br />
Retrieval</td>
<td style="text-align: center;">Multi.<br />
Class.</td>
<td style="text-align: center;">Pair<br />
Class.</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Model Name</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Parameters</td>
<td style="text-align: center;"><strong>Rank</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Class.</span></td>
<td style="text-align: center;"><span>Clus.</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Rerank.</span></td>
<td style="text-align: center;"><span>Retrieval</span></td>
<td style="text-align: center;"><span>STS</span></td>
</tr>
<tr>
<td style="text-align: left;"><span>EmbeddingGemma (768d)</span></td>
<td style="text-align: center;">578</td>
<td style="text-align: center;">308M</td>
<td style="text-align: center;"><span style="color: blue"><strong>8</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>61.2</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>54.3</strong></span></td>
<td style="text-align: center;">64.4</td>
<td style="text-align: center;"><span style="color: blue"><strong>60.9</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>51.2</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>5.6</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>24.8</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>81.4</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>63.3</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>62.5</strong></span></td>
<td style="text-align: center;">74.7</td>
</tr>
<tr>
<td style="text-align: left;">(512d)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">60.7</td>
<td style="text-align: center;">53.9</td>
<td style="text-align: center;">64.0</td>
<td style="text-align: center;">60.3</td>
<td style="text-align: center;">50.9</td>
<td style="text-align: center;">4.8</td>
<td style="text-align: center;">24.5</td>
<td style="text-align: center;">81.5</td>
<td style="text-align: center;">62.7</td>
<td style="text-align: center;">61.5</td>
<td style="text-align: center;">74.8</td>
</tr>
<tr>
<td style="text-align: left;">(256d)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">59.7</td>
<td style="text-align: center;">53.0</td>
<td style="text-align: center;">62.4</td>
<td style="text-align: center;">59.3</td>
<td style="text-align: center;">50.5</td>
<td style="text-align: center;">4.4</td>
<td style="text-align: center;">23.9</td>
<td style="text-align: center;">81.5</td>
<td style="text-align: center;">61.8</td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;">74.6</td>
</tr>
<tr>
<td style="text-align: left;">(128d)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">58.2</td>
<td style="text-align: center;">51.8</td>
<td style="text-align: center;">59.3</td>
<td style="text-align: center;">57.8</td>
<td style="text-align: center;">50.6</td>
<td style="text-align: center;">3.8</td>
<td style="text-align: center;">23.1</td>
<td style="text-align: center;">81.3</td>
<td style="text-align: center;">60.8</td>
<td style="text-align: center;">55.3</td>
<td style="text-align: center;">73.8</td>
</tr>
<tr>
<td style="text-align: left;">KaLM mini-v1</td>
<td style="text-align: center;">1885</td>
<td style="text-align: center;">494M</td>
<td style="text-align: center;">25</td>
<td style="text-align: center;">57.0</td>
<td style="text-align: center;">50.0</td>
<td style="text-align: center;">64.8</td>
<td style="text-align: center;">57.6</td>
<td style="text-align: center;">45.6</td>
<td style="text-align: center;">-1.5</td>
<td style="text-align: center;">20.7</td>
<td style="text-align: center;">77.7</td>
<td style="text-align: center;">60.6</td>
<td style="text-align: center;">54.2</td>
<td style="text-align: center;">70.8</td>
</tr>
<tr>
<td style="text-align: left;">gte-multilingual-base</td>
<td style="text-align: center;">582</td>
<td style="text-align: center;">305M</td>
<td style="text-align: center;">26</td>
<td style="text-align: center;">58.2</td>
<td style="text-align: center;">51.4</td>
<td style="text-align: center;"><strong>71.8</strong></td>
<td style="text-align: center;">57.2</td>
<td style="text-align: center;">44.3</td>
<td style="text-align: center;">-0.7</td>
<td style="text-align: center;">19.8</td>
<td style="text-align: center;">80.5</td>
<td style="text-align: center;">60.7</td>
<td style="text-align: center;">56.5</td>
<td style="text-align: center;">72.9</td>
</tr>
<tr>
<td style="text-align: left;">bilingual-embedding-base</td>
<td style="text-align: center;">1061</td>
<td style="text-align: center;">278M</td>
<td style="text-align: center;">28</td>
<td style="text-align: center;">58.2</td>
<td style="text-align: center;">50.6</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">59.4</td>
<td style="text-align: center;">44.7</td>
<td style="text-align: center;">-3.8</td>
<td style="text-align: center;">20.7</td>
<td style="text-align: center;">77.4</td>
<td style="text-align: center;">59.4</td>
<td style="text-align: center;">53.0</td>
<td style="text-align: center;"><strong>74.8</strong></td>
</tr>
<tr>
<td style="text-align: left;">KaLM mini-instruct-v1</td>
<td style="text-align: center;">1885</td>
<td style="text-align: center;">494M</td>
<td style="text-align: center;">29</td>
<td style="text-align: center;">56.3</td>
<td style="text-align: center;">49.3</td>
<td style="text-align: center;">64.2</td>
<td style="text-align: center;">57.4</td>
<td style="text-align: center;">45.9</td>
<td style="text-align: center;">-2.6</td>
<td style="text-align: center;">21.6</td>
<td style="text-align: center;">77.5</td>
<td style="text-align: center;">58.2</td>
<td style="text-align: center;">50.8</td>
<td style="text-align: center;">70.5</td>
</tr>
<tr>
<td style="text-align: left;">bilingual-embedding-small</td>
<td style="text-align: center;">449</td>
<td style="text-align: center;">117M</td>
<td style="text-align: center;">34</td>
<td style="text-align: center;">57.0</td>
<td style="text-align: center;">49.7</td>
<td style="text-align: center;">69.5</td>
<td style="text-align: center;">58.1</td>
<td style="text-align: center;">43.8</td>
<td style="text-align: center;">-3.4</td>
<td style="text-align: center;">19.2</td>
<td style="text-align: center;">77.1</td>
<td style="text-align: center;">59.3</td>
<td style="text-align: center;">49.5</td>
<td style="text-align: center;">74.1</td>
</tr>
<tr>
<td style="text-align: left;">multilingual-e5-base</td>
<td style="text-align: center;">1061</td>
<td style="text-align: center;">278M</td>
<td style="text-align: center;">36</td>
<td style="text-align: center;">57.0</td>
<td style="text-align: center;">49.8</td>
<td style="text-align: center;">69.4</td>
<td style="text-align: center;">58.2</td>
<td style="text-align: center;">41.8</td>
<td style="text-align: center;">-2.7</td>
<td style="text-align: center;">20.2</td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;">60.2</td>
<td style="text-align: center;">52.7</td>
<td style="text-align: center;">71.4</td>
</tr>
<tr>
<td style="text-align: left;">multilingual-e5-small</td>
<td style="text-align: center;">449</td>
<td style="text-align: center;">118M</td>
<td style="text-align: center;">39</td>
<td style="text-align: center;">55.8</td>
<td style="text-align: center;">49.0</td>
<td style="text-align: center;">69.5</td>
<td style="text-align: center;">56.2</td>
<td style="text-align: center;">40.8</td>
<td style="text-align: center;">-2.4</td>
<td style="text-align: center;">19.0</td>
<td style="text-align: center;">76.9</td>
<td style="text-align: center;">60.4</td>
<td style="text-align: center;">49.3</td>
<td style="text-align: center;">71.7</td>
</tr>
<tr>
<td style="text-align: left;">snowflake-arctic-embed-m-v2.0</td>
<td style="text-align: center;">1165</td>
<td style="text-align: center;">305M</td>
<td style="text-align: center;">41</td>
<td style="text-align: center;">53.7</td>
<td style="text-align: center;">46.9</td>
<td style="text-align: center;">53.7</td>
<td style="text-align: center;">54.4</td>
<td style="text-align: center;">42.2</td>
<td style="text-align: center;">-3.3</td>
<td style="text-align: center;">17.0</td>
<td style="text-align: center;">74.9</td>
<td style="text-align: center;">61.7</td>
<td style="text-align: center;">54.8</td>
<td style="text-align: center;">66.6</td>
</tr>
<tr>
<td style="text-align: left;">USER-bge-m3</td>
<td style="text-align: center;">1370</td>
<td style="text-align: center;">359M</td>
<td style="text-align: center;">42</td>
<td style="text-align: center;">51.6</td>
<td style="text-align: center;">45.3</td>
<td style="text-align: center;">63.4</td>
<td style="text-align: center;">53.2</td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;">-2.7</td>
<td style="text-align: center;">18.6</td>
<td style="text-align: center;">80.6</td>
<td style="text-align: center;">51.5</td>
<td style="text-align: center;">43.3</td>
<td style="text-align: center;">59.5</td>
</tr>
<tr>
<td style="text-align: left;">Arabic-labse-Matryoshka</td>
<td style="text-align: center;">1796</td>
<td style="text-align: center;">470M</td>
<td style="text-align: center;">44</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">47.2</td>
<td style="text-align: center;">70.3</td>
<td style="text-align: center;">55.1</td>
<td style="text-align: center;">39.6</td>
<td style="text-align: center;">-1.8</td>
<td style="text-align: center;">19.9</td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;">51.6</td>
<td style="text-align: center;">37.0</td>
<td style="text-align: center;">72.1</td>
</tr>
<tr>
<td style="text-align: left;">granite-embedding-278m-multi.</td>
<td style="text-align: center;">530</td>
<td style="text-align: center;">278M</td>
<td style="text-align: center;">45</td>
<td style="text-align: center;">53.7</td>
<td style="text-align: center;">47.2</td>
<td style="text-align: center;">58.5</td>
<td style="text-align: center;">54.1</td>
<td style="text-align: center;">41.4</td>
<td style="text-align: center;">-1.8</td>
<td style="text-align: center;">17.7</td>
<td style="text-align: center;">75.7</td>
<td style="text-align: center;">59.9</td>
<td style="text-align: center;">52.2</td>
<td style="text-align: center;">67.3</td>
</tr>
</tbody>
</table>

#### MTEB(Multilingual, v2)

We compare EmbeddingGemma to other top-ranked models from the MTEB multilingual benchmark in Table 6. Besides achieving the highest values for the aggregate scores, it leads in nearly all task types. Moreover, EmbeddingGemma offers drastic improvements in each of the task types it excels at, even going so far as to compete with larger models. For example, it outperforms Qwen3 Embedding 0.6B, the top-ranked model with fewer than 1B parameters, in instruction retrieval, multilabel classification, pair classification, and reranking (Table 5).

<table>
<caption>Table 7: Performance of top leaderboard models under 500M parameters on MTEB(Eng, v2).<br />
Rank is computed using Borda count against all models, regardless of parameter count.</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">Memory<br />
(MB)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Task)</strong></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Type)</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Pair.<br />
Class.</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Model Name</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Parameters</td>
<td style="text-align: center;"><strong>Rank</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Class.</span></td>
<td style="text-align: center;"><span>Clus.</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Rerank.</span></td>
<td style="text-align: center;"><span>Retrieval</span></td>
<td style="text-align: center;"><span>STS</span></td>
<td style="text-align: center;"><span>Summar.</span></td>
</tr>
<tr>
<td style="text-align: left;"><span>EmbeddingGemma (768d)</span></td>
<td style="text-align: center;">578</td>
<td style="text-align: center;">308M</td>
<td style="text-align: center;"><span style="color: blue"><strong>16</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>69.7</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>65.1</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>87.6</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>56.6</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>87.3</strong></span></td>
<td style="text-align: center;">47.4</td>
<td style="text-align: center;">55.7</td>
<td style="text-align: center;">83.6</td>
<td style="text-align: center;"><span style="color: blue"><strong>37.6</strong></span></td>
</tr>
<tr>
<td style="text-align: left;">(512d)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">69.2</td>
<td style="text-align: center;">64.6</td>
<td style="text-align: center;">87.4</td>
<td style="text-align: center;">56.5</td>
<td style="text-align: center;">87.2</td>
<td style="text-align: center;">47.2</td>
<td style="text-align: center;">54.0</td>
<td style="text-align: center;">83.6</td>
<td style="text-align: center;">36.2</td>
</tr>
<tr>
<td style="text-align: left;">(256d)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">68.4</td>
<td style="text-align: center;">64.0</td>
<td style="text-align: center;">86.9</td>
<td style="text-align: center;">56.2</td>
<td style="text-align: center;">86.9</td>
<td style="text-align: center;">47.0</td>
<td style="text-align: center;">51.4</td>
<td style="text-align: center;">83.8</td>
<td style="text-align: center;">35.9</td>
</tr>
<tr>
<td style="text-align: left;">(128d)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">62.7</td>
<td style="text-align: center;">85.9</td>
<td style="text-align: center;">55.9</td>
<td style="text-align: center;">86.7</td>
<td style="text-align: center;">46.9</td>
<td style="text-align: center;">46.0</td>
<td style="text-align: center;">83.3</td>
<td style="text-align: center;">34.1</td>
</tr>
<tr>
<td style="text-align: left;">GIST-large-Embedding-v0</td>
<td style="text-align: center;">1278</td>
<td style="text-align: center;">335M</td>
<td style="text-align: center;">23</td>
<td style="text-align: center;">66.3</td>
<td style="text-align: center;">62.0</td>
<td style="text-align: center;">78.9</td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">86.7</td>
<td style="text-align: center;"><strong>48.8</strong></td>
<td style="text-align: center;">54.5</td>
<td style="text-align: center;"><strong>84.4</strong></td>
<td style="text-align: center;">31.5</td>
</tr>
<tr>
<td style="text-align: left;">mxbai-embed-large-v1</td>
<td style="text-align: center;">639</td>
<td style="text-align: center;">335M</td>
<td style="text-align: center;">27</td>
<td style="text-align: center;">66.3</td>
<td style="text-align: center;">62.0</td>
<td style="text-align: center;">79.1</td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;">87.2</td>
<td style="text-align: center;">48.1</td>
<td style="text-align: center;">55.4</td>
<td style="text-align: center;"><strong>84.4</strong></td>
<td style="text-align: center;">32.6</td>
</tr>
<tr>
<td style="text-align: left;">UAE-Large-V1</td>
<td style="text-align: center;">1278</td>
<td style="text-align: center;">335M</td>
<td style="text-align: center;">28</td>
<td style="text-align: center;">66.4</td>
<td style="text-align: center;">61.8</td>
<td style="text-align: center;">79.1</td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;">87.2</td>
<td style="text-align: center;">48.4</td>
<td style="text-align: center;"><strong>55.9</strong></td>
<td style="text-align: center;"><strong>84.4</strong></td>
<td style="text-align: center;">30.1</td>
</tr>
<tr>
<td style="text-align: left;">GIST-Embedding-v0</td>
<td style="text-align: center;">418</td>
<td style="text-align: center;">109M</td>
<td style="text-align: center;">33</td>
<td style="text-align: center;">65.5</td>
<td style="text-align: center;">61.4</td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;">48.5</td>
<td style="text-align: center;">86.3</td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">83.3</td>
<td style="text-align: center;">32.3</td>
</tr>
<tr>
<td style="text-align: left;">bge-large-en-v1.5</td>
<td style="text-align: center;">1242</td>
<td style="text-align: center;">335M</td>
<td style="text-align: center;">36</td>
<td style="text-align: center;">65.9</td>
<td style="text-align: center;">61.9</td>
<td style="text-align: center;">78.3</td>
<td style="text-align: center;">48.0</td>
<td style="text-align: center;">87.1</td>
<td style="text-align: center;">48.3</td>
<td style="text-align: center;">55.4</td>
<td style="text-align: center;">82.8</td>
<td style="text-align: center;">33.1</td>
</tr>
<tr>
<td style="text-align: left;">GIST-small-Embedding-v0</td>
<td style="text-align: center;">127</td>
<td style="text-align: center;">33M</td>
<td style="text-align: center;">41</td>
<td style="text-align: center;">64.8</td>
<td style="text-align: center;">60.7</td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;">48.0</td>
<td style="text-align: center;">84.8</td>
<td style="text-align: center;">47.3</td>
<td style="text-align: center;">52.0</td>
<td style="text-align: center;">82.8</td>
<td style="text-align: center;">31.8</td>
</tr>
<tr>
<td style="text-align: left;">NoInstruct-small-Embed.-v0</td>
<td style="text-align: center;">127</td>
<td style="text-align: center;">33M</td>
<td style="text-align: center;">42</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;">85.1</td>
<td style="text-align: center;">47.0</td>
<td style="text-align: center;">53.7</td>
<td style="text-align: center;">82.8</td>
<td style="text-align: center;">31.3</td>
</tr>
<tr>
<td style="text-align: left;">gte-large</td>
<td style="text-align: center;">639</td>
<td style="text-align: center;">335M</td>
<td style="text-align: center;">43</td>
<td style="text-align: center;">64.8</td>
<td style="text-align: center;">60.9</td>
<td style="text-align: center;">75.5</td>
<td style="text-align: center;">48.2</td>
<td style="text-align: center;">85.1</td>
<td style="text-align: center;">47.8</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;">83.3</td>
<td style="text-align: center;">32.9</td>
</tr>
<tr>
<td style="text-align: left;">bge-base-en-v1.5</td>
<td style="text-align: center;">390</td>
<td style="text-align: center;">109M</td>
<td style="text-align: center;">44</td>
<td style="text-align: center;">65.1</td>
<td style="text-align: center;">60.8</td>
<td style="text-align: center;">77.7</td>
<td style="text-align: center;">47.4</td>
<td style="text-align: center;">86.6</td>
<td style="text-align: center;">46.7</td>
<td style="text-align: center;">54.8</td>
<td style="text-align: center;">82.1</td>
<td style="text-align: center;">30.2</td>
</tr>
<tr>
<td style="text-align: left;">mini-gte</td>
<td style="text-align: center;">253</td>
<td style="text-align: center;">66M</td>
<td style="text-align: center;">46</td>
<td style="text-align: center;">65.1</td>
<td style="text-align: center;">60.7</td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;">84.8</td>
<td style="text-align: center;">46.9</td>
<td style="text-align: center;">53.2</td>
<td style="text-align: center;">81.6</td>
<td style="text-align: center;">30.3</td>
</tr>
<tr>
<td style="text-align: left;">SearchMap_Preview</td>
<td style="text-align: center;">1660</td>
<td style="text-align: center;">435M</td>
<td style="text-align: center;">47</td>
<td style="text-align: center;">64.1</td>
<td style="text-align: center;">60.5</td>
<td style="text-align: center;">75.0</td>
<td style="text-align: center;">48.5</td>
<td style="text-align: center;">84.9</td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;">52.2</td>
<td style="text-align: center;">81.6</td>
<td style="text-align: center;">33.2</td>
</tr>
</tbody>
</table>

#### MTEB(Eng, v2)

Compared to the models in Table 7, EmbeddingGemma again achieves the highest overall scores and exceptional improvements in classification (+8.5), clustering (+7.8), and summarization (+4.4) compared to all other models. In fact, EmbeddingGemma also tops the sub-1B-parameter leaderboard in these task types (again excluding models with possible data leakage due to training with over 25% of the MTEB data).

<table>
<caption>Table 8: Performance of top leaderboard models under 500M parameters on MTEB(Code, v1).<br />
Rank is computed using Borda count against all models, regardless of parameter count.</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">Memory<br />
(MB)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>All</strong></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>-COIR</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Model Name</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Parameters</td>
<td style="text-align: center;"><strong>Rank</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>AppsR.</span></td>
<td style="text-align: center;"><span>COIR</span></td>
<td style="text-align: center;"><span>CESR</span></td>
<td style="text-align: center;"><span>CFMT</span></td>
<td style="text-align: center;"><span>CSMT</span></td>
<td style="text-align: center;"><span>CSNCCR</span></td>
<td style="text-align: center;"><span>CSNR</span></td>
<td style="text-align: center;"><span>CTOC</span></td>
<td style="text-align: center;"><span>CTODL</span></td>
<td style="text-align: center;"><span>CQA</span></td>
<td style="text-align: center;"><span>SOQA</span></td>
<td style="text-align: center;"><span>ST2SQL</span></td>
</tr>
<tr>
<td style="text-align: left;"><span>EmbeddingGemma (768d)</span></td>
<td style="text-align: center;">578</td>
<td style="text-align: center;">308M</td>
<td style="text-align: center;"><span style="color: blue"><strong>7</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>68.8</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>68.1</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>84.4</strong></span></td>
<td style="text-align: center;">75.5</td>
<td style="text-align: center;"><span style="color: blue"><strong>62.1</strong></span></td>
<td style="text-align: center;">51.4</td>
<td style="text-align: center;">80.3</td>
<td style="text-align: center;">73.7</td>
<td style="text-align: center;"><span style="color: blue"><strong>90.1</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>85.5</strong></span></td>
<td style="text-align: center;">33.5</td>
<td style="text-align: center;"><span style="color: blue"><strong>43.6</strong></span></td>
<td style="text-align: center;">86.5</td>
<td style="text-align: center;">58.4</td>
</tr>
<tr>
<td style="text-align: left;">(512d)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">68.5</td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;">84.3</td>
<td style="text-align: center;">74.6</td>
<td style="text-align: center;">60.9</td>
<td style="text-align: center;">50.9</td>
<td style="text-align: center;">79.8</td>
<td style="text-align: center;">73.1</td>
<td style="text-align: center;">89.7</td>
<td style="text-align: center;">85.2</td>
<td style="text-align: center;">35.0</td>
<td style="text-align: center;">44.1</td>
<td style="text-align: center;">86.0</td>
<td style="text-align: center;">58.0</td>
</tr>
<tr>
<td style="text-align: left;">(256d)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">66.3</td>
<td style="text-align: center;">82.4</td>
<td style="text-align: center;">71.8</td>
<td style="text-align: center;">56.8</td>
<td style="text-align: center;">49.1</td>
<td style="text-align: center;">78.4</td>
<td style="text-align: center;">71.0</td>
<td style="text-align: center;">88.5</td>
<td style="text-align: center;">81.9</td>
<td style="text-align: center;">36.5</td>
<td style="text-align: center;">42.8</td>
<td style="text-align: center;">84.0</td>
<td style="text-align: center;">57.7</td>
</tr>
<tr>
<td style="text-align: left;">(128d)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">63.0</td>
<td style="text-align: center;">62.7</td>
<td style="text-align: center;">79.5</td>
<td style="text-align: center;">65.9</td>
<td style="text-align: center;">50.2</td>
<td style="text-align: center;">46.1</td>
<td style="text-align: center;">76.5</td>
<td style="text-align: center;">65.7</td>
<td style="text-align: center;">86.0</td>
<td style="text-align: center;">76.0</td>
<td style="text-align: center;">36.4</td>
<td style="text-align: center;">38.5</td>
<td style="text-align: center;">79.7</td>
<td style="text-align: center;">55.0</td>
</tr>
<tr>
<td style="text-align: left;">KaLM mini-v1</td>
<td style="text-align: center;">1885</td>
<td style="text-align: center;">494M</td>
<td style="text-align: center;">13</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">63.2</td>
<td style="text-align: center;">46.8</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">84.0</td>
<td style="text-align: center;">59.5</td>
<td style="text-align: center;">88.0</td>
<td style="text-align: center;">79.9</td>
<td style="text-align: center;">34.0</td>
<td style="text-align: center;">33.6</td>
<td style="text-align: center;">92.4</td>
<td style="text-align: center;">64.6</td>
</tr>
<tr>
<td style="text-align: left;">KaLM mini-instruct-v1</td>
<td style="text-align: center;">1885</td>
<td style="text-align: center;">494M</td>
<td style="text-align: center;">15</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">63.4</td>
<td style="text-align: center;">46.9</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">54.6</td>
<td style="text-align: center;">62.6</td>
<td style="text-align: center;">81.2</td>
<td style="text-align: center;">59.6</td>
<td style="text-align: center;">87.0</td>
<td style="text-align: center;">83.3</td>
<td style="text-align: center;"><strong>36.4</strong></td>
<td style="text-align: center;">29.6</td>
<td style="text-align: center;"><strong>92.8</strong></td>
<td style="text-align: center;">63.4</td>
</tr>
<tr>
<td style="text-align: left;">gte-modernbert-base</td>
<td style="text-align: center;">284</td>
<td style="text-align: center;">149M</td>
<td style="text-align: center;">16</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">56.4</td>
<td style="text-align: center;">83.1</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>85.8</strong></td>
<td style="text-align: center;"><strong>85.5</strong></td>
<td style="text-align: center;"><strong>93.4</strong></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">73.0</td>
<td style="text-align: center;">36.1</td>
<td style="text-align: center;">42.2</td>
<td style="text-align: center;">90.9</td>
<td style="text-align: center;"><strong>64.7</strong></td>
</tr>
<tr>
<td style="text-align: left;">granite-embedding-125m-eng.</td>
<td style="text-align: center;">238</td>
<td style="text-align: center;">125M</td>
<td style="text-align: center;">30</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;">53.1</td>
<td style="text-align: center;">11.8</td>
<td style="text-align: center;">55.1</td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;">42.1</td>
<td style="text-align: center;">75.3</td>
<td style="text-align: center;">47.6</td>
<td style="text-align: center;">76.9</td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">29.6</td>
<td style="text-align: center;">36.6</td>
<td style="text-align: center;">89.8</td>
<td style="text-align: center;">48.7</td>
</tr>
<tr>
<td style="text-align: left;">gte-multilingual-base</td>
<td style="text-align: center;">582</td>
<td style="text-align: center;">305M</td>
<td style="text-align: center;">32</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">55.3</td>
<td style="text-align: center;">12.0</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">51.4</td>
<td style="text-align: center;">52.2</td>
<td style="text-align: center;">77.3</td>
<td style="text-align: center;">53.8</td>
<td style="text-align: center;">89.4</td>
<td style="text-align: center;">67.7</td>
<td style="text-align: center;">35.6</td>
<td style="text-align: center;">34.0</td>
<td style="text-align: center;">87.1</td>
<td style="text-align: center;">48.0</td>
</tr>
<tr>
<td style="text-align: left;">b1ade-embed</td>
<td style="text-align: center;">1278</td>
<td style="text-align: center;">335M</td>
<td style="text-align: center;">36</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">51.2</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;"><strong>79.8</strong></td>
<td style="text-align: center;">55.8</td>
<td style="text-align: center;">37.8</td>
<td style="text-align: center;">72.5</td>
<td style="text-align: center;">51.8</td>
<td style="text-align: center;">86.7</td>
<td style="text-align: center;">57.0</td>
<td style="text-align: center;">22.3</td>
<td style="text-align: center;">35.3</td>
<td style="text-align: center;">83.5</td>
<td style="text-align: center;">54.0</td>
</tr>
<tr>
<td style="text-align: left;">snowflake-arctic-embed-m-v2.0</td>
<td style="text-align: center;">1165</td>
<td style="text-align: center;">305M</td>
<td style="text-align: center;">37</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">55.4</td>
<td style="text-align: center;">10.8</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">59.3</td>
<td style="text-align: center;">45.3</td>
<td style="text-align: center;">77.6</td>
<td style="text-align: center;">52.8</td>
<td style="text-align: center;">80.3</td>
<td style="text-align: center;">75.0</td>
<td style="text-align: center;">28.2</td>
<td style="text-align: center;">36.8</td>
<td style="text-align: center;">90.7</td>
<td style="text-align: center;">52.9</td>
</tr>
<tr>
<td style="text-align: left;">e5-large-v2</td>
<td style="text-align: center;">1278</td>
<td style="text-align: center;">335M</td>
<td style="text-align: center;">38</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">55.3</td>
<td style="text-align: center;">14.2</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">57.3</td>
<td style="text-align: center;">47.8</td>
<td style="text-align: center;">76.2</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">83.2</td>
<td style="text-align: center;">65.1</td>
<td style="text-align: center;">32.4</td>
<td style="text-align: center;">32.1</td>
<td style="text-align: center;">89.9</td>
<td style="text-align: center;">49.7</td>
</tr>
<tr>
<td style="text-align: left;">granite-embedding-eng.-r2</td>
<td style="text-align: center;">284</td>
<td style="text-align: center;">149M</td>
<td style="text-align: center;">40</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">14.0</td>
<td style="text-align: center;">64.7</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;">47.7</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">77.1</td>
<td style="text-align: center;">35.0</td>
<td style="text-align: center;">37.0</td>
<td style="text-align: center;">91.8</td>
<td style="text-align: center;">49.6</td>
</tr>
<tr>
<td style="text-align: left;">granite-embedding-small-eng.-r2</td>
<td style="text-align: center;">91</td>
<td style="text-align: center;">47M</td>
<td style="text-align: center;">45</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">13.5</td>
<td style="text-align: center;">60.5</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">52.2</td>
<td style="text-align: center;">76.9</td>
<td style="text-align: center;">48.4</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">77.6</td>
<td style="text-align: center;">33.6</td>
<td style="text-align: center;">35.6</td>
<td style="text-align: center;">90.0</td>
<td style="text-align: center;">46.3</td>
</tr>
<tr>
<td style="text-align: left;">snowflake-arctic-embed-m-long</td>
<td style="text-align: center;">522</td>
<td style="text-align: center;">137M</td>
<td style="text-align: center;">46</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">53.1</td>
<td style="text-align: center;">7.4</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">56.4</td>
<td style="text-align: center;">51.0</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">47.1</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">67.2</td>
<td style="text-align: center;">30.6</td>
<td style="text-align: center;">35.2</td>
<td style="text-align: center;">89.8</td>
<td style="text-align: center;">49.5</td>
</tr>
</tbody>
</table>

#### MTEB(Code)

In Table 8, we compare results for the individual tasks present in the MTEB(Code) benchmark. Note that only a few models (including EmbeddingGemma) have been submitted to the MTEB(Code) leaderboard with evaluation metrics for all tasks. Specifically, most top models are missing COIRCodeSearchNetRetrieval (COIR); for this reason, we additionally report the mean score over the eleven remaining tasks, **Mean -COIR**. EmbeddingGemma achieves the best performance in this metric in addition to all other aggregate metrics. Observe that, compared to the second-best model, EmbeddingGemma provides dramatic performance increases in AppsRetrieval (+37.6) and CosQA (+10.0), both of which require retrieving relevant code given natural language queries—–code contest problems and web queries, respectively. This highlights EmbeddingGemma’s ability to create representations which not only work across languages, but also across domains.

|  | Parameters | Average | as | bho | brx | gbm | gom | gu | hi | hne | kn | mai | ml | mni | mr | mwr | or | pa | ps | sa | ta | ur |  |
|:---|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| EmbeddingGemma | 308M | <span style="color: blue">**47.7**</span> | <span style="color: blue">**48.4**</span> | <span style="color: blue">**56.2**</span> | <span style="color: blue">**12.1**</span> | <span style="color: blue">**55.7**</span> | <span style="color: blue">**44.7**</span> | <span style="color: blue">**53.0**</span> | <span style="color: blue">**63.2**</span> | <span style="color: blue">**59.0**</span> | <span style="color: blue">**54.0**</span> | <span style="color: blue">**60.7**</span> | <span style="color: blue">**55.5**</span> | <span style="color: blue">**22.2**</span> | <span style="color: blue">**58.3**</span> | <span style="color: blue">**54.8**</span> | 21.2 | 45.5 | <span style="color: blue">**35.2**</span> | <span style="color: blue">**55.8**</span> | <span style="color: blue">**50.3**</span> | <span style="color: blue">**48.6**</span> |  |
| Gecko Embedding$^\dagger$ | 278M | 7.6 | 3.2 | 10.7 | 1.0 | 12.9 | 3.7 | 2.9 | 20.4 | 11.8 | 6.9 | 13.5 | 10.4 | 1.5 | 10.3 | 12.9 | 1.5 | 1.1 | 2.5 | 8.1 | 8.5 | 8.5 |  |
| gte-multilingual-base | 305M | 19.0 | 17.6 | 22.4 | 2.7 | 22.7 | 14.0 | 24.0 | 30.2 | 23.6 | 18.7 | 26.7 | 22.5 | 5.5 | 25.1 | 21.3 | 13.0 | 18.7 | 13.2 | 17.2 | 22.1 | 19.7 |  |
| multiling.-e5-large-instr. | 560M | 18.7 | 21.2 | 21.9 | 1.5 | 19.3 | 8.7 | 13.9 | 30.6 | 22.6 | 24.2 | 24.0 | 8.6 | 6.3 | 23.0 | 19.8 | 17.3 | 24.5 | 15.9 | 19.1 | 22.9 | 28.2 |  |
| bge-m3 | 568M | 26.9 | 26.5 | 31.7 | 1.8 | 29.1 | 18.7 | 31.9 | 35.1 | 31.2 | 30.3 | 32.6 | 35.2 | 5.4 | 31.8 | 29.5 | 23.1 | 29.2 | 23.4 | 30.4 | 31.0 | 30.4 |  |
| jina-embeddings-v3 | 572M | 8.5 | 9.8 | 7.9 | 0.1 | 7.0 | 2.8 | 12.9 | 13.8 | 7.9 | 10.1 | 8.7 | 11.5 | 0.9 | 12.2 | 8.6 | 6.7 | 11.2 | 7.0 | 8.8 | 10.7 | 12.0 |  |
| Qwen3-Embedding-0.6B | 595M | 6.6 | 4.6 | 9.6 | 0.3 | 8.8 | 2.1 | 6.7 | 18.1 | 9.6 | 8.0 | 10.9 | 7.0 | 0.1 | 10.2 | 8.1 | 2.0 | 8.0 | 1.0 | 7.0 | 3.7 | 6.8 |  |
| Linq-Embed-Mistral | 7.11B | 24.6 | 23.8 | 38.1 | 8.6 | 37.0 | 21.7 | 11.6 | 44.2 | 39.7 | 21.7 | 38.5 | 10.2 | 14.7 | 31.4 | 36.2 | 10.7 | 8.3 | 13.8 | 37.7 | 14.3 | 29.3 |  |
| gte-Qwen2-7B-instruct | 7.61B | 17.4 | 14.7 | 22.7 | 5.4 | 23.0 | 7.0 | 19.1 | 30.4 | 19.1 | 16.2 | 25.9 | 21.7 | 7.2 | 23.8 | 24.0 | 11.3 | 19.2 | 11.0 | 21.1 | 9.7 | 15.5 |  |
| voyage-3-large | – | 39.2 | 34.3 | 44.8 | 7.9 | 46.6 | 27.1 | 46.7 | 54.3 | 45.3 | 41.5 | 48.3 | 45.3 | 19.2 | 45.5 | 47.9 | **32.3** | **48.4** | 26.8 | 40.0 | 36.0 | 45.6 |  |
| text-embedding-3-large | – | 18.8 | 18.2 | 28.8 | 3.3 | 28.4 | 11.1 | 14.6 | 40.4 | 29.3 | 17.1 | 31.1 | 15.6 | 2.9 | 25.5 | 28.7 | 8.3 | 11.3 | 6.8 | 26.6 | 6.0 | 22.0 |  |

Table 9: Performance of top multilingual models on XTREME-UP (MRR@10). $^\dagger$: For Gecko Embedding \[15\], we evaluate a smaller version of the model discussed in the paper.

#### XTREME-UP

Table 9 shows results on XTREME-UP for EmbeddingGemma and other top multilingual models. The XTREME-UP cross-lingual retrieval task involves mapping queries in 20 underrepresented languages to English passages. EmbeddingGemma’s performance is remarkable, vastly outperforming top models with billions of parameters as well as commercial API models. Moreover, against the selected open models, EmbeddingGemma achieves the strongest performance for each individual language evaluated, being outperformed only by a commercial model in two languages. Note that even models with strong performance in the MTEB multilingual benchmark may struggle in XTREME-UP, such as Qwen3 Embedding 0.6B \[33\] and Jina Embeddings v3 \[23\]. This highlights EmbeddingGemma’s exceptional capability in low-resource languages.

# 5 Future Work

We intend to extend EmbeddingGemma’s capabilities beyond text, into modalities such as image, audio, and video. This includes exploring new recipes to excel simultaneously at various unimodal (e.g. text $\Leftrightarrow$ text), cross-modal (e.g. text $\Leftrightarrow$ image), and multimodal (e.g. text+image $\Leftrightarrow$ image) use cases. Gemma 3 has demonstrated strong multimodal understanding, and previous work has shown promise in adapting multimodal large language models into multimodal embedding models, (Jiang et al., ; Jiang et al., ). However, these models use several billion parameters; we aim to fulfill the need for lightweight, natively multimodal embedding models able to be run on-device.

# 6 Conclusion

EmbeddingGemma is a lightweight yet powerful general-purpose embedding model built upon the Gemma 3 language model family. Our novel training recipe leverages knowledge from larger models through initialization from a rich T5Gemma encoder and distillation from the highly-capable Gemini Embedding model. It also includes spread-out regularization and model merging with multiple optimized mixtures, to ensure that the resulting representations are expressive and generalizable. As a result, EmbeddingGemma sets a new standard for resource-efficient text embeddings.

Our extensive evaluations demonstrate that EmbeddingGemma pushes the state-of-the-art across multilingual, English, and code benchmarks on the Massive Text Embedding Benchmark (MTEB) leaderboard for models under 500M parameters, and its performance is even comparable to models twice its size. This lead persists when using quantization for low-cost inference or truncating embeddings to reduce storage costs.

By delivering state-of-the-art performance in a compact size, EmbeddingGemma addresses the growing demand for models that enable faster, private, and offline-capable applications directly on user devices. We release our checkpoints to the community to accelerate research and development in efficient models.

## References

[1] A. Asai, J. Kasai, J. H. Clark, K. Lee, E. Choi, and H. Hajishirzi. Xor qa: Cross-lingual open-retrieval question answering. In *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pages 547–564, 2021.

[2] P. Belcak, G. Heinrich, S. Diao, Y. Fu, X. Dong, S. Muralidharan, Y. C. Lin, and P. Molchanov. Small language models are the future of agentic ai, 2025. URL <https://arxiv.org/abs/2506.02153>.

[3] G. de Souza P. Moreira, R. Osmulski, M. Xu, R. Ak, B. Schifferer, and E. Oldridge. Nv-retriever: Improving text embedding models with effective hard-negative mining, 2025. URL <https://arxiv.org/abs/2407.15831>.

[4] K. Enevoldsen, I. Chung, I. Kerboua, M. Kardos, A. Mathur, D. Stap, J. Gala, W. Siblini, D. Krzemiński, G. I. Winata, et al. Mmteb: Massive multilingual text embedding benchmark. *arXiv preprint arXiv:2502.13595*, 2025. . URL <https://arxiv.org/abs/2502.13595>.

[5] T. Gao, X. Yao, and D. Chen. Simcse: Simple contrastive learning of sentence embeddings, 2022. URL <https://arxiv.org/abs/2104.08821>.

[6] G. Izacard, M. Caron, L. Hosseini, S. Riedel, P. Bojanowski, A. Joulin, and E. Grave. Towards unsupervised dense information retrieval with contrastive learning. *CoRR*, abs/2112.09118, 2021. URL <https://arxiv.org/abs/2112.09118>.

[7] P. Izmailov, D. Podoprikhin, T. Garipov, D. P. Vetrov, and A. G. Wilson. Averaging weights leads to wider optima and better generalization. *CoRR*, abs/1803.05407, 2018. URL <http://arxiv.org/abs/1803.05407>.

[8] B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, and D. Kalenichenko. Quantization and training of neural networks for efficient integer-arithmetic-only inference. In *2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 2704–2713, 2018. .

[9] T. Jiang, M. Song, Z. Zhang, H. Huang, W. Deng, F. Sun, Q. Zhang, D. Wang, and F. Zhuang. E5-v: Universal embeddings with multimodal large language models, 2024. URL <https://arxiv.org/abs/2407.12580>.

[10] Z. Jiang, R. Meng, X. Yang, S. Yavuz, Y. Zhou, and W. Chen. Vlm2vec: Training vision-language models for massive multimodal embedding tasks, 2025. URL <https://arxiv.org/abs/2410.05160>.

[11] S. Kim, A. S. Rawat, M. Zaheer, S. Jayasumana, V. Sadhanala, W. Jitkrittum, A. K. Menon, R. Fergus, and S. Kumar. Embeddistill: A geometric knowledge distillation for information retrieval, 2023. URL <https://arxiv.org/abs/2301.12005>.

[12] A. Kusupati, G. Bhatt, A. Rege, M. Wallingford, A. Sinha, V. Ramanujan, W. Howard-Snyder, K. Chen, S. Kakade, P. Jain, and A. Farhadi. Matryoshka representation learning. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh, editors, *Advances in Neural Information Processing Systems*, volume 35, pages 30233–30249. Curran Associates, Inc., 2022. URL <https://proceedings.neurips.cc/paper_files/paper/2022/file/c32319f4868da7613d78af9993100e42-Paper-Conference.pdf>.

[13] Z. Lan, L. Niu, F. Meng, J. Zhou, and J. Su. Llave: Large language and vision embedding models with hardness-weighted contrastive learning, 2025. URL <https://arxiv.org/abs/2503.04812>.

[14] C. Lee, R. Roy, M. Xu, J. Raiman, M. Shoeybi, B. Catanzaro, and W. Ping. Nv-embed: Improved techniques for training llms as generalist embedding models, 2025. URL <https://arxiv.org/abs/2405.17428>.

[15] J. Lee, Z. Dai, X. Ren, B. Chen, D. Cer, J. R. Cole, K. Hui, M. Boratko, R. Kapadia, W. Ding, Y. Luan, S. M. K. Duddu, G. H. Abrego, W. Shi, N. Gupta, A. Kusupati, P. Jain, S. R. Jonnalagadda, M.-W. Chang, and I. Naim. Gecko: Versatile text embeddings distilled from large language models. *arXiv preprint arXiv:2403.20327*, 2024.

[16] J. Lee, F. Chen, S. Dua, D. Cer, M. Shanbhogue, I. Naim, G. H. Ábrego, Z. Li, K. Chen, H. S. Vera, X. Ren, S. Zhang, D. Salz, M. Boratko, J. Han, B. Chen, S. Huang, V. Rao, P. Suganthan, F. Han, A. Doumanoglou, N. Gupta, F. Moiseev, C. Yip, A. Jain, S. Baumgartner, S. Shahi, F. P. Gomez, S. Mariserla, M. Choi, P. Shah, S. Goenka, K. Chen, Y. Xia, K. Chen, S. M. K. Duddu, Y. Chen, T. Walker, W. Zhou, R. Ghiya, Z. Gleicher, K. Gill, Z. Dong, M. Seyedhosseini, Y. Sung, R. Hoffmann, and T. Duerig. Gemini embedding: Generalizable embeddings from gemini, 2025. URL <https://arxiv.org/abs/2503.07891>.

[17] N. Muennighoff, N. Tazi, L. Magne, and N. Reimers. Mteb: Massive text embedding benchmark. *arXiv preprint arXiv:2210.07316*, 2022. . URL <https://arxiv.org/abs/2210.07316>.

[18] N. Muennighoff, H. Su, L. Wang, N. Yang, F. Wei, T. Yu, A. Singh, and D. Kiela. Generative representational instruction tuning, 2025. URL <https://arxiv.org/abs/2402.09906>.

[19] A. Neelakantan, T. Xu, R. Puri, A. Radford, J. M. Han, J. Tworek, Q. Yuan, N. Tezak, J. W. Kim, C. Hallacy, J. Heidecke, P. Shyam, B. Power, T. E. Nekoul, G. Sastry, G. Krueger, D. Schnurr, F. P. Such, K. Hsu, M. Thompson, T. Khan, T. Sherbakov, J. Jang, P. Welinder, and L. Weng. Text and code embeddings by contrastive pre-training, 2022. URL <https://arxiv.org/abs/2201.10005>.

[20] J. Ni, C. Qu, J. Lu, Z. Dai, G. H. Ábrego, J. Ma, V. Y. Zhao, Y. Luan, K. B. Hall, M.-W. Chang, and Y. Yang. Large dual encoders are generalizable retrievers, 2021. URL <https://arxiv.org/abs/2112.07899>.

[21] S. Ruder, J. H. Clark, A. Gutkin, M. Kale, M. Ma, M. Nicosia, S. Rijhwani, P. Riley, J.-M. Sarr, X. Wang, et al. Xtreme-up: A user-centric scarce-data benchmark for under-represented languages. In *Findings of the Association for Computational Linguistics: EMNLP 2023*, pages 1856–1884, 2023.

[22] K. Santhanam, O. Khattab, J. Saad-Falcon, C. Potts, and M. Zaharia. Colbertv2: Effective and efficient retrieval via lightweight late interaction, 2022. URL <https://arxiv.org/abs/2112.01488>.

[23] S. Sturua, I. Mohr, M. K. Akram, M. Günther, B. Wang, M. Krimmel, F. Wang, G. Mastrapas, A. Koukounas, N. Wang, and H. Xiao. jina-embeddings-v3: Multilingual embeddings with task lora, 2024. URL <https://arxiv.org/abs/2409.10173>.

[24] H. Su, W. Shi, J. Kasai, Y. Wang, Y. Hu, M. Ostendorf, W. tau Yih, N. A. Smith, L. Zettlemoyer, and T. Yu. One embedder, any task: Instruction-finetuned text embeddings, 2023. URL <https://arxiv.org/abs/2212.09741>.

[25] P. Suganthan, F. Moiseev, L. Yan, J. Wu, J. Ni, J. Han, I. Zitouni, E. Alfonseca, X. Wang, and Z. Dong. Adapting decoder-based language models for diverse encoder downstream tasks, 2025. URL <https://arxiv.org/abs/2503.02656>.

[26] Y. Tay, M. Dehghani, V. Q. Tran, X. Garcia, J. Wei, X. Wang, H. W. Chung, S. Shakeri, D. Bahri, T. Schuster, H. S. Zheng, D. Zhou, N. Houlsby, and D. Metzler. Ul2: Unifying language learning paradigms, 2023. URL <https://arxiv.org/abs/2205.05131>.

[27] G. Team. Gemma 3 technical report, 2025. URL <https://arxiv.org/abs/2503.19786>.

[28] L. Wang, N. Yang, X. Huang, B. Jiao, L. Yang, D. Jiang, R. Majumder, and F. Wei. Text embeddings by weakly-supervised contrastive pre-training, 2024. URL <https://arxiv.org/abs/2212.03533>.

[29] L. Wang, N. Yang, X. Huang, L. Yang, R. Majumder, and F. Wei. Improving text embeddings with large language models, 2024. URL <https://arxiv.org/abs/2401.00368>.

[30] M. Wortsman, G. Ilharco, S. Y. Gadre, R. Roelofs, R. Gontijo-Lopes, A. S. Morcos, H. Namkoong, A. Farhadi, Y. Carmon, S. Kornblith, and L. Schmidt. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time, 2022. URL <https://arxiv.org/abs/2203.05482>.

[31] B. Zhang, F. Moiseev, J. Ainslie, P. Suganthan, M. Ma, S. Bhupatiraju, F. Lebron, O. Firat, A. Joulin, and Z. Dong. Encoder-decoder gemma: Improving the quality-efficiency trade-off via adaptation, 2025. URL <https://arxiv.org/abs/2504.06225>.

[32] X. Zhang, F. X. Yu, S. Kumar, and S. Chang. Learning spread-out local feature descriptors. *CoRR*, abs/1708.06320, 2017. URL <http://arxiv.org/abs/1708.06320>.

[33] Y. Zhang, M. Li, D. Long, X. Zhang, H. Lin, B. Yang, P. Xie, A. Yang, D. Liu, J. Lin, F. Huang, and J. Zhou. Qwen3 embedding: Advancing text embedding and reranking through foundation models, 2025. URL <https://arxiv.org/abs/2506.05176>.

[34] D. Zhu, L. Wang, N. Yang, Y. Song, W. Wu, F. Wei, and S. Li. Longembed: Extending embedding models for long context retrieval, 2024. URL <https://arxiv.org/abs/2404.12096>.

# A Full Results

| Task Name                                  | Performance |
|:-------------------------------------------|:-----------:|
| AILAStatutes                               |    37.37    |
| AfriSentiClassification                    |    44.47    |
| AlloProfClusteringS2S.v2                   |    52.82    |
| AlloprofReranking                          |    79.69    |
| AmazonCounterfactualClassification         |    84.23    |
| ArXivHierarchicalClusteringP2P             |    63.59    |
| ArXivHierarchicalClusteringS2S             |    59.59    |
| ArguAna                                    |    71.54    |
| ArmenianParaphrasePC                       |    92.68    |
| BUCC.v2                                    |    98.75    |
| BelebeleRetrieval                          |    72.38    |
| BibleNLPBitextMining                       |    12.68    |
| BigPatentClustering.v2                     |    41.64    |
| BiorxivClusteringP2P.v2                    |    52.10    |
| BornholmBitextMining                       |    34.63    |
| BrazilianToxicTweetsClassification         |    22.34    |
| BulgarianStoreReviewSentimentClassfication |    71.26    |
| CEDRClassification                         |    52.76    |
| CLSClusteringP2P.v2                        |    41.45    |
| CSFDSKMovieReviewSentimentClassification   |    34.49    |
| CTKFactsNLI                                |    79.34    |
| CataloniaTweetClassification               |    51.23    |
| Core17InstructionRetrieval                 |    6.31     |
| CovidRetrieval                             |    78.93    |
| CyrillicTurkicLangClassification           |    58.63    |
| CzechProductReviewSentimentClassification  |    58.63    |
| DBpediaClassification                      |    94.27    |
| DalajClassification                        |    50.28    |
| DiaBlaBitextMining                         |    83.93    |
| EstonianValenceClassification              |    38.29    |
| FaroeseSTS                                 |    65.30    |
| FilipinoShopeeReviewsClassification        |    40.52    |
| FinParaSTS                                 |    25.22    |
| FinancialPhrasebankClassification          |    86.45    |
| FloresBitextMining                         |    55.35    |
| GermanSTSBenchmark                         |    84.67    |
| GreekLegalCodeClassification               |    29.03    |
| GujaratiNewsClassification                 |    82.78    |
| HALClusteringS2S.v2                        |    29.34    |
| HagridRetrieval                            |    98.92    |
| IN22GenBitextMining                        |    74.40    |
| IndicCrosslingualSTS                       |    43.07    |
| IndicGenBenchFloresBitextMining            |    87.09    |
| IndicLangClassification                    |    46.62    |
| IndonesianIdClickbaitClassification        |    60.87    |
| IsiZuluNewsClassification                  |    26.42    |
| ItaCaseholdClassification                  |    70.36    |
| JSICK                                      |    84.40    |
| KorHateSpeechMLClassification              |    11.58    |
| KorSarcasmClassification                   |    58.10    |
| KurdishSentimentClassification             |    59.97    |
| LEMBPasskeyRetrieval                       |    60.75    |
| LegalBenchCorporateLobbying                |    95.08    |
| MIRACLRetrievalHardNegatives               |    66.20    |
| MLQARetrieval                              |    78.95    |
| MacedonianTweetSentimentClassification     |    45.31    |
| MalteseNewsClassification                  |    33.08    |
| MasakhaNEWSClassification                  |    74.93    |
| MasakhaNEWSClusteringS2S                   |    43.46    |
| MassiveIntentClassification                |    62.70    |
| MedrxivClusteringP2P.v2                    |    44.11    |
| MultiEURLEXMultilabelClassification        |    4.34     |
| MultiHateClassification                    |    61.00    |
| NTREXBitextMining                          |    73.87    |
| NepaliNewsClassification                   |    95.48    |
| News21InstructionRetrieval                 |    11.45    |

Table 10: Full results of EmbeddingGemma on MTEB(Multilingual, v2).

| Task Name                                | Performance |
|:-----------------------------------------|:-----------:|
| NollySentiBitextMining                   |    41.26    |
| NordicLangClassification                 |    65.56    |
| NorwegianCourtsBitextMining              |    90.79    |
| NusaParagraphEmotionClassification       |    44.16    |
| NusaTranslationBitextMining              |    66.05    |
| NusaX-senti                              |    69.80    |
| NusaXBitextMining                        |    67.11    |
| OdiaNewsClassification                   |    57.95    |
| OpusparcusPC                             |    93.35    |
| PAC                                      |    67.87    |
| PawsXPairClassification                  |    57.73    |
| PlscClusteringP2P.v2                     |    72.14    |
| PoemSentimentClassification              |    58.86    |
| PolEmo2.0-OUT                            |    62.77    |
| PpcPC                                    |    90.86    |
| PunjabiNewsClassification                |    82.36    |
| RTE3                                     |    89.67    |
| Robust04InstructionRetrieval             |    -0.94    |
| RomaniBibleClustering                    |    41.88    |
| RuBQReranking                            |    71.26    |
| SCIDOCS                                  |    18.43    |
| SIB200ClusteringS2S                      |    26.53    |
| SICK-R                                   |    81.37    |
| STS12                                    |    79.32    |
| STS13                                    |    86.42    |
| STS14                                    |    83.67    |
| STS15                                    |    89.35    |
| STS17                                    |    84.42    |
| STS22.v2                                 |    71.20    |
| STSB                                     |    81.64    |
| STSBenchmark                             |    88.16    |
| STSES                                    |    82.31    |
| ScalaClassification                      |    50.77    |
| SemRel24STS                              |    65.22    |
| SentimentAnalysisHindi                   |    65.49    |
| SinhalaNewsClassification                |    65.67    |
| SiswatiNewsClassification                |    57.00    |
| SlovakMovieReviewSentimentClassification |    73.27    |
| SpartQA                                  |    10.68    |
| SprintDuplicateQuestions                 |    97.03    |
| StackExchangeClustering.v2               |    90.94    |
| StackOverflowQA                          |    86.47    |
| StatcanDialogueDatasetRetrieval          |    46.27    |
| SwahiliNewsClassification                |    65.95    |
| SwednClusteringP2P                       |    40.04    |
| SwissJudgementClassification             |    57.74    |
| T2Reranking                              |    67.54    |
| TERRa                                    |    65.15    |
| TRECCOVID                                |    80.35    |
| Tatoeba                                  |    51.35    |
| TempReasonL1                             |    1.00     |
| ToxicConversationsClassification         |    82.93    |
| TswanaNewsClassification                 |    31.15    |
| TweetTopicSingleClassification           |    73.02    |
| TwitterHjerneRetrieval                   |    72.04    |
| TwitterURLCorpus                         |    86.90    |
| VoyageMMarcoReranking                    |    60.99    |
| WebLINXCandidatesReranking               |    10.16    |
| WikiCitiesClustering                     |    92.02    |
| WikiClusteringP2P.v2                     |    27.03    |
| WikipediaRerankingMultilingual           |    89.88    |
| WikipediaRetrievalMultilingual           |    90.00    |
| WinoGrande                               |    59.40    |
| XNLI                                     |    81.73    |
| indonli                                  |    60.95    |

Table 10: Full results of EmbeddingGemma on MTEB(Multilingual, v2).

| Task Name                              | Performance |
|:---------------------------------------|:-----------:|
| AmazonCounterfactualClassification     |    90.07    |
| ArXivHierarchicalClusteringP2P         |    63.59    |
| ArXivHierarchicalClusteringS2S         |    59.59    |
| ArguAna                                |    71.54    |
| AskUbuntuDupQuestions                  |    62.95    |
| BIOSSES                                |    86.38    |
| Banking77Classification                |    91.45    |
| BiorxivClusteringP2P.v2                |    52.10    |
| CQADupstackGamingRetrieval             |    59.52    |
| CQADupstackUnixRetrieval               |    41.52    |
| ClimateFEVERHardNegatives              |    26.71    |
| FEVERHardNegatives                     |    80.75    |
| FiQA2018                               |    47.74    |
| HotpotQAHardNegatives                  |    71.48    |
| ImdbClassification                     |    92.92    |
| MTOPDomainClassification               |    99.11    |
| MassiveIntentClassification            |    85.79    |
| MassiveScenarioClassification          |    91.54    |
| MedrxivClusteringP2P.v2                |    44.11    |
| MedrxivClusteringS2S.v2                |    41.93    |
| MindSmallReranking                     |    31.90    |
| SCIDOCS                                |    18.43    |
| SICK-R                                 |    81.37    |
| STS12                                  |    79.32    |
| STS13                                  |    86.42    |
| STS14                                  |    83.67    |
| STS15                                  |    89.35    |
| STS17                                  |    90.31    |
| STS22.v2                               |    67.52    |
| STSBenchmark                           |    88.16    |
| SprintDuplicateQuestions               |    97.03    |
| StackExchangeClustering.v2             |    90.94    |
| StackExchangeClusteringP2P.v2          |    48.90    |
| SummEvalSummarization.v2               |    37.64    |
| TRECCOVID                              |    80.35    |
| Touche2020Retrieval.v3                 |    58.90    |
| ToxicConversationsClassification       |    82.93    |
| TweetSentimentExtractionClassification |    66.59    |
| TwentyNewsgroupsClustering.v2          |    51.29    |
| TwitterSemEval2015                     |    77.94    |
| TwitterURLCorpus                       |    86.90    |

Table 11: Full results of EmbeddingGemma on MTEB(English, v2) (left) and MTEB(Code) (right). We include the comparison of top 20 embedding models under 500M parameters in MTEB(English, v2), excluding models trained on more than 25% of the MTEB data to mitigate potential over‑fitting.

| Task Name                  | Performance |
|:---------------------------|:-----------:|
| AppsRetrieval              |    84.39    |
| COIRCodeSearchNetRetrieval |    75.54    |
| CodeEditSearchRetrieval    |    62.10    |
| CodeFeedbackMT             |    51.42    |
| CodeFeedbackST             |    80.26    |
| CodeSearchNetCCRetrieval   |    73.71    |
| CodeSearchNetRetrieval     |    90.15    |
| CodeTransOceanContest      |    85.51    |
| CodeTransOceanDL           |    33.52    |
| CosQA                      |    43.60    |
| StackOverflowQA            |    86.46    |
| SyntheticText2SQL          |    58.42    |

Table 11: Full results of EmbeddingGemma on MTEB(English, v2) (left) and MTEB(Code) (right). We include the comparison of top 20 embedding models under 500M parameters in MTEB(English, v2), excluding models trained on more than 25% of the MTEB data to mitigate potential over‑fitting.

![image](images/ceecf43d69664a488091578d7b4b856405d7e9115301983fb3afbb5b5ba78bf2.webp)

|              |          | Performance |       |
|:-------------|---------:|:-----------:|:-----:|
| 3-4 Language | R@5000kt |  R@2000kt   |       |
| Arabic       |     (ar) |    83.50    | 75.08 |
| Bengali      |     (bn) |    91.45    | 85.86 |
| Finnish      |     (fi) |    78.34    | 71.97 |
| Japanese     |     (ja) |    81.33    | 72.61 |
| Korean       |     (ko) |    83.86    | 78.25 |
| Russian      |     (ru) |    82.70    | 78.90 |
| Telugu       |     (te) |    87.82    | 83.19 |

Table 12: Full results of EmbeddingGemma on XOR-Retrieve (left) and XTREME-UP (right).

|               |          |             |
|:--------------|---------:|:-----------:|
|               |          | Performance |
| Language      | (MRR@10) |             |
| Assamese      |     (as) |    48.44    |
| Bhojpuri      |    (bho) |    56.21    |
| Boro          |    (brx) |    12.14    |
| Garhwali      |    (gbm) |    55.71    |
| Konkani       |    (gom) |    44.65    |
| Gujrati       |     (gu) |    52.95    |
| Hindi         |     (hi) |    63.19    |
| Chhattisgarhi |    (hne) |    58.96    |
| Kannada       |     (kn) |    54.04    |
| Maithili      |    (mai) |    60.74    |
| Malayalam     |   \(ml\) |    55.46    |
| Manipuri      |    (mni) |    22.16    |
| Marathi       |     (mr) |    58.27    |
| Marwari       |    (mwr) |    54.81    |
| Odia          |     (or) |    21.21    |
| Punjabi       |     (pa) |    45.50    |
| Pashto        |     (ps) |    35.21    |
| Sanskrit      |     (sa) |    55.81    |
| Tamil         |     (ta) |    50.34    |
| Urdu          |     (ur) |    48.61    |

Table 12: Full results of EmbeddingGemma on XOR-Retrieve (left) and XTREME-UP (right).

# B Contributions and Acknowledgments

**Core Contributors** ($^*$: equal contributions)\
Henrique Schechter Vera$^*$\
Sahil Dua$^*$\
Daniel Salz\
Ryan Mullins\
Sindhu Raghuram Panyam\
Sara Smoot\
Iftekhar Naim\
Joe Zou\
Feiyang Chen\
Daniel Cer\
**Contributors**\
Alice Lisak\
Min Choi\
Lucas Gonzalez\
Omar Sanseviero\
Glenn Cameron\
Ian Ballantyne\
Kat Black\
Kaifeng Chen\
Weiyi Wang\
Zhe Li\
Gus Martins\
Jinhyuk Lee\
Mark Sherwood\
Juyeong Ji\
Renjie Wu\
Jingxiao Zheng\
Jyotinder Singh\
Abheesht Sharma\
Divyashree Sreepathihalli\
**Gemini Embedding** *(alphabetical order)*\
Aashi Jain\
Adham Elarabawy\
AJ Co\
Andreas Doumanoglou\
Babak Samari\
Ben Hora\
Brian Potetz\
Dahun Kim\
Enrique Alfonseca\
Fedor Moiseev\
Feng Han\
Frank Palma Gomez\
Gustavo Hernández Ábrego\
Hesen Zhang\
Hui Hui\
Jay Han\
Karan Gill\
Ke Chen\
Koert Chen\
Madhuri Shanbhogue\
Michael Boratko\
Sai Meher Karthik Duddu\
Sandeep Mariserla\
Setareh Ariafar\
Shanfeng Zhang\
Shijie Zhang\
Simon Baumgartner\
Sonam Goenka\
Steve Qiu\
Tanmaya Dabral\
Trevor Walker\
Vikram Rao\
Waleed Khawaja\
Wenlei Zhou\
Xiaoqi Ren\
Ye Xia\
Yichang Chen\
Yi-Ting Chen\
Zhe Dong\
Zhongli Ding\
**Gemma** *(alphabetical order)*\
Francesco Visin\
Jiageng Zhang\
Kathleen Kenealy\
Michelle Casbon\
Ravin Kumar\
Thomas Mesnard\
**T5Gemma** *(alphabetical order)*\
Biao Zhang\
Gaël Liu\
Paul Suganthan\
**Leadership**\
Zach Gleicher\
Cormac Brick\
Olivier Lacombe\
Adam Roberts\
Qin Yin\
Yunhsuan Sung\
Raphael Hoffmann\
Tris Warkentin\
Armand Joulin\
Tom Duerig\
Mojtaba Seyedhosseini

**Acknowledgement**\
Daniel Estrada Alva, Krzysztof Czuba, Howard Zhou, Tomáš Ižo, Tom Aarsen, Aditya Kusupati, Samer Hassan, Aishwarya Nagarajan, Imed Zitouni

[^1]: Our model is available at <https://ai.google.dev/gemma/docs/embeddinggemma>.

[^2]: <https://huggingface.co/spaces/mteb/leaderboard>; September 23rd, 2025.

[^3]: <https://ai.google.dev/gemma/docs/embeddinggemma/model_card#prompt-instructions>
