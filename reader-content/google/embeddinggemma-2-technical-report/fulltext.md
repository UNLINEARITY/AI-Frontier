---
id: google:embeddinggemma-2-technical-report
title: EmbeddingGemma 2: Unified and Efficient Multimodal Representations
source_url: https://arxiv.org/abs/2610.37364v2
source_sha256: 4f1e6516b8a5e496b1ea7814e035d920a70c212e5aa8bf9146cd17c55db3cf20
arxiv_id: 2610.37364
arxiv_version: v2
arxiv_eprint_sha256: 2a414a89f99f8357f265fde7114a4c0cca724d028cc4932732b255c50fbe1edc
arxiv_main_tex: main.tex
---
# EmbeddingGemma 2: Unified and Efficient Multimodal Representations

Henrique Schechter Vera, Sahil Dua, Jovan Andonov, Sara Smoot, Sebastian Russo, Ivan Llanos, Max Matveev, Jae Hyeon Yoo, Kat Black, Shih-Cheng Huang, Josiah Aklilu, Maarten Grootendorst, Omar Sanseviero, Chandramouli Amarnath, Ian Ballantyne, Zhe Li, Daniel Salz, Ibrahim Alabdulmohsin, Ilya Philippov, Kristen Quan, Glenn Cameron, Edouard Yvinec, Luciano Martins, Doug Reid, Sindhu Raghuram Panyam, Weiyi Wang, Hengxuan Ying, Madhuri Shanbhogue, Tanmaya Dabral, Shanfeng Zhang, Juyeong Ji, Renjie Wu, Joe Zou, Xu Chen, Yunan Zhang, Yu-Hui Chen, Matthew Soulanille, Vinod Mamillapalli, Yi-Chun Kuo, Wai Hon Law, Matt Kreileder, Alice Zheng, Suril Shah, Mogan Shieh, Pooja Consul, Alberto Montes, Andreas Hess, Andres Sevilla, Babak Samari, Brendan McCloskey, Brian Potetz, Daniel Cer, Dilip Kumar Margam, Feodor Beloborodov, Georgios Kathareios, Gustavo Hernández Ábrego, Hesen Zhang, Ji Ma, Jianan Lu, Jiaxing Wu, Keegan Mosley, Paul Suganthan, Rui Meng, Shen Gao, Shengcao Cao, Wing Lowe, Yi-Ting Chen, Yichang Chen, Zhongli Ding, Kendra Byrne, Cormac Brick, Olivier Lacombe, Qin Yin, Tris Warkentin, Armand Joulin, Tom Duerig, Mojtaba Seyedhosseini

# 1 Introduction

Embedding models map data to fixed-length vector representations, placing semantically similar data near each other in the embedding space. Text embedding models have become a popular choice for tasks like information retrieval, semantic similarity, clustering, and retrieval-augmented generation. However, to work with audio and visual data, these require additional tools like automatic speech recognition (ASR) and image captioners which both add computational cost and fail to capture signals like fine-grained visual details and non-verbal or environmental sounds.

Multimodal embedding models like CLIP \[7\], ALIGN \[2\], and SigLIP \[58\] add a modality tower for vision, and so achieve strong cross-modal quality, but they are unable to natively process mixed-modal input to capture interactions between input modalities. Recent efforts have adapted Multimodal Large Language Models (MLLMs) into embedding models that allow interleaved mixed-modal input and support more complex tasks such as visual question answering and visual grounding \[13, 68, 42, 21\]; subsequent work has built on more capable MLLMs to incorporate video and audio modalities \[17, 46, 31, 12, 48\]. However, as MLLMs have grown in size, so have embedding models adapted from them. These models typically contain several billion parameters, making them prohibitively expensive for applications that are latency-sensitive, high-throughput, or require on-device deployment for privacy or offline access.

In this paper, we introduce EmbeddingGemma 2,[^1] a 744M-parameter general-purpose multimodal embedding model that maps text, images, video, and audio—as well as arbitrary interleaved combinations thereof—into a single unified embedding space (Figure 1). EmbeddingGemma 2 combines a 271M-parameter bidirectional transformer backbone (embedder included) with a 167M-parameter vision encoder and a 305M-parameter audio encoder. The modality encoders independently convert media into sequences of soft token embeddings that enter the shared transformer backbone, which means these parameters are modular: EmbeddingGemma 2 can alternatively be run with 271M parameters as a text-only model, with 439M as a vision-language model, or with 577M as an audio-language model.

![](images/3c5ad6c531a661a607d4412a470a095af72e3b578459a426036e35fd48efcb14.webp)

Figure 1: EmbeddingGemma 2 natively maps text, images, video, audio, and combinations thereof into a unified, semantically-aligned vector space.

The model builds on the architecture and weights from the capable Gemma 4 model family \[20\] and learns from the powerful Gemini Embedding 2 model \[17\]. Our training regime consists of three stages spanning various tasks, modalities, and domains, which results in a broadly capable model, excelling at problems like code search, visual question answering, video moment retrieval, audio classification, and much more. We separate text-only and multimodal training as a form of curriculum learning, and separate distillation from contrastive and regularization objectives in order to effectively learn an embedding space tailored to the model. For extreme resource-constrained settings, the model offers high-quality truncated embeddings and separate checkpoints adapted with quantization-aware training.

We present ablation studies explaining our architectural and training choices. We find that simplifying per-layer embeddings to omit the dedicated lookup table not only reduces cost but improves performance; we present the effects of using different vision token budgets during training and inference, observing it only significantly affects tasks like document retrieval which require fine-grained visual understanding; we demonstrate the importance of co-training the vision encoder; we show the impact of finetuning with contrastive learning rather than distillation; and we confirm the value of native audio understanding over ASR.

![](images/69859b85cbc82b54588b63e36e19fc934d56883f0fcba5d467ba588358a173c0.webp)

Figure 2: EmbeddingGemma 2 establishes a new Pareto frontier across benchmarks covering code, image, video, visual documents, and audio. Methods and detailed results in Section 4. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math>Mean(Task) for MTEB(Code), MAEB, and MMEB-v2; Mean(Type) for MIEB(lite).

Finally, we evaluate the model on seven major, comprehensive benchmark suites spanning text, code, image, video, document, speech, and sound inputs. EmbeddingGemma 2 establishes a new Pareto frontier across benchmarks spanning all modalities (Figure 2). Despite using fewer parameters for text than its predecessor and handling more modalities, it improves on both multilingual text and code benchmarks. On multimodal evals, EmbeddingGemma 2 often matches or exceeds the quality of specialized and multi-billion-parameter models.

# 2 EmbeddingGemma 2

## 2.1 Architecture

#### Backbone

The backbone follows a transformer architecture \[62\] with bidirectional attention. Given a tokenized input sequence $\mathbf{T}$ of length $L$, we map discrete text tokens via an embedder $\mathcal{E}$ into input token embeddings $\mathbf{T}_{\text{in}} = \mathcal{E}(\mathbf{T}) \in \mathbb{R}^{L \times d_M}$, where $d_M$ is the model dimension used for the transformer’s inner representations (note multimodal inputs are incorporated into $\mathbf{T}_{\text{in}}$ as well, described in detail in Section 2.2). We then apply $\mathcal{M}_n$, an $n$-layer transformer with bidirectional attention, to produce a sequence of output token embeddings $\mathbf{T}_{\text{out}} = \mathcal{M}_n(\mathbf{T}_{\text{in}}) \in \mathbb{R}^{L \times d_M}$. Next, we employ mean pooling $\mathcal{P}$ to average the output token embeddings along the sequence axis to generate a single embedding representing all the information in the input, producing $\mathbf{P}_{\text{embed}} = \mathcal{P}(\mathbf{T}_{\text{out}}) \in \mathbb{R}^{d_M}$. Finally, we apply a randomly initialized linear projection $f$ to scale the embedding to the target dimension $d$, followed by $\ell_2$-normalization to produce the final unit-norm embedding, $\mathbf{E} = \frac{f(\mathbf{P}_{\text{embed}})}{\|f(\mathbf{P}_{\text{embed}})\|_2} \in \mathbb{R}^{d}$. In EmbeddingGemma 2, we use $n=24, d_M=512, d=768$.

Notably, the transformer $\mathcal{M}_n$ harnesses per-layer embeddings (PLE), as introduced in Gemma 3n \[19\]. These act as residual inputs which give each layer a path to receive tailored information directly from the input token embeddings. However, instead of additionally utilizing a large, separate token lookup table specifically for PLE, EmbeddingGemma 2 simply adapts the input embeddings $\mathbf{T}_{\text{in}}$ produced by the main embedding table and modality encoders (comparison in Section 3.1). For each layer $l \in [n]$, we project the input token embeddings into a layer-specific representation $\mathbf{P}_l = \text{RMSNorm}(p_l(\mathbf{T}_{\text{in}})) \in \mathbb{R}^{L \times d_P}$ via linear projection $p_l$. We use the layer’s output $\mathbf{H}'_l \in \mathbb{R}^{L \times d_M}$ to compute gate $\mathbf{G}_l = \sigma(g_l(\mathbf{H}'_{l})) \in \mathbb{R}^{L \times d_P}$, where $g_l$ is a linear projection and $\sigma$ is a GELU activation \[16\]. We then modulate the per-layer input and project it back to the model dimension via linear projection $u_l$, producing update $\mathbf{U}_l = \text{RMSNorm}(u_{l}(\mathbf{G}_l \odot \mathbf{P}_l)) \in \mathbb{R}^{L \times d_M}$, to finally yield $\mathbf{H}_l = \mathbf{H}'_l + \mathbf{U}_l$ to be processed by the next layer. In EmbeddingGemma 2, we use $d_P = d_M = 512$.

#### Modality Encoders

As in Gemma 4, the vision encoder is a vision transformer \[67\] with a patch size of 16 and the audio encoder consists of two downsampling convolution layers followed by twelve conformer layers \[10\], based on the Universal Speech Model (USM) architecture \[66\]. The vision and audio encoders produce soft tokens with dimensionalities $d_V = 768$ and $d_A = 1536$, respectively. Using learned linear projections $\phi_{\text{vis}}$ and $\phi_{\text{aud}}$, we map these to the model dimension ${d_M}$. These soft tokens are interleaved with the token embeddings at their corresponding positions to form a combined input token embedding sequence $\mathbf{T}_{\text{in}} \in \mathbb{R}^{L \times d_M}$, which is processed as described above. See Section 2.2 below for more details on how multimodal inputs are handled.

## 2.2 Input

In general, an input $x$ consists of an ordered sequence of $M \ge 1$ modality segments $x = (s_1, s_2, \dots, s_M)$, where each segment $s_m$ belongs to one of four modalities:

1.  **Text** is tokenized into $N_{\text{txt}}$ tokens which are mapped via the embedding table to a sequence of token embeddings: $\mathbf{T}_{\text{txt}} = \mathcal{E}(s_m) \in \mathbb{R}^{N_{\text{txt}} \times d_M}$.

2.  **Images** are each processed by the vision encoder $\mathcal{V}$ and spatially pooled to below a fixed budget of $N_{\text{vis}}$ soft tokens, $\mathbf{T}'_{\text{vis}} = \mathcal{V}(s_m) \in \mathbb{R}^{N_{\text{vis}} \times d_V}$. $N_{\text{vis}}$ defaults to $280$ for images and $140$ for video during training, but is configurable to $70$, $140$, $280$, $560$, or $1120$ at inference time—see how this impacts quality in Section 3.4. These soft tokens are then projected by the vision adapter and wrapped with delimiter tokens: $\mathbf{T}_{\text{vis}} = \texttt{<|SOI|>} \oplus \phi_{\text{vis}}(\mathbf{T}'_{\text{vis}}) \oplus \texttt{<|EOI|>} \in \mathbb{R}^{(N_{\text{vis}}+2) \times d_M}$.

3.  **Audio** is processed in 40ms chunks with Mel filterbank inputs, producing 25 soft tokens per second of audio: $\mathbf{T}'_{\text{aud}} = \mathcal{A}(s_m) \in \mathbb{R}^{N_{\text{aud}} \times d_A}$. These are projected by the audio adapter and wrapped with different delimiter tokens to produce: $\mathbf{T}_{\text{aud}} = \texttt{<|SOA|>} \oplus \phi_{\text{aud}}(\mathbf{T}'_{\text{aud}}) \oplus \texttt{<|EOA|>} \in \mathbb{R}^{(N_{\text{aud}}+2) \times d_M}$.

4.  **Video** clips are typically sampled at 1 frame per second to begin. Then, for longer videos, frames are further sampled to fit a per-video frame budget $N_{\text{frm}}$—this is sometimes via truncation, by selecting the first $N_{\text{frm}}$ frames, and sometimes via uniform sampling, by selecting $N_{\text{frm}}$ evenly spaced frames over the entire video. During our training and evaluations we use $N_{\text{frm}}=32$. Since each frame is processed by the vision encoder as an image, this results in up to $N_{\text{frm}}$ segments, each with at most $N_{\text{vis}}$ soft tokens and two image delimiter tokens.\
    Optionally, frames can be interleaved with audio tokens from the video’s soundtrack, with each frame coming first and then the audio that follows it divided into 1-second segments. Usually, this corresponds to a single 1-second audio segment per frame, but if frames are truncated we might have multiple trailing audio segments, and if frames are uniformly sampled, we might have multiple audio segments between frames. In interleaved video-audio, we include text timestamps in `MM:SS` format both before each frame and before each audio segment, to indicate when the frame is taken and when the audio chunk begins. Thus, video is represented as a combination of the former modalities, yielding an embedding sequence $\mathbf{T}_{\text{vid}}$ composed of interleaved sequences of $\mathbf{T}_{\text{txt}}$, $\mathbf{T}_{\text{vis}}$, and $\mathbf{T}_{\text{aud}}$.

Then, denoting as $\mathbf{T}_{m} \in \{\mathbf{T}_{\text{txt}}, \mathbf{T}_{\text{vis}}, \mathbf{T}_{\text{aud}}, \mathbf{T}_{\text{vid}}\}$ the embedding sequence of segment $s_m$, the final concatenated sequence is $\mathcal{T}(x) = \texttt{<|BOS|>} \oplus \mathbf{T}_{1} \oplus \mathbf{T}_{2} \oplus \dots \oplus \mathbf{T}_{M} \oplus \texttt{<|EOS|>} \in \mathbb{R}^{L \times d_M}$, with a total sequence length $L$ of up to $8192$ during training. This is consumed by the model as $\mathbf{T}_{\text{in}}$ in Section 2.1.

Each training example includes multiple inputs: a query $q_i$, a positive target (or *passage*) $p_i^+$, and (optionally) hard negative targets $\{p_i^-\}$. An example may also include prescribed task prefixes $t_q$ and $t_p$ for queries and targets respectively, describing the nature of the task (see Section A). For instance, for retrieval we use “*task: search result \| query:* {text}” and “*title:* {title \| ‘none’} *\| text:* {text}”. The query and targets are embedded as vectors in $\mathbb{R}^d$: $$\begin{equation}
\mathbf{q}_i = f(\mathcal{P}(\mathcal{M}_n(\mathcal{T}(t_q \oplus q_i)))), \quad \mathbf{p}_i^{\pm} = f(\mathcal{P}(\mathcal{M}_n(\mathcal{T}(t_p \oplus p_i^{\pm})))).
\end{equation}$$

## 2.3 Objective

EmbeddingGemma 2 was trained using multiple losses. Here we introduce the loss functions themselves, and in Section 2.4 we explain how they are introduced during training.

#### Contrastive loss

The first is a noise-contrastive estimation (NCE) loss with in-batch, hard, and same-tower negatives. Given a batch of size $B$, we define the contrastive loss as: $$\begin{equation}
\begin{aligned}
\mathcal{L}_C &= -\frac{1}{B} \sum_{i=1}^{B} \log \frac{Z_i^{\text{P}}}{Z_i^{\text{P}} + Z_i^{\text{HN}} + Z_i^{\text{IB}} + Z_i^{\text{STN}}} \\[4pt]
Z_i^{\text{P}} &= e^{\text{sim}(\mathbf{q}_i, \mathbf{p}_i^+)/\tau} \\
Z_i^{\text{HN}} &= \sum_{\mathbf{p}_i^-} e^{\text{sim}(\mathbf{q}_i, \mathbf{p}_i^-)/\tau} \\
Z_i^{\text{IB}} &= \sum_{j=1}^{B} \mathbb{1}_{\text{TN}}(i, j) \, e^{\text{sim}(\mathbf{q}_i, \mathbf{p}_j^+)/\tau} \\
Z_i^{\text{STN}} &= \sum_{j=1}^{B} \mathbb{1}_{\text{TN}}(i, j) \, \bigl(e^{\text{sim}(\mathbf{q}_i, \mathbf{q}_j)/\tau} + e^{\text{sim}(\mathbf{p}_i^+, \mathbf{p}_j^+)/\tau}\bigr)
\end{aligned}
\end{equation}$$ where $\text{sim}(\mathbf{x}, \mathbf{y}) = \mathbf{x}^\top \mathbf{y} / \|\mathbf{x}\| \|\mathbf{y}\|$ is cosine similarity. Above, $Z_i^{\text{P}}$ corresponds to the positive, $Z_i^{\text{HN}}$ corresponds to the hard negatives, $Z_i^{\text{IB}}$ corresponds to in-batch negatives, and $Z_i^{\text{STN}}$ corresponds to same-tower negatives \[56\]. $\mathbb{1}_{\text{TN}}$ masks out false negatives from duplicates: $$\begin{align}
\mathbb{1}_{\text{TN}}(i, j) &=
\begin{cases}
0 & \text{if } \mathbf{q}_i = \mathbf{q}_j \text{ or } \mathbf{p}_i^+ = \mathbf{p}_j^+, \\
1 & \text{otherwise,}
\end{cases}
\end{align}$$

We forego the hardness weighting mechanism from our previous model as it amplifies noisy or weakly associated positive pairs, especially during early training, and compounds gradient scale imbalances between tasks of different modalities. We add same-tower negatives to prevent queries and targets from clustering into disjoint subspaces.

For listwise ranking data with $P$ ordered positives $(\mathbf{p}_{i,1}^+ \succ \dots \succ \mathbf{p}_{i,P}^+)$ per query, we train both on extracted triplets using $\mathcal{L}_C$ and on the full ranked lists using a listwise loss that extends $\mathcal{L}_C$ based on the Plackett–Luce model, as in \[1\]: $$\begin{equation}
\begin{aligned}
\mathcal{L}_C^{\text{list}} &= -\frac{1}{BP} \sum_{i=1}^{B} \sum_{r=1}^{P} \log \frac{Z_{i,r}^{\text{P}}}{\sum_{k=r}^{P} Z_{i,k}^{\text{P}} + Z_i^{\text{HN}} + Z_i^{\text{IB}}} \\[4pt]
Z_{i,r}^{\text{P}} &= e^{\text{sim}(\mathbf{q}_i, \mathbf{p}_{i,r}^+)/\tau}, \qquad
Z_i^{\text{IB}} = \sum_{j=1}^{B} \mathbb{1}_{\text{TN}}(i, j) \Bigl( \sum_{k=1}^{P} e^{\text{sim}(\mathbf{q}_i, \mathbf{p}_{j,k}^+)/\tau} + \sum_{\mathbf{p}_j^-} e^{\text{sim}(\mathbf{q}_i, \mathbf{p}_j^-)/\tau} \Bigr)
\end{aligned}
\end{equation}$$ Here, we contrast each rank-$r$ positive against all lower-ranked positives ($k > r$) in addition to hard and in-batch negatives, with $\mathbb{1}_{\text{TN}}(i, j)$ adapted to mask out in-batch negatives that duplicate $\mathbf{p}_{i,r}^+$. We also add small squared-hinge penalties on positive and hard-negative similarities to calibrate the absolute score distribution for threshold-based tasks.

#### Spread-out regularizer

The second loss is based on the global orthogonal regularizer (GOR) introduced in \[61\]. The idea is to make the embeddings of a random pair of inputs have similar statistical properties (mean and second moment) as two points independently and uniformly sampled from the unit sphere. Following EmbeddingGemma 1 \[14\], we use only the “second moment” term of the regularizer’s original definition, as we find this also sufficiently pushes the “mean” term towards its target value: $$\begin{align}
\mathcal{L}_S &= \frac{1}{B\,(B-1)} \sum_{1 \le i \ne j \le B} (\mathbf{q}_{i}^\top \mathbf{q}_{j})^2 +\, \frac{1}{B\,(B-1)} \sum_{1 \le i \ne j \le B} (\mathbf{p}_{i}^{+\top} \mathbf{p}_{j}^+)^2 .
\end{align}$$ This loss encourages the model to produce embeddings that are spread out over the embedding space, to fully utilize its expressive power. Embedding spaces have been observed to form narrow cones \[39, 47, 52, 24\], but there are theoretical and empirical benefits to isotropy \[64, 26\], including performance in downstream tasks. Note that pushing random pairs toward orthogonality complements the squared-hinge penalties above to make scores more calibrated and interpretable. Enforcing isotropy also aims to ensure that a) the model is robust to weight and embedding quantization, and b) the embeddings can be retrieved efficiently in vector databases using approximate nearest neighbor (ANN) algorithms.

#### Distillation loss

The final is an embedding matching loss based on \[29\]. In contrast to previous distillation research which has relied only on the teacher’s query-document relevance scores as a signal \[43, 57\], this loss directly aligns EmbeddingGemma 2’s embedding space with that of a teacher model, allowing it to more effectively learn from the larger, more powerful Gemini Embedding 2 model. Unlike \[29\], which applies a projection layer to distill from a model with different dimensionality, we instead make use of Gemini Embedding 2’s support for lower dimensions and simply truncate the teacher embeddings. As in \[14\], we apply embedding matching not only to queries and targets but also to hard negative targets, which intuitively serves to transfer the teacher’s ability to discriminate between queries and their hard negatives, and empirically does improve performance. We weigh these individual losses uniformly, letting $$\begin{align}
\mathcal{L}_D &= \mathcal{L}_D^{\mathbf{q}} + \mathcal{L}_D^{\mathbf{p}^+} + \mathcal{L}_D^{\mathbf{p}^-}, \quad \text{where} \quad \mathcal{L}_D^{\mathbf{u}} = \frac{1}{B} \sum_{i=1}^{B} \bigl\| \mathbf{u}_i - \tilde{\mathbf{u}}_i \bigr\|_2^2 \quad \text{for } \mathbf{u} \in \{\mathbf{q}, \mathbf{p}^+, \mathbf{p}^-\},
\end{align}$$ and $\tilde{\mathbf{u}}_i$ denotes the truncated, $\ell_2$-normalized teacher embedding for input $\mathbf{u}_i$ (with $\mathcal{L}_D^{\mathbf{p}^-}$ averaged over hard negatives when multiple $\mathbf{p}_i^-$ are present).

#### Matryoshka Representation Learning

We adapt the contrastive, spread-out, and distillation losses with Matryoshka Representation Learning (MRL) \[30\], splitting each loss into $k$ separate losses applied to $k$ overlapping sub-dimensions of the embedding. EmbeddingGemma 2 provides $768$-dimensional embeddings, additionally supporting $512$-, $256$-, and $128$-dimensional embeddings via MRL.

## 2.4 Recipe

#### Initialization

EmbeddingGemma 2 builds directly on Gemma 4’s extensive world knowledge and capabilities. The backbone is adapted from a pretrained Gemma 4 decoder-only model, switching the causal attention mask to bidirectional attention to enable fully contextual token representations \[11, 23, 18, 17\]. We omit explicit adaptation stages for bidirectional attention \[14, 34\], which can be costly and have been shown to be unnecessary for learning expressive representations \[14, 32\]. We also remove the PLE-specific token lookup table (detailed in Section 3.1), and add mean pooling \[22, 14\], a linear projection, and $\ell_2$-normalization after the transformer. The vision encoder is initialized with the smaller Gemma 4 vision encoder and further trained in the two multimodal stages, which we show in Section 3 to be critical for quality. The audio encoder is bit-identical to that in the Gemma 4 E2B and E4B models \[20\] and kept frozen during training.

We then train EmbeddingGemma 2 on a mixture of embedding tasks spanning various modalities and task types. In total, the model sees approximately 2.9T tokens, of which $\sim$300B are seen during text pre-finetuning, $\sim$2T during multimodal pre-finetuning, and $\sim$600B during multimodal finetuning.

#### Text Pre-finetuning

We begin with a pre-finetuning stage like the one in \[14\]. This entails a large-scale unsupervised data mixture of query-target pairs from question answering, sentence similarity, code retrieval, and web search tasks using various languages. As before, we opt for a larger batch size both to stabilize the gradient and to provide more (in-batch) negatives for each input example. In this stage we almost exclusively employ distillation loss, with only an additional contrastive loss using a small weight. Here, as with subsequent stages, tasks are sampled at pre-determined, empirically defined rates. We found the inclusion of a text-only stage important for the model’s final text quality. This stage can be seen as a form of curriculum learning, or as an implicit warm-up for the bidirectional attention, similar to \[34\]; it has also been shown to enhance the discriminability of both text and non-text embeddings \[31\].

#### Multimodal Pre-finetuning

We then continue with pre-finetuning, but with a new mixture which also includes inputs with images, audio, video, and documents across unimodal, cross-modal, and mixed-modal tasks, most with additional hard negatives. The text tasks in this stage and the next include those described in the finetuning stage of \[14\], which aim to cover task diversity, language diversity, and coding capability. In this stage, we exclusively employ distillation loss, to inherit the teacher’s ability to map diverse and mixed modalities into a shared semantic space. We continue training with larger batch sizes and larger learning rates, but train for twice as many steps as in text pre-finetuning to cover the expanded multimodal training set.

#### Multimodal Finetuning

In the finetuning stage, we completely replace distillation with contrastive loss. This allows the model to learn a tailored embedding space independent of its teacher, as the teacher’s embedding space is not optimized for the student’s architecture, size, and MRL sub-dimensions. We also add other losses which aim to shape the final embedding space to have desirable properties: spread-out regularizer and MRL losses. As in \[14\], we transition to smaller learning rates and batch sizes, and shift towards higher-quality, task-specific datasets, such as tool retrieval, audio captioning, video ranking, medical imaging, visual product search, cropped-object retrieval, and academic question-answering.

#### Model Merging

Finally, we combine checkpoints from our finetuning run by averaging their weights, to improve our final model’s quality and robustness. Rather than running multiple finetuning jobs, either with different data mixture rates \[14\] or with different hyperparameters \[60\], we merge checkpoints along a single finetuning trajectory \[55\]. Specifically, we compute an unweighted average between the final checkpoint from the finetuning run and a significantly earlier checkpoint from the same run. Like \[72\], which similarly merges pretrained and finetuned checkpoints, we found that this helps mitigate degradation on tasks that overfit during finetuning, while also further improving performance on tasks that already benefited from finetuning.

#### Quantization-Aware Training

|  |  | MTEB(Multilingual, v2) | MTEB(English, v2) | MTEB(Code) | MIEB(lite)$^\ddagger$ | MSEB(Retrieval)$^\ddagger$ |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-4 (lr)5-6 (lr)7-7 (lr)8-9 (lr)10-12 Model | Precision | Mean(Task) | Mean(Type) | Mean(Task) | Mean(Type) | Mean(Task) | Mean(Task) | Mean(Type) | Overall | In-Lang | Cross-Lang |
| EG 2 | bfloat16 | 61.36 | 53.82 | 68.46 | 63.86 | 78.68 | 60.17 | 65.67 | 69.54 | 71.63 | 67.68 |
|  | int4 (Q4_0)$^*$ | 60.96 | 53.47 | 68.48 | 63.91 | 76.85 | 56.59 | 61.95 | 64.99 | 68.56 | 61.80 |
|  | int4 (Q4_C)$^\dagger$ | 60.84 | 53.36 | 68.49 | 63.93 | 76.70 | 56.71 | 62.26 | 63.92 | 67.93 | 60.33 |
| EG 1 | bfloat16 | 61.15 | 54.31 | 69.67 | 65.11 | 68.76 | — | — | — | — | — |
|  | int4 (Q4_0)$^*$ | 60.62 | 53.61 | 69.31 | 64.65 | 67.99 | — | — | — | — | — |

Table 1: Comparison of raw and quantized EmbeddingGemma 2 and EmbeddingGemma 1 checkpoints across benchmarks covering text, vision, and audio: MTEB, MIEB(lite), and MSEB(Retrieval).\
$^*$Per-block int4. $^\dagger$Per-channel int4. $^\ddagger$Different eval harnesses between float and quantized runs.

We additionally provide quantized versions of EmbeddingGemma 2 in different quantization configurations. We provide checkpoints with two types of weight representations for the backbone: int4 per-block (Q4_0) and int4 per-channel (Q4_C). For the modality encoders, we follow the quantization schemes used in Gemma 4: the vision encoder uses 8-bit precision for both weights and activations (W8A8), and the audio encoder uses 8-bit activation precision and {2, 4, 8}-bit weight precision varying by layer cluster.

We apply quantization-aware training \[51\] to both the backbone and vision encoder to minimize quality degradation (the audio encoder is taken directly from Gemma 4). However, instead of applying QAT directly in the finetuning stage as in \[14\], we introduce a separate post-merging tail-patch stage in which we distill (and initialize) our QAT checkpoint from the frozen float checkpoint \[3\]. This allows for a more resource-efficient QAT stage and narrows the gap in quality between the float and quantized checkpoints for some evaluations, notably MTEB(English, v2). Table 1 shows the quality is comparable between our quantized checkpoints and our raw checkpoint (evaluated at half-precision bfloat16 weights). With Q4_C quantization, the peak on-device memory footprint during inference (including runtime compilation overhead) on a Google Pixel 11 Pro is reduced to 191 MB for text-only, 447 MB for text and vision, and 567 MB for the full multimodal model.

# 3 Ablation Studies

We analyze some key design choices to better understand how they contributed to EmbeddingGemma 2’s ability to produce high-quality embeddings across modalities, domains, and task types. Baseline and ablation models use an intermediate recipe and so numbers are not representative of the final model. Unless otherwise stated, the experiments run finetuning on a pre-finetuned model. We evaluate the models on MMEB-v2 as it covers various tasks involving combinations of text, images, documents, and video, excluding only audio.

## 3.1 Per-Layer Embeddings Table

<table>
<caption>Table 2: Results with and without a dedicated Per-Layer Embeddings (PLE) lookup table.</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"><strong>MMEB-v2</strong><br />
<strong>Overall</strong></td>
<td style="text-align: center;">Image<br />
(Hit@1)</td>
<td style="text-align: center;">Video<br />
(Hit@1)</td>
<td style="text-align: center;">VisDoc<br />
(NDCG@5)</td>
</tr>
<tr>
<td style="text-align: left;">PLE Strategy</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Projection-only</td>
<td style="text-align: center;"><span style="color: blue"><strong>55.46</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>54.67</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>47.82</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>62.37</strong></span></td>
</tr>
<tr>
<td style="text-align: left;">With lookup</td>
<td style="text-align: center;">55.07</td>
<td style="text-align: center;">54.57</td>
<td style="text-align: center;">47.13</td>
<td style="text-align: center;">61.76</td>
</tr>
</tbody>
</table>

Gemma 3n and Gemma 4 incorporate Per-Layer Embeddings (PLE) to inject token-level information into intermediate transformer layers. Specifically, they combine a learned projection of the main token embedding with an additional dedicated PLE lookup table. However, a dedicated PLE lookup table provides no direct signals for non-text modalities and consumes additional memory.

We utilize only the projection, as described in detail in Section 2.1; this way, we continue providing per-layer inputs but can omit the lookup table. We compare our approach to PLE with a lookup table in Table 2. Removing the dedicated PLE table not only reduces parameter overhead, but also strengthens performance across all three categories (notably +0.69 on Video and +0.61 on VisDoc), confirming that deriving per-layer inputs solely from the shared $d_M$-dimensional embedding space improves multimodal representation quality. We also found similar improvements in text-only evaluations, where one might expect the lookup table to help the most.

## 3.2 Finetuning Stage

<table>
<caption>Table 3: Results of continued distillation versus adding a finetuning stage with contrastive learning.</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"><strong>MMEB-v2</strong><br />
<strong>Overall</strong></td>
<td style="text-align: center;">Image<br />
(Hit@1)</td>
<td style="text-align: center;">Video<br />
(Hit@1)</td>
<td style="text-align: center;">VisDoc<br />
(NDCG@5)</td>
</tr>
<tr>
<td style="text-align: left;">Training Stage</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Multimodal Pre-finetuning</td>
<td style="text-align: center;">52.27</td>
<td style="text-align: center;">50.10</td>
<td style="text-align: center;">43.26</td>
<td style="text-align: center;">62.26</td>
</tr>
<tr>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>+</mi><annotation encoding="application/x-tex">+</annotation></semantics></math> Extra Pre-finetuning</td>
<td style="text-align: center;">52.28</td>
<td style="text-align: center;">49.74</td>
<td style="text-align: center;">43.86</td>
<td style="text-align: center;"><span style="color: blue"><strong>62.40</strong></span></td>
</tr>
<tr>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>+</mi><annotation encoding="application/x-tex">+</annotation></semantics></math> Finetuning Stage</td>
<td style="text-align: center;"><span style="color: blue"><strong>55.46</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>54.67</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>47.82</strong></span></td>
<td style="text-align: center;">62.37</td>
</tr>
</tbody>
</table>

We investigate whether the gains from our finetuning stage are truly driven by a difference in recipe or merely by extending training. Starting from the multimodal pre-finetuning checkpoint, we compare running the multimodal finetuning stage against continuing distillation for an approximately compute-equivalent duration (the same number of steps, but with larger batch sizes on distillation). Table 3 shows that while distillation plateaus, transitioning to the finetuning recipe with contrastive and spread-out objectives boosts performance significantly for image and video tasks while yielding similar results for visual documents. This demonstrates that the finetuning stage enables the model to move beyond imitating its teacher and learn a better-optimized representation space.

## 3.3 Vision Encoder Training

<table>
<caption>Table 4: Results with trainable and frozen vision encoder.</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"><strong>MMEB-v2</strong><br />
<strong>Overall</strong></td>
<td style="text-align: center;">Image<br />
(Hit@1)</td>
<td style="text-align: center;">Video<br />
(Hit@1)</td>
<td style="text-align: center;">VisDoc<br />
(NDCG@5)</td>
</tr>
<tr>
<td style="text-align: left;">Vision Encoder</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Trainable</td>
<td style="text-align: center;"><span style="color: blue"><strong>52.27</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>50.10</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>43.26</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>62.26</strong></span></td>
</tr>
<tr>
<td style="text-align: left;">Frozen</td>
<td style="text-align: center;">48.18</td>
<td style="text-align: center;">44.35</td>
<td style="text-align: center;">39.24</td>
<td style="text-align: center;">60.59</td>
</tr>
</tbody>
</table>

MLLMs often keep modality encoders frozen throughout training \[50, 33, 49, 20\]. This strategy is also popular in recent multimodal embedding models \[63, 46, 28, 13\]. For MLLMs, ablations investigating whether freezing or unfreezing the vision encoder is better are mixed \[6, 50, 41\]. However, we show in Table 4 that, though the Gemma 4 vision encoder is quite strong by itself, training the vision encoder greatly improves performance of the resulting embeddings on multimodal tasks. Analogous gains are likely possible by further training the audio encoder. Note that both runs here start with a text pre-finetuning checkpoint and run multimodal pre-finetuning, to ensure the vision encoder has not already been updated prior to either experiment.

Some MLLMs manage to additionally keep the backbone frozen \[5\]. \[28\] similarly joins a backbone text embedding model with modality encoders, keeping each of them frozen. This prevents users from having to backfill embedding databases created with the text embedding model; however, it is possible to translate embeddings from one model’s space to another \[40\], even without access to paired data or to the original models \[65\]. Moreover, freezing a text-only backbone empirically seems to limit its ability to understand multimodal inputs, and indeed many of the strongest multimodal embedding models finetune the backbone alongside the modality encoders \[48, 31\].

## 3.4 Vision Token Budgets

<table>
<caption>Table 5: Results with different vision token budgets (max soft tokens per image or video frame) at train and inference time. Evaluation uses a single budget for all tasks. <strong>Top:</strong> Inference-time scaling of a model trained with 280 tokens per image and 140 per video frame. <strong>Bottom:</strong> Train-time scaling with 70 vs. 140 tokens per video frame. The two experiments use different intermediate recipes.</caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;">Vision Token Budget</th>
<th style="text-align: center;"><strong>MMEB-v2</strong><br />
<strong>Overall</strong></th>
<th style="text-align: center;">Image<br />
(Hit@1)</th>
<th style="text-align: center;">Video<br />
(Hit@1)</th>
<th style="text-align: center;">VisDoc<br />
(NDCG@5)</th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-3</span> Experiment</td>
<td style="text-align: center;">Train (Img / Vid)</td>
<td style="text-align: center;">Eval</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span>Inference-Time Scaling</span></td>
<td style="text-align: center;">280 / 140</td>
<td style="text-align: center;">70</td>
<td style="text-align: center;">50.07</td>
<td style="text-align: center;">50.90</td>
<td style="text-align: center;">46.33</td>
<td style="text-align: center;">51.61</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">280 / 140</td>
<td style="text-align: center;">140</td>
<td style="text-align: center;">55.37</td>
<td style="text-align: center;">53.58</td>
<td style="text-align: center;">47.99</td>
<td style="text-align: center;">63.60</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">280 / 140</td>
<td style="text-align: center;">280</td>
<td style="text-align: center;">56.15</td>
<td style="text-align: center;">55.15</td>
<td style="text-align: center;"><span style="color: blue"><strong>48.51</strong></span></td>
<td style="text-align: center;">63.38</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">280 / 140</td>
<td style="text-align: center;">560</td>
<td style="text-align: center;"><span style="color: blue"><strong>57.02</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>55.21</strong></span></td>
<td style="text-align: center;">46.52</td>
<td style="text-align: center;"><span style="color: blue"><strong>67.62</strong></span></td>
</tr>
<tr>
<td style="text-align: left;"><span>Train-Time Scaling</span></td>
<td style="text-align: center;">280 / 70</td>
<td style="text-align: center;">70</td>
<td style="text-align: center;">49.62</td>
<td style="text-align: center;">50.56</td>
<td style="text-align: center;"><span style="color: blue"><strong>46.60</strong></span></td>
<td style="text-align: center;">50.49</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">280 / 140</td>
<td style="text-align: center;">70</td>
<td style="text-align: center;"><span style="color: blue"><strong>49.76</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>50.76</strong></span></td>
<td style="text-align: center;">45.79</td>
<td style="text-align: center;"><span style="color: blue"><strong>51.25</strong></span></td>
</tr>
<tr>
<td style="text-align: left;"><span>2-7</span></td>
<td style="text-align: center;">280 / 70</td>
<td style="text-align: center;">140</td>
<td style="text-align: center;">54.66</td>
<td style="text-align: center;">53.29</td>
<td style="text-align: center;">47.16</td>
<td style="text-align: center;">62.33</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">280 / 140</td>
<td style="text-align: center;">140</td>
<td style="text-align: center;"><span style="color: blue"><strong>55.46</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>54.67</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>47.82</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>62.37</strong></span></td>
</tr>
</tbody>
</table>

We train EmbeddingGemma 2 with a budget of 280 vision tokens for images and 140 tokens per frame for videos, but the underlying Gemma 4 vision encoder supports budgets from 70 to 1120 tokens. In Table 5 (top), we show the effect of using different vision token budgets at inference time using an intermediate checkpoint trained with 280 tokens per image and 140 per frame. Overall performance scales monotonically, with some distinct modality-specific behaviors. Visual document tasks are highly sensitive to fine-grained details and continue to improve greatly past the training budget; image quality in aggregate begins to saturate at the 280-token budget (despite continued gains on several individual tasks); and video performance actually degrades between 280 tokens and 560, likely because the excessive sequence lengths dilute attention and mean-pooled representations.

Additionally, we compare models trained with 70 vs. 140 per-frame video tokens (Table 5, bottom) to see whether training with a smaller vision budget could improve quality when using smaller vision budgets at inference time, for resource-constrained deployment. When evaluated with 70 tokens, training with 70 video tokens improves performance on video tasks, as the model is directly exposed to 70-token frames during training. But this advantage does not hold for image or visual document tasks, which drop in quality. This is likely because a) single-image tasks, which continue to be trained with 280 tokens, are treated as a separate modality and do not benefit from seeing 70-token video frames; and b) coarser video representations discard spatial details that otherwise transfer to stronger general visual representations. The latter is further supported when evaluating with 140 tokens, where training with 70 video tokens degrades performance even more, and across modalities—this makes the 140-token video budget preferable across both evaluation regimes. More gains are likely possible by increasing train-time budgets, but with seemingly diminishing returns and at a significant computational cost.

# 4 Evaluation

We evaluate EmbeddingGemma 2 on a comprehensive set of benchmarks across diverse modalities, task types, domains, and languages. Specifically, we report numbers from the Massive Text Embedding Benchmark \[15, 45\] for natural language and code; the Massive Multimodal Embedding Benchmark v2 \[69\] and Massive Image Embedding Benchmark \[38\] for image, video, and visual documents; and the Massive Sound Embedding Benchmark and Massive Audio Embedding Benchmark for speech, music, and environmental sounds \[44, 36\]. We provide a summary of our results in Table 6 and dive into each benchmark in more detail below.

|  |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  |  |  |  |  |  |  |  |  |
| Gemma 2 |  |  |  |  |  |  |  |  |
| Gemma 1 |  |  |  |  |  |  |  |  |
| v5 Omni Nano |  |  |  |  |  |  |  |  |
| Embed 0.6B |  |  |  |  |  |  |  |  |
| UIR CAFe 0.5B |  |  |  |  |  |  |  |  |
| SoViT 400M |  |  |  |  |  |  |  |  |
| General |  |  |  |  |  |  |  |  |
| 1-9 **Total Parameters** |  | 744M | 308M | 986M | 596M | 894M | 878M | 194M |
| 1-9 **Embedding Dimension** |  | 768 | 768 | 768 | 1024 | 896 | 1152 | 512 |
| 1-9 **MTEB(Multi, v2)** | Mean (Task) | 61.36 | 61.15 | **65.52** | 64.34 | – | – | – |
|  | Mean (Type) | 53.82 | 54.31 | **57.66** | 56.01 | – | – | – |
| 1-9 **MTEB(Eng, v2)** | Mean (Task) | 68.46 | 69.67 | **71.11** | 70.47 | – | – | – |
|  | Mean (Type) | 63.86 | 65.11 | **65.22** | 64.72 | – | – | – |
| 1-9 **MTEB(Code)** | Mean (Task) | <span style="color: blue">**78.68**</span> | 68.76 | – | 75.42 | – | – | – |
|  |  |  |  |  |  |  |  |  |
| 1-9 **MMEB-v2** | Mean (Task) | <span style="color: blue">**59.01**</span> | $*$ | 43.61 | $*$ | 49.33 | – | $*$ |
| 2-9 | \- Image | <span style="color: blue">**57.28**</span> | $*$ | 31.56 | $*$ | 55.43 | – | $*$ |
|  | \- Video | <span style="color: blue">**50.67**</span> | $*$ | 30.73 | $*$ | 35.87 | – | $*$ |
|  | \- VisDoc | 67.84 | $*$ | **71.34** | $*$ | 50.26 | – | $*$ |
| 1-9 **MIEB(lite)** | Mean (Task) | <span style="color: blue">**60.17**</span> | $*$ | 44.24 | $*$ | – | 52.28 | $*$ |
|  | Mean (Type) | <span style="color: blue">**65.67**</span> | $*$ | 49.38 | $*$ | – | 53.50 | $*$ |
| 1-9 **MAEB** | Mean (Task) | 49.87 | $*$ | **50.14** | $*$ | $*$ | $*$ | 34.98 |
|  | Mean (Type) | 48.65 | $*$ | **55.31** | $*$ | $*$ | $*$ | 41.08 |
| 1-9 **MSEB(Retrieval)** | Mean (Task) | <span style="color: blue">**69.54**</span> | 50.95$^\dagger$ | – | $*$ | $*$ | $*$ | – |
|  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |

Table 6: Comparison on benchmarks against a slightly larger multimodal peer and modality specialists.\
$*$Modality not supported. –Score unavailable. $^\dagger$Computed by transcribing audio with ASR.

## 4.1 Methods

We select as baselines the top-ranked models on each benchmark, including both modality specialists and general-purpose embedding models which support all evaluated modalities. For MTEB, MAEB, and MIEB(lite), we compare against models under 1B parameters; for MMEB-v2, we include models under 2B parameters, as small models are scarce. Because it is one of the most directly comparable models, we evaluate `jina-embeddings-v5-omni-nano` on MMEB-v2 using its official implementation and verify that, on the subset reported in \[28\], our reproduced score is slightly higher. All other baseline scores are sourced from public leaderboards. We restrict our analysis to single-vector models, given the disparity in storage and latency costs with multi-vector models, and omit models trained on $>$25% of the evaluation data, as data contamination undermines the evaluation’s validity.

We evaluate EmbeddingGemma 2 using half-precision weights (bfloat16) and the seven types of task instructions detailed in Section A. We use different sequence lengths depending on the modality and task type. For visual inputs, we use up to $N_{\text{frm}}=32$ frames per video at 140 vision tokens per frame and 280 vision tokens per image to reflect realistic model use, though we note that higher vision token budgets could yield further gains, particularly for visual documents (Section 3.4). Because most baseline models support limited modalities, we count only the parameters EmbeddingGemma 2 utilized for each benchmark; other models’ parameter counts are as reported on respective leaderboards.

## 4.2 Text

The MTEB suite consists of a massive collection of individual, quality-controlled evaluation tasks. Together, the 162 tasks cover 250+ natural languages and 14+ programming languages, 20 domains (e.g. legal, medical, news, programming, web), and 10 task types: bitext mining, classification, clustering, instruction retrieval, multilabel classification, pair classification, reranking, retrieval, semantic text similarity (STS), and summarization.

Despite having fewer text parameters and sharing its representation space with vision and audio, EmbeddingGemma 2 improves over its predecessor on multilingual text (driven by gains in bitext mining and classification). On English, the model sees a modest regression. Only two smaller models surpass it on multilingual text, and one on English, but they are all trained as specialist text models (Section B). The model presents competitive text scores which outperform much larger models.

On code (Table 7), EmbeddingGemma 2’s performance is stellar, establishing a new Pareto frontier. It outperforms every sub-4B model on the leaderboard and even comes within 2 points of the 28$\times$ larger frontrunner. In all three benchmarks, the model’s truncated representations degrade minimally, especially down to 256 dimensions.

<table>
<caption>Table 7: Performance of top-ranking models under 1B parameters on MTEB(Code).</caption>
<thead>
<tr>
<th style="text-align: left;">Model Name</th>
<th style="text-align: center;">Params</th>
<th style="text-align: center;">Dim.</th>
<th style="text-align: center;"><strong>Mean</strong><br />
<strong>(Task)</strong></th>
<th style="text-align: center;"><span>AppsR.</span></th>
<th style="text-align: center;"><span>COIR</span></th>
<th style="text-align: center;"><span>CESR</span></th>
<th style="text-align: center;"><span>CFMT</span></th>
<th style="text-align: center;"><span>CSMT</span></th>
<th style="text-align: center;"><span>CSNCCR</span></th>
<th style="text-align: center;"><span>CSNR</span></th>
<th style="text-align: center;"><span>CTOC</span></th>
<th style="text-align: center;"><span>CTODL</span></th>
<th style="text-align: center;"><span>CQA</span></th>
<th style="text-align: center;"><span>SOQA</span></th>
<th style="text-align: center;"><span>ST2SQL</span></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>EmbeddingGemma 2</span></td>
<td style="text-align: center;">271M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;"><span style="color: blue"><strong>78.7</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>89.2</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>86.9</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>80.5</strong></span></td>
<td style="text-align: center;">85.6</td>
<td style="text-align: center;">82.2</td>
<td style="text-align: center;"><span style="color: blue"><strong>93.8</strong></span></td>
<td style="text-align: center;">90.9</td>
<td style="text-align: center;">84.6</td>
<td style="text-align: center;">35.6</td>
<td style="text-align: center;"><span style="color: blue"><strong>53.3</strong></span></td>
<td style="text-align: center;">89.1</td>
<td style="text-align: center;">72.5</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;"><span style="color: blue"><strong>89.2</strong></span></td>
<td style="text-align: center;">86.6</td>
<td style="text-align: center;">79.9</td>
<td style="text-align: center;">85.3</td>
<td style="text-align: center;">82.0</td>
<td style="text-align: center;">93.7</td>
<td style="text-align: center;">90.7</td>
<td style="text-align: center;">82.9</td>
<td style="text-align: center;">35.7</td>
<td style="text-align: center;">52.7</td>
<td style="text-align: center;">87.0</td>
<td style="text-align: center;">61.1</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">256</td>
<td style="text-align: center;">76.2</td>
<td style="text-align: center;">88.3</td>
<td style="text-align: center;">85.5</td>
<td style="text-align: center;">77.9</td>
<td style="text-align: center;">84.1</td>
<td style="text-align: center;">80.5</td>
<td style="text-align: center;">92.9</td>
<td style="text-align: center;">90.2</td>
<td style="text-align: center;">82.8</td>
<td style="text-align: center;">35.8</td>
<td style="text-align: center;">50.5</td>
<td style="text-align: center;">84.9</td>
<td style="text-align: center;">60.9</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">128</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">82.5</td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">78.5</td>
<td style="text-align: center;">74.8</td>
<td style="text-align: center;">89.5</td>
<td style="text-align: center;">88.1</td>
<td style="text-align: center;">77.4</td>
<td style="text-align: center;">34.6</td>
<td style="text-align: center;">44.1</td>
<td style="text-align: center;">77.0</td>
<td style="text-align: center;">59.7</td>
</tr>
<tr>
<td style="text-align: left;">pplx-embed-v1-0.6b</td>
<td style="text-align: center;">596M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">75.8</td>
<td style="text-align: center;">78.7</td>
<td style="text-align: center;">82.4</td>
<td style="text-align: center;">76.4</td>
<td style="text-align: center;">83.0</td>
<td style="text-align: center;">84.7</td>
<td style="text-align: center;">88.1</td>
<td style="text-align: center;">89.9</td>
<td style="text-align: center;">85.0</td>
<td style="text-align: center;">35.2</td>
<td style="text-align: center;">43.3</td>
<td style="text-align: center;">90.7</td>
<td style="text-align: center;">73.0</td>
</tr>
<tr>
<td style="text-align: left;">UltraBERT-Embed-150M</td>
<td style="text-align: center;">151M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">68.5</td>
<td style="text-align: center;">82.2</td>
<td style="text-align: center;">62.2</td>
<td style="text-align: center;">84.4</td>
<td style="text-align: center;">86.4</td>
<td style="text-align: center;">93.7</td>
<td style="text-align: center;">90.0</td>
<td style="text-align: center;"><strong>88.1</strong></td>
<td style="text-align: center;">37.2</td>
<td style="text-align: center;">36.3</td>
<td style="text-align: center;"><strong>92.4</strong></td>
<td style="text-align: center;">58.0</td>
</tr>
<tr>
<td style="text-align: left;">Giga-Embeddings-instruct</td>
<td style="text-align: center;">484M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">72.9</td>
<td style="text-align: center;">81.6</td>
<td style="text-align: center;">71.8</td>
<td style="text-align: center;">61.8</td>
<td style="text-align: center;"><strong>91.2</strong></td>
<td style="text-align: center;"><strong>89.6</strong></td>
<td style="text-align: center;">73.9</td>
<td style="text-align: center;">87.3</td>
<td style="text-align: center;">86.5</td>
<td style="text-align: center;"><strong>37.6</strong></td>
<td style="text-align: center;">37.9</td>
<td style="text-align: center;">92.3</td>
<td style="text-align: center;">62.9</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-0.6B</td>
<td style="text-align: center;">596M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">75.4</td>
<td style="text-align: center;">75.3</td>
<td style="text-align: center;">84.7</td>
<td style="text-align: center;">64.4</td>
<td style="text-align: center;">90.8</td>
<td style="text-align: center;">86.4</td>
<td style="text-align: center;">91.7</td>
<td style="text-align: center;"><strong>91.0</strong></td>
<td style="text-align: center;">86.0</td>
<td style="text-align: center;">31.4</td>
<td style="text-align: center;">36.5</td>
<td style="text-align: center;">90.0</td>
<td style="text-align: center;"><strong>76.7</strong></td>
</tr>
<tr>
<td style="text-align: left;">embeddinggemma-300m</td>
<td style="text-align: center;">308M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">84.4</td>
<td style="text-align: center;">75.5</td>
<td style="text-align: center;">62.1</td>
<td style="text-align: center;">51.4</td>
<td style="text-align: center;">80.3</td>
<td style="text-align: center;">73.7</td>
<td style="text-align: center;">90.1</td>
<td style="text-align: center;">85.5</td>
<td style="text-align: center;">33.5</td>
<td style="text-align: center;">43.6</td>
<td style="text-align: center;">86.5</td>
<td style="text-align: center;">58.4</td>
</tr>
<tr>
<td style="text-align: left;">granite-embed-311m-multi</td>
<td style="text-align: center;">312M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">63.8</td>
<td style="text-align: center;">60.6</td>
<td style="text-align: center;">77.6</td>
<td style="text-align: center;">56.2</td>
<td style="text-align: center;">57.0</td>
<td style="text-align: center;">77.3</td>
<td style="text-align: center;">55.5</td>
<td style="text-align: center;">86.9</td>
<td style="text-align: center;">83.2</td>
<td style="text-align: center;">34.4</td>
<td style="text-align: center;">35.4</td>
<td style="text-align: center;">86.3</td>
<td style="text-align: center;">55.7</td>
</tr>
<tr>
<td style="text-align: left;">granite-embed-english-r2</td>
<td style="text-align: center;">149M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">57.2</td>
<td style="text-align: center;">14.0</td>
<td style="text-align: center;">64.7</td>
<td style="text-align: center;">59.3</td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;">47.7</td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;">77.1</td>
<td style="text-align: center;">35.0</td>
<td style="text-align: center;">37.0</td>
<td style="text-align: center;">91.8</td>
<td style="text-align: center;">49.6</td>
</tr>
<tr>
<td style="text-align: left;">granite-embed-97m-multi</td>
<td style="text-align: center;">97M</td>
<td style="text-align: center;">384</td>
<td style="text-align: center;">60.4</td>
<td style="text-align: center;">50.2</td>
<td style="text-align: center;">75.4</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;">55.2</td>
<td style="text-align: center;">75.2</td>
<td style="text-align: center;">51.9</td>
<td style="text-align: center;">85.3</td>
<td style="text-align: center;">76.5</td>
<td style="text-align: center;">34.0</td>
<td style="text-align: center;">34.0</td>
<td style="text-align: center;">82.0</td>
<td style="text-align: center;">52.3</td>
</tr>
<tr>
<td style="text-align: left;">granite-embed-small-eng</td>
<td style="text-align: center;">48M</td>
<td style="text-align: center;">384</td>
<td style="text-align: center;">55.8</td>
<td style="text-align: center;">13.5</td>
<td style="text-align: center;">60.5</td>
<td style="text-align: center;">57.2</td>
<td style="text-align: center;">52.2</td>
<td style="text-align: center;">76.9</td>
<td style="text-align: center;">48.4</td>
<td style="text-align: center;">78.3</td>
<td style="text-align: center;">77.6</td>
<td style="text-align: center;">33.6</td>
<td style="text-align: center;">35.6</td>
<td style="text-align: center;">90.0</td>
<td style="text-align: center;">46.3</td>
</tr>
<tr>
<td style="text-align: left;">granite-embed-125m-eng</td>
<td style="text-align: center;">125M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">53.3</td>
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
<td style="text-align: left;">b1ade-embed</td>
<td style="text-align: center;">335M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">79.8</td>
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
</tbody>
</table>

## 4.3 Vision

MMEB-v2 spans 78 tasks across image, video, and visual document modalities, the latter of which includes PDFs, slides, and charts. These include retrieval, classification, question answering, visual grounding, and moment retrieval. MIEB(lite) complements this with linear-probe classification, clustering, multiple choice, compositionality, and visual semantic text similarity. They both implicitly evaluate countless visual skills like object detection, counting, optical character recognition, and temporal reasoning. They also cover various permutations of cross-modal and mixed-modal situations.

EmbeddingGemma 2 is the smallest model on the MMEB-v2 leaderboard (Table 8). It excels especially at classification and retrieval, but provides strong scores across the board—its overall score is exceeded only by models around 2B parameters. It also outperforms various recent models including vision-language specialists with more than 8B parameters. On MIEB(lite), only two models beat EmbeddingGemma 2, and they have well over 4B parameters. Compared to top models under 1B parameters (Table 9), EmbeddingGemma 2 sets the state of the art on both aggregate metrics by a wide margin (+7.9 Task, +12.2 Type). It also offers remarkable improvements in nearly all task types, notably multilingual visual STS (+22.8) and multilingual retrieval (+12.5). Even at 128 dimensions, the model outperforms every other sub-1B model at full dimensionality.

## 4.4 Audio

|  |  |  | \[0pt\]\[0pt\]**Mean** | **Image** | **Video** | **VisDoc** |  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 5-9 (lr)10-14 (lr)15-19 Model Name | Params | Dim. | **(Task)** | CLS | QA | RET | GD | **All** | CLS | QA | RET | MRET | **All** | VDRv1 | VDRv2 | VR | OOD | **All** |
| EmbeddingGemma 2 | 439M | 768 | 59.0 | 54.4 | 41.9 | <span style="color: blue">**65.8**</span> | 77.4 | 57.3 | <span style="color: blue">**56.2**</span> | 48.6 | <span style="color: blue">**47.2**</span> | <span style="color: blue">**50.6**</span> | <span style="color: blue">**50.7**</span> | 70.6 | <span style="color: blue">**58.3**</span> | 72.7 | 63.3 | 67.8 |
|  |  | 512 | 58.4 | 54.2 | 41.4 | 65.4 | 77.1 | 56.9 | 56.0 | 48.5 | 46.5 | 50.3 | 50.3 | 69.2 | 56.3 | 72.0 | 62.2 | 66.6 |
|  |  | 256 | 56.2 | 53.2 | 39.5 | 63.6 | 76.5 | 55.5 | 54.6 | 48.4 | 44.9 | 49.2 | 49.3 | 64.9 | 53.2 | 67.2 | 59.5 | 62.6 |
|  |  | 128 | 45.6 | 39.9 | 29.6 | 54.7 | 72.8 | 45.6 | 40.8 | 44.4 | 34.9 | 43.6 | 40.6 | 51.9 | 39.2 | 52.6 | 48.8 | 49.5 |
| Eddy-vl_embed_1.9B_v1 | 1.93B | 2048 | **63.2** | 54.9 | **61.7** | 64.8 | **84.7** | **63.4** | 51.5 | **57.9** | 41.9 | 48.0 | 50.0 | **78.8** | 55.7 | **79.1** | **64.9** | **72.7** |
| interestFM-UIR-CAFe | 894M | 896 | 49.3 | **56.4** | 45.3 | 57.5 | 72.0 | 55.4 | 33.9 | 41.7 | 29.7 | 39.7 | 35.9 | 56.9 | 32.6 | 68.6 | 23.8 | 50.3 |
| jina-embed-v5-omni-nano | 986M | 768 | 43.6 | 34.6 | 16.0 | 37.4 | 45.5 | 31.6 | 28.1 | 41.5 | 18.0 | 38.3 | 30.7 | 77.6 | 53.9 | 78.6 | 62.2 | 71.3 |

Table 8: Performance of top-ranking models under 2B parameters on MMEB-v2.

<table>
<caption>Table 9: Performance of top-ranking models under 1B parameters on MIEB(lite).</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Task)</strong></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Type)</strong></td>
<td style="text-align: center;">Multi.<br />
Retr.</td>
<td style="text-align: center;">A2A<br />
Retr.</td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Doc.<br />
Und.</td>
<td style="text-align: center;">Image<br />
Class.</td>
<td style="text-align: center;">Image<br />
Clus.</td>
<td style="text-align: center;">Vision<br />
QA</td>
<td style="text-align: center;">VSTS<br />
(eng)</td>
<td style="text-align: center;">VSTS<br />
(multi)</td>
<td style="text-align: center;">0-shot<br />
Class.</td>
</tr>
<tr>
<td style="text-align: left;">Model Name</td>
<td style="text-align: center;">Params</td>
<td style="text-align: center;">Dim.</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Comp.</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><span>EmbeddingGemma 2</span></td>
<td style="text-align: center;">439M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;"><span style="color: blue"><strong>60.2</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>65.7</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>65.4</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>38.3</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>45.7</strong></span></td>
<td style="text-align: center;">67.3</td>
<td style="text-align: center;">74.3</td>
<td style="text-align: center;"><span style="color: blue"><strong>81.3</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>59.1</strong></span></td>
<td style="text-align: center;">81.5</td>
<td style="text-align: center;"><span style="color: blue"><strong>76.8</strong></span></td>
<td style="text-align: center;">67.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">59.9</td>
<td style="text-align: center;">65.3</td>
<td style="text-align: center;">64.8</td>
<td style="text-align: center;">38.1</td>
<td style="text-align: center;"><span style="color: blue"><strong>45.7</strong></span></td>
<td style="text-align: center;">66.5</td>
<td style="text-align: center;">74.2</td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;">81.6</td>
<td style="text-align: center;"><span style="color: blue"><strong>76.8</strong></span></td>
<td style="text-align: center;">66.9</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">256</td>
<td style="text-align: center;">58.6</td>
<td style="text-align: center;">64.2</td>
<td style="text-align: center;">62.9</td>
<td style="text-align: center;">37.1</td>
<td style="text-align: center;">44.5</td>
<td style="text-align: center;">64.0</td>
<td style="text-align: center;">73.7</td>
<td style="text-align: center;">78.9</td>
<td style="text-align: center;">56.4</td>
<td style="text-align: center;"><span style="color: blue"><strong>81.8</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>76.8</strong></span></td>
<td style="text-align: center;">65.5</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">128</td>
<td style="text-align: center;">54.2</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">50.7</td>
<td style="text-align: center;">33.0</td>
<td style="text-align: center;">40.1</td>
<td style="text-align: center;">56.6</td>
<td style="text-align: center;">71.5</td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;">56.7</td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;">74.8</td>
<td style="text-align: center;">56.4</td>
</tr>
<tr>
<td style="text-align: left;">siglip-so400m-patch14-384</td>
<td style="text-align: center;">878M</td>
<td style="text-align: center;">1152</td>
<td style="text-align: center;">52.3</td>
<td style="text-align: center;">53.5</td>
<td style="text-align: center;">35.4</td>
<td style="text-align: center;">32.4</td>
<td style="text-align: center;">32.8</td>
<td style="text-align: center;">46.9</td>
<td style="text-align: center;"><strong>78.8</strong></td>
<td style="text-align: center;">75.9</td>
<td style="text-align: center;">48.0</td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;">41.4</td>
<td style="text-align: center;"><strong>73.8</strong></td>
</tr>
<tr>
<td style="text-align: left;">siglip-large-patch16-384</td>
<td style="text-align: center;">652M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">51.4</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;">43.5</td>
<td style="text-align: center;">31.9</td>
<td style="text-align: center;">32.1</td>
<td style="text-align: center;">44.9</td>
<td style="text-align: center;">77.7</td>
<td style="text-align: center;">75.2</td>
<td style="text-align: center;">46.8</td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;">39.8</td>
<td style="text-align: center;">71.3</td>
</tr>
<tr>
<td style="text-align: left;">siglip-base-patch16-512</td>
<td style="text-align: center;">204M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">49.6</td>
<td style="text-align: center;">50.9</td>
<td style="text-align: center;">34.8</td>
<td style="text-align: center;">30.8</td>
<td style="text-align: center;">29.7</td>
<td style="text-align: center;">42.6</td>
<td style="text-align: center;">74.6</td>
<td style="text-align: center;">69.7</td>
<td style="text-align: center;">55.5</td>
<td style="text-align: center;">67.1</td>
<td style="text-align: center;">38.1</td>
<td style="text-align: center;">66.3</td>
</tr>
<tr>
<td style="text-align: left;">CLIP-ViT-L-14-DataComp.XL</td>
<td style="text-align: center;">428M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">49.0</td>
<td style="text-align: center;">50.4</td>
<td style="text-align: center;">22.6</td>
<td style="text-align: center;">31.0</td>
<td style="text-align: center;">31.7</td>
<td style="text-align: center;">30.8</td>
<td style="text-align: center;">75.3</td>
<td style="text-align: center;">80.4</td>
<td style="text-align: center;">54.9</td>
<td style="text-align: center;">72.5</td>
<td style="text-align: center;">35.8</td>
<td style="text-align: center;">69.4</td>
</tr>
<tr>
<td style="text-align: left;">CLIP-ViT-H-14-laion2B</td>
<td style="text-align: center;">986M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">49.3</td>
<td style="text-align: center;">50.0</td>
<td style="text-align: center;">23.9</td>
<td style="text-align: center;">32.8</td>
<td style="text-align: center;">34.8</td>
<td style="text-align: center;">33.7</td>
<td style="text-align: center;">76.8</td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;">46.8</td>
<td style="text-align: center;">68.3</td>
<td style="text-align: center;">33.9</td>
<td style="text-align: center;">69.4</td>
</tr>
<tr>
<td style="text-align: left;">siglip-base-patch16-256-multi</td>
<td style="text-align: center;">371M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;">49.7</td>
<td style="text-align: center;">52.9</td>
<td style="text-align: center;">28.2</td>
<td style="text-align: center;">30.7</td>
<td style="text-align: center;">22.9</td>
<td style="text-align: center;">73.4</td>
<td style="text-align: center;">68.2</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;">63.7</td>
<td style="text-align: center;">40.3</td>
<td style="text-align: center;">63.2</td>
</tr>
<tr>
<td style="text-align: left;">jina-embed-v5-omni-nano</td>
<td style="text-align: center;">986M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">44.2</td>
<td style="text-align: center;">49.4</td>
<td style="text-align: center;">38.7</td>
<td style="text-align: center;">23.6</td>
<td style="text-align: center;">29.6</td>
<td style="text-align: center;"><strong>74.2</strong></td>
<td style="text-align: center;">63.7</td>
<td style="text-align: center;">60.5</td>
<td style="text-align: center;">50.0</td>
<td style="text-align: center;">77.9</td>
<td style="text-align: center;">54.0</td>
<td style="text-align: center;">21.8</td>
</tr>
<tr>
<td style="text-align: left;">CLIP-ViT-L-14-laion2B</td>
<td style="text-align: center;">428M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">47.4</td>
<td style="text-align: center;">47.6</td>
<td style="text-align: center;">21.4</td>
<td style="text-align: center;">31.1</td>
<td style="text-align: center;">33.6</td>
<td style="text-align: center;">28.7</td>
<td style="text-align: center;">75.9</td>
<td style="text-align: center;">76.4</td>
<td style="text-align: center;">46.9</td>
<td style="text-align: center;">68.7</td>
<td style="text-align: center;">26.0</td>
<td style="text-align: center;">67.8</td>
</tr>
<tr>
<td style="text-align: left;">clip-vit-large-patch14</td>
<td style="text-align: center;">428M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">46.4</td>
<td style="text-align: center;">47.4</td>
<td style="text-align: center;">19.8</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;">39.4</td>
<td style="text-align: center;">29.4</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;">71.3</td>
<td style="text-align: center;">44.8</td>
<td style="text-align: center;">69.4</td>
<td style="text-align: center;">35.1</td>
<td style="text-align: center;">63.8</td>
</tr>
<tr>
<td style="text-align: left;">siglip-base-patch16-224</td>
<td style="text-align: center;">203M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">46.1</td>
<td style="text-align: center;">47.4</td>
<td style="text-align: center;">33.6</td>
<td style="text-align: center;">29.3</td>
<td style="text-align: center;">32.5</td>
<td style="text-align: center;">20.9</td>
<td style="text-align: center;">73.5</td>
<td style="text-align: center;">68.4</td>
<td style="text-align: center;">53.0</td>
<td style="text-align: center;">64.2</td>
<td style="text-align: center;">33.5</td>
<td style="text-align: center;">65.0</td>
</tr>
<tr>
<td style="text-align: left;">CLIP-ViT-B-16-DataComp.XL</td>
<td style="text-align: center;">150M</td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">45.5</td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;">19.9</td>
<td style="text-align: center;">28.3</td>
<td style="text-align: center;">31.4</td>
<td style="text-align: center;">22.7</td>
<td style="text-align: center;">73.2</td>
<td style="text-align: center;">73.6</td>
<td style="text-align: center;">56.9</td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;">28.5</td>
<td style="text-align: center;">61.9</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 10: Performance of top-ranking models under 1B parameters on MAEB.</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Task)</strong></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Type)</strong></td>
<td style="text-align: center;">A2A<br />
Retr.</td>
<td style="text-align: center;">Audio<br />
Class.</td>
<td style="text-align: center;">Audio<br />
Clus.</td>
<td style="text-align: center;">Multi.<br />
Class.</td>
<td style="text-align: center;">Pair<br />
Class.</td>
<td style="text-align: center;">Audio<br />
Rerank.</td>
<td style="text-align: center;">0-shot<br />
Class.</td>
</tr>
<tr>
<td style="text-align: left;">Model Name</td>
<td style="text-align: center;">Params</td>
<td style="text-align: center;">Dim.</td>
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
<td style="text-align: left;"><span>EmbeddingGemma 2</span></td>
<td style="text-align: center;">577M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">49.9</td>
<td style="text-align: center;">48.7</td>
<td style="text-align: center;"><span style="color: blue"><strong>53.6</strong></span></td>
<td style="text-align: center;"><span style="color: blue"><strong>52.9</strong></span></td>
<td style="text-align: center;">4.1</td>
<td style="text-align: center;">38.7</td>
<td style="text-align: center;"><span style="color: blue"><strong>67.4</strong></span></td>
<td style="text-align: center;">68.5</td>
<td style="text-align: center;">55.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">49.8</td>
<td style="text-align: center;">48.6</td>
<td style="text-align: center;">53.4</td>
<td style="text-align: center;">52.7</td>
<td style="text-align: center;">4.3</td>
<td style="text-align: center;">38.8</td>
<td style="text-align: center;"><span style="color: blue"><strong>67.4</strong></span></td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">55.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">256</td>
<td style="text-align: center;">49.1</td>
<td style="text-align: center;">48.2</td>
<td style="text-align: center;">52.1</td>
<td style="text-align: center;">52.2</td>
<td style="text-align: center;">4.2</td>
<td style="text-align: center;">38.4</td>
<td style="text-align: center;">67.2</td>
<td style="text-align: center;">68.7</td>
<td style="text-align: center;">54.8</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">128</td>
<td style="text-align: center;">47.3</td>
<td style="text-align: center;">46.3</td>
<td style="text-align: center;">49.0</td>
<td style="text-align: center;">50.4</td>
<td style="text-align: center;">4.5</td>
<td style="text-align: center;">30.8</td>
<td style="text-align: center;">66.9</td>
<td style="text-align: center;">67.1</td>
<td style="text-align: center;">55.1</td>
</tr>
<tr>
<td style="text-align: left;">larger_clap_general</td>
<td style="text-align: center;">194M</td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">35.0</td>
<td style="text-align: center;">41.1</td>
<td style="text-align: center;">18.9</td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;">6.6</td>
<td style="text-align: center;">80.6</td>
<td style="text-align: center;">51.9</td>
<td style="text-align: center;">66.8</td>
<td style="text-align: center;">14.9</td>
</tr>
<tr>
<td style="text-align: left;">jina-embed-v5-omni-nano</td>
<td style="text-align: center;">986M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;"><strong>50.1</strong></td>
<td style="text-align: center;"><strong>55.3</strong></td>
<td style="text-align: center;">50.0</td>
<td style="text-align: center;">51.3</td>
<td style="text-align: center;">6.0</td>
<td style="text-align: center;">70.8</td>
<td style="text-align: center;">65.6</td>
<td style="text-align: center;">83.2</td>
<td style="text-align: center;"><strong>60.3</strong></td>
</tr>
<tr>
<td style="text-align: left;">larger_clap_music_and_speech</td>
<td style="text-align: center;">194M</td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">34.7</td>
<td style="text-align: center;">40.7</td>
<td style="text-align: center;">18.6</td>
<td style="text-align: center;">47.4</td>
<td style="text-align: center;">7.7</td>
<td style="text-align: center;">80.6</td>
<td style="text-align: center;">52.1</td>
<td style="text-align: center;">65.6</td>
<td style="text-align: center;">13.2</td>
</tr>
<tr>
<td style="text-align: left;">clap-htsat-unfused</td>
<td style="text-align: center;">153M</td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">33.0</td>
<td style="text-align: center;">40.5</td>
<td style="text-align: center;">18.1</td>
<td style="text-align: center;">41.9</td>
<td style="text-align: center;">12.5</td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;">52.6</td>
<td style="text-align: center;">66.5</td>
<td style="text-align: center;">11.3</td>
</tr>
<tr>
<td style="text-align: left;">msclap-2023</td>
<td style="text-align: center;">160M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">34.0</td>
<td style="text-align: center;">42.5</td>
<td style="text-align: center;">18.7</td>
<td style="text-align: center;">42.2</td>
<td style="text-align: center;">15.2</td>
<td style="text-align: center;">79.7</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">75.4</td>
<td style="text-align: center;">12.6</td>
</tr>
<tr>
<td style="text-align: left;">clap-htsat-fused</td>
<td style="text-align: center;">154M</td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">33.5</td>
<td style="text-align: center;">41.3</td>
<td style="text-align: center;">17.6</td>
<td style="text-align: center;">41.2</td>
<td style="text-align: center;"><strong>22.7</strong></td>
<td style="text-align: center;"><strong>81.1</strong></td>
<td style="text-align: center;">52.0</td>
<td style="text-align: center;">61.3</td>
<td style="text-align: center;">13.2</td>
</tr>
<tr>
<td style="text-align: left;">MuQ-MuLan-large</td>
<td style="text-align: center;">630M</td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">28.2</td>
<td style="text-align: center;">34.0</td>
<td style="text-align: center;">11.7</td>
<td style="text-align: center;">38.8</td>
<td style="text-align: center;">4.3</td>
<td style="text-align: center;">33.1</td>
<td style="text-align: center;">51.9</td>
<td style="text-align: center;"><strong>85.4</strong></td>
<td style="text-align: center;">12.6</td>
</tr>
<tr>
<td style="text-align: left;">wav2clip</td>
<td style="text-align: center;">163M</td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">26.6</td>
<td style="text-align: center;">31.1</td>
<td style="text-align: center;">9.5</td>
<td style="text-align: center;">37.4</td>
<td style="text-align: center;">6.0</td>
<td style="text-align: center;">31.8</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">68.9</td>
<td style="text-align: center;">10.8</td>
</tr>
<tr>
<td style="text-align: left;">msclap-2022</td>
<td style="text-align: center;">196M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">32.2</td>
<td style="text-align: center;">39.3</td>
<td style="text-align: center;">21.7</td>
<td style="text-align: center;">36.1</td>
<td style="text-align: center;">19.9</td>
<td style="text-align: center;">70.9</td>
<td style="text-align: center;">51.7</td>
<td style="text-align: center;">62.9</td>
<td style="text-align: center;">12.1</td>
</tr>
<tr>
<td style="text-align: left;">speecht5_multimodal</td>
<td style="text-align: center;">298M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">26.4</td>
<td style="text-align: center;">30.0</td>
<td style="text-align: center;">7.9</td>
<td style="text-align: center;">38.5</td>
<td style="text-align: center;">1.1</td>
<td style="text-align: center;">32.5</td>
<td style="text-align: center;">57.9</td>
<td style="text-align: center;">56.5</td>
<td style="text-align: center;">15.9</td>
</tr>
<tr>
<td style="text-align: left;">larger_clap_music</td>
<td style="text-align: center;">194M</td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">20.7</td>
<td style="text-align: center;">22.8</td>
<td style="text-align: center;">9.1</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;">5.3</td>
<td style="text-align: center;">8.1</td>
<td style="text-align: center;">50.3</td>
<td style="text-align: center;">48.6</td>
<td style="text-align: center;">11.5</td>
</tr>
</tbody>
</table>

MAEB includes 30 tasks encompassing five acoustic domains: speech, music, environmental, bioacoustics, and emotion. These are spread across unimodal and cross-modal tasks within retrieval, reranking, clustering, and multiple types of classification. MSEB(Retrieval) contributes a focus on multilingual speech understanding. It evaluates the model’s ability to retrieve a text passage from a spoken query, both in the same language and across languages, with a total of 26 languages and regional locales.

On MAEB, EmbeddingGemma 2 again sets a new frontier for efficiency. Notably, among sub-1B models, it achieves state-of-the-art scores on any-to-any retrieval and audio classification (Table 10), as well as on about a third of all individual tasks. It is also state-of-the-art among models of all sizes for classification of audio pairs and a sixth of all individual tasks. Its mean task score is only about 0.2 points away from the best model under 1B parameters, and about 3.5 points away from the highest-scoring model overall. Even its 128-dimensional embeddings beat every other sub-1B model.

On average, the model surpasses various audio-text specialists, but there is an interesting specialization divide between them. While EmbeddingGemma 2 does beat specialists like CLAP at non-speech tasks like clustering vehicle sounds (`VehicleSoundClustering`), these models still outperform in tasks like audio captioning (`ClothoT2ARetrieval`). In speech tasks, EmbeddingGemma 2 sets the state of the art even in tasks with multiple languages (`FleursT2ARetrieval`) and singing (`JamAltLyricA2TRetrieval`). But it sometimes struggles at zero-shot tasks with a paralinguistic focus, despite understanding the acoustics deep down. For example, it struggles tremendously at clustering speakers by gender (`VoxPopuliGenderClustering`: 0.40), but recovers quickly when doing the same task with a linear probe (`IEMOCAPGender`: 66.40). This indicates the model’s speech representations are dominated by semantics, desirably avoiding biases such as speaker demographic while retaining paralinguistic and acoustic attributes for extraction when needed.

The model’s excellence on spoken language is further underscored on MSEB. Even when using ASR and text embeddings, EmbeddingGemma 2 greatly outperforms EmbeddingGemma 1, indicating the strength persists throughout modalities (Table 11). Encoding audio natively yields another even larger improvement. Instead of suffering from transcription errors from accents, homophones, or artifacts, native audio inputs preserve these signals and let the model take them into account. As a result, even the 256-dimensional embeddings greatly outperform the full-dimension ASR embeddings.

| Model Name | Audio Mode | Parameters | Dim. | **Overall** | In-Lang | Cross-Lang |
|:---|:---|:--:|:--:|:--:|:--:|:--:|
| EmbeddingGemma 2 | Native Audio | 577M | 768 | <span style="color: blue">**69.54**</span> | <span style="color: blue">**71.63**</span> | <span style="color: blue">**67.68**</span> |
|  |  |  | 512 | 69.18 | 71.20 | 67.38 |
|  |  |  | 256 | 66.76 | 68.86 | 64.89 |
|  |  |  | 128 | 56.71 | 60.30 | 53.49 |
| EmbeddingGemma 2 | ASR | 271M | 768 | 57.59 | 62.14 | 53.52 |
| EmbeddingGemma 1 | ASR | 308M | 768 | 50.95 | 61.10 | 41.87 |
| Gemini Embedding 2 | Native Audio | – | 3072 | **73.99** | **75.58** | **72.56** |
| Gemini Embedding 2 | ASR | – | 3072 | 70.40 | 73.58 | 67.55 |

Table 11: Results with ASR and native audio on MSEB(Retrieval) (MRR@10).

# 5 Future Work

Our work points to several concrete directions for future research. EmbeddingGemma 2 supports long sequences and variable vision token budgets, but further extending context length, for example via content-aware methods, could enable direct indexing of full-length media, improve performance on long-horizon tasks, and support novel agentic memory systems. Innovations such as encoder-free architectures could enable both quality improvements and further reductions in memory footprint and latency. Changes in training paradigms like the introduction of end-to-end RAG training present another opportunity to further optimize embedding models for downstream use. As interleaved all-to-all multimodal search becomes more prevalent, evaluation frameworks that represent novel use cases will become more important.

At the same time, EmbeddingGemma 2’s utility extends far beyond single-vector retrieval, serving as a general-purpose multimodal encoder. Operating on its final embeddings or unpooled token representations, the model can be adapted into (or may even excel zero-shot as) a general decision model \[4, 35, 25, 27\], model router \[54\], reward model \[53\], reranker \[37\], speech-to-text model \[70, 71\], late interaction retriever \[59, 8, 9\], and much more.

# 6 Conclusion

EmbeddingGemma 2 builds on its predecessor with a smaller, stronger backbone and native multimodal capabilities. Our approach introduces improvements like simplified per-layer embeddings and a multi-stage curriculum with both modality and objective progression. This enables EmbeddingGemma 2 to set a new Pareto frontier across text, vision, and audio benchmarks, often surpassing specialist and general-purpose models several times larger. With native support for weight quantization, embedding truncation, and modular encoder loading, EmbeddingGemma 2 makes high-quality multimodal embeddings practical in resource-constrained and on-device settings. We release EmbeddingGemma 2 checkpoints to the community to accelerate research and development, for both off-the-shelf use and as a foundational multimodal encoder.

## References

[1] Fen Xia, Tie-Yan Liu, Jue Wang, Wensheng Zhang, and Hang Li. Listwise approach to learning to rank: theory and algorithm. In *International Conference on Machine Learning*, 2008.

[2] Chao Jia, Yinfei Yang, Ye Xia, Yi-Ting Chen, Zarana Parekh, Hieu Pham, Quoc V. Le, Yun-Hsuan Sung, Zhen Li, and Tom Duerig. Scaling up visual and vision-language representation learning with noisy text supervision. *CoRR*, abs/2102.05918, 2021.

[3] Asit Mishra and Debbie Marr. Apprentice: Using knowledge distillation techniques to improve low-precision network accuracy, 2017.

[4] Ying Fang, Zhifu Gao, Qing Gu, Jiajun He, Kangqi Jing, Xiangang Li, Yu Pu, and Wupeng Wang. Qwen-Audio-Jev: A unified interface for audio decisions, 2026.

[5] Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. BLIP-2: Bootstrapping language-image pre-training with frozen image encoders and large language models, 2023.

[6] Shengbang Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Manoj Middepogu, Sai Charitha Akula, Jihan Yang, Shusheng Yang, Adithya Iyer, Xichen Pan, Ziteng Wang, Rob Fergus, Yann LeCun, and Saining Xie. Cambrian-1: A fully open, vision-centric exploration of multimodal LLMs, 2024.

[7] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning transferable visual models from natural language supervision. *CoRR*, abs/2103.00020, 2021.

[8] Omar Khattab and Matei Zaharia. ColBERT: Efficient and effective passage search via contextualized late interaction over BERT, 2020.

[9] Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud, Céline Hudelot, and Pierre Colombo. ColPali: Efficient document retrieval with vision language models, 2025.

[10] Anmol Gulati, James Qin, Chung-Cheng Chiu, Niki Parmar, Yu Zhang, Jiahui Yu, Wei Han, Shibo Wang, Zhengdong Zhang, Yonghui Wu, and Ruoming Pang. Conformer: Convolution-augmented transformer for speech recognition, 2020.

[11] Liang Wang, Nan Yang, Xiaolong Huang, Binxing Jiao, Linjun Yang, Daxin Jiang, Rangan Majumder, and Furu Wei. Text embeddings by weakly-supervised contrastive pre-training, 2024.

[12] Haonan Chen, Sicheng Gao, Radu Timofte, Tetsuya Sakai, and Zhicheng Dou. e5-omni: Explicit cross-modal alignment for omni-modal embeddings, 2026.

[13] Ting Jiang, Minghui Song, Zihan Zhang, Haizhen Huang, Weiwei Deng, Feng Sun, Qi Zhang, Deqing Wang, and Fuzhen Zhuang. E5-V: Universal embeddings with multimodal large language models, 2024.

[14] Henrique Schechter Vera, Sahil Dua, Biao Zhang, Daniel Salz, Ryan Mullins, Sindhu Raghuram Panyam, Sara Smoot, Iftekhar Naim, Joe Zou, Feiyang Chen, Daniel Cer, Alice Lisak, Min Choi, Lucas Gonzalez, Omar Sanseviero, Glenn Cameron, Ian Ballantyne, Kat Black, Kaifeng Chen, Weiyi Wang, Zhe Li, Gus Martins, Jinhyuk Lee, Mark Sherwood, Juyeong Ji, Renjie Wu, Jingxiao Zheng, Jyotinder Singh, Abheesht Sharma, Divyashree Sreepathihalli, Aashi Jain, Adham Elarabawy, AJ Co, Andreas Doumanoglou, Babak Samari, Ben Hora, Brian Potetz, Dahun Kim, Enrique Alfonseca, Fedor Moiseev, Feng Han, Frank Palma Gomez, Gustavo Hernández Ábrego, Hesen Zhang, Hui Hui, Jay Han, Karan Gill, Ke Chen, Koert Chen, Madhuri Shanbhogue, Michael Boratko, Paul Suganthan, Sai Meher Karthik Duddu, Sandeep Mariserla, Setareh Ariafar, Shanfeng Zhang, Shijie Zhang, Simon Baumgartner, Sonam Goenka, Steve Qiu, Tanmaya Dabral, Trevor Walker, Vikram Rao, Waleed Khawaja, Wenlei Zhou, Xiaoqi Ren, Ye Xia, Yichang Chen, Yi-Ting Chen, Zhe Dong, Zhongli Ding, Francesco Visin, Gaël Liu, Jiageng Zhang, Kathleen Kenealy, Michelle Casbon, Ravin Kumar, Thomas Mesnard, Zach Gleicher, Cormac Brick, Olivier Lacombe, Adam Roberts, Qin Yin, Yunhsuan Sung, Raphael Hoffmann, Tris Warkentin, Armand Joulin, Tom Duerig, and Mojtaba Seyedhosseini. EmbeddingGemma: Powerful and Lightweight Text Representations, 2025.

[15] Kenneth Enevoldsen, Isaac Chung, Imene Kerboua, Márton Kardos, Ashwin Mathur, David Stap, Jay Gala, Wissam Siblini, Dominik Krzemiński, Genta Indra Winata, et al. MMTEB: massive multilingual text embedding benchmark. *arXiv preprint arXiv:2502.13595*, 2025.

[16] Dan Hendrycks and Kevin Gimpel. Bridging nonlinearities and stochastic regularizers with Gaussian Error Linear Units. *CoRR*, abs/1606.08415, 2016.

[17] Madhuri Shanbhogue, Zhe Li, Shanfeng Zhang, Gustavo Hernández Ábrego, Shih-Cheng Huang, Aashi Jain, Daniel Salz, Sonam Goenka, Chaitra Hegde, Ji Ma, Feiyang Chen, Jiaxing Wu, Tanmaya Dabral, Babak Samari, Kevin Poulet, Daniel Cer, Kaifeng Chen, Paul Suganthan, Hui Hui, Jovan Andonov, Philippe Schlattner, Jay Han, Iftekhar Naim, Wing Lowe, Vladimir Pchelin, Albert Yang, Yi-Ting Chen, Zhongli Ding, Grace Zhang, Georg Heigold, Yichang Chen, Antoine Reveillon, Brendan McCloskey, Wenlei Zhou, Dahun Kim, Rui Meng, Emma Wang, Jack Zheng, Halley Fede, Zhen Yang, Keegan Mosley, Brian Potetz, Sahil Dua, Henrique Schechter Vera, Shen Gao, Hesen Zhang, Andreas Hess, Hengxuan Ying, Alberto Montes, Karan Gill, Min Choi, Sebastian Russo, Anja Hauth, Jinhyuk Lee, Michael Boratko, Megan Barnes, Vikram Rao, Claudiu Musat, Cyril Allauzen, Ehsan Variani, Shankar Kumar, Tom Bagby, Junyi Jiao, Yang Gu, Tengxin Li, Ayush Agrawal, Roberto Santana, Dev Nath, Stephen Karukas, Shuoxuan Han, Lucia Loher, Alice Twu, Nidhi Vyas, Siddharth Bhai, Frank Palma Gomez, Wangyuan Zhang, Chaoren Liu, Jizheng Yang, Steve Qiu, Shijie Zhang, Sujay Kulkarni, Sascha Rothe, Sean Nakamoto, Raphael Hoffmann, Zach Gleicher, Yunhsuan Sung, Qin Yin, Tom Duerig, and Mojtaba Seyedhosseini. Gemini Embedding 2: A native multimodal embedding model from Gemini, 2026.

[18] Jinhyuk Lee, Feiyang Chen, Sahil Dua, Daniel Cer, Madhuri Shanbhogue, Iftekhar Naim, Gustavo Hernández Ábrego, Zhe Li, Kaifeng Chen, Henrique Schechter Vera, Xiaoqi Ren, Shanfeng Zhang, Daniel Salz, Michael Boratko, Jay Han, Blair Chen, Shuo Huang, Vikram Rao, Paul Suganthan, Feng Han, Andreas Doumanoglou, Nithi Gupta, Fedor Moiseev, Cathy Yip, Aashi Jain, Simon Baumgartner, Shahrokh Shahi, Frank Palma Gomez, Sandeep Mariserla, Min Choi, Parashar Shah, Sonam Goenka, Ke Chen, Ye Xia, Koert Chen, Sai Meher Karthik Duddu, Yichang Chen, Trevor Walker, Wenlei Zhou, Rakesh Ghiya, Zach Gleicher, Karan Gill, Zhe Dong, Mojtaba Seyedhosseini, Yunhsuan Sung, Raphael Hoffmann, and Tom Duerig. Gemini Embedding: Generalizable embeddings from Gemini, 2025.

[19] Gemma Team. Gemma 3n. <https://deepmind.google/models/gemma/gemma-3n/>, 2025.

[20] Gemma Team. Gemma 4 technical report, 2026.

[21] Xin Zhang, Yanzhao Zhang, Wen Xie, Mingxin Li, Ziqi Dai, Dingkun Long, Pengjun Xie, Meishan Zhang, Wenjie Li, and Min Zhang. GME: Improving universal multimodal retrieval by multimodal LLMs, 2025.

[22] Niklas Muennighoff, Hongjin Su, Liang Wang, Nan Yang, Furu Wei, Tao Yu, Amanpreet Singh, and Douwe Kiela. Generative representational instruction tuning, 2025.

[23] Zehan Li, Xin Zhang, Yanzhao Zhang, Dingkun Long, Pengjun Xie, and Meishan Zhang. Towards general text embeddings with multi-stage contrastive learning, 2023.

[24] Kawin Ethayarajh. How contextual are contextualized word representations? Comparing the geometry of BERT, ELMo, and GPT-2 embeddings. *CoRR*, abs/1909.00512, 2019.

[25] Jonathan Geuter, Andrew Cheng, and David Alvarez-Melis. Releasing the inner Jev: A simple recipe for open decision models, 2026.

[26] Jiaqi Mu, Suma Bhat, and Pramod Viswanath. All-but-the-top: Simple and effective postprocessing for word representations, 2018.

[27] Diogo Almeida. Introducing system one models and jev. <https://typesafe.ai/blog/introducing-system-one-models-and-jev>, 2026.

[28] Florian Hönicke, Michael Günther, Andreas Koukounas, Mohammad Kalim Akram, Saba Sturua, and Han Xiao. jina-embeddings-v5-omni: Geometry-preserving embeddings via locked aligned towers, 2026.

[29] Seungyeon Kim, Ankit Singh Rawat, Manzil Zaheer, Sadeep Jayasumana, Veeranjaneyulu Sadhanala, Wittawat Jitkrittum, Aditya Krishna Menon, Rob Fergus, and Sanjiv Kumar. EmbedDistill: A geometric knowledge distillation for information retrieval, 2023.

[30] Aditya Kusupati, Gantavya Bhatt, Aniket Rege, Matthew Wallingford, Aditya Sinha, Vivek Ramanujan, William Howard-Snyder, Kaifeng Chen, Sham Kakade, Prateek Jain, and Ali Farhadi. Matryoshka representation learning. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh, editors, *Advances in Neural Information Processing Systems*, volume 35, pages 30233–30249. Curran Associates, Inc., 2022.

[31] Chenghao Xiao, Hou Pong Chan, Hao Zhang, Weiwen Xu, Mahani Aljunied, and Yu Rong. Scaling language-centric omnimodal representation learning, 2025.

[32] Chankyu Lee, Rajarshi Roy, Mengyao Xu, Jonathan Raiman, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. NV-Embed: improved techniques for training LLMs as generalist embedding models, 2025.

[33] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning, 2023.

[34] Parishad BehnamGhader, Vaibhav Adlakha, Marius Mosbach, Dzmitry Bahdanau, Nicolas Chapados, and Siva Reddy. LLM2Vec: Large language models are secretly powerful text encoders, 2024.

[35] Yinheng Li and Justin Wagle. LLM-as-Jev: LLMs are already Jev-style decision models – when and how to fine-tune them, 2026.

[36] Adnan El Assadi, Isaac Chung, Chenghao Xiao, Roman Solomatin, Animesh Jha, Rahul Chand, Silky Singh, Kaitlyn Wang, Ali Sartaz Khan, Marc Moussa Nasser, Sufen Fong, Pengfei He, Alan Xiao, Ayush Sunil Munot, Aditya Shrivastava, Artem Gazizov, Niklas Muennighoff, and Kenneth Enevoldsen. MAEB: Massive audio embedding benchmark, 2026.

[37] Xin Zhang, Yanzhao Zhang, Dingkun Long, Wen Xie, Ziqi Dai, Jialong Tang, Huan Lin, Baosong Yang, Pengjun Xie, Fei Huang, Meishan Zhang, Wenjie Li, and Min Zhang. mGTE: Generalized long-context text representation and reranking models for multilingual text retrieval, 2024.

[38] Chenghao Xiao, Isaac Chung, Imene Kerboua, Jamie Stirling, Xin Zhang, Márton Kardos, Roman Solomatin, Noura Al Moubayed, Kenneth Enevoldsen, and Niklas Muennighoff. MIEB: Massive image embedding benchmark, 2025.

[39] Weixin Liang, Yuhui Zhang, Yongchan Kwon, Serena Yeung, and James Zou. Mind the gap: Understanding the modality gap in multi-modal contrastive representation learning, 2022.

[40] Jaeseok Byun, Gukyeong Kwon, Han-Kai Hsu, Meher Gitika Karumuri, Zhikang Zhang, Hao Yang, and Davide Modolo. Multi-modal knowledge preserving adapter for embedding backward compatibility, 2026.

[41] Brandon McKinzie, Zhe Gan, Jean-Philippe Fauconnier, Sam Dodge, Bowen Zhang, Philipp Dufter, Dhruti Shah, Xianzhi Du, Futang Peng, Floris Weers, Anton Belyi, Haotian Zhang, Karanjeet Singh, Doug Kang, Ankur Jain, Hongyu Hè, Max Schwarzer, Tom Gunter, Xiang Kong, Aonan Zhang, Jianyu Wang, Chong Wang, Nan Du, Tao Lei, Sam Wiseman, Guoli Yin, Mark Lee, Zirui Wang, Ruoming Pang, Peter Grasch, Alexander Toshev, and Yinfei Yang. MM1: Methods, analysis & insights from multimodal LLM pre-training, 2024.

[42] Sheng-Chieh Lin, Chankyu Lee, Mohammad Shoeybi, Jimmy Lin, Bryan Catanzaro, and Wei Ping. MM-Embed: universal multimodal retrieval with multimodal LLMs, 2025.

[43] Gabriel de Souza P. Moreira, Radek Osmulski, Mengyao Xu, Ronay Ak, Benedikt Schifferer, and Even Oldridge. NV-Retriever: Improving text embedding models with effective hard-negative mining, 2025.

[44] Georg Heigold, Ehsan Variani, Tom Bagby, Cyril Allauzen, Ji Ma, Shankar Kumar, and Michael Riley. Massive sound embedding benchmark (MSEB), 2026.

[45] Niklas Muennighoff, Nouamane Tazi, Loı̈c Magne, and Nils Reimers. MTEB: massive text embedding benchmark. *arXiv preprint arXiv:2210.07316*, 2022.

[46] Mengyao Xu, Wenfei Zhou, Yauhen Babakhin, Gabriel Moreira, Ronay Ak, Radek Osmulski, Bo Liu, Even Oldridge, and Benedikt Schifferer. Omni-Embed-Nemotron: A unified multimodal retrieval model for text, image, audio, and video, 2025.

[47] Bohan Li, Hao Zhou, Junxian He, Mingxuan Wang, Yiming Yang, and Lei Li. On the sentence embeddings from pre-trained language models, 2020.

[48] Embedding Team. Ovis-Embedding: Pushing the frontiers of universal omni-modal embeddings, 2026.

[49] Danny Driess, Fei Xia, Mehdi S. M. Sajjadi, Corey Lynch, Aakanksha Chowdhery, Brian Ichter, Ayzaan Wahid, Jonathan Tompson, Quan Vuong, Tianhe Yu, Wenlong Huang, Yevgen Chebotar, Pierre Sermanet, Daniel Duckworth, Sergey Levine, Vincent Vanhoucke, Karol Hausman, Marc Toussaint, Klaus Greff, Andy Zeng, Igor Mordatch, and Pete Florence. PaLM-E: An embodied multimodal language model, 2023.

[50] Siddharth Karamcheti, Suraj Nair, Ashwin Balakrishna, Percy Liang, Thomas Kollar, and Dorsa Sadigh. Prismatic VLMs: Investigating the design space of visually-conditioned language models, 2024.

[51] Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang, Andrew Howard, Hartwig Adam, and Dmitry Kalenichenko. Quantization and training of neural networks for efficient integer-arithmetic-only inference. In *2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 2704–2713, 2018.

[52] Jun Gao, Di He, Xu Tan, Tao Qin, Liwei Wang, and Tie-Yan Liu. Representation degeneration problem in training natural language generation models, 2019.

[53] Nathan Lambert, Valentina Pyatkin, Jacob Morrison, LJ Miranda, Bill Yuchen Lin, Khyathi Chandu, Nouha Dziri, Sachin Kumar, Tom Zick, Yejin Choi, Noah A. Smith, and Hannaneh Hajishirzi. RewardBench: Evaluating reward models for language modeling, 2024.

[54] Isaac Ong, Amjad Almahairi, Vincent Wu, Wei-Lin Chiang, Tianhao Wu, Joseph E. Gonzalez, M Waleed Kadous, and Ion Stoica. RouteLLM: Learning to route LLMs with preference data, 2025.

[55] Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, Dmitry P. Vetrov, and Andrew Gordon Wilson. Averaging weights leads to wider optima and better generalization. *CoRR*, abs/1803.05407, 2018.

[56] Fedor Moiseev, Gustavo Hernandez Abrego, Peter Dornbach, Imed Zitouni, Enrique Alfonseca, and Zhe Dong. SamToNe: Improving contrastive loss for dual encoder retrieval models with same tower negatives, 2023.

[57] Keshav Santhanam, Omar Khattab, Jon Saad-Falcon, Christopher Potts, and Matei Zaharia. ColBERTv2: effective and efficient retrieval via lightweight late interaction, 2022.

[58] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, Olivier Hénaff, Jeremiah Harmsen, Andreas Steiner, and Xiaohua Zhai. SigLIP 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features, 2025.

[59] Jianrui Zhang, Hyun Jung Lee, Sukanta Ganguly, Tae-Eui Kam, Donghyun Kim, and Yong Jae Lee. Your embedding model is SMARTer than you think, 2026.

[60] Mitchell Wortsman, Gabriel Ilharco, Samir Yitzhak Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S. Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, and Ludwig Schmidt. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time, 2022.

[61] Xu Zhang, Felix X. Yu, Sanjiv Kumar, and Shih-Fu Chang. Learning spread-out local feature descriptors. *CoRR*, abs/1708.06320, 2017.

[62] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. *CoRR*, abs/1706.03762, 2017.

[63] Tingyu Song, Mingxin Li, Yanzhao Zhang, Dingkun Long, Pengjun Xie, Zhijie Nie, Yilun Zhao, and Shu Wu. UEmbed: Unified sparse and dense multimodal embeddings, 2026.

[64] Tongzhou Wang and Phillip Isola. Understanding contrastive representation learning through alignment and uniformity on the hypersphere. *CoRR*, abs/2005.10242, 2020.

[65] Rishi Jha, Collin Zhang, Vitaly Shmatikov, and John X. Morris. Harnessing the universal geometry of embeddings, 2026.

[66] Yu Zhang, Wei Han, James Qin, Yongqiang Wang, Ankur Bapna, Zhehuai Chen, Nanxin Chen, Bo Li, Vera Axelrod, Gary Wang, Zhong Meng, Ke Hu, Andrew Rosenberg, Rohit Prabhavalkar, Daniel S. Park, Parisa Haghani, Jason Riesa, Ginger Perng, Hagen Soltau, Trevor Strohman, Bhuvana Ramabhadran, Tara Sainath, Pedro Moreno, Chung-Cheng Chiu, Johan Schalkwyk, Françoise Beaufays, and Yonghui Wu. Google USM: Scaling automatic speech recognition beyond 100 languages, 2023.

[67] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale, 2021.

[68] Ziyan Jiang, Rui Meng, Xinyi Yang, Semih Yavuz, Yingbo Zhou, and Wenhu Chen. VLM2Vec: Training vision-language models for massive multimodal embedding tasks, 2025.

[69] Rui Meng, Ziyan Jiang, Ye Liu, Mingyi Su, Xinyi Yang, Yuepeng Fu, Can Qin, Zeyuan Chen, Ran Xu, Caiming Xiong, Yingbo Zhou, Wenhu Chen, and Semih Yavuz. VLM2Vec-V2: Advancing multimodal embedding for videos, images, and visual documents, 2025.

[70] Alexei Baevski, Henry Zhou, Abdelrahman Mohamed, and Michael Auli. wav2vec 2.0: A framework for self-supervised learning of speech representations, 2020.

[71] Yu-An Chung, Yu Zhang, Wei Han, Chung-Cheng Chiu, James Qin, Ruoming Pang, and Yonghui Wu. W2v-BERT: Combining contrastive learning and masked language modeling for self-supervised speech pre-training, 2021.

[72] Mitchell Wortsman, Gabriel Ilharco, Jong Wook Kim, Mike Li, Simon Kornblith, Rebecca Roelofs, Raphael Gontijo-Lopes, Hannaneh Hajishirzi, Ali Farhadi, Hongseok Namkoong, and Ludwig Schmidt. Robust fine-tuning of zero-shot models, 2022.

# A Task Instructions

| Use Case | Query Task Instruction | Target Task Instruction |
|:---|:---|:---|
| Web / Document Search | `task: search result \| query: {text}` | `title: {title} \| text: {text}` |
| Question Answering | `task: question answering \| query: {text}` | `title: {title} \| text: {text}` |
| Fact Checking | `task: fact checking \| query: {text}` | `title: {title} \| text: {text}` |
| Code Search | `task: code retrieval \| query: {text}` | `title: {title} \| text: {text}` |
| Classification | `task: classification \| query: {text}` | *Same as query* |
| Clustering | `task: clustering \| query: {text}` | *Same as query* |
| Semantic Similarity | `task: sentence similarity \| query: {text}` | *Same as query* |

Table 12: Task instruction prefixes used for EmbeddingGemma 2. Asymmetric tasks (top) format queries and targets differently, using `title: none` when no document title is available. Symmetric tasks (bottom) apply the same prefix to all inputs.

# B Multilingual and English Leaderboards

<table>
<caption>Table 13: Performance of top-ranking models under 1B parameters on MTEB(Multilingual, v2).</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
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
<td style="text-align: center;">Parameters</td>
<td style="text-align: center;">Dim.</td>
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
<td style="text-align: left;"><span>EmbeddingGemma 2</span></td>
<td style="text-align: center;">271M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">61.4</td>
<td style="text-align: center;">53.8</td>
<td style="text-align: center;">65.7</td>
<td style="text-align: center;">63.0</td>
<td style="text-align: center;">50.4</td>
<td style="text-align: center;">2.9</td>
<td style="text-align: center;">25.2</td>
<td style="text-align: center;">78.8</td>
<td style="text-align: center;">62.9</td>
<td style="text-align: center;">60.8</td>
<td style="text-align: center;">74.7</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">61.2</td>
<td style="text-align: center;">53.7</td>
<td style="text-align: center;">65.4</td>
<td style="text-align: center;">62.7</td>
<td style="text-align: center;">51.0</td>
<td style="text-align: center;">2.5</td>
<td style="text-align: center;">25.1</td>
<td style="text-align: center;">78.8</td>
<td style="text-align: center;">62.8</td>
<td style="text-align: center;">60.2</td>
<td style="text-align: center;">74.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">256</td>
<td style="text-align: center;">60.4</td>
<td style="text-align: center;">53.0</td>
<td style="text-align: center;">63.6</td>
<td style="text-align: center;">61.9</td>
<td style="text-align: center;">51.1</td>
<td style="text-align: center;">2.0</td>
<td style="text-align: center;">24.7</td>
<td style="text-align: center;">78.7</td>
<td style="text-align: center;">62.0</td>
<td style="text-align: center;">58.7</td>
<td style="text-align: center;">74.1</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">128</td>
<td style="text-align: center;">57.9</td>
<td style="text-align: center;">50.7</td>
<td style="text-align: center;">59.4</td>
<td style="text-align: center;">59.7</td>
<td style="text-align: center;">49.0</td>
<td style="text-align: center;">0.8</td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;">78.5</td>
<td style="text-align: center;">59.9</td>
<td style="text-align: center;">52.3</td>
<td style="text-align: center;">73.6</td>
</tr>
<tr>
<td style="text-align: left;">harrier-oss-v1-0.6b</td>
<td style="text-align: center;">596M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;"><strong>69.0</strong></td>
<td style="text-align: center;"><strong>59.0</strong></td>
<td style="text-align: center;"><strong>82.8</strong></td>
<td style="text-align: center;"><strong>73.9</strong></td>
<td style="text-align: center;">54.0</td>
<td style="text-align: center;">0.8</td>
<td style="text-align: center;">26.4</td>
<td style="text-align: center;"><strong>82.1</strong></td>
<td style="text-align: center;">63.2</td>
<td style="text-align: center;"><strong>70.8</strong></td>
<td style="text-align: center;">77.1</td>
</tr>
<tr>
<td style="text-align: left;">harrier-oss-v1-270m</td>
<td style="text-align: center;">268M</td>
<td style="text-align: center;">640</td>
<td style="text-align: center;">66.5</td>
<td style="text-align: center;">56.9</td>
<td style="text-align: center;">81.5</td>
<td style="text-align: center;">70.8</td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">-0.5</td>
<td style="text-align: center;">24.0</td>
<td style="text-align: center;">80.1</td>
<td style="text-align: center;">61.9</td>
<td style="text-align: center;">66.4</td>
<td style="text-align: center;">75.4</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-0.6B</td>
<td style="text-align: center;">596M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">64.3</td>
<td style="text-align: center;">56.0</td>
<td style="text-align: center;">72.2</td>
<td style="text-align: center;">66.8</td>
<td style="text-align: center;">52.3</td>
<td style="text-align: center;">5.1</td>
<td style="text-align: center;">24.6</td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;">61.4</td>
<td style="text-align: center;">64.6</td>
<td style="text-align: center;">76.2</td>
</tr>
<tr>
<td style="text-align: left;">jina-embed-v5-text-nano</td>
<td style="text-align: center;">212M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">65.5</td>
<td style="text-align: center;">57.7</td>
<td style="text-align: center;">67.7</td>
<td style="text-align: center;">69.2</td>
<td style="text-align: center;">52.7</td>
<td style="text-align: center;">0.0</td>
<td style="text-align: center;"><strong>41.3</strong></td>
<td style="text-align: center;">81.9</td>
<td style="text-align: center;">64.6</td>
<td style="text-align: center;">63.3</td>
<td style="text-align: center;"><strong>78.2</strong></td>
</tr>
<tr>
<td style="text-align: left;">multilingual-e5-large-instruct</td>
<td style="text-align: center;">560M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">63.2</td>
<td style="text-align: center;">55.1</td>
<td style="text-align: center;">80.1</td>
<td style="text-align: center;">64.9</td>
<td style="text-align: center;">50.7</td>
<td style="text-align: center;">-0.4</td>
<td style="text-align: center;">23.0</td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;">62.6</td>
<td style="text-align: center;">57.1</td>
<td style="text-align: center;">76.8</td>
</tr>
<tr>
<td style="text-align: left;">F2LLM-v2-0.6B</td>
<td style="text-align: center;">596M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">62.7</td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;">70.3</td>
<td style="text-align: center;">64.1</td>
<td style="text-align: center;"><strong>56.6</strong></td>
<td style="text-align: center;">1.4</td>
<td style="text-align: center;">25.2</td>
<td style="text-align: center;">79.0</td>
<td style="text-align: center;"><strong>65.1</strong></td>
<td style="text-align: center;">59.3</td>
<td style="text-align: center;">74.2</td>
</tr>
<tr>
<td style="text-align: left;">embeddinggemma-300m</td>
<td style="text-align: center;">308M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">61.1</td>
<td style="text-align: center;">54.3</td>
<td style="text-align: center;">64.4</td>
<td style="text-align: center;">60.9</td>
<td style="text-align: center;">51.2</td>
<td style="text-align: center;"><strong>5.6</strong></td>
<td style="text-align: center;">24.7</td>
<td style="text-align: center;">81.4</td>
<td style="text-align: center;">63.2</td>
<td style="text-align: center;">62.5</td>
<td style="text-align: center;">74.7</td>
</tr>
<tr>
<td style="text-align: left;">BidirLM-0.6B-Embedding</td>
<td style="text-align: center;">596M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">60.4</td>
<td style="text-align: center;">52.9</td>
<td style="text-align: center;">67.6</td>
<td style="text-align: center;">62.5</td>
<td style="text-align: center;">49.5</td>
<td style="text-align: center;">1.2</td>
<td style="text-align: center;">24.1</td>
<td style="text-align: center;">78.4</td>
<td style="text-align: center;">62.7</td>
<td style="text-align: center;">59.1</td>
<td style="text-align: center;">70.7</td>
</tr>
<tr>
<td style="text-align: left;">F2LLM-v2-330M</td>
<td style="text-align: center;">334M</td>
<td style="text-align: center;">896</td>
<td style="text-align: center;">60.8</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;">69.8</td>
<td style="text-align: center;">61.7</td>
<td style="text-align: center;">54.7</td>
<td style="text-align: center;">-1.7</td>
<td style="text-align: center;">24.6</td>
<td style="text-align: center;">77.8</td>
<td style="text-align: center;">63.3</td>
<td style="text-align: center;">56.5</td>
<td style="text-align: center;">72.7</td>
</tr>
<tr>
<td style="text-align: left;">jina-embeddings-v3</td>
<td style="text-align: center;">572M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">58.4</td>
<td style="text-align: center;">50.7</td>
<td style="text-align: center;">65.3</td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;">45.6</td>
<td style="text-align: center;">-1.3</td>
<td style="text-align: center;">18.4</td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;">57.1</td>
<td style="text-align: center;">55.8</td>
<td style="text-align: center;">77.1</td>
</tr>
<tr>
<td style="text-align: left;">nomic-embed-text-v2-moe</td>
<td style="text-align: center;">475M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">57.6</td>
<td style="text-align: center;">49.6</td>
<td style="text-align: center;">60.7</td>
<td style="text-align: center;">60.4</td>
<td style="text-align: center;">44.5</td>
<td style="text-align: center;">-3.9</td>
<td style="text-align: center;">19.6</td>
<td style="text-align: center;">76.3</td>
<td style="text-align: center;">60.3</td>
<td style="text-align: center;">57.2</td>
<td style="text-align: center;">71.0</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 14: Performance of top-ranking models under 1B parameters on MTEB(English, v2).</caption>
<tbody>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Task)</strong></td>
<td style="text-align: center;"><strong>Mean</strong><br />
<strong>(Type)</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">Pair<br />
Class.</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Model Name</td>
<td style="text-align: center;">Parameters</td>
<td style="text-align: center;">Dim.</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Class.</span></td>
<td style="text-align: center;"><span>Clus.</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><span>Rerank.</span></td>
<td style="text-align: center;"><span>Retrieval</span></td>
<td style="text-align: center;"><span>STS</span></td>
<td style="text-align: center;"><span>Summ.</span></td>
</tr>
<tr>
<td style="text-align: left;"><span>EmbeddingGemma 2</span></td>
<td style="text-align: center;">271M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">68.5</td>
<td style="text-align: center;">63.9</td>
<td style="text-align: center;">88.8</td>
<td style="text-align: center;">55.4</td>
<td style="text-align: center;">86.4</td>
<td style="text-align: center;">46.3</td>
<td style="text-align: center;">51.7</td>
<td style="text-align: center;">83.2</td>
<td style="text-align: center;">35.1</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">68.4</td>
<td style="text-align: center;">63.9</td>
<td style="text-align: center;">88.7</td>
<td style="text-align: center;">55.3</td>
<td style="text-align: center;">86.4</td>
<td style="text-align: center;">46.3</td>
<td style="text-align: center;">51.6</td>
<td style="text-align: center;">83.3</td>
<td style="text-align: center;">35.6</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">256</td>
<td style="text-align: center;">67.8</td>
<td style="text-align: center;">63.3</td>
<td style="text-align: center;">88.5</td>
<td style="text-align: center;">55.5</td>
<td style="text-align: center;">86.1</td>
<td style="text-align: center;">45.9</td>
<td style="text-align: center;">49.4</td>
<td style="text-align: center;">83.1</td>
<td style="text-align: center;">34.8</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">128</td>
<td style="text-align: center;">65.7</td>
<td style="text-align: center;">61.5</td>
<td style="text-align: center;">87.6</td>
<td style="text-align: center;">54.3</td>
<td style="text-align: center;">85.3</td>
<td style="text-align: center;">45.7</td>
<td style="text-align: center;">43.7</td>
<td style="text-align: center;">82.5</td>
<td style="text-align: center;">31.4</td>
</tr>
<tr>
<td style="text-align: left;">jina-embed-v5-text-nano</td>
<td style="text-align: center;">212M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">71.1</td>
<td style="text-align: center;"><strong>65.2</strong></td>
<td style="text-align: center;"><strong>90.1</strong></td>
<td style="text-align: center;">53.5</td>
<td style="text-align: center;">84.7</td>
<td style="text-align: center;">49.2</td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;"><strong>88.3</strong></td>
<td style="text-align: center;">31.9</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-0.6B</td>
<td style="text-align: center;">596M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">70.5</td>
<td style="text-align: center;">64.7</td>
<td style="text-align: center;">84.6</td>
<td style="text-align: center;">54.1</td>
<td style="text-align: center;">84.4</td>
<td style="text-align: center;">48.2</td>
<td style="text-align: center;">61.8</td>
<td style="text-align: center;">86.6</td>
<td style="text-align: center;">33.4</td>
</tr>
<tr>
<td style="text-align: left;">Yuan-embedding-2.0-en</td>
<td style="text-align: center;">596M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;"><strong>71.7</strong></td>
<td style="text-align: center;"><strong>65.2</strong></td>
<td style="text-align: center;">84.4</td>
<td style="text-align: center;">51.7</td>
<td style="text-align: center;">82.0</td>
<td style="text-align: center;"><strong>53.3</strong></td>
<td style="text-align: center;"><strong>70.7</strong></td>
<td style="text-align: center;">84.9</td>
<td style="text-align: center;">29.7</td>
</tr>
<tr>
<td style="text-align: left;">embeddinggemma-300m</td>
<td style="text-align: center;">308M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">69.7</td>
<td style="text-align: center;">65.1</td>
<td style="text-align: center;">87.6</td>
<td style="text-align: center;"><strong>56.6</strong></td>
<td style="text-align: center;">87.3</td>
<td style="text-align: center;">47.4</td>
<td style="text-align: center;">55.7</td>
<td style="text-align: center;">83.6</td>
<td style="text-align: center;"><strong>37.6</strong></td>
</tr>
<tr>
<td style="text-align: left;">Nano-Em1-0.6B-v2.1</td>
<td style="text-align: center;">596M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;">64.1</td>
<td style="text-align: center;">87.6</td>
<td style="text-align: center;">55.4</td>
<td style="text-align: center;"><strong>89.9</strong></td>
<td style="text-align: center;">49.5</td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;">85.4</td>
<td style="text-align: center;">34.2</td>
</tr>
<tr>
<td style="text-align: left;">Tarka-Embedding-350M-V1</td>
<td style="text-align: center;">354M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">69.3</td>
<td style="text-align: center;">63.3</td>
<td style="text-align: center;">88.4</td>
<td style="text-align: center;">55.7</td>
<td style="text-align: center;">84.0</td>
<td style="text-align: center;">47.8</td>
<td style="text-align: center;">55.1</td>
<td style="text-align: center;">84.6</td>
<td style="text-align: center;">27.4</td>
</tr>
<tr>
<td style="text-align: left;">Giga-Embeddings-instruct</td>
<td style="text-align: center;">484M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">69.5</td>
<td style="text-align: center;">64.4</td>
<td style="text-align: center;">90.0</td>
<td style="text-align: center;">55.2</td>
<td style="text-align: center;">84.8</td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;">56.3</td>
<td style="text-align: center;">82.3</td>
<td style="text-align: center;">34.1</td>
</tr>
<tr>
<td style="text-align: left;">GIST-large-Embedding-v0</td>
<td style="text-align: center;">335M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">66.3</td>
<td style="text-align: center;">62.0</td>
<td style="text-align: center;">78.9</td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">86.7</td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">54.5</td>
<td style="text-align: center;">84.4</td>
<td style="text-align: center;">31.5</td>
</tr>
<tr>
<td style="text-align: left;">UltraBERT-Embed-150M</td>
<td style="text-align: center;">151M</td>
<td style="text-align: center;">768</td>
<td style="text-align: center;">67.2</td>
<td style="text-align: center;">62.8</td>
<td style="text-align: center;">81.7</td>
<td style="text-align: center;">49.7</td>
<td style="text-align: center;">85.3</td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;">57.2</td>
<td style="text-align: center;">83.0</td>
<td style="text-align: center;">34.9</td>
</tr>
<tr>
<td style="text-align: left;">mxbai-embed-large-v1</td>
<td style="text-align: center;">335M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">66.3</td>
<td style="text-align: center;">62.0</td>
<td style="text-align: center;">79.1</td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;">87.2</td>
<td style="text-align: center;">48.1</td>
<td style="text-align: center;">55.4</td>
<td style="text-align: center;">84.4</td>
<td style="text-align: center;">32.6</td>
</tr>
<tr>
<td style="text-align: left;">UAE-Large-V1</td>
<td style="text-align: center;">335M</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">66.4</td>
<td style="text-align: center;">61.8</td>
<td style="text-align: center;">79.1</td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;">87.2</td>
<td style="text-align: center;">48.4</td>
<td style="text-align: center;">55.9</td>
<td style="text-align: center;">84.4</td>
<td style="text-align: center;">30.1</td>
</tr>
</tbody>
</table>

# C Full Results

| Task Name                                  | Performance |
|:-------------------------------------------|:-----------:|
| AILAStatutes                               |    32.44    |
| AfriSentiClassification                    |    45.67    |
| AlloProfClusteringS2S.v2                   |    52.31    |
| AlloprofReranking                          |    76.92    |
| AmazonCounterfactualClassification         |    85.83    |
| ArXivHierarchicalClusteringP2P             |    63.42    |
| ArXivHierarchicalClusteringS2S             |    60.59    |
| ArguAna                                    |    59.88    |
| ArmenianParaphrasePC                       |    93.36    |
| BUCC.v2                                    |    98.50    |
| BelebeleRetrieval                          |    71.91    |
| BibleNLPBitextMining                       |    12.27    |
| BigPatentClustering.v2                     |    33.31    |
| BiorxivClusteringP2P.v2                    |    48.83    |
| BornholmBitextMining                       |    49.41    |
| BrazilianToxicTweetsClassification         |    28.35    |
| BulgarianStoreReviewSentimentClassfication |    68.68    |
| CEDRClassification                         |    50.38    |
| CLSClusteringP2P.v2                        |    39.91    |
| CSFDSKMovieReviewSentimentClassification   |    35.08    |
| CTKFactsNLI                                |    78.55    |
| CataloniaTweetClassification               |    51.66    |
| Core17InstructionRetrieval                 |    4.34     |
| CovidRetrieval                             |    77.22    |
| CyrillicTurkicLangClassification           |    68.49    |
| CzechProductReviewSentimentClassification  |    58.35    |
| DBpediaClassification                      |    91.83    |
| DalajClassification                        |    50.30    |
| DiaBlaBitextMining                         |    81.71    |
| EstonianValenceClassification              |    38.59    |
| FaroeseSTS                                 |    71.58    |
| FilipinoShopeeReviewsClassification        |    37.17    |
| FinParaSTS                                 |    24.57    |
| FinancialPhrasebankClassification          |    83.89    |
| FloresBitextMining                         |    54.89    |
| GermanSTSBenchmark                         |    83.14    |
| GreekLegalCodeClassification               |    35.42    |
| GujaratiNewsClassification                 |    87.44    |
| HALClusteringS2S.v2                        |    28.35    |
| HagridRetrieval                            |    99.10    |
| IN22GenBitextMining                        |    73.59    |
| IndicCrosslingualSTS                       |    42.92    |
| IndicGenBenchFloresBitextMining            |    86.74    |
| IndicLangClassification                    |    85.49    |
| IndonesianIdClickbaitClassification        |    64.53    |
| IsiZuluNewsClassification                  |    24.76    |
| ItaCaseholdClassification                  |    69.09    |
| JSICK                                      |    84.23    |
| KorHateSpeechMLClassification              |    11.58    |
| KorSarcasmClassification                   |    59.80    |
| KurdishSentimentClassification             |    64.04    |
| LEMBPasskeyRetrieval                       |    54.25    |
| LegalBenchCorporateLobbying                |    93.02    |
| MIRACLRetrievalHardNegatives               |    66.11    |
| MLQARetrieval                              |    76.82    |
| MacedonianTweetSentimentClassification     |    57.97    |
| MalteseNewsClassification                  |    30.94    |
| MasakhaNEWSClassification                  |    75.70    |
| MasakhaNEWSClusteringS2S                   |    46.02    |
| MassiveIntentClassification                |    61.52    |
| MedrxivClusteringP2P.v2                    |    43.13    |
| MultiEURLEXMultilabelClassification        |    4.78     |
| MultiHateClassification                    |    57.64    |
| NTREXBitextMining                          |    73.97    |
| NepaliNewsClassification                   |    95.46    |
| News21InstructionRetrieval                 |    5.10     |

Table 15: Results of EmbeddingGemma 2 on MTEB(Multilingual, v2).

| Task Name                                | Performance |
|:-----------------------------------------|:-----------:|
| NollySentiBitextMining                   |    37.21    |
| NordicLangClassification                 |    65.88    |
| NorwegianCourtsBitextMining              |    92.98    |
| NusaParagraphEmotionClassification       |    45.05    |
| NusaTranslationBitextMining              |    71.37    |
| NusaX-senti                              |    68.86    |
| NusaXBitextMining                        |    67.19    |
| OdiaNewsClassification                   |    72.81    |
| OpusparcusPC                             |    92.38    |
| PAC                                      |    67.16    |
| PawsXPairClassification                  |    56.38    |
| PlscClusteringP2P.v2                     |    72.46    |
| PoemSentimentClassification              |    57.04    |
| PolEmo2.0-OUT                            |    58.10    |
| PpcPC                                    |    88.46    |
| PunjabiNewsClassification                |    82.87    |
| RTE3                                     |    86.63    |
| Robust04InstructionRetrieval             |    -0.75    |
| RomaniBibleClustering                    |    40.46    |
| RuBQReranking                            |    71.05    |
| SCIDOCS                                  |    18.14    |
| SIB200ClusteringS2S                      |    26.40    |
| SICK-R                                   |    82.19    |
| STS12                                    |    77.82    |
| STS13                                    |    86.48    |
| STS14                                    |    82.75    |
| STS15                                    |    88.45    |
| STS17                                    |    85.79    |
| STS22.v2                                 |    69.91    |
| STSB                                     |    81.34    |
| STSBenchmark                             |    87.48    |
| STSES                                    |    81.24    |
| ScalaClassification                      |    50.12    |
| SemRel24STS                              |    65.43    |
| SentimentAnalysisHindi                   |    68.23    |
| SinhalaNewsClassification                |    69.54    |
| SiswatiNewsClassification                |    55.88    |
| SlovakMovieReviewSentimentClassification |    78.44    |
| SpartQA                                  |    14.56    |
| SprintDuplicateQuestions                 |    96.50    |
| StackExchangeClustering.v2               |    91.55    |
| StackOverflowQA                          |    89.08    |
| StatcanDialogueDatasetRetrieval          |    45.01    |
| SwahiliNewsClassification                |    61.29    |
| SwednClusteringP2P                       |    42.72    |
| SwissJudgementClassification             |    57.68    |
| T2Reranking                              |    66.64    |
| TERRa                                    |    57.02    |
| TRECCOVID                                |    79.33    |
| Tatoeba                                  |    54.18    |
| TempReasonL1                             |    1.32     |
| ToxicConversationsClassification         |    91.03    |
| TswanaNewsClassification                 |    32.61    |
| TweetTopicSingleClassification           |    73.01    |
| TwitterHjerneRetrieval                   |    68.69    |
| TwitterURLCorpus                         |    86.83    |
| VoyageMMarcoReranking                    |    61.78    |
| WebLINXCandidatesReranking               |    12.79    |
| WikiCitiesClustering                     |    89.59    |
| WikiClusteringP2P.v2                     |    27.05    |
| WikipediaRerankingMultilingual           |    88.38    |
| WikipediaRetrievalMultilingual           |    89.47    |
| WinoGrande                               |    57.93    |
| XNLI                                     |    75.95    |
| indonli                                  |    54.59    |

Table 15: Results of EmbeddingGemma 2 on MTEB(Multilingual, v2).

| Task Name                              | Performance |
|:---------------------------------------|:-----------:|
| AmazonCounterfactualClassification     |    91.10    |
| ArXivHierarchicalClusteringP2P         |    63.66    |
| ArXivHierarchicalClusteringS2S         |    60.59    |
| ArguAna                                |    59.95    |
| AskUbuntuDupQuestions                  |    60.61    |
| BIOSSES                                |    85.33    |
| Banking77Classification                |    92.27    |
| BiorxivClusteringP2P.v2                |    48.85    |
| CQADupstackGamingRetrieval             |    56.90    |
| CQADupstackUnixRetrieval               |    42.16    |
| ClimateFEVERHardNegatives              |    23.08    |
| FEVERHardNegatives                     |    81.65    |
| FiQA2018                               |    32.47    |
| HotpotQAHardNegatives                  |    78.25    |
| ImdbClassification                     |    91.03    |
| MTOPDomainClassification               |    98.74    |
| MassiveIntentClassification            |    88.41    |
| MassiveScenarioClassification          |    91.66    |
| MedrxivClusteringP2P.v2                |    42.86    |
| MedrxivClusteringS2S.v2                |    39.54    |
| MindSmallReranking                     |    32.05    |
| SCIDOCS                                |    18.16    |
| SICK-R                                 |    82.20    |
| STS12                                  |    77.82    |
| STS13                                  |    86.48    |
| STS14                                  |    82.75    |
| STS15                                  |    88.46    |
| STS17                                  |    91.08    |
| STS22.v2                               |    67.42    |
| STSBenchmark                           |    87.48    |
| SprintDuplicateQuestions               |    96.50    |
| StackExchangeClustering.v2             |    91.79    |
| StackExchangeClusteringP2P.v2          |    48.23    |
| SummEvalSummarization.v2               |    35.11    |
| TRECCOVID                              |    79.33    |
| Touche2020Retrieval.v3                 |    44.70    |
| ToxicConversationsClassification       |    91.03    |
| TweetSentimentExtractionClassification |    66.44    |
| TwentyNewsgroupsClustering.v2          |    48.05    |
| TwitterSemEval2015                     |    75.83    |
| TwitterURLCorpus                       |    86.83    |

Table 16: Results of EmbeddingGemma 2 on MTEB(English, v2) (left) and MTEB(Code) (right).

| Task Name                  | Performance |
|:---------------------------|:-----------:|
| AppsRetrieval              |    89.19    |
| COIRCodeSearchNetRetrieval |    86.89    |
| CodeEditSearchRetrieval    |    80.52    |
| CodeFeedbackMT             |    85.60    |
| CodeFeedbackST             |    82.16    |
| CodeSearchNetCCRetrieval   |    93.84    |
| CodeSearchNetRetrieval     |    90.85    |
| CodeTransOceanContest      |    84.55    |
| CodeTransOceanDL           |    35.60    |
| CosQA                      |    53.34    |
| StackOverflowQA            |    89.08    |
| SyntheticText2SQL          |    72.47    |

Table 16: Results of EmbeddingGemma 2 on MTEB(English, v2) (left) and MTEB(Code) (right).

| Task Name                         | Performance |
|:----------------------------------|:-----------:|
| BeijingOpera                      |    81.37    |
| BirdCLEF                          |    16.00    |
| CREMADPairClassification          |    52.50    |
| CREMA_D                           |    19.67    |
| CREMA_DClustering                 |    0.57     |
| ClothoT2ARetrieval                |    10.71    |
| CommonLanguageAgeDetection        |    17.59    |
| CommonVoiceMini21T2ARetrieval     |    93.26    |
| FSD2019Kaggle                     |    38.72    |
| FleursT2ARetrieval                |    97.32    |
| GTZANAudioReranking               |    68.48    |
| GTZANGenre                        |    58.00    |
| GigaSpeechT2ARetrieval            |    82.03    |
| IEMOCAPGender                     |    66.40    |
| JamAltArtistA2ARetrieval          |    55.55    |
| JamAltLyricA2TRetrieval           |    64.01    |
| MACST2ARetrieval                  |    6.36     |
| MInDS14                           |    90.30    |
| MridinghamTonic                   |    32.89    |
| NMSQAPairClassification           |    98.12    |
| RavdessZeroshot                   |    13.96    |
| SIBFLEURS                         |    54.53    |
| SpeechCommandsZeroshotv0.02       |    96.86    |
| SpokenSQuADT2ARetrieval           |    72.33    |
| UrbanSound8KT2ARetrieval          |    0.47     |
| VehicleSoundClustering            |    11.31    |
| VoxCelebSA                        |    45.17    |
| VoxPopuliAccentPairClassification |    51.71    |
| VoxPopuliGenderClustering         |    0.40     |
| VoxPopuliLanguageID               |    99.60    |

Table 17: Results of EmbeddingGemma 2 on MAEB (left) and MSEB(Retrieval) (right).

|                        |                 | Performance (MRR@10) |       |
|:-----------------------|----------------:|:--------------------:|:-----:|
| 3-4 Language           |         In-Lang |      Cross-Lang      |       |
| Arabic (Egypt)         |         (ar-EG) |        75.51         | 75.45 |
| Arabic (Gulf)          |     (ar-x-gulf) |        77.02         | 77.61 |
| Arabic (Levant)        |   (ar-x-levant) |        78.60         | 78.47 |
| Arabic (Maghreb)       | (ar-x-maghrebi) |        73.31         | 72.54 |
| Bengali (Bangladesh)   |         (bn-BD) |        79.19         | 79.06 |
| Bengali (India)        |         (bn-IN) |        80.01         | 80.17 |
| English (Australia)    |         (en-AU) |        74.26         |  \-   |
| English (UK)           |         (en-GB) |        68.29         |  \-   |
| English (India)        |         (en-IN) |        72.78         |  \-   |
| English (Philippines)  |         (en-PH) |        68.94         |  \-   |
| English (US)           |         (en-US) |        72.30         |  \-   |
| Finnish (Finland)      |         (fi-FI) |        48.55         | 48.40 |
| Gujarati (India)       |         (gu-IN) |          \-          | 62.58 |
| Hindi (India)          |         (hi-IN) |          \-          | 65.27 |
| Indonesian (Indonesia) |         (id-ID) |        75.24         |  \-   |
| Japanese (Japan)       |         (ja-JP) |          \-          | 67.09 |
| Kannada (India)        |         (kn-IN) |          \-          | 61.26 |
| Korean (South Korea)   |         (ko-KR) |        62.45         | 73.09 |
| Malayalam (India)      |         (ml-IN) |          \-          | 61.63 |
| Marathi (India)        |         (mr-IN) |          \-          | 62.42 |
| Russian (Russia)       |         (ru-RU) |        65.24         | 80.79 |
| Swahili                |            (sw) |        65.35         |  \-   |
| Tamil (India)          |         (ta-IN) |          \-          | 54.11 |
| Telugu (India)         |         (te-IN) |        80.74         | 69.85 |
| Urdu (India)           |         (ur-IN) |          \-          | 59.24 |
| Urdu (Pakistan)        |         (ur-PK) |          \-          | 56.81 |

Table 17: Results of EmbeddingGemma 2 on MAEB (left) and MSEB(Retrieval) (right).

| Task Name                | Performance |
|:-------------------------|:-----------:|
| AROCocoOrder             |    57.00    |
| AROFlickrOrder           |    56.12    |
| AROVisualAttribution     |    77.97    |
| AROVisualRelation        |    56.93    |
| BLINKIT2IMultiChoice     |    75.87    |
| CIFAR100ZeroShot         |    75.61    |
| CIRRIT2IRetrieval        |    22.12    |
| CUB200I2IRetrieval       |    78.84    |
| CVBenchCount             |    59.77    |
| CVBenchDepth             |    52.67    |
| CVBenchDistance          |    53.67    |
| CVBenchRelation          |    53.39    |
| Country211               |    20.83    |
| Country211ZeroShot       |    22.73    |
| DTD                      |    77.50    |
| EuroSAT                  |    85.90    |
| FER2013ZeroShot          |    61.80    |
| FGVCAircraftZeroShot     |    45.21    |
| Fashion200kI2TRetrieval  |    15.32    |
| Food101ZeroShot          |    81.58    |
| GTSRB                    |    82.86    |
| HatefulMemesI2TRetrieval |    78.21    |
| ImageCoDe                |    14.16    |
| ImageNetDog15Clustering  |    91.39    |
| InfoSeekIT2TRetrieval    |    13.87    |
| NIGHTSI2IRetrieval       |    26.16    |

Table 18: Results of EmbeddingGemma 2 on MIEB(lite).

| Task Name                       | Performance |
|:--------------------------------|:-----------:|
| OVENIT2TRetrieval               |    16.00    |
| OxfordPets                      |    93.32    |
| OxfordPetsZeroShot              |    90.81    |
| PatchCamelyon                   |    69.34    |
| RESISC45                        |    89.76    |
| RP2kI2IRetrieval                |    73.74    |
| STS13VisualSTS                  |    77.31    |
| STS15VisualSTS                  |    85.67    |
| SUN397                          |    75.13    |
| StanfordCarsZeroShot            |    91.17    |
| TinyImageNetClustering          |    71.26    |
| VQA2IT2TRetrieval               |    16.60    |
| VidoreDocVQARetrieval           |    39.81    |
| VidoreInfoVQARetrieval          |    77.34    |
| VidoreShiftProjectRetrieval     |    65.31    |
| VidoreSyntheticDocQAAIRetrieval |    87.76    |
| VidoreTabfquadRetrieval         |    91.33    |
| VidoreTatdqaRetrieval           |    42.26    |
| VisualNewsI2TRetrieval          |    16.94    |
| VisualSTS-b-Multilingual        |    75.59    |
| VisualSTS17Multilingual         |    77.95    |
| WITT2IRetrieval                 |    65.31    |
| WebQAT2ITRetrieval              |    64.00    |
| Winoground                      |    12.00    |
| XM3600T2IRetrieval              |    65.45    |

Table 18: Results of EmbeddingGemma 2 on MIEB(lite).

| Task Name              | Performance |
|:-----------------------|:-----------:|
| A-OKVQA                |    35.20    |
| ActivityNetQA          |    52.10    |
| Breakfast              |    35.57    |
| CIRR                   |    40.10    |
| Charades-STA           |    25.58    |
| ChartQA                |    18.90    |
| Country211             |    18.50    |
| DiDeMo                 |    52.49    |
| DocVQA                 |    51.50    |
| EDIS                   |    80.70    |
| EgoSchema              |    56.60    |
| FashionIQ              |    27.90    |
| GQA                    |    61.40    |
| HMDB51                 |    55.30    |
| HatefulMemes           |    51.40    |
| ImageNet-1K            |    65.00    |
| ImageNet-A             |    39.80    |
| ImageNet-R             |    87.40    |
| InfographicsVQA        |    22.70    |
| K700                   |    54.70    |
| MMLongBench-doc        |    45.08    |
| MMLongBench-page-fixed |    46.34    |
| MSCOCO                 |    63.20    |
| MSCOCO_i2t             |    72.80    |
| MSCOCO_t2i             |    77.70    |
| MSR-VTT                |    50.90    |
| MSVD                   |    67.46    |
| MVBench                |    43.80    |
| MomentSeeker           |    47.88    |
| N24News                |    38.10    |
| NExTQA                 |    52.74    |
| NIGHTS                 |    66.70    |
| OK-VQA                 |    43.40    |
| OVEN                   |    68.00    |
| ObjectNet              |    65.50    |
| Place365               |    35.30    |
| QVHighlight            |    78.21    |
| RefCOCO                |    82.90    |
| RefCOCO-Matching       |    72.40    |

Table 19: Results of EmbeddingGemma 2 on MMEB-v2.

| Task Name                                     | Performance |
|:----------------------------------------------|:-----------:|
| SUN397                                        |    67.50    |
| ScienceQA                                     |    26.90    |
| SmthSmthV2                                    |    59.80    |
| TextVQA                                       |    74.10    |
| UCF101                                        |    75.90    |
| VATEX                                         |    48.06    |
| VOC2007                                       |    75.20    |
| ViDoRe_arxivqa                                |    70.56    |
| ViDoRe_biomedical_lectures_v2_multilingual    |    46.99    |
| ViDoRe_docvqa                                 |    36.60    |
| ViDoRe_economics_reports_v2_multilingual      |    53.81    |
| ViDoRe_esg_reports_human_labeled_v2           |    78.22    |
| ViDoRe_esg_reports_v2_multilingual            |    54.25    |
| ViDoRe_infovqa                                |    78.79    |
| ViDoRe_shiftproject                           |    63.54    |
| ViDoRe_syntheticDocQA_artificial_intelligence |    81.78    |
| ViDoRe_syntheticDocQA_energy                  |    78.67    |
| ViDoRe_syntheticDocQA_government_reports      |    81.87    |
| ViDoRe_syntheticDocQA_healthcare_industry     |    87.60    |
| ViDoRe_tabfquad                               |    91.62    |
| ViDoRe_tatdqa                                 |    34.75    |
| ViDoSeek-doc                                  |    79.50    |
| ViDoSeek-page-fixed                           |    82.29    |
| Video-MME                                     |    37.89    |
| VisDial                                       |    76.50    |
| VisRAG_ArxivQA                                |    68.14    |
| VisRAG_ChartQA                                |    72.33    |
| VisRAG_InfoVQA                                |    83.26    |
| VisRAG_MP-DocVQA                              |    67.67    |
| VisRAG_PlotQA                                 |    55.52    |
| VisRAG_SlideVQA                               |    89.08    |
| Visual7W                                      |    38.50    |
| Visual7W-Pointing                             |    91.00    |
| VisualNews_i2t                                |    60.00    |
| VisualNews_t2i                                |    58.50    |
| VizWiz                                        |    46.40    |
| WebQA                                         |    89.70    |
| Wiki-SS-NQ                                    |    71.40    |
| YouCook2                                      |    17.08    |

Table 19: Results of EmbeddingGemma 2 on MMEB-v2.

# Contributions and Acknowledgements

**Core Contributors** ($^*$: equal contributions)\
Henrique Schechter Vera$^*$\
Sahil Dua$^*$\
Jovan Andonov\
Sara Smoot\
Sebastian Russo\
Ivan Llanos\
Max Matveev\
Jae Hyeon Yoo\
Kat Black\
**Contributors**\
Shih-Cheng Huang\
Josiah Aklilu\
Maarten Grootendorst\
Omar Sanseviero\
Chandramouli Amarnath\
Ian Ballantyne\
Zhe Li\
Daniel Salz\
Ibrahim Alabdulmohsin\
Ilya Philippov\
Kristen Quan\
Glenn Cameron\
Edouard Yvinec\
Luciano Martins\
Doug Reid\
Sindhu Raghuram Panyam\
Weiyi Wang\
Hengxuan Ying\
Madhuri Shanbhogue\
Tanmaya Dabral\
Shanfeng Zhang\
Juyeong Ji\
Renjie Wu\
Joe Zou\
Xu Chen\
Yunan Zhang\
Yu-Hui Chen\
Matthew Soulanille\
Vinod Mamillapalli\
Yi-Chun Kuo\
Wai Hon Law\
Matt Kreileder\
Alice Zheng\
Suril Shah\
Mogan Shieh\
Pooja Consul\
**Gemini Embedding** *(alphabetical order)*\
Alberto Montes\
Andreas Hess\
Andres Sevilla\
Babak Samari\
Brendan McCloskey\
Brian Potetz\
Daniel Cer\
Dilip Kumar Margam\
Feodor Beloborodov\
Georgios Kathareios\
Gustavo Hernández Ábrego\
Hesen Zhang\
Ji Ma\
Jianan Lu\
Jiaxing Wu\
Keegan Mosley\
Paul Suganthan\
Rui Meng\
Shen Gao\
Shengcao Cao\
Wing Lowe\
Yi-Ting Chen\
Yichang Chen\
Zhongli Ding\
**Leadership**\
Kendra Byrne\
Cormac Brick\
Olivier Lacombe\
Qin Yin\
Tris Warkentin\
Armand Joulin\
Mojtaba Seyedhosseini\
Tom Duerig\
**Acknowledgements**\
Anand Rao, Raushan Turganbay, Anton Vlasjuk, Tom Aarsen, Srinivasan (Cheenu) Venkatachary, Tomáš Ižo, Raia Hadsell, Zoubin Ghahramani

[^1]: Our model is available at <https://ai.google.dev/gemma/docs/embeddinggemma>.
