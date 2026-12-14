---
id: google:gemini-embedding-2
title: Gemini Embedding 2: A Native Multimodal Embedding Model from Gemini
source_url: https://arxiv.org/abs/2605.27295v1
source_sha256: f8844b01afdea7eaeaa0abd3f89f01c3e311cc505f1d83e4cd58e193c8cf76e7
arxiv_id: 2605.27295
arxiv_version: v1
arxiv_eprint_sha256: 711b63f551d1633565c7e287cd1d09d2911a0cda51668bf75c5d0e9baafa0a4e
arxiv_main_tex: main.tex
---
# Gemini Embedding 2: A Native Multimodal Embedding Model from Gemini

Madhuri Shanbhogue, Zhe Li, Shanfeng Zhang, Gustavo Hernández Ábrego, Shih-Cheng Huang, Aashi Jain, Daniel Salz, Sonam Goenka, Chaitra Hegde, Ji Ma, Feiyang Chen, Jiaxing Wu, Tanmaya Dabral, Babak Samari, Kevin Poulet, Daniel Cer, Kaifeng Chen, Paul Suganathan, Hui Hui, Jovan Andonov, Philippe Schlattner, Jay Han, Iftekhar Naim, Wing Lowe, Vladimir Pchelin, Albert Yang, Yi-Ting Chen, Zhongli Ding, Grace Zhang, Georg Heigold, Yichang Chen, Antoine Reveillon, Brendan Mccloskey, Wenlei Zhou, Dahun Kim, Rui Meng, Emma Wang, Jack Zheng, Halley Fede, Zhen Yang, Keegan Mosley, Brian Potetz, Sahil Dua, Henrique Schechter Vera, Shen Gao, Hesen Zhang, Andreas Hess, Hengxuan Ying, Alberto Montes, Karan Gill, Min Choi, Sebastian Russo, Anja Hauth, Jinhyuk Lee, Michael Boratko, Megan Barnes, Vikram Rao, Claudiu Musat, Cyril Allauzen, Ehsan Variani, Shankar Kumar, Tom Bagby, Junyi Jiao, Yang Gu, Tengxin Li, Ayush Agrawal, Roberto Santana, Dev Nath, Stephen Karukas, Shuoxuan Han, Lucia Loher, Alice Twu, Nidhi Vyas, Siddharth Bhai, Frank Palma Gomez, Wangyuan Zhang, Chaoren Liu, Jizheng Yang, Steve Qiu, Shijie Zhang, Sujay Kulkarni, Sascha Rothe, Sean Nakamoto, Raphael Hoffmann, Zach Gleicher, Yunhsuan Sung, Qin Yin, Tom Duerig, Mojtaba Seyedhosseini

# 1 Introduction

Embedding models provide dense vector representations capturing semantic information that is crucial for adaptation in a wide range of downstream tasks. With foundational models being natively multimodal and powered with exceptionally growing capabilities, it is important to ensure embedding models capture semantic information within and across all modalities in a coherent manner. Such general-purpose embedding models will also enhance the performance across a broad spectrum of applications like video recommendations and document search which are rich in information across different modalities but since the contained modalities are not inherently homogenous, they can benefit from having rich semantic information from across all modalities.

Existing multimodal embedding models like CLIP \[38\], ALIGN \[21\], SigLIP 2 \[40\], CoCa \[44\] embed heterogenous modalities by using paired cross-modal data and training modality-specific encoders to encode them into a unified vector space. This late-fusion approach results in good unimodal and cross-modal capabilities but has a key limitation in handling mixed-modality inputs and lacks richness since it does not utilize interactions between modalities. With advances in Multimodal Large Language Models (MLLMs), it is now possible to achieve semantically richer embeddings enabled by the deep fusion of cross-modal interactions.

![](images/e30d51c3d2008c2ca52f0cf1763a135e3ef3af6233c834768953cfbb1f0e4103.webp)

Figure 1: Conceptual overview of the Gemini Embedding 2 workflow. The model natively processes heterogeneous inputs—text, images, video, audio, documents, and their combinations—mapping them into a single, unified high-dimensional vector space where cross-modal semantic relationships are preserved.

In this work, we introduce a generalizable multimodal embedding model that embeds video, audio, image, text modalities, and any arbitrary combination thereof into a single representation space. The multimodal Gemini Embedding 2 is trained by leveraging Gemini’s \[14\] capabilities and utilizing multi-task training with a diverse set of tasks resulting in a model that captures various interactions between modalities. Figure 1 shows a high-level representation of how multimodal Gemini Embedding 2 maps the heterogenous sources into a unified vector space. The curated set of tasks help the model generalize across a wide variety of enterprise use cases like document retrieval, video recommendation, audio-based search, and RAG applications \[26\]. Crucially, enabling the model to handle interleaved sequences of images, text, and video facilitates complex, novel retrieval paradigms—such as zeroing in on specific temporal events in a video using combined visual and textual prompts. Using Gemini’s capabilities we also show that native audio understanding and native multimodal understanding outperforms text-based alternatives like ASR or captioning.

![](images/c1ecea2853c6207cda3327c46e662ff249a50f1b5b5210d675a05a6b02994a41.webp)

Figure 2: Gemini Embedding 2 shows strong performance across multimodal retrieval tasks spanning image, text, video, and document modalities. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math>.

We evaluate comprehensively on a wide variety of benchmarks, both academic-focused and enterprise-focused. As shown in Figure 2, our model achieves state-of-the-art performance compared to other models. For evaluating the text embedding capabilities, we rely on the Massive Multilingual Text Embedding Benchmark (MMTEB) \[16\] which consists of multi-lingual tasks spanning key downstream embedding use cases like retrieval, clustering, classification, etc. Gemini Embedding 2 achieves state-of-the-art performance on multilingual and code surpassing existing models on the leaderboard. We demonstrate strong numbers on a broad range of cross-modal retrieval benchmarks like MSCOCO \[11\], Flickr30k \[37\], and MSR-VTT \[7\]. We also demonstrate the model’s ability to generalize to most multimodal retrieval tasks in general as well as specialized domains.

# 2 Related Work

#### Large Language Models as Text Embedders

The paradigm of text embedding models has matured from relying on purely encoder-only architectures (e.g., BERT \[15\], RoBERTa \[30\]) to utilizing decoder-only or massive LLM backbones. Models such as the BGE \[12\] series and E5 \[42\] established instruction-tuned representations, effectively unifying downstream tasks—like semantic search, clustering, and classification—into a single model via task-specific prefixes. Recognizing the rich semantic understanding capabilities of LLMs, recent research has focused heavily on LLM-augmented training and distillation. The Gecko model \[23\] demonstrated that lightweight, highly-efficient retrievers can be trained through a two-step distillation pipeline that leverages the vast knowledge of massive LLM teachers. Concurrently, NV-Embed \[25\] achieved strong performance on the MMTEB leaderboard \[35\] by transforming decoder-only LLMs into generalist embedders using instruction-tuned contrastive learning and the aggressive integration of synthetic, non-retrieval data. Gemini Embedding \[24\] demonstrated state-of-the-art performance on the MMTEB leaderboard due to utilizing synthetic data and excellent generalization to multilingual tasks through the powerful pre-training of Gemini.

#### Evolution of Multimodal Embedders

Early multimodal embedding paradigms, exemplified by dual-tower models like CLIP \[38\] and ALIGN \[21\], were limited by their reliance on narrow contrastive learning objectives over simple image–text pairs. Today, the field is gravitating towards multimodal architectures capable of mapping text, code, images, structured documents, audio, and video into a single, unified, continuous semantic space. Embedding models are trained by extending existing MLLMs for retrieval via multi-stage contrastive training thereby enabling excellent cross-modal retrieval capabilities. SAIL-Embedding \[29\] further illustrates this shift by employing a content-aware progressive training methodology mapping multimodal representations seamlessly into industrial recommendation environments (e.g., sequence-to-item prediction). Similarly, Amazon Nova MME \[2\] and SigLIP 2 \[40\] have demonstrated strong performance in unifying disparate modalities for cross-modal retrieval workflows.

#### Architectural Adaptations for Bidirectional Attention

While causal (autoregressive) LLMs excel in generative tasks, their inherently unidirectional attention mechanism imposes unnecessary limits when generating dense, context-aware embeddings. Several innovative frameworks have emerged to circumvent this limitation. MoCa \[13\] directly addresses this by introducing modality-aware continual pre-training, utilizing a joint reconstruction objective that denoises interleaved text and image inputs to force bidirectional context-aware reasoning on top of a causal backbone. Similarly, MM-Embed \[28\] tackles the problem of modality bias through modality-aware hard negative mining, ensuring that embedding models do not disproportionally favor text-to-text resonance at the expense of cross-modal relevance.

#### Adaptation to Enterprise Use Cases

With enterprise and agentic needs scaling to massive contexts and increasingly focused on documents, modern embedders are required to ingest vast informational payloads efficiently. Models utilize specialized visual-document processing (such as tiled mixtures of vision encoders) to embed complex PDFs, charts, and tables which causes the RAG system’s quality to be dependent on various parts of the processing pipeline like chunking strategies etc.

While these preceding architectures have successfully pushed the boundaries of multi-stage distillation, LLM backbone adaptation, and applications to enterprise use cases, they predominantly address these axes in isolation. Gemini Embedding 2 unifies these capabilities into a single model that spans a breadth of use cases across which the model can be used out-of-the-box.

# 3 Multimodal Gemini Embedding

In this section we provide technical details of the Multimodal Gemini Embedding 2 in terms of the model architecture, the objective function, and the training recipe.

## 3.1 Model Architecture

The Gemini Embedding 2 model is built to create holistic representations of inputs of different modalities and of inputs that combine such modalities. These representations can be used in diverse downstream tasks including retrieval, clustering, classification, and ranking. Gemini Embedding 2 leverages the multimodal and cross-modal power of Gemini to build such representations. The embedding model is initialized from Gemini and further fine-tuned with task-specific, modality-specific, and cross-modality training. This allows Gemini Embedding 2 to build representations on top of the vast knowledge already present in the Gemini parameters. In this sense, initializing Gemini Embedding 2 from Gemini can be understood as the “pre-training" stage of the embedding model.

Gemini Embedding 2 constructs representations in a manner similar to our previous Gemini Embedding model \[24\], but with the important difference that different modalities require different steps to convert the raw format into a sequence of tokens. In Gemini Embedding 2 we leverage Gemini to do these types of data and format conversions. In this way, the model can take as input raw images, video or audio in the formats natively supported by Gemini. After tokenization, an input sequence $\mathbf{T}$ of $L$ tokens is processed by $\mathcal M$, a transformer with bidirectional attention initialized from Gemini, producing a sequence of token embeddings $\mathbf{T}_\mathrm{embed} = \mathcal{M}(\mathbf{T}) \in \mathbb{R}^{L \times d_\mathcal{M}}$, where $d_\mathcal{M}$ is the transformer model dimension. To generate a single embedding representing all the information in the input, a pooler $\mathcal{P}$ is applied, $\mathbf{P}_\mathrm{embed} = \mathcal{P}(\mathbf{T}_\mathrm{embed}) \in \mathbb{R}^{d_\mathcal{M}}$. Prior research \[39\] demonstrated that simple pooling strategies can be effective in model adaptation. Therefore we choose mean pooling, and simply average the token embeddings along the sequence axis. Finally, a randomly initialized linear projection $\mathit{f}$ is applied to scale the embedding to the target dimension, $\mathbf{E} = \mathit{f}(\mathbf{P}_\mathrm{embed}) \in \mathbb{R}^{d}$, where $d$ is the output embedding dimension.

## 3.2 Training Objective

The multimodal nature of Gemini Embedding 2 requires a multi-task and multi-stage type of training. This way different modalities can be trained in separate tasks. We used a multitude of single-modality tasks, multimodal tasks, as well as cross-modal tasks.

Similar to our previous version \[24\], the multimodal Gemini Embedding 2 model was trained with a noise-contrastive estimation (NCE) loss with in-batch negatives \[36\]. The exact loss differs slightly depending on the task being trained. In general, a training example includes a query $q_i$, a positive target $p_i^+$ and (optionally) a hard negative target $p_{i}^-$. In text-only training tasks, each example also has a prescribed task string $t$, for example "question answering" or "fact checking", describing the nature of the task. During training, we randomly drop off the task string $t$ to augment the robustness of the model to different modality inputs where the task strings are not used. The query and passages are embedded as vectors in $\mathbb R^d$: $$\begin{equation}
    \mathbf q_i = f(\texttt{mean\_pool}(\mathcal M(t \oplus q_i))),\quad \mathbf p^\pm_i = f(\texttt{mean\_pool}(\mathcal M(p^\pm_i))).
\end{equation}$$ Given a batch of size $B$ the loss applied to these embeddings is as follows: $$\begin{equation}
    \mathcal L = \frac 1 B \sum_{i=1}^B \left[ -\log \frac{e^{\operatorname{sim}(\mathbf q_i, \mathbf p_i^+)/\tau}}{e^{\operatorname{sim}(\mathbf q_i, \mathbf p_i^+)/\tau} + 
    e^{\operatorname{sim}(\mathbf q_i, \mathbf p_{i}^-)/\tau} +
    \sum_{j=1}^B \texttt{mask}(i,j)
    e^{\operatorname{sim}(\mathbf q_i, \mathbf p_j^+) / \tau}}\right]
\end{equation}$$ where $\operatorname{sim}(\mathbf x, \mathbf y)= \mathbf x^\top \mathbf y / \lVert \mathbf x \rVert \lVert \mathbf y \rVert$ is cosine similarity, and $$\begin{equation}
    \texttt{mask}(i,j) = \begin{cases}
    0 \quad & \text{if }q_i=q_j \text{ or } p_i^+=p_j^+,\\
    1 \quad & \text{otherwise.}
    \end{cases}
\end{equation}$$ This masking term is particularly relevant for classification tasks, where the number of targets (labels) is small. It should be noted that the second term in the denominator is omitted if no hard negatives are provided.

In order to support different dimensions of embeddings with a single model, we adapt the above loss using MRL \[22\] into $k$ separate losses across $k$ overlapping sub-dimensions of the embedding dimensions (e.g. multi-loss training with one loss for the first 768 embedding dimensions, another for the first 1,536 dimensions, and so on). Gemini Embedding 2 provides $d=3{,}072$ dimensional embeddings, with the MRL support optimized for 768 and 1,536 dimensions.

## 3.3 Recipe

We heavily lean on the multi-task nature of our training setup to let the model learn from each of the different tasks that, as mentioned in section Section 3.2, contribute in different ways to build the unified embedding space across the different modalities. We adopt the multi-stage training from previous models like Gecko \[23\] and Gemini Embedding \[24\] as described below.

#### Pre-Fine-Tuning (PFT)

To adapt the parameters in the model from auto-regressive generation to encoding, this stage uses as training a large number of potentially noisy query–target pairs in a multi-task setup. Further, in this stage we find it beneficial to use large batch sizes which provide more stable gradients, mitigating the impact of the noisy inputs. During this stage, only image, text and code tasks are used in our multi-task setup. The examples from each different task are sampled at pre-specified sampling rates to build training batches of a single task.

#### Fine-Tuning (FT)

The fine-tuning stage for this model is based on training with a large number of text, code, document, image, audio, and video tasks. Many, but not all, of the tasks in this fine-tuning include examples that contain query, target, and hard negative target triplets. For this training stage we found it beneficial to tune batch sizes for each task to improve quality on corresponding evaluations. In this stage we also sample examples from one single task to build the training batches. The alignment between modalities is based on training multiple single-modality batches as well as cross-modality ones. As in the previous stage, training with all the different tasks and modalities require a multi-task training setup and the sampling rates of each of the different tasks are defined empirically. Empirically, we found that balancing overall performance across all modalities was sensitive to hyper-parameters like sampling rates and batch sizes in the multi-task setup.

#### Model Soup

To systematize the combination of different checkpoints and obtain additional generalization performance across the different modalities, we average the parameters obtained from individual fine-tuning runs. We experimented with different combinations of parameters, including averaging checkpoints from the same training run \[20\], from different training runs \[43\], as well as various weighted averages.

# 4 Evaluation

We rigorously evaluate Gemini Embedding 2 across a comprehensive suite of multimodal and unimodal benchmarks, demonstrating its state-of-the-art capabilities in text, image, video, and audio understanding. Unlike competing models that often rely on brittle, task-specific instructions, Gemini Embedding 2 provides a robust, unified latent space that delivers high performance in zero-shot settings without the need for manual prompt engineering.

## 4.1 Multimodal Retrieval

llS\[table-format=2.2,table-number-alignment=center\]S\[table-format=2.2,table-number-alignment=center\]\|S\[table-format=2.2,table-number-alignment=center\]S\[table-format=2.2,table-number-alignment=center\] & & <span class="smallcaps">Gemini</span> & <span class="smallcaps">Amazon Nova$^\ddagger$</span> & <span class="smallcaps">Voyage-3.5- $^\ddagger$</span> & <span class="smallcaps">multimodal$^\ddagger$</span>\
& & <span class="smallcaps">Embedding 2</span> & <span class="smallcaps">MME</span> & <span class="smallcaps">multimodal</span> & <span class="smallcaps">embedding@001</span>\
& & & & &\
**Image $\to$ Image**\
(Recall@1) & GUIEC \[18\] & **79.4** & 68.6 & 69.4 & 69.5\
& ImageNet \[1\] & **83.6** & - & - & 71.8\
**Text $\to$ Image**\
(Recall@1) & Mean$^\dagger$ & **80.5** & 71.6 & 75.8 & 69.5\
& MSCOCO \[11\] & **62.9** & 57.2 & 58.1 & 53.1\
& Flickr30k \[37\] & 89.1 & 81.6 & **89.9** & 81.4\
& DOCCI \[3\] & **93.4** & 84.0 & 83.8 & -\
& TextCaps \[5\] & **89.6** & 76.0 & 79.4 & 74.0\
**Image $\to$ Text**\
(Recall@1) & Mean$^\dagger$ & **91.2** & 81.6 & 85.9 & 83.4\
& MSCOCO \[11\] & **78.8** & 68.3 & 74.5 & 68.2\
& Flickr30k \[37\] & **97.4** & 87.5 & 94.5 & 94.0\
& DOCCI \[3\] & **91.3** & 76.5 & 77.4 & -\
& TextCaps \[5\] & **97.4** & 88.9 & 88.6 & 88.1\
**Text $\to$ Video**\
(NDCG@10) & Mean & **63.1** & 54.0 & 49.9 & 49.2\
& Vatex \[41\] & **68.8** & 60.3 & 55.2 & 54.9\
& MSR-VTT \[7\] & **68.0** & 67.0 & 63.0 & 57.9\
& YouCook2 \[47\]& **52.5** & 34.7 & 31.4 & 34.9\
**Image+Text $\to$ Text**\
(Recall@20) & EncyclopedicVQA \[4\] & **71.5** & - & 58.6 & -\
&

&   & & &\
**Document Retrieval**\
(NDCG@10) & ViDoRe V2 \[32\] & 64.9 & 60.6 & **65.5** & 28.9\
&

&   & & &\
**Overall Performance$^\dagger$** & & **77.2** & 68.2 & 70.0 & 64.1\
**Modality** & & V/A/I/T & V/A/I/T & V/I/T & I/T\

We evaluate Gemini Embedding 2 against other multimodal embedding models — Voyage-3.5-multimodal \[6\], Amazon Nova MME \[2\], and Google’s legacy model multimodalembedding@001 \[17\] — across a diverse suite of unimodal, cross-modal and multimodal retrieval benchmarks spanning image, text, and video modalities (see Table 1). For unimodal image evaluation, we utilize the Google Universal Embedding Challenge (GUIEC) \[9\] which requires instance-level retrieval over a large-sized index consisting of 200,000 images. We also evaluate cross-modal retrieval quality on image-to-text and text-to-image benchmarks including MSCOCO \[11\], Flickr30K \[37\], DOCCI \[3\] and TextCaps \[5\]. These tasks range from challenging the models on basic image captioning to long captions including spatial reasoning and scene text understanding. We embed the images and texts separately using Gemini Embedding 2 and then retrieve using cosine similarity between queries and documents over the whole test set. We also evaluate on multimodal embedding capabilities by embedding images and texts together. We do visual question answering as a retrieval evaluation using EncyclopedicVQA \[4\] where we embed the image along with the question to retrieve the correct answer. For text-to-video retrieval, we evaluate on Vatex \[41\], MSR-VTT \[8\], and YouCook2 \[47\] where the video is embedded at 1 FPS up to 32 frames. 

Gemini Embedding 2 achieves the highest global mean score and leads decisively on unimodal image retrieval, text-to-image, image-to-text, and text-to-video tasks, with particularly strong results on long-caption benchmarks such as DOCCI and TextCaps. The training mixture shows very good capabilities to generalize to third-party evaluation tasks like Vatex, MSR-VTT, and YouCook2 despite not including any specific in-domain training splits of those datasets.

On the ViDoRe Benchmark V2 \[32\] document retrieval benchmark, as presented in Table 1 Gemini Embedding 2 achieves a score of 64.9, delivering competitive performance in a task that demands understanding of page-level visual structure, layout, and embedded text. This places Gemini Embedding 2 ahead of Amazon Nova MME (60.6) and within close range of Voyage-3.5-multimodal (65.5). Gemini Embedding 2 also stands out as one of only two models in this comparison to support the full Video/Audio/Image/Text modality set (alongside Amazon Nova MME), making its document retrieval performance particularly noteworthy given the breadth of tasks it is simultaneously optimized for.

## 4.2 MMTEB

|  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|
|  |  | <span class="smallcaps">Gemini</span> | <span class="smallcaps">Amazon Nova$^*$</span> | <span class="smallcaps">Gemini</span> | <span class="smallcaps">voyage-3.5/$^\dagger$</span> |
|  |  | <span class="smallcaps">Embedding 2</span> | <span class="smallcaps">MME</span> | <span class="smallcaps">Embedding</span> | <span class="smallcaps">voyage-code-3</span> |
| **MTEB(Multilingual)** | Mean (Task) | **69.9** | 63.8 | 68.4 | 58.5 |
|  | Mean (Type) | **61.2** |  | 59.6 | 51.9 |
| 2-6 | \- Bitext Mining | **85.4** |  | 79.3 | 60.5 |
|  | \- Classification | **73.1** |  | 71.8 | 58.5 |
|  | \- Clustering | **55.3** |  | 54.6 | 45.9 |
|  | \- Inst. Retrieval | 2.9 |  | 5.2 | **6.5** |
|  | \- Multilabel Class. | **32.2** |  | 29.2 | 21.7 |
|  | \- Pair Class. | 83.2 |  | **83.6** | 76.0 |
|  | \- Reranking | **69.0** |  | 65.7 | 64.2 |
|  | \- Retrieval | **70.0** |  | 67.7 | 64.0 |
|  | \- STS | **79.4** |  | **79.4** | 70.0 |
| **MTEB(Code)** | Mean | **84.0** | –$^\ddagger$ | 76.0 | –$^\ddagger$ |
|  |  |  |  |  |  |
| **CoIR** | Mean | **82.3** | –$^\ddagger$ | 73.9 | 78.5 |
|  |  |  |  |  |  |
| **Modality** |  | V/A/I/T | V/A/I/T | T | T |

Table 2: Comparison of multimodal and text-only embedding models on the Massive Text Embedding Benchmark, MTEB(Multilingual), MTEB Code v1, and CoIR benchmarks. Modality abbreviations: V=Video, A=Audio, I=Image, T=Text. $^*$: only self-reported the aggregated MTEB(Multilingual) mean score. $^\dagger$: <span class="smallcaps">voyage-3.5</span> for MTEB(Multilingual) and <span class="smallcaps">voyage-code-3</span> in CoIR. $^\ddagger$: Results were not reported.

The multilingual benchmark MMTEB \[16\] consists of a large collection of individual evaluation tasks covering 250+ languages and 10 task types: Bitext Mining, Classification, Clustering, Instruction Retrieval, Multilabel Classification, Pair Classification, Reranking, Retrieval, STS, and Summarization. Gemini Embedding 2 overall performance, along with the performance of other multimodal models, is presented in Table 2 where we also include the modalities supported by each model.

The MMTEB results demonstrate that Gemini Embedding 2 outperforms other multimodal models on this text-only benchmark, indicating that its expanded multimodal capabilities do not compromise its performance on purely textual tasks. Relative to our previous text-only Gemini Embedding model, the new multimodal Gemini Embedding 2 shows stronger performance surpassing the Mean (by task) of 68.32 of our previous model with an equivalent of 69.9. Moreover, our multimodal Gemini Embedding 2 sets a new state-of-the-art performance level in task-specific evaluations such as MTEB Code v1 \[16\], which consists of 12 code retrieval tasks in 15 coding languages, and the Code Information Retrieval benchmark, CoIR \[27\], which includes 10 of coding retrieval tasks in 9 coding languages. Table 2 also shows that our new Gemini Embedding 2 model achieves performance that is considerably better in these benchmarks than our previous Gemini Embedding text-only model. Notably, Gemini Embedding 2 is also considerably better relative to other text-only models and also better than domain-specific models such as voyage-code-3.

## 4.3 MSEB

| **Model Setup** | **Average** | **Retrieval Split (mrr@10)** |  |
|:---|:--:|:--:|:--:|
| 3-4 |  | Passage In-Lang | Passage Cross-Lang |
| Gemini Embedding 2 w/ ASR | 70.40 | 73.58 | 67.55 |
| Gemini Embedding 2 w/ Native Audio | **73.99** | **75.58** | **72.56** |

Table 3: Results on the passage retrieval split of the MSEB benchmark. Utilizing native audio input consistently enhances retrieval performance over the ASR baseline, yielding robust gains in both intra-lingual and cross-lingual generalization setups.

To rigorously evaluate the auditory capabilities of Gemini Embedding 2, we benchmark the model on the Massive Sound Embedding Benchmark (MSEB) \[19\]. We focus our evaluation on the retrieval split of MSEB. The model is given a spoken query and the task is to find the most relevant information for the query in a large corpus of text documents.

### 4.3.1 Experimental Setup

A persistent challenge in multimodal retrieval is the bottleneck introduced by standard pipelined approaches, where audio is typically transcribed to text before producing the embeddings. To isolate the impact of our unified multimodal architecture, we juxtapose two distinct input modalities:

1.  **Gemini Embedding 2 with ASR**: A cascaded baseline where the raw audio signal is first transcribed into text via an Automatic Speech Recognition (ASR) system, and the resulting text is subsequently encoded.

2.  **Gemini Embedding 2 with audio**: Our proposed approach, which directly processes raw audio inputs without intermediate textual transcription.

We utilize Mean Reciprocal Rank at 10 (mrr@10) as our principal evaluation metric. The retrieval setup is further stratified into two key partitions to assess generalization: PassageInLang (intra-lingual retrieval within the same language) and PassageCrossLang (cross-lingual retrieval).

### 4.3.2 Results

As shown in Table 3, the results demonstrate that utilizing native audio processing significantly enhances retrieval performance over the ASR baseline. As shown, Gemini Embedding 2 with native audio achieves an average retrieval mrr@10 of 73.99, yielding a substantial improvement over the ASR-based approach (70.40).

Breaking down the task partitions, we observe consistent gains across varying degrees of linguistic complexity:

#### PassageInLang:

Direct audio modeling improves same-language retrieval by +2.0 points (75.58 vs. 73.58). The performance gap between the cascade baseline and Gemini Embedding 2 highlights a structural flaw in pipeline architectures. The cascade system (ASR → Retrieval) in this experiment—suffers heavily from error propagation. If the ASR system misinterprets an ambiguous audio snippet and commits to an incorrect text output, the downstream retrieval system faces a fundamentally altered query, leading to poor search results. Gemini Embedding 2 overcomes this bottleneck by natively encoding the raw audio directly. Instead of forcing a "hard" textual decision (e.g., "recognize speech" vs. "wreck a nice beach"), the resulting embedding preserves the inherent ambiguity of the original acoustic signal. This robust, continuous representation gives the system a significantly better chance of surfacing the correct retrieval results by preserving rich acoustic cues (e.g., prosody, intonation, and emphasis).

#### PassageCrossLang:

Notably, the performance delta widens in cross-lingual setups. Native audio embeddings yield a striking +5.01 point enhancement (72.56 vs. 67.55). The dramatic jump in PassageCrossLang validates that the modality-agnostic latent space of Gemini Embedding 2 deeply aligns semantic features regardless of the source audio’s spoken language, generalizing robustly beyond the strict phonetic bounds parameterized by an intermediate ASR transcriber.

In aggregate, the MSEB benchmark corroborates that Gemini Embedding 2 successfully models contiguous raw audio, effectively consolidating a holistic representation that significantly outperforms transcription-reliant bottlenecks.

# 5 Ablation Study

To better understand how Gemini Embedding 2 achieves great performance across many different tasks and languages, we provide a systematic analysis of our training recipe.

| **Model** | **Variant** | **MicroVQA** \[10\] | **ArtCap** \[31\] | **AstroLLaVA** \[45\] | **Recipe1M** \[34\] |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|
| 6-7 |  |  |  |  | **Ingredients** | **Instructions** |
| CLIP \[38\] | Base Patch32 | 34.1 | 34.1 | 21.2 | 64.6 | 61.1 |
|  | Large Patch14 | 44.4 | 49.4 | 28.8 | 76.5 | 74.6 |
|  | Large Patch14-336 | 46.7 | 52.2 | 31.6 | 76.0 | 75.6 |
| ALIGN \[21\] | Base | 48.1 | 49.2 | 18.4 | 70.3 | 70.8 |
| SigLIP 2 \[40\] | Base Patch16-256 | 23.0 | 16.3 | 6.3 | 69.8 | 70.7 |
|  | Large Patch16-384 | 27.4 | 7.3 | 11.0 | 78.7 | 78.3 |
|  | Giant Patch16-384 | 33.3 | 8.4 | 13.2 | 81.2 | 80.4 |
| TIPS \[33\] | Base Patch14 | 14.8 | 59.3 | 6.9 | 60.7 | 59.3 |
|  | Large Patch14 | 21.5 | 59.9 | 8.9 | 61.3 | 63.0 |
|  | Giant Patch14 | 20.0 | 65.2 | 10.1 | 66.0 | 65.6 |
| Voyage-3.5-multimodal | $-$ | 53.3 | 48.7 | 30.3 | $-$ | $-$ |
| Gemini Embedding 2 | $-$ | **79.3** | **67.7** | **64.4** | **90.2** | **92.1** |

## 5.1 Generalization to specialized domains

To rigorously assess the versatility and multimodal alignment of Gemini Embedding 2 in specialized contexts, we evaluated its zero-shot image-to-text retrieval capabilities across a diverse suite of domain-specific datasets. To ensure a comprehensive evaluation, we selected datasets corresponding to distinct real-world applications: microscopy and bioscience (MicroVQA \[10\]), fine art (ArtCap \[31\]), astronomy (AstroLLaVA \[45\]), and culinary arts (Recipe1M \[34\]). Formulated as a standard Recall@5 (R@5) benchmark, we compared our model against an array of open-source and proprietary vision-language models (see Table 4).

Our findings demonstrate that Gemini Embedding 2 achieves state-of-the-art performance across all evaluated domains, frequently establishing substantial margins of improvement over existing baselines. For instance, in astronomy (AstroLLaVA) and microscopy (MicroVQA), Gemini Embedding 2 achieves a R@5 of 64.4 and 79.3, respectively, effectively doubling the performance of these baselines in astronomy, and outperforming them by over 48% in microscopy. On the Recipe1M dataset, it breaks the 90.0 barrier for retrieving both ingredients (90.2) and instructions (92.1), decisively outperforming the next-best model, SigLIP2-Giant (81.2 and 80.4).

Beyond absolute performance margins, our evaluation highlights a notable difference in cross-domain consistency. While the performance of existing model families often fluctuates significantly depending on the target domain, Gemini Embedding 2 maintains a robust, general-purpose alignment. As shown in Table 4, many baseline architectures exhibit incidental performance peaks and valleys across different specialized domains. For instance, the TIPS \[33\] model family demonstrates strong alignment in the fine art domain, with TIPS-G14 achieving a R@5 of 65.2 on ArtCap. Yet its performance is comparatively much lower on microscopic biological imagery (20.0 on MicroVQA). Similarly, while the SigLIP2 lineage excels at the Recipe1M dataset (scoring up to 81.2), it struggles to capture the visual semantics of ArtCap (dropping to 8.4). Conversely, Gemini Embedding 2 does not exhibit these sharp, domain-dependent fluctuations. Instead, it offers a consistently reliable multimodal embedding space that generalizes predictably across a diverse array of highly specialized tasks.

Ultimately, these results underscore the unprecedented robustness of Gemini Embedding 2’s representations out-of-the-box. Users—ranging from bench biologists and astrophysicists to culinary platforms and digital humanities researchers—can readily integrate Gemini Embedding 2 into their diverse workflows to power highly-accurate, domain-aware, multimodal retrieval systems.

## 5.2 Impact of synthetic data

The text-only Gemini Embedding model \[24\] showed the effectiveness of the Gemini model to improve the quality of the text data used to train the Gemini Embedding model. In this new Gemini Embedding 2 model, we also used the power of Gemini to improve the quality of the data used to train the model. We illustrate this with some of the MTEB Code tasks as example of the impact of Gemini when it is used to synthesize high-quality training data. The results are shown in Table 5. Considering the results of the text-only Gemini Embedding model as baseline, the equivalent results of the multimodal Gemini Embedding 2 model show some improvement, even before adding any synthetic data. This is remarkable because, as it has been observed in other text-only evaluations, the new multimodal model surpasses the performance of our previous text-only version (refer to Table 2 for an MMTEB comparison). Adding synthetic data generated with Gemini, results in very noticeable improvements in the three MTEB Code tasks subject of this analysis, especially in the CodeFeedbackMT \[46\] task and also in the SyntheticText2SQL and CodeFeedbackST \[27\] ones. Overall, the use of synthetic data gives a remarkable improvement of +15.81 points in average over our previous Gemini Embedding model in these challenging code retrieval tasks.

|  | **Average** | CodeFeedbackMT | CodeFeedbackST | SyntheticText2SQL |
|:---|:---|:--:|:--:|:--:|
| **Gemini Embedding** | 70.5 | 56.3 | 85.3 | 70.0 |
| **Gemini Embedding 2** **w/o Synthetic** | 73.0 | 57.9 | 85.5 | 75.7 |
| **Gemini Embedding 2** **w/ Synthetic** | **86.3** (+15.8) | **92.3** | **88.6** | **78.1** |

Table 5: Results on selected MTEB Code v1 tasks using synthetic datasets. Ablation models exclude souping.

## 5.3 Impact of Fine-Tuning and Pre-Fine-Tuning

![](images/97085f98e77fbfc24e28f93d0832c4d87449ce34ad43fc06429837d4bfe71a9a.webp)

Figure 3: Comparing Pre-Fine-Tuning (PFT) and Fine-Tuning (FT) checkpoints on multimodal evals.

We compare the performance of the Pre-Fine-Tuning (PFT) checkpoint and the final Fine-Tuning (FT) checkpoint across various image and video understanding tasks. As shown in Figure 3, FT improves performance over PFT across almost all evaluated benchmarks. The improvements on image tasks, while consistent, are relatively modest. The most significant improvements are concentrated in the video evaluations due to the additional video training data in FT.

## 5.4 Impact of In-Domain Video Data

| **Model Configuration** | **MSR-VTT** | **YouCook2** | **Vatex** |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-5 (lr)6-7 | nDCG@10 | $\Delta$ | nDCG@10 | $\Delta$ | nDCG@10 | $\Delta$ |
| **Baseline** |  |  |  |  |  |  |
| Gemini Embedding 2 | 68.2 | – | 55.9 | – | 69.2 | – |
| **Fine-Tuned ($\text{FT}_{\text{mix}}$) Models** |  |  |  |  |  |  |
| \+ data ($\text{FT}_{\text{mix-m}}$) | 75.0 | +6.8 | 56.1 | +0.2 | 71.7 | +2.5 |
| \+ & data ($\text{FT}_{\text{mix-mv}}$) | 76.1 | +7.9 | 55.3 | -0.6 | 79.5 | +10.3 |
| **Model Soups (Gemini Embedding 2 : $\text{FT}_{\text{mix-mv}}$)** |  |  |  |  |  |  |
| Ratio 2:1 ($w_{\text{base}}=2, w_{\text{ft}}=1$) | 71.7 | +3.5 | 56.1 | +0.2 | 74.5 | +5.3 |
| Ratio 1:1 ($w_{\text{base}}=1, w_{\text{ft}}=1$) | 73.7 | +5.5 | 56.8 | +0.9 | 76.8 | +7.6 |

Comparing the fine-tuned models built on top of Gemini Embedding 2, Table 6 shows that the evaluation metrics are highly sensitive to the addition of targeted, in-domain data. Note that we add the in-domain data into the finetuning mixture and train one epoch of the added data. With only a few thousand steps of training and modest O(k) data quantities , we can drive significant improvements in targeted tasks (e.g., adding MSR-VTT and Vatex’s training splits pushes MSR-VTT to 76.1% and Vatex to 79.5%). However, this narrow focus can lead to slight degradations in out-of-domain tasks (such as YouCook2 dipping to 55.3%). Interestingly, the newly fine-tuned weights remain highly compatible with the original base model through model souping. Simple interpolation of the souping weights (such as the $2 \times \text{Gemini Embedding 2} + 1 \times \text{fine-tuned}$ or $1 \times \text{Gemini Embedding 2} + 1 \times \text{fine-tuned}$ mixtures) effectively brings back the video performance gains, in several cases yielding better results across the board than the baseline by balancing task-specific knowledge with the robustness of the original model.

# 6 Future Work

The vast native multimodal capabilities of Gemini Embedding 2 unlocks the potential for numerous enterprise use cases like agentic RAG, video recommendation, interleaved multimodal retrieval, etc. without the need for conversion to intermediate modalities. With LLM backbones being highly capable, we believe including other signals from search systems like ranking can be hugely beneficial to improving the retrieval capabilities of embeddings. Agentic RAG use cases also point towards potential future directions of training end-to-end RAG use cases with embeddings being fine-tuned for these enterprise use cases. As the scope of interleaved multimodal applications continues to expand, we invite the broader academic community to contribute novel evaluation frameworks to help benchmark these emerging capabilities.

# 7 Conclusion

Gemini Embedding 2 represents a transformative step forward in general-purpose representation, delivering a state-of-the-art multimodal successor to our text-only Gemini Embedding model. Gemini Embedding 2 generalizes well across a wide variety of tasks by seamlessly producing embeddings for arbitrary combinations of interleaved inputs across all modalities including text, image, audio, and video. By leveraging Gemini’s core multimodal, multilingual and code-centric foundations, the Gemini Embedding 2 model achieves landmark performance on well-known embedding benchmarks like MSCOCO, Vatex and MMTEB with a particularly significant leap in code retrieval. Our findings highlight its remarkable versatility, showing that it excels not only in general tasks but also across specialized domains such as microscopy, astronomy, and the culinary arts. Furthermore, by demonstrating that native audio input outperforms traditional ASR in retrieval tasks and removing the need for costly task-specific instructions, Gemini Embedding 2 offers a highly efficient architecture. This unified approach to embedding facilitates a sophisticated cross-data retrieval setup, providing the essential infrastructure for building next-generation agentic systems in tandem with Gemini.

## References

[1] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. . In *2009 IEEE Computer Society Conference on Computer Vision and Pattern Recognition Workshops (CVPR Workshops)*, pages 248–255, Los Alamitos, CA, USA, June 2009. IEEE Computer Society.

[2] Danilo Poccia. Amazon nova multimodal embeddings: State-of-the-art embedding model for agentic rag and semantic search. <https://aws.amazon.com/blogs/aws/amazon-nova-multimodal-embeddings-now-available-in-amazon-bedrock/>, 2025.

[3] Yasumasa Onoe, Sunayana Rane, Zachary Berger, Yonatan Bitton, Jaemin Cho, Roopal Garg, Alexander Ku, Zarana Parekh, Jordi Pont-Tuset, Garrett Tanzer, Su Wang, and Jason Baldridge. Docci: Descriptions of connected and contrasting images, 2024.

[4] Thomas Mensink, Jasper Uijlings, Lluis Castrejon, Arushi Goel, Felipe Cadar, Howard Zhou, Fei Sha, André Araujo, and Vittorio Ferrari. Encyclopedic vqa: Visual questions about detailed properties of fine-grained categories. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pages 3113–3124, October 2023.

[5] Oleksii Sidorov, Ronghang Hu, Marcus Rohrbach, and Amanpreet Singh. Textcaps: A dataset for image captioning with reading comprehension. In *Computer Vision – ECCV 2020: 16th European Conference, Glasgow, UK, August 23–28, 2020, Proceedings, Part II*, page 742–758, Berlin, Heidelberg, 2020. Springer-Verlag.

[6] Voyage AI. Voyage multimodal 3.5. <https://blog.voyageai.com/2026/01/15/voyage-multimodal-3-5/>, January 2026.

[7] Jun Xu, Tao Mei, Ting Yao, and Yong Rui. Msr-vtt: A large video description dataset for bridging video and language. , pages 5288–5296, 2016.

[8] Jun Xu, Tao Mei, Ting Yao, and Yong Rui. Msr-vtt: A large video description dataset for bridging video and language. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, June 2016.

[9] Andre Araujo, Bingyi Cao, boris (bbl), Francis Chen, Maggie, Mário Lipovský, Mojtaba Seyedhosseini, Pelin Dogan, Sohier Dane, and Will Cukierski. Google universal image embedding. <https://kaggle.com/competitions/google-universal-image-embedding>, 2022.

[10] James Burgess, Jeffrey J Nirschl, Laura Bravo-Sánchez, Alejandro Lozano, Sanket Rajan Gupte, Jesus G Galaz-Montoya, Yuhui Zhang, Yuchang Su, Disha Bhowmik, Zachary Coman, et al. Microvqa: A multimodal reasoning benchmark for microscopy-based scientific research. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 19552–19564, 2025.

[11] Xinlei Chen, Hao Fang, Tsung-Yi Lin, Ramakrishna Vedantam, Saurabh Gupta, Piotr Dollar, and C. Lawrence Zitnick. Microsoft coco captions: Data collection and evaluation server, 2015.

[12] Jianlv Chen, Shitao Xiao, Peitian Zhang, Kun Luo, Defu Lian, and Zheng Liu. M3-embedding: Multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation, 2025.

[13] Haonan Chen, Hong Liu, Yuping Luo, Liang Wang, Nan Yang, Furu Wei, and Zhicheng Dou. Moca: Modality-aware continual pre-training makes better bidirectional multimodal embeddings, 2025.

[14] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. , 2025.

[15] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. pre-training of deep bidirectional transformers for language understanding. In Jill Burstein, Christy Doran, and Thamar Solorio, editors, *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, NAACL-HLT 2019, Minneapolis, MN, USA, June 2-7, 2019, Volume 1 (Long and Short Papers)*, pages 4171–4186. Association for Computational Linguistics, 2019.

[16] Kenneth Enevoldsen, Isaac Chung, Imene Kerboua, Márton Kardos, Ashwin Mathur, David Stap, Jay Gala, Wissam Siblini, Dominik Krzemiński, Genta Indra Winata, et al. Mmteb: Massive multilingual text embedding benchmark. , 2025.

[17] Google Cloud. Multimodal embeddings API. <https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/multimodal-embeddings-api>.

[18] Zhen Qin, Rolf Jagerman, Kai Hui, Honglei Zhuang, Junru Wu, Jiaming Shen, Tianqi Liu, Jialu Liu, Donald Metzler, Xuanhui Wang, et al. Introducing the google universal image embedding challenge. .

[19] Georg Heigold, Ehsan Variani, Tom Bagby, Cyril Allauzen, Ji Ma, Shankar Kumar, and Michael Riley. Massive sound embedding benchmark (mseb), 2026.

[20] Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, Dmitry Vetrov, and Andrew Gordon Wilson. Averaging weights leads to wider optima and better generalization. , 2018.

[21] Chao Jia, Yinfei Yang, Ye Xia, Yi-Ting Chen, Zarana Parekh, Hieu Pham, Quoc Le, Yun-Hsuan Sung, Zhen Li, and Tom Duerig. Scaling up visual and vision-language representation learning with noisy text supervision. In *International conference on machine learning*, pages 4904–4916. PMLR, 2021.

[22] Aditya Kusupati, Gantavya Bhatt, Aniket Rege, Matthew Wallingford, Aditya Sinha, Vivek Ramanujan, William Howard-Snyder, Kaifeng Chen, Sham Kakade, Prateek Jain, et al. Matryoshka representation learning. , 35:30233–30249, 2022.

[23] Jinhyuk Lee, Zhuyun Dai, Xiaoqi Ren, Blair Chen, Daniel Cer, Jeremy R. Cole, Kai Hui, Michael Boratko, Rajvi Kapadia, Wen Ding, Yi Luan, Sai Meher Karthik Duddu, Gustavo Hernández Ábrego, Weiqiang Shi, Nithi Gupta, Aditya Kusupati, Prateek Jain, Siddhartha Reddy Jonnalagadda, Ming-Wei Chang, and Iftekhar Naim. Gecko: Versatile text embeddings distilled from large language models, 2024.

[24] Jinhyuk Lee, Feiyang Chen, Sahil Dua, Daniel Cer, Madhuri Shanbhogue, Iftekhar Naim, Gustavo Hernández Ábrego, Zhe Li, Kaifeng Chen, Henrique Schechter Vera, Xiaoqi Ren, Shanfeng Zhang, Daniel Salz, Michael Boratko, Jay Han, Blair Chen, Shuo Huang, Vikram Rao, Paul Suganthan, Feng Han, Andreas Doumanoglou, Nithi Gupta, Fedor Moiseev, Cathy Yip, Aashi Jain, Simon Baumgartner, Shahrokh Shahi, Frank Palma Gomez, Sandeep Mariserla, Min Choi, Parashar Shah, Sonam Goenka, Ke Chen, Ye Xia, Koert Chen, Sai Meher Karthik Duddu, Yichang Chen, Trevor Walker, Wenlei Zhou, Rakesh Ghiya, Zach Gleicher, Karan Gill, Zhe Dong, Mojtaba Seyedhosseini, Yunhsuan Sung, Raphael Hoffmann, and Tom Duerig. Gemini embedding: Generalizable embeddings from gemini, 2025.

[25] Chankyu Lee, Rajarshi Roy, Mengyao Xu, Jonathan Raiman, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. Nv-embed: Improved techniques for training llms as generalist embedding models. , 2025.

[26] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, et al. Retrieval-augmented generation for knowledge-intensive nlp tasks. , 33:9459–9474, 2020.

[27] Xiangyang Li, Kuicai Dong, Yi Quan Lee, Wei Xia, Yichun Yin, Hao Zhang, Yong Liu, Yasheng Wang, and Ruiming Tang. Coir: A comprehensive benchmark for code information retrieval models, 2024.

[28] Sheng-Chieh Lin, Chankyu Lee, Mohammad Shoeybi, Jimmy Lin, Bryan Catanzaro, and Wei Ping. Mm-embed: Universal multimodal retrieval with multimodal llms, 2025.

[29] Lin Lin, Jiefeng Long, Zhihe Wan, Yuchi Wang, Dingkang Yang, Shuang Yang, Yueyang Yao, Xu Chen, Zirui Guo, Shengqiang Li, Weiran Li, Hanyu Li, Yaling Mou, Yan Qiu, Haiyang Yu, Xiao Liang, Hongsheng Li, and Chao Feng. Sail-embedding technical report: Omni-modal embedding foundation model, 2025.

[30] Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, and Veselin Stoyanov. Roberta: A robustly optimized bert pretraining approach, 2019.

[31] Yue Lu, Chao Guo, Xingyuan Dai, and Fei-Yue Wang. Artcap: A dataset for image captioning of fine art paintings. , 11(1):576–587, 2022.

[32] Quentin Macé, António Loison, and Manuel Faysse. Vidore benchmark v2: Raising the bar for visual retrieval, 2025.

[33] Kevis-Kokitsi Maninis, Kaifeng Chen, Soham Ghosh, Arjun Karpur, Koert Chen, Ye Xia, Bingyi Cao, Daniel Salz, Guangxing Han, Jan Dlabal, Dan Gnanapragasam, Mojtaba Seyedhosseini, Howard Zhou, and Andre Araujo. Tips: Text-image pretraining with spatial awareness, 2025.

[34] Javier Marın, Aritro Biswas, Ferda Ofli, Nicholas Hynes, Amaia Salvador, Yusuf Aytar, Ingmar Weber, and Antonio Torralba. Recipe1m+: A dataset for learning cross-modal embeddings for cooking recipes and food images. , 43(1):187–203, 2021.

[35] Niklas Muennighoff, Nouamane Tazi, Loic Magne, and Nils Reimers. Mteb: Massive text embedding benchmark. In *Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics*, pages 2006–2029, 2023.

[36] Aaron van den Oord, Yazhe Li, and Oriol Vinyals. Representation learning with contrastive predictive coding. , 2018.

[37] Bryan A. Plummer, Liwei Wang, Chris M. Cervantes, Juan C. Caicedo, Julia Hockenmaier, and Svetlana Lazebnik. Flickr30k entities: Collecting region-to-phrase correspondences for richer image-to-sentence models, 2016.

[38] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In *International conference on machine learning*, pages 8748–8763. PmLR, 2021.

[39] Paul Suganthan, Fedor Moiseev, Le Yan, Junru Wu, Jianmo Ni, Jay Han, Imed Zitouni, Enrique Alfonseca, Xuanhui Wang, and Zhe Dong. Adapting decoder-based language models for diverse encoder downstream tasks, 2025.

[40] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, et al. Siglip 2: Multilingual vision-language encoders with improved semantic understanding. , 6, 2025.

[41] Xin Wang, Jiawei Wu, Junkun Chen, Lei Li, Yuan-Fang Wang, and William Yang Wang. Vatex: A large-scale, high-quality multilingual dataset for video-and-language research, 2020.

[42] Liang Wang, Nan Yang, Xiaolong Huang, Binxing Jiao, Linjun Yang, Daxin Jiang, Rangan Majumder, and Furu Wei. Text embeddings by weakly-supervised contrastive pre-training, 2024.

[43] Mitchell Wortsman, Gabriel Ilharco, Samir Ya Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, et al. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. In *International conference on machine learning*, pages 23965–23998. PMLR, 2022.

[44] Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. Coca: Contrastive captioners are image-text foundation models, 2022.

[45] Sharaf Zaman, Michael J Smith, Pranav Khetarpal, Rishabh Chakrabarty, Michele Ginolfi, Marc Huertas-Company, Maja Jabłońska, Sandor Kruk, Matthieu Le Lain, Sergio José Rodrı́guez Méndez, et al. Astrollava: towards the unification of astronomical data and natural language. , 2025.

[46] Tianyu Zheng, Ge Zhang, Tianhao Shen, Xueling Liu, Bill Yuchen Lin, Jie Fu, Wenhu Chen, and Xiang Yue. Opencodeinterpreter: Integrating code generation with execution and refinement, 2024.

[47] Luowei Zhou, Chenliang Xu, and Jason J. Corso. Towards automatic learning of procedures from web instructional videos, 2017.

# 8 Full Results

| Task Name                                  | Performance |
|:-------------------------------------------|:-----------:|
| AILAStatutes                               |    49.50    |
| AfriSentiClassification                    |    59.38    |
| AlloProfClusteringS2S.v2                   |    61.75    |
| AlloprofReranking                          |    84.16    |
| AmazonCounterfactualClassification         |    86.99    |
| ArXivHierarchicalClusteringP2P             |    63.86    |
| ArXivHierarchicalClusteringS2S             |    64.54    |
| ArguAna                                    |    83.60    |
| ArmenianParaphrasePC                       |    97.56    |
| BUCC.v2                                    |    99.09    |
| BelebeleRetrieval                          |    93.81    |
| BibleNLPBitextMining                       |    34.09    |
| BigPatentClustering.v2                     |    41.59    |
| BiorxivClusteringP2P.v2                    |    53.10    |
| BornholmBitextMining                       |    64.14    |
| BrazilianToxicTweetsClassification         |    33.21    |
| BulgarianStoreReviewSentimentClassfication |    81.32    |
| CEDRClassification                         |    57.13    |
| CLSClusteringP2P.v2                        |    43.56    |
| CSFDSKMovieReviewSentimentClassification   |    54.92    |
| CTKFactsNLI                                |    87.20    |
| CataloniaTweetClassification               |    58.76    |
| Core17InstructionRetrieval                 |    6.44     |
| CovidRetrieval                             |    80.14    |
| CyrillicTurkicLangClassification           |    95.16    |
| CzechProductReviewSentimentClassification  |    68.47    |
| DBpediaClassification                      |    93.83    |
| DalajClassification                        |    51.26    |
| DiaBlaBitextMining                         |    89.00    |
| EstonianValenceClassification              |    54.47    |
| FaroeseSTS                                 |    88.83    |
| FilipinoShopeeReviewsClassification        |    50.11    |
| FinParaSTS                                 |    32.37    |
| FinancialPhrasebankClassification          |    87.16    |
| FloresBitextMining                         |    90.43    |
| GermanSTSBenchmark                         |    87.90    |
| GreekLegalCodeClassification               |    51.65    |
| GujaratiNewsClassification                 |    92.19    |
| HALClusteringS2S.v2                        |    32.30    |
| HagridRetrieval                            |    99.19    |
| IN22GenBitextMining                        |    98.43    |
| IndicCrosslingualSTS                       |    61.36    |
| IndicGenBenchFloresBitextMining            |    99.22    |
| IndicLangClassification                    |    83.39    |
| IndonesianIdClickbaitClassification        |    64.95    |
| IsiZuluNewsClassification                  |    46.16    |
| ItaCaseholdClassification                  |    69.68    |
| JSICK                                      |    84.85    |
| KorHateSpeechMLClassification              |    26.39    |
| KorSarcasmClassification                   |    64.39    |
| KurdishSentimentClassification             |    87.90    |
| LEMBPasskeyRetrieval                       |    62.25    |
| LegalBenchCorporateLobbying                |    96.37    |
| MIRACLRetrievalHardNegatives               |    71.15    |
| MLQARetrieval                              |    84.51    |
| MacedonianTweetSentimentClassification     |    73.13    |
| MalteseNewsClassification                  |    39.76    |
| MasakhaNEWSClassification                  |    82.63    |
| MasakhaNEWSClusteringS2S                   |    60.44    |
| MassiveIntentClassification                |    80.86    |
| MedrxivClusteringP2P.v2                    |    46.53    |
| MultiEURLEXMultilabelClassification        |    4.70     |
| MultiHateClassification                    |    79.31    |
| NTREXBitextMining                          |    96.48    |
| NepaliNewsClassification                   |    97.98    |
| News21InstructionRetrieval                 |    2.64     |

Table 7: Full results of Gemini Embedding 2 on MTEB (Multilingual).

| Task Name                                | Performance |
|:-----------------------------------------|:-----------:|
| NollySentiBitextMining                   |    76.46    |
| NordicLangClassification                 |    90.34    |
| NorwegianCourtsBitextMining              |    95.39    |
| NusaParagraphEmotionClassification       |    62.17    |
| NusaTranslationBitextMining              |    84.47    |
| NusaX-senti                              |    85.26    |
| NusaXBitextMining                        |    93.04    |
| OdiaNewsClassification                   |    95.78    |
| OpusparcusPC                             |    97.11    |
| PAC                                      |    70.75    |
| PawsXPairClassification                  |    61.22    |
| PlscClusteringP2P.v2                     |    75.65    |
| PoemSentimentClassification              |    57.27    |
| PolEmo2.0-OUT                            |    77.00    |
| PpcPC                                    |    95.40    |
| PunjabiNewsClassification                |    83.12    |
| RTE3                                     |    89.79    |
| Robust04InstructionRetrieval             |    -0.44    |
| RomaniBibleClustering                    |    47.88    |
| RuBQReranking                            |    77.98    |
| SCIDOCS                                  |    25.68    |
| SIB200ClusteringS2S                      |    43.33    |
| SICK-R                                   |    83.59    |
| SNLHierarchicalClusteringP2P             |    59.59    |
| STS12                                    |    81.07    |
| STS13                                    |    89.69    |
| STS14                                    |    85.48    |
| STS15                                    |    90.67    |
| STS17                                    |    88.96    |
| STS22.v2                                 |    70.80    |
| STSB                                     |    85.02    |
| STSBenchmark                             |    88.68    |
| STSES                                    |    76.66    |
| ScalaClassification                      |    54.30    |
| SemRel24STS                              |    74.87    |
| SentimentAnalysisHindi                   |    74.48    |
| SinhalaNewsClassification                |    82.82    |
| SiswatiNewsClassification                |    57.63    |
| SlovakMovieReviewSentimentClassification |    93.57    |
| SpartQA                                  |    8.74     |
| SprintDuplicateQuestions                 |    96.61    |
| StackExchangeClustering.v2               |    92.18    |
| StackOverflowQA                          |    97.76    |
| StatcanDialogueDatasetRetrieRetrieval    |    63.11    |
| SwahiliNewsClassification                |    65.71    |
| SwednClusteringP2P                       |    45.96    |
| SwissJudgementClassification             |    61.77    |
| T2Reranking                              |    67.72    |
| TERRa                                    |    64.52    |
| TRECCOVID                                |    77.57    |
| Tatoeba                                  |    89.35    |
| TempReasonL1                             |    7.77     |
| ToxicConversationsClassification         |    85.85    |
| TswanaNewsClassification                 |    53.92    |
| TweetTopicSingleClassification           |    73.15    |
| TwitterHjerneRetrieval                   |    94.54    |
| TwitterURLCorpus                         |    88.07    |
| VoyageMMarcoReranking                    |    71.89    |
| WebLINXCandidatesReranking               |    19.01    |
| WikiCitiesClustering                     |    79.46    |
| WikiClusteringP2P.v2                     |    28.51    |
| WikipediaRerankingMultilingual           |    93.25    |
| WikipediaRetrievalMultilingual           |    94.82    |
| WinoGrande                               |    69.57    |
| XNLI                                     |    78.95    |
| indonli                                  |    59.21    |

Table 7: Full results of Gemini Embedding 2 on MTEB (Multilingual).

| Task Name                  | Performance |
|:---------------------------|:-----------:|
| AppsRetrieval              |    98.60    |
| COIRCodeSearchNetRetrieval |    91.90    |
| CodeEditSearchRetrieval    |    91.94    |
| CodeFeedbackMT             |    92.30    |
| CodeFeedbackST             |    88.59    |
| CodeSearchNetCCRetrieval   |    96.25    |
| CodeSearchNetRetrieval     |    92.96    |
| CodeTransOceanContest      |    93.19    |
| CodeTransOceanDL           |    33.72    |
| CosQA                      |    52.05    |
| StackOverflowQA            |    97.89    |
| SyntheticText2SQL          |    78.11    |

Table 8: Full results of Gemini Embedding 2 on MTEB(Code).

# 9 Contributions and Acknowledgments

**Core Contributors** ($^*$: equal contributions)\
Madhuri Shanbhogue$^*$\
Zhe Li$^*$\
Shanfeng Zhang$^*$\
Gustavo Hernández Ábrego$^*$\
Shih-Cheng Huang$^*$\
Aashi Jain$^*$\
Daniel Salz\
Sonam Goenka\
Chaitra Hegde\
Ji Ma\
Feiyang Chen\
Jiaxing Wu\
Tanmaya Dabral\
Babak Samari\
Kevin Poulet\
Daniel Cer\
Kaifeng Chen\
Paul Suganathan\
Hui Hui\
Jovan Andonov\
Philippe Schlattner\
Jay Han\
Iftekhar Naim\
Wing Lowe\
Vladimir Pchelin\
Albert Yang\
Yi-Ting Chen\
Zhongli Ding\
Grace Zhang\
Georg Heigold\
Yichang Chen\
Antoine Reveillon\
Brendan Mccloskey\
Wenlei Zhou\
Dahun Kim\
Rui Meng\
Emma Wang\
Jack Zheng\
Halley Fede\
Zhen Yang\
Keegan Mosley\
Brian Potetz\
Sahil Dua\
Henrique Schechter Vera\
Shen Gao\
Hesen Zhang\
Andreas Hess\
Hengxuan Ying\
Alberto Montes\
Karan Gill\
Min Choi\
Sebastian Russo\
Anja Hauth\
Jinhyuk Lee\
Michael Boratko\
Megan Barnes\
Vikram Rao\
Claudiu Musat\
Cyril Allauzen\
Ehsan Variani\
Shankar Kumar\
Tom Bagby\
Junyi Jiao\
Yang Gu\
Tengxin Li\
Ayush Agrawal\
Roberto Santana\
Dev Nath\
Stephen Karukas\
Shuoxuan Han\
Lucia Loher\
Alice Twu\
Nidhi Vyas\
Siddharth Bhai\
Frank Palma Gomez\
Wangyuan Zhang\
Chaoren Liu\
Jizheng Yang\
Steve Qiu\
Shijie Zhang\
Sujay Kulkarni\
Sascha Rothe\
Sean Nakamoto

**Leadership**\
Raphael Hoffmann\
Zach Gleicher\
Yunhsuan Sung\
Qin Yin\
Tom Duerig\
Mojtaba Seyedhosseini

**Acknowledgement**\
James Gan, Jon Matthews, Luciano Martins, Patrick Löber, Anna Kelly, Kristen Quan, Roxanne Daniel, Ryan Trostle, Tania Bedrax-Weiss, Srinivasan (Cheenu) Venkatachary, Howard Zhou, Tomas Izo.
