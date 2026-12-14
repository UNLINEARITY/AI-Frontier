---
id: qwen:qwen3-vl-embedding-and-qwen3-vl-reranker-technical-report
title: Qwen3-VL-Embedding and Qwen3-VL-Reranker Technical Report
source_url: https://arxiv.org/abs/2601.04720v2
source_sha256: 6e3ae8b1302fb31618c2db19d89791fced1c55c85cb0871eb01f0d8081b56c0e
arxiv_id: 2601.04720
arxiv_version: v2
arxiv_eprint_sha256: 2d20994a337e4a9d4d45ad8f960323e3d4a05fd002e01a113d6445bd87f929ee
arxiv_main_tex: colm2024_conference.tex
---
# Qwen3-VL-Embedding and Qwen3-VL-Reranker Technical Report

Mingxin Li Yanzhao Zhang<span class="footnote-mark" data-note-num="1"></span> Dingkun Long<span class="footnote-mark" data-note-num="1"></span> Keqin Chen\
Sibo Song Shuai Bai Zhibo Yang Pengjun Xie\
An Yang Dayiheng Liu Jingren Zhou Junyang Lin\
**Tongyi Lab, Alibaba Group**

**Abstract**

In this report, we introduce the Qwen3-VL-Embedding and Qwen3-VL-Reranker model series, the latest extensions of the Qwen family built on the Qwen3-VL foundation model. Together, they provide an end-to-end pipeline for high-precision multimodal search by mapping diverse modalities, including text, images, document images, and video, into a unified representation space. The Qwen3-VL-Embedding model employs a multi-stage training paradigm, progressing from large-scale contrastive pre-training to reranking model distillation, to generate semantically rich high-dimensional vectors. It supports Matryoshka Representation Learning, enabling flexible embedding dimensions, and handles inputs up to 32k tokens. Complementing this, Qwen3-VL-Reranker performs fine-grained relevance estimation for query-document pairs using a cross-encoder architecture with cross-attention mechanisms. Both model series inherit the multilingual capabilities of Qwen3-VL, supporting more than 30 languages, and are released in **2B** and **8B** parameter sizes to accommodate diverse deployment requirements. Empirical evaluations demonstrate that the Qwen3-VL-Embedding series achieves state-of-the-art results across diverse multimodal embedding evaluation benchmarks. Specifically, Qwen3-VL-Embedding-8B attains an overall score of **77.8** on MMEB-V2, ranking first among all models (as of January 8, 2025). This report presents the architecture, training methodology, and practical capabilities of the series, demonstrating their effectiveness on various multimodal retrieval tasks, including image-text retrieval, visual question answering, and video-text matching.

![](images/20eb4aad7f5bac76641886a2b8f2375a31e7c6774f4564701686d6788005d416.webp)

![](images/624883ac283cfd0936cf72fcc789c5fd311742e9c5c12d95de95f12542133191.webp)

Figure 1: Illustration of the Unified Multimodal Representation Space. Qwen3-VL-Embedding model series represent multi-source data (Text, Image, Visual Document, and Video) into a common manifold. By aligning semantic concepts across modalities (e.g., the text "urban architecture" and its corresponding image), the model achieves a holistic understanding of complex visual and textual information.

# 1 Introduction

The exponential growth of multimodal content on the internet has fundamentally transformed how information is created, shared, and consumed. Modern digital ecosystems are increasingly populated with diverse data modalities, including natural images, text documents, infographics, screenshots, and videos. This proliferation necessitates advanced retrieval systems capable of understanding and matching semantic concepts across different modalities, moving beyond traditional text-only search paradigms. Multimodal search, which aims to retrieve relevant content regardless of the query or document modality, has emerged as a critical capability for applications ranging from e-commerce product discovery to scientific literature exploration and social media navigation \[11, 12\].

Within contemporary multimodal retrieval architectures, embedding and reranking models constitute the two most critical modules. The field of multimodal representation learning has witnessed significant progress over the past decade \[27, 28\]. Among these pioneering works, CLIP (Contrastive Language-Image Pre-training) \[35\] has been particularly influential by demonstrating that large-scale contrastive learning on image-text pairs can produce powerful aligned representations. Its success has cemented the importance of learning shared embedding spaces where semantically similar content is positioned proximate in the representation space regardless of its modality.

As the development of foundation models accelerates, multimodal pre-trained vision-language models (VLMs) such as Qwen-VL \[42, 3\] and GPT-4o \[16\] have achieved unprecedented success in multimodal comprehension. Building on these breakthroughs, the multimodal retrieval community has increasingly explored training unified multimodal embedding models based on VLMs. Notable efforts in this space include E5-V \[18\], GME \[47\], BGE-VL \[49\], and VLM2Vec \[29, 19\]. Training unified multimodal representations based on VLMs offers several compelling advantages. First, VLMs possess inherent cross-modal alignment through their pre-training on large-scale image-text datasets. Second, they leverage sophisticated attention mechanisms to capture fine-grained interactions between visual and textual elements. Third, they provide a natural pathway to handling complex multimodal documents such as infographics and presentation slides where visual and textual information are deeply intertwined. Furthermore, VLM-based approaches can inherit the extensive multilingual and multi-domain knowledge encoded in foundation models, enabling more robust generalization across diverse retrieval scenarios.

In this work, we introduce the Qwen3-VL-Embedding and Qwen3-VL-Reranker model series, which are specifically designed for multimodal retrieval applications. Built upon the powerful Qwen3-VL \[3\] foundation model, these models bring together advanced vision-language understanding capabilities with specialized training methodologies tailored for retrieval tasks. The Qwen3-VL-Embedding series employs a sophisticated multi-stage training paradigm that progresses from contrastive pre-training on large-scale multimodal data to knowledge distillation from ranking models, ultimately producing semantically rich embeddings that capture nuanced relationships across modalities. These models support Matryoshka Representation Learning \[21\], allowing users to flexibly select embedding dimensions according to their storage and computational constraints without retraining. Additionally, we incorporate quantization-aware training strategies during the training process to ensure that the generated embeddings maintain robust performance after quantization. This capability significantly improves the storage efficiency and computational friendliness of downstream tasks. The models can process inputs containing up to 32,768 tokens, enabling comprehensive understanding of long documents and videos. Complementing the embedding models, the Qwen3-VL-Reranker series adopts a cross-encoder architecture that performs deep cross-attention between query and document representations, providing precise relevance scores for candidate retrieval results. Both model series inherit the impressive multilingual capabilities of the Qwen3-VL foundation model, supporting more than 30 languages with high proficiency, and are released in two sizes (2B, and 8B parameters) to accommodate diverse application scenarios.

We evaluate the Qwen3-VL-Embedding and Qwen3-VL-ReRanker model series across a comprehensive set of benchmarks spanning multiple tasks and domains. Experimental results demonstrate that our embedding and reranking models achieve state-of-the-art performance across multiple types of downstream tasks. For example, the flagship model Qwen3-VL-Embedding-8B attains a score of 77.8 on the MMEB-V2 benchmark \[29\], as evaluated in January 2026, surpassing all models currently on the leaderboard[^1], including both open-source models and closed-source API services. Beyond multimodal evaluation, in pure text evaluation, the Qwen3-VL-Embedding-8B model achieves a mean task score of 67.9 on the MTEB Multilingual benchmark \[8\], demonstrating highly competitive performance. Moreover, our reranking model delivers competitive results across a range of retrieval tasks. The Qwen3-VL-Reranker-2B model exceeds previously top-performing models in numerous retrieval tasks, while the larger Qwen3-VL-Reranker-8B model demonstrates even superior performance, improving ranking results by 4.1 points over the 2B model across multiple tasks. Furthermore, we include a constructive ablation study to elucidate the key factors contributing to the superior performance of the Qwen3-VL-Embedding series, providing insights into its effectiveness.

In the following sections, we present the architectural design of our model, elaborate on the training procedures, report comprehensive experimental results for both the embedding and reranking components, and conclude this technical report by synthesizing key findings and discussing promising avenues for future investigation.

![](images/7a10806a36b671b88eb847731aaae19dbec0f803fd2b1d056a9a0b1259ebefd6.webp)

Figure 2: Overview of the Qwen3-VL-Embedding and Qwen3-VL-Reranker architecture.

# 2 Model

<table>
<caption>Table 1: Model specifications for the Qwen3-VL-Embedding and Qwen3-VL-Reranker. “Quantization Support” indicates the supported quantization formats for the embeddings. “MRL support” denotes whether the embedding model allows user-specified embedding dimensionalities. “Instruction-aware” indicates whether the models support task-specific customization of the input instruction. </caption>
<thead>
<tr>
<th style="text-align: center;">Model Type</th>
<th style="text-align: center;">Size</th>
<th style="text-align: center;">Layers</th>
<th style="text-align: center;"><table>
<caption>Table 1: Model specifications for the Qwen3-VL-Embedding and Qwen3-VL-Reranker. “Quantization Support” indicates the supported quantization formats for the embeddings. “MRL support” denotes whether the embedding model allows user-specified embedding dimensionalities. “Instruction-aware” indicates whether the models support task-specific customization of the input instruction. </caption>
<tbody>
<tr>
<td style="text-align: center;">Sequence</td>
</tr>
<tr>
<td style="text-align: center;">Length</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 1: Model specifications for the Qwen3-VL-Embedding and Qwen3-VL-Reranker. “Quantization Support” indicates the supported quantization formats for the embeddings. “MRL support” denotes whether the embedding model allows user-specified embedding dimensionalities. “Instruction-aware” indicates whether the models support task-specific customization of the input instruction. </caption>
<tbody>
<tr>
<td style="text-align: center;">Embedding</td>
</tr>
<tr>
<td style="text-align: center;">Dimension</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 1: Model specifications for the Qwen3-VL-Embedding and Qwen3-VL-Reranker. “Quantization Support” indicates the supported quantization formats for the embeddings. “MRL support” denotes whether the embedding model allows user-specified embedding dimensionalities. “Instruction-aware” indicates whether the models support task-specific customization of the input instruction. </caption>
<tbody>
<tr>
<td style="text-align: center;">Quantization</td>
</tr>
<tr>
<td style="text-align: center;">Support</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 1: Model specifications for the Qwen3-VL-Embedding and Qwen3-VL-Reranker. “Quantization Support” indicates the supported quantization formats for the embeddings. “MRL support” denotes whether the embedding model allows user-specified embedding dimensionalities. “Instruction-aware” indicates whether the models support task-specific customization of the input instruction. </caption>
<tbody>
<tr>
<td style="text-align: center;">MRL</td>
</tr>
<tr>
<td style="text-align: center;">Support</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 1: Model specifications for the Qwen3-VL-Embedding and Qwen3-VL-Reranker. “Quantization Support” indicates the supported quantization formats for the embeddings. “MRL support” denotes whether the embedding model allows user-specified embedding dimensionalities. “Instruction-aware” indicates whether the models support task-specific customization of the input instruction. </caption>
<tbody>
<tr>
<td style="text-align: center;">Instruction</td>
</tr>
<tr>
<td style="text-align: center;">Aware</td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;">Qwen3-VL-Embedding</td>
<td style="text-align: center;">2B</td>
<td style="text-align: center;">28</td>
<td style="text-align: center;">32K</td>
<td style="text-align: center;">2048</td>
<td style="text-align: center;">Yes</td>
<td style="text-align: center;">Yes</td>
<td style="text-align: center;">Yes</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">36</td>
<td style="text-align: center;">32K</td>
<td style="text-align: center;">4096</td>
<td style="text-align: center;">Yes</td>
<td style="text-align: center;">Yes</td>
<td style="text-align: center;">Yes</td>
</tr>
<tr>
<td style="text-align: center;">Qwen3-VL-Reranker</td>
<td style="text-align: center;">2B</td>
<td style="text-align: center;">28</td>
<td style="text-align: center;">32K</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">Yes</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">36</td>
<td style="text-align: center;">32K</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">Yes</td>
</tr>
</tbody>
</table>

Qwen3-VL-Embedding and Qwen3-VL-Reranker models are designed to make task-aware relevance judgments for multimodal instances. As shown in Figure 2, the embedding model follows a bi-encoder architecture to produce dense vector representations of instances and uses cosine similarity as the relevance measure. In contrast, the reranking model adopts a cross-encoder architecture to provide more fine-grained relevance estimates for each query–document pair.

#### Model Architecture

Both the embedding and reranking models are built on the Qwen3-VL backbone, using causal attention. After being trained on a large-scale collection of multimodal, multi-task relevance data, they retain the backbone’s world knowledge, multimodal perception, and instruction-following capabilities, while additionally gaining the ability to estimate relevance. We train two model sizes—2B and 8B—and summarize their specifications in Table 1.

#### Embedding Method

The embedding model extracts task-aware dense vectors for multimodal inputs. The input format follows the Qwen3-VL context structure, where the instruction is passed as a system message, with the default instruction being “Represent the user’s input.” The multimodal instance to be represented is passed as a user message, and it can be in the form of text, images, videos, or any combination of these modalities. Finally, a “PAD” (`<|endoftext|>`) token is appended to the input, and the last hidden state corresponding to this token is used as the dense vector representation of the instance.

Input Template for Embedding

    <|im_start|>system
    {Instruction}
    <|im_end|>
    <|im_start|>user
    {Instance}
    <|im_end|>
    <|im_start|>assistant
    <|endoftext|>

#### Reranking Method

The reranking model adopts a pointwise ranking approach, which evaluates the relevance between a pair of multimodal instances according to the relevance definition provided in the instruction. The input format follows the Qwen3-VL context structure, where both the relevance-defining instruction and the pair of multimodal instances to be evaluated are passed as user messages. These multimodal inputs can be text, images, videos, or any combination of these modalities. Finally, the relevance estimation for the pair is obtained by calculating the model’s probability of predicting “yes” or “no” as the next output token.

Input Template for Reranking

    <|im_start|>system
    Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".
    <|im_end|>
    <|im_start|>user
    <Instruct>: {Instruction} 
    <Query>: {Query} 
    <Document>: {Document}
    <|im_end|>
    <|im_start|>assistant

# 3 Data

To endow the model with universal representation capabilities across diverse modalities, tasks, and domains, we curated a massive-scale dataset. The distribution of different categories within the dataset is illustrated in Figure 3. However, both publicly available and proprietary in-house data exhibit significant imbalances and, in specific scenarios, notable scarcity across these dimensions. To address these challenges, we leverage data synthesis to construct a balanced training corpus that ensures robust coverage across all modalities, tasks, and domains.

## 3.1 Dataset Format

The complete dataset comprises multiple sub-datasets, denoted as $\mathcal{D} = \{D_i\}_{i=1}^M$. Each sub-dataset $D_i$ is defined by a quadruple $D_i = (I_i, Q_i, C_i, R_i)$, structured as follows:

- **Instruction** ($I_i$): A textual description defining the specific relevance criteria and task objectives for the sub-dataset.

- **Queries** ($Q_i$): A collection of $N_q$ query objects, $Q_i = \{q_{j}\}_{j=1}^{N_q}$. Each $q_{j}$ can consist of text, images, videos, or any multimodal combination thereof.

- **Corpus** ($C_i$): A repository of $N_d$ document objects, $C_i = \{d_{j}\}_{j=1}^{N_d}$. Similar to queries, each $d_{j}$ may be a single modality or a multimodal composite of text, images, and videos.

- **Relevance Labels** ($R_i$): This component identifies the relationships between queries and documents, denoted as $R_i = \{(q_{j}, \{d_{j,k}^+\}_{k=1}^{n^+}, \{d_{j,k}^-\}_{k=1}^{n^-})\}_{j=1}^{N_q}$. For each query $q_{j}$, $\{d_{j,k}^+\}_{k=1}^{n^+} \subset C_i$ represents the set of relevant documents (positive documents), while $\{d_{j,k}^-\}_{k=1}^{n^-} \subset C_i$ represents the set of irrelevant documents (negative documents).

Representative dataset examples are presented in Appendix A.

## 3.2 Data Synthesis

![](images/2491dc4a3c274bb565d3092e4b11b3719b1992e0bd8866b0d5c0f460c0f2d495.webp)

Figure 3: Distribution of different categories in the training data.

![](images/32b4dc187b7a216c2d63368e12ccc2bc0614cb11c9f426d3f9fccc7e08a49330.webp)

Figure 4: Data distribution of the seed pool for data synthesis.

We employ data synthesis to construct various sub-datasets $D_i$. Specifically, we extend the methodology introduced in Qwen3 Embedding \[34\] to multimodal scenarios.

#### Seed Pool Construction

Since the diversity of synthesized data depends on the underlying seed pool, we first aggregate an extensive collection of high-quality and diverse raw image and video datasets. To establish a high-quality foundation, we first apply coarse-grained quality filtering to prune assets with low resolutions or irregular aspect ratios. This is followed by structural refinement, specifically employing scene cut detection and removing static or corrupted segments, to preserve the integrity of temporal dynamics in video data. Subsequently, we leverage Qwen3-VL-32B \[3\] to generate fine-grained categorical labels for the remaining assets. To ensure cross-modal alignment, we implement a rigorous filtering mechanism that excludes samples with low-confidence annotations or poor visual-text correspondence, as measured by similarity scores from the GME \[47\] embedding model. Finally, we perform category-wise rebalancing on the refined dataset to construct the final seed pool. The resulting category distribution is illustrated in Figure 4.

Based on the seed pool, we leverage Qwen3-VL-32B \[3\] to perform multimodal and multi-task annotation.

#### Image Tasks Annotation

We synthesize image datasets across three primary task paradigms:

1.  **Image Classification**: The query $q$ comprises an image and a classification instruction, while the document $d$ is the specific category label. We synthesize datasets for a wide range of classification tasks, including object recognition, scene parsing, landmark identification, and action recognition. For each sample, the model designates a specific task type and annotates the image with its ground-truth category along with a semantically confusing negative label.

2.  **Image Question Answering**: The query $q$ consists of an image and a grounded question, and the document $d$ is the corresponding answer. We generate diverse QA pairs covering factoid identification, visual reasoning, OCR-based data extraction, and domain-specific knowledge inquiry. Following a prescribed task orientation, the model formulates a question based on the visual content, providing a ground-truth response and a plausible but deceptive distractor.

3.  **Image Retrieval**: The query $q$ is a search text, and the document $d$ is the candidate image. We synthesize retrieval queries across a hierarchy of semantic depths, spanning direct visual descriptions, abstract narrative scenarios, compositional logical constraints, and knowledge-centric textual localization. The model assigns a specific retrieval intent and generates a corresponding search query that captures either the salient visual features or the embedded textual logic within the image.

#### Video Tasks Annotation

We synthesize video datasets across four primary task paradigms:

1.  **Video Classification**: The query $q$ combines a video with a classification task, and the document $d$ is the resulting category. We synthesize datasets for diverse classification tasks, including activity recognition, scene parsing, event categorization, and sentiment/intent analysis. For each sample, the model identifies its category and generates a semantically related negative label.

2.  **Video Question Answering**: The query $q$ includes a video and a question, while the document $d$ is the answer. We generate diverse QA pairs spanning factual identification, temporal grounding, thematic reasoning, and cinematic analysis. Guided by a specified task type, the model formulates a question and provides a correct response and a deceptive distractor.

3.  **Video Retrieval**: The query $q$ is a textual description, and the document $d$ is the video. We synthesize retrieval queries across a spectrum of semantic granularities, ranging from entity and action-centric searches to temporal-event descriptions, thematic/emotional discovery, and instructional tutorial localization. The model produces a search query that captures the primary events and thematic content of the video.

4.  **Moment Retrieval**: The query $q$ is a textual query (optionally including a keyframe), and the document $d$ is a specific video segment. The moment retrieval task aims at fine-grained temporal grounding. The model identifies a specific target—such as an action, object, or character—and localizes a relevant temporal segment. Simultaneously, it identifies an irrelevant segment with a clear temporal gap to serve as a negative contrast.

Prior to synthesizing task-specific annotations, we require the model to generate a descriptive caption for each image or video to provide necessary context. This two-step approach ensures higher quality and consistency in the subsequent annotation generation. Selected prompt examples for the synthesis of specific tasks are provided in Appendix B.

## 3.3 Positive Refinement and Hard Negative Mining

Hard negative samples play a crucial role in contrastive representation learning \[37\]. To enhance the quality of positive pairs and identify effective hard negatives, we implement an automated two-stage mining pipeline: Recall and Relevance Filtering.

#### Recall

For each sub-dataset $D_i$, we use an embedding model to extract representations for all queries $q_j \in Q_i$ and documents $d_k \in C_i$. For each query $q_j$, we retrieve the top-$K$ most relevant candidates $\{d_k\}_{k=1}^K$ based on cosine similarity, denoted as relevance scores $S = \{s_{j,k}\}_{k=1}^K$.

#### Relevance Filtering

Finally, we refine the relevance labels $R_i$ based on the relevance scores $S$ to eliminate noise:

- **Positive Refinement**: We retain $q_j$ only if at least one positive document $d^+ \in \{d_k\}_{k=1}^{K}$ achieves a score $s > t^+$, where $t^+$ is a hyperparameter acting as the score threshold. If no such candidate exists, the query $q_j$ is discarded.

- **Hard Negative Selection**: For a valid query $q_j$, we compute the average score of its refined positive samples, $\bar{s}^+$. Any non-positive document $d \in \{d_k\}_{k=1}^{K}$ is selected as a hard negative only if its score satisfies $s < \bar{s}^+ + \delta^-$, where $\delta^-$ is a small safety margin to prevent the inclusion of “false negatives”.

# 4 Training Strategy

![](images/fa526ff06f76bab902c8656ca878ec8e9f40ade8493fd6988154dbebe281c404.webp)

Figure 5: The multi-stage training pipeline of Qwen3-VL-Embedding and Qwen3-VL-Reranker.

To train our Qwen3-VL-Embedding and Qwen3-VL-Reranker, we employ a multi-stage training pipeline, as shown in Figure 5. This approach is designed to mitigate the data imbalance between abundant weakly-supervised data and scarce high-quality samples \[40, 24, 6, 34\]. The model is first pre-trained on vast amounts of weakly supervised, noisy data to establish a baseline for relevance understanding and to boost generalization. We then perform fine-tuning on high-quality, task-specific datasets to steer the model toward more precise relevance scoring and fine-grained interaction. In addition to the aforementioned reasons, another objective of the multi-stage training strategy is to bootstrap both data quality and model performance. As the training progresses through successive stages, the model’s capabilities are continuously enhanced. This improvement, in turn, facilitates more effective data mining, thereby refining the quality of the training data. This iterative cycle ultimately leads to a substantial boost in the model’s overall performance.

## 4.1 Multi-stage Training

We implement a three-stage training strategy as follows:

#### Stage 1: Contrastive Pre-training

In the pre-training stage, we first perform contrastive learning on the embedding model using large-scale, multimodal, and multi-task synthetic data. The synthetic data utilized in this stage is mined using the methodology described in Section 3.3, utilizing an existing open-source model \[47\] as the embedding model.

The optimization objective employed during training is defined in Equation 1. Upon completion of this stage, we obtain the initial model version, Qwen3-VL-Embedding: s0.

#### Stage 2: Multi-Task Contrastive Learning and Supervised Fine-Tuning

In this stage, we primarily utilize a combination of curated public datasets and proprietary in-house data, augmented with sampled synthetic data to address the task imbalance inherent in existing datasets. Benefiting from the improved multi-task performance of Qwen3-VL-Embedding: s0, we employ this model to perform data mining, thereby ensuring high data quality across various tasks. We then train our embedding model using multi-task contrastive learning, implementing tailored contrastive objectives for different task types (see Section 5.1 for details). This results in Qwen3-VL-Embedding: s1.

Simultaneously, we train a new reranking model, Qwen3-VL-Reranker, by training on the retrieval-specific subset of the newly mined data, using Equation 4 as the optimization objective. This subset encompasses diverse tasks, including image retrieval, video retrieval, moment retrieval, and visual document retrieval. The resulting model demonstrates superior performance across these retrieval-centric tasks.

#### Stage 3: Distillation and Model Merging

In this final stage, we further enhance the embedding model by distilling the relevance discrimination expertise from the previously trained Qwen3-VL-Reranker. To achieve this, we curate a compact sub-dataset from both public and proprietary sources, ensuring a balanced distribution across multiple retrieval categories. We then employ Qwen3-VL-Reranker to generate fine-grained relevance scores for this subset, which serves as the supervision signal for training the embedding model under the objective defined in Equation 3. This distillation process yields Qwen3-VL-Embedding: s2.

While Qwen3-VL-Embedding: s2 exhibits significant gains in retrieval-centric tasks, it suffers a slight performance degradation in classification and QA tasks. To address this, we merge Qwen3-VL-Embedding: s2 with Qwen3-VL-Embedding: s1 using the methodology proposed by \[25\]. This process results in our final model, Qwen3-VL-Embedding: s3, which achieves optimal and balanced performance across all evaluated tasks.

## 4.2 Implementation

We employ Low-Rank Adaptation (LoRA) \[2\] for model training, with the model parameters initialized from Qwen3-VL-Instruct. This approach offers several key advantages: 1) reduced memory footprint, allowing for larger effective batch sizes; 2) enhanced generalization performance; and 3) significantly more efficient hyperparameter search for model merging \[25\]. Additionally, we adopt dynamic resolution and frame rates. For the image modality, we preserve the original aspect ratio while capping the maximum token consumption at 1,280 (approximately $1.3 \times 10^6$ pixels). For video, we first sample at 1 FPS with a maximum of 64 frames. For each frame, the aspect ratio is maintained, and the total token budget for all frames is constrained to 4,500 (approximately $9.2 \times 10^6$ pixels).

# 5 Training Objective

This section outlines the training objectives for the Qwen3-VL-Embedding and Qwen3-VL-Reranker. For Qwen3-VL Embedding model, We extend the loss function from the Qwen3 Embedding model \[34\] to handle a wider variety of data types. We also integrate two key techniques: Matryoshka Representation Learning (MRL) \[21\] to produce variable-dimension embeddings, and Quantization-Aware Training (QAT) \[10\] to support multiple numerical precisions. Together, these methods reduce storage and compute costs, improving inference efficiency. The Qwen3-VL-Reranker adopts the same objective function as Qwen3 Reranker \[34\]. The specific loss functions for each model are detailed below.

## 5.1 Loss Functions for the Embedding Model

The training of Qwen3-VL-Embedding involves diverse data types across multiple stages. To accommodate this, we employ distinct loss function tailored to the specific characteristics of each data category.

#### Loss for Retrieval Data

This category includes data from various multimodal and cross-modal retrieval tasks, such as Text-to-Text (T2T), Text-to-Image (T2I), and Image+Text-to-Image+Text (IT2IT) retrieval. In Stage 1, we use the same InfoNCE loss \[33\] formulation as in the Qwen3-Embedding: $$\begin{equation}

    \mathcal{L}_\textrm{retrieval} = - \frac{1}{N} \sum_i^N \log\frac{e^{(s(q_i, d_i^+)/\tau)}}{Z_i},
\end{equation}$$ where $s(\cdot, \cdot)$ is a similarity function (we use cosine similarity), $\tau$ is a temperature parameter, and $Z_i$ aggregates scores from the positive pair and various types of negative pairs: $$\begin{equation*}
    Z_i = e^{(s(q_i, d_i^+) / \tau)}  + \sum_k^K m_{ik}e^{(s(q_i, d_{i,k}^-)/\tau)} + \sum_{j\neq i} m_{ij}e^{(s(q_i, q_j) / \tau)} + \sum_{j\neq i} m_{ij}e^{(s(d_i^+, d_j) / \tau)} + \sum_{j\neq i} m_{ij}e^{(s(q_i, d_j) / \tau)}
\end{equation*}$$ corresponding to similarities with (1) the positive document $d_i^+$, (2) $K$ hard negatives $\{d_{i,k}^-\}_{k=1}^{K}$, (3) other in-batch queries $\{q_j\}_{j\neq i}$, (4) other in-batch documents $\{d_j\}_{j\neq i}$ contrasted with $d_i^+$, and (5) other in-batch documents $\{d_j\}_{j\neq i}$ contrasted with $q_i$. $m_{ij}$ is a masking factor to mitigate the impact of false negatives: $$\begin{equation*}
m_{ij}=
\begin{cases}
0, & \text{if } s_{ij} > s(q_i,d_i^+) + 0.1 \text{ or } d_j = d_i^+,\\
1, & \text{otherwise},
\end{cases}
\end{equation*}$$ where $s_{ij}$ denotes the corresponding similarity score (e.g., $s(q_i,d_j)$ or $s(q_i,q_j)$).

In Stage 2, we further modify the objective by removing the query–query and document–document terms from $Z_i$. Empirically, this adjustment yields better performance on high-quality multimodal retrieval data.

#### Loss for Classification Data

For text or image classification tasks, we likewise formulate training as contrastive learning. Specifically, the instance to be classified is treated as a query $q$, and its class label is treated as the corresponding document $d^+$. In contrast to retrieval, negative samples are restricted to explicitly incorrect labels for the same query, while other labels in the batch are ignored to avoid introducing false negatives.

#### Semantic Textual Similarity (STS) Data

STS datasets are symmetric and thus do not admit a natural query–document asymmetry. Moreover, supervision is typically provided as real-valued similarity scores. To exploit this fine-grained signal, we optimize the model with the CoSent loss \[1\], which encourages cosine similarities between paired embeddings to preserve the ordering induced by ground-truth similarity scores: $$\begin{equation}

\mathcal{L}_{\mathrm{sts}}
=
\log\!\left(
1 + \sum_{\hat{s}(q_i,d_j) > \hat{s}(q_m,d_n)}
\exp\!\left(
\frac{\cos(q_m,d_n) - \cos(q_i,d_j)}{\tau}
\right)
\right),
\end{equation}$$

where $\hat{s}(q_i, d_j)$ denotes the ground-truth score for the pair $(q_i, d_j)$.

#### Distillation Data

In the final training stage, we further improve the embedding model via knowledge distillation. We sample a high-quality subset from the union of all training data and use a strong reranker to provide supervision. Concretely, for each query $q$, we pre-compute (offline) reranker relevance logits for its positive document and $k$ negatives. During training, we compute embedding-based scores online using cosine similarity and minimize a distribution-matching objective (cross-entropy) to align the embedding model’s score distribution with that of the reranker: $$\begin{equation}
\mathcal{L}_{\text{distill}}
=
-\sum_{i=1}^{k+1} P_{\text{reranker}}(d_i \mid q)\,
\log P_{\text{embedding}}(d_i \mid q),
\end{equation}$$ where $P(d_i \mid q)$ is the softmax distribution over the $(k{+}1)$ candidate documents (one positive and $k$ negatives) for query $q$.

### 5.1.1 Additional Techniques for Efficient Inference

In practical retrieval systems, index construction requires storing a large number of embeddings offline. To reduce storage overhead and improve retrieval efficiency, we incorporate the following auxiliary training objectives.

#### Matryoshka Representation Learning (MRL)

When optimizing the objectives described above, we compute each loss not only on the full-dimensional embedding, but also on truncated lower-dimensional prefixes of the same representation \[21\]. Empirically, training over a sufficiently dense set of MRL dimensions yields strong generalization, enabling competitive performance at intermediate dimensions that are not explicitly included during training.

#### Quantization-Aware Training (QAT)

Storing embeddings with lower numerical precision (int8 or binary) can further reduce both storage and compute overhead. To preserve embedding quality under low-precision representations, we adopt a quantization-aware training (QAT) strategy. Concretely, during training we compute the optimization objective using both full-precision embeddings and their low-precision (quantized) counterparts, so that the model learns to produce embeddings that are robust to quantization. This allows the learned representations to better adapt to low-bit embedding formats, mitigating the performance degradation that may otherwise occur at deployment time. We instantiate QAT with Learned Step Size Quantization (LSQ) \[10\]. LSQ treats the quantization scale (step size) as a learnable parameter and optimizes it jointly with the model weights via backpropagation. In addition, it uses a Straight-Through Estimator (STE) \[5\] to propagate gradients through the non-differentiable rounding operation, enabling end-to-end training under simulated quantization.

## 5.2 Loss Function for the Reranking Model

We frame reranking as a binary classification problem: given a query–document pair, the model predicts either a special yes token (relevant) or no token (irrelevant).

$$\begin{equation}

        \mathcal{L}_\textrm{reranking} = -\log p(l|I,q,d),
\end{equation}$$

where $p(\cdot|*)$ denotes the probability assigned by the VLM. The label $l$ is “yes” for positive pairs and “no” for negatives. This loss function encourages the model to assign higher probabilities to correct labels, thereby improving the ranking performance \[7\].

During inference, the final relevance score is computed by applying the sigmoid function to the difference between the logits of the ’yes’ and ’no’ tokens: $$\begin{equation}
    s = \text{sigmoid}(\text{logit}(\text{yes}) - \text{logit}(\text{no})).
\end{equation}$$

# 6 Evaluation

## 6.1 Multimodal Benchmarks

<table>
<caption>Table 2: Results on the MMEB-V2 benchmark [29]. CLS: classification, QA: question answering, RET: retrieval, GD: grounding, MRET: moment retrieval, VDR: ViDoRe, VR: VisRAG, OOD: out-of-distribution. <span class="math inline">$\textsuperscript{\dag}$</span>: link to the model’s homepage. All models except IFM-TTE have been re-evaluated on the updated VisDoc OOD<a href="#fn1" class="footnote-ref" id="fnref1" role="doc-noteref"><sup>1</sup></a>split. </caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Model</strong></th>
<th style="text-align: center;"><strong>Size</strong></th>
<th style="text-align: center;"><strong>Image</strong></th>
<th style="text-align: center;"><strong>Video</strong></th>
<th style="text-align: center;"><strong>VisDoc</strong></th>
<th style="text-align: center;"><strong>All</strong></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>3-7</span> (lr)<span>8-12</span> (lr)<span>13-17</span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>CLS</strong></td>
<td style="text-align: center;"><strong>QA</strong></td>
<td style="text-align: center;"><strong>RET</strong></td>
<td style="text-align: center;"><strong>GD</strong></td>
<td style="text-align: center;"><strong>Overall</strong></td>
<td style="text-align: center;"><strong>CLS</strong></td>
<td style="text-align: center;"><strong>QA</strong></td>
<td style="text-align: center;"><strong>RET</strong></td>
<td style="text-align: center;"><strong>MRET</strong></td>
<td style="text-align: center;"><strong>Overall</strong></td>
<td style="text-align: center;"><strong>VDRv1</strong></td>
<td style="text-align: center;"><strong>VDRv2</strong></td>
<td style="text-align: center;"><strong>VR</strong></td>
<td style="text-align: center;"><strong>OOD</strong></td>
<td style="text-align: center;"><strong>Overall</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><strong># of Datasets</strong> <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\rightarrow</annotation></semantics></math></td>
<td style="text-align: center;"></td>
<td style="text-align: center;">10</td>
<td style="text-align: center;">10</td>
<td style="text-align: center;">12</td>
<td style="text-align: center;">4</td>
<td style="text-align: center;">36</td>
<td style="text-align: center;">5</td>
<td style="text-align: center;">5</td>
<td style="text-align: center;">5</td>
<td style="text-align: center;">3</td>
<td style="text-align: center;">18</td>
<td style="text-align: center;">10</td>
<td style="text-align: center;">4</td>
<td style="text-align: center;">6</td>
<td style="text-align: center;">4</td>
<td style="text-align: center;">24</td>
<td style="text-align: center;">78</td>
</tr>
<tr>
<td style="text-align: left;"><strong><em>Open-Source Models</em></strong></td>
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
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">VLM2Vec [19]</td>
<td style="text-align: center;">2B</td>
<td style="text-align: center;">58.7</td>
<td style="text-align: center;">49.3</td>
<td style="text-align: center;">65.0</td>
<td style="text-align: center;">72.9</td>
<td style="text-align: center;">59.7</td>
<td style="text-align: center;">33.4</td>
<td style="text-align: center;">30.5</td>
<td style="text-align: center;">20.6</td>
<td style="text-align: center;">30.7</td>
<td style="text-align: center;">28.6</td>
<td style="text-align: center;">49.8</td>
<td style="text-align: center;">13.5</td>
<td style="text-align: center;">51.8</td>
<td style="text-align: center;">48.2</td>
<td style="text-align: center;">44.0</td>
<td style="text-align: center;">47.7</td>
</tr>
<tr>
<td style="text-align: left;">VLM2Vec-V2 [29]</td>
<td style="text-align: center;">2B</td>
<td style="text-align: center;">62.9</td>
<td style="text-align: center;">56.3</td>
<td style="text-align: center;">69.5</td>
<td style="text-align: center;">77.3</td>
<td style="text-align: center;">64.9</td>
<td style="text-align: center;">39.3</td>
<td style="text-align: center;">34.3</td>
<td style="text-align: center;">28.8</td>
<td style="text-align: center;">36.8</td>
<td style="text-align: center;">34.6</td>
<td style="text-align: center;">75.5</td>
<td style="text-align: center;">44.9</td>
<td style="text-align: center;">79.4</td>
<td style="text-align: center;">62.2</td>
<td style="text-align: center;">69.2</td>
<td style="text-align: center;">59.2</td>
</tr>
<tr>
<td style="text-align: left;">GME [47]</td>
<td style="text-align: center;">2B</td>
<td style="text-align: center;">54.4</td>
<td style="text-align: center;">29.9</td>
<td style="text-align: center;">66.9</td>
<td style="text-align: center;">55.5</td>
<td style="text-align: center;">51.9</td>
<td style="text-align: center;">34.9</td>
<td style="text-align: center;">42.0</td>
<td style="text-align: center;">25.6</td>
<td style="text-align: center;">31.1</td>
<td style="text-align: center;">33.6</td>
<td style="text-align: center;">86.1</td>
<td style="text-align: center;">54.0</td>
<td style="text-align: center;">82.5</td>
<td style="text-align: center;">67.5</td>
<td style="text-align: center;">76.8</td>
<td style="text-align: center;">55.3</td>
</tr>
<tr>
<td style="text-align: left;">Ops-MM-embedding-v1<a href="https://huggingface.co/OpenSearch-AI/Ops-MM-embedding-v1-2B"><span class="math inline">$\textsuperscript{\dag}$</span></a></td>
<td style="text-align: center;">2B</td>
<td style="text-align: center;">68.1</td>
<td style="text-align: center;">65.1</td>
<td style="text-align: center;">69.2</td>
<td style="text-align: center;">80.9</td>
<td style="text-align: center;">69.0</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">55.6</td>
<td style="text-align: center;">41.8</td>
<td style="text-align: center;">33.7</td>
<td style="text-align: center;">47.6</td>
<td style="text-align: center;">76.4</td>
<td style="text-align: center;">53.2</td>
<td style="text-align: center;">77.6</td>
<td style="text-align: center;">64.2</td>
<td style="text-align: center;">70.8</td>
<td style="text-align: center;">64.6</td>
</tr>
<tr>
<td style="text-align: left;">RzenEmbed [17]</td>
<td style="text-align: center;">2B</td>
<td style="text-align: center;">68.5</td>
<td style="text-align: center;">66.3</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;">90.3</td>
<td style="text-align: center;">72.3</td>
<td style="text-align: center;">50.4</td>
<td style="text-align: center;">49.7</td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;">38.9</td>
<td style="text-align: center;">47.3</td>
<td style="text-align: center;">87.1</td>
<td style="text-align: center;">55.1</td>
<td style="text-align: center;">87.2</td>
<td style="text-align: center;">43.4</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;">67.2</td>
</tr>
<tr>
<td style="text-align: left;"><p><span>1-18</span></p>
<p>VLM2Vec [19]</p></td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">62.7</td>
<td style="text-align: center;">56.9</td>
<td style="text-align: center;">69.4</td>
<td style="text-align: center;">82.2</td>
<td style="text-align: center;">65.5</td>
<td style="text-align: center;">39.1</td>
<td style="text-align: center;">30.0</td>
<td style="text-align: center;">29.0</td>
<td style="text-align: center;">38.9</td>
<td style="text-align: center;">33.7</td>
<td style="text-align: center;">56.9</td>
<td style="text-align: center;">9.4</td>
<td style="text-align: center;">59.1</td>
<td style="text-align: center;">54.0</td>
<td style="text-align: center;">49.1</td>
<td style="text-align: center;">53.1</td>
</tr>
<tr>
<td style="text-align: left;">GME [47]</td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">57.7</td>
<td style="text-align: center;">34.7</td>
<td style="text-align: center;">71.2</td>
<td style="text-align: center;">59.3</td>
<td style="text-align: center;">56.0</td>
<td style="text-align: center;">37.4</td>
<td style="text-align: center;">50.4</td>
<td style="text-align: center;">28.4</td>
<td style="text-align: center;">37.0</td>
<td style="text-align: center;">38.4</td>
<td style="text-align: center;">89.4</td>
<td style="text-align: center;">55.6</td>
<td style="text-align: center;">85.0</td>
<td style="text-align: center;">68.3</td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;">59.1</td>
</tr>
<tr>
<td style="text-align: left;">Ops-MM-embedding-v1<a href="https://huggingface.co/OpenSearch-AI/Ops-MM-embedding-v1-7B"><span class="math inline">$\textsuperscript{\dag}$</span></a></td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">69.7</td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;">73.1</td>
<td style="text-align: center;">87.2</td>
<td style="text-align: center;">72.7</td>
<td style="text-align: center;">59.7</td>
<td style="text-align: center;">62.2</td>
<td style="text-align: center;">45.7</td>
<td style="text-align: center;">43.2</td>
<td style="text-align: center;">53.8</td>
<td style="text-align: center;">80.1</td>
<td style="text-align: center;">59.6</td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;">67.8</td>
<td style="text-align: center;">74.4</td>
<td style="text-align: center;">68.9</td>
</tr>
<tr>
<td style="text-align: left;">RzenEmbed [17]</td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">70.6</td>
<td style="text-align: center;">71.7</td>
<td style="text-align: center;">78.5</td>
<td style="text-align: center;">92.1</td>
<td style="text-align: center;">75.9</td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;">63.5</td>
<td style="text-align: center;">51.0</td>
<td style="text-align: center;">45.5</td>
<td style="text-align: center;">55.7</td>
<td style="text-align: center;">89.7</td>
<td style="text-align: center;">60.7</td>
<td style="text-align: center;">88.7</td>
<td style="text-align: center;">69.9</td>
<td style="text-align: center;">81.3</td>
<td style="text-align: center;">72.9</td>
</tr>
<tr>
<td style="text-align: left;"><strong><em>Closed-Source Models</em></strong></td>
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
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">IFM-TTE<a href="https://interestfm-tte.github.io/"><span class="math inline">$\textsuperscript{\dag}$</span></a></td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">78.5</td>
<td style="text-align: center;">74.6</td>
<td style="text-align: center;">89.3</td>
<td style="text-align: center;">77.9</td>
<td style="text-align: center;">60.5</td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;">51.7</td>
<td style="text-align: center;">54.9</td>
<td style="text-align: center;">59.2</td>
<td style="text-align: center;">85.2</td>
<td style="text-align: center;">71.5</td>
<td style="text-align: center;">92.7</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;">79.5</td>
<td style="text-align: center;">74.1</td>
</tr>
<tr>
<td style="text-align: left;">Seed-1.6-embedding-0615<a href="https://seed1-6-embedding.github.io/"><span class="math inline">$\textsuperscript{\dag}$</span></a></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">76.1</td>
<td style="text-align: center;">74.0</td>
<td style="text-align: center;">77.9</td>
<td style="text-align: center;">91.3</td>
<td style="text-align: center;">77.8</td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;">60.8</td>
<td style="text-align: center;">51.3</td>
<td style="text-align: center;">53.5</td>
<td style="text-align: center;">55.3</td>
<td style="text-align: center;">85.3</td>
<td style="text-align: center;">56.6</td>
<td style="text-align: center;">84.7</td>
<td style="text-align: center;">68.6</td>
<td style="text-align: center;">77.7</td>
<td style="text-align: center;">72.6</td>
</tr>
<tr>
<td style="text-align: left;">Seed-1.6-embedding-1215<a href="https://seed1-6-embedding.github.io/"><span class="math inline">$\textsuperscript{\dag}$</span></a></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">75.0</td>
<td style="text-align: center;">74.9</td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;">89.0</td>
<td style="text-align: center;">78.0</td>
<td style="text-align: center;">85.2</td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">59.1</td>
<td style="text-align: center;">54.8</td>
<td style="text-align: center;">67.7</td>
<td style="text-align: center;">90.0</td>
<td style="text-align: center;">60.3</td>
<td style="text-align: center;">90.0</td>
<td style="text-align: center;">70.7</td>
<td style="text-align: center;">82.2</td>
<td style="text-align: center;">76.9</td>
</tr>
<tr>
<td style="text-align: left;"><strong><em>Qwen3 VL Embedding Models</em></strong></td>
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
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL-Embedding-2B</strong></td>
<td style="text-align: center;">2B</td>
<td style="text-align: center;">70.3</td>
<td style="text-align: center;">74.3</td>
<td style="text-align: center;">74.8</td>
<td style="text-align: center;">88.5</td>
<td style="text-align: center;">75.0</td>
<td style="text-align: center;">71.9</td>
<td style="text-align: center;">64.9</td>
<td style="text-align: center;">53.9</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;">61.9</td>
<td style="text-align: center;">84.4</td>
<td style="text-align: center;">65.3</td>
<td style="text-align: center;">86.4</td>
<td style="text-align: center;">69.4</td>
<td style="text-align: center;">79.2</td>
<td style="text-align: center;">73.2</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL-Embedding-8B</strong></td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">74.2</td>
<td style="text-align: center;">81.1</td>
<td style="text-align: center;">80.2</td>
<td style="text-align: center;">92.3</td>
<td style="text-align: center;">80.1</td>
<td style="text-align: center;">78.4</td>
<td style="text-align: center;">71.0</td>
<td style="text-align: center;">58.7</td>
<td style="text-align: center;">56.1</td>
<td style="text-align: center;">67.1</td>
<td style="text-align: center;">87.2</td>
<td style="text-align: center;">69.9</td>
<td style="text-align: center;">88.7</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">82.4</td>
<td style="text-align: center;">77.8</td>
</tr>
</tbody>
</table>
1. <https://huggingface.co/datasets/VLM2Vec/MMLongBench-page-fixed>, <https://huggingface.co/datasets/VLM2Vec/ViDoSeek-page-fixed>↩︎

To evaluate the overall performance of Qwen3-VL-Embedding in multimodal and multi-task representation learning, we report its results on the MMEB-v2 benchmark \[29\]. MMEB-v2 provides a comprehensive assessment spanning three primary domains—Image, Video, and Visual Document—comprising nine task categories and 78 datasets in total. We compared our model against several prominent open-source and proprietary baselines. During evaluation, the context length is constrained to 16,384 tokens. For image-based tasks, the maximum token consumption is set at 1,800, while for video-based tasks, we cap the total tokens at 15,000 and the frame count at 64. As summarized in Table 2, the results demonstrate that our model achieves state-of-the-art (SOTA) average performance and exhibits exceptional proficiency across all three domains. Specifically, Qwen3-VL-Embedding-8B achieves an average score of 77.8 on MMEB-v2, representing a 6.7% improvement over the previous best open-source model.

## 6.2 Visual Document Benchmarks

In addition to the evaluation datasets in MMEB-V2, we conducted further tests on the latest JinaVDR \[14\] and Vidore-v3 [^3] benchmarks for visual document retrieval tasks. We compared our models with current state-of-the-art ColPali-style models, with the results illustrated in Table 3. As shown, our embedding model achieves performance comparable to ColPali-style models that require significantly higher computational costs. Furthermore, our reranker model substantially outperforms ColPali models of a similar parameter size.

| Model | Size | VisRAG | VisDocOOD | Vidore-v1 | Vidore-v2 | Vidore-v3 | JinaVDR | Avg |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| llama-nemoretriever-colembed-1b-v1 \[45\] | 1B | 82.4 | 65.6 | 90.5 | 62.1 | 55.5 | 66.4 | 70.4 |
| llama-nemoretriever-colembed-3b-v1 \[45\] | 3B | 85.5 | 69.7 | 91.0 | 55.5 | 57.1 | 67.8 | 71.1 |
| colnomic-embed-multimodal-3b \[32\] | 3B | 86.8 | 71.0 | 89.7 | 63.5 | 56.4 | 77.6 | 74.2 |
| colqwen2.5-v0.2 \[11\] | 3B | 86.6 | 70.9 | 89.5 | 59.3 | 52.4 | 75.6 | 72.4 |
| tomoro-colqwen3-embed-4b \[15\] | 4B | 89.0 | 75.9 | 90.6 | 66.0 | 60.2 | 76.2 | 76.5 |
| colnomic-embed-multimodal-7b \[32\] | 7B | 88.7 | 75.6 | 90.0 | 62.0 | 57.6 | 78.9 | 75.5 |
| tomoro-colqwen3-embed-8b \[15\] | 8B | 90.2 | 76.8 | 90.8 | 67.7 | 61.6 | 79.2 | 77.7 |
| ***Qwen3 VL Embedding Models*** |  |  |  |  |  |  |  |  |
| Qwen3-VL-Embedding-2B | 2B | 86.4 | 69.4 | 84.4 | 65.3 | 52.9 | 71.0 | 71.6 |
| Qwen3-VL-Embedding-8B | 8B | 88.7 | 73.3 | 87.2 | 69.9 | 59.0 | 76.9 | 75.8 |
| ***Qwen3 VL Reranking Models*** |  |  |  |  |  |  |  |  |
| Qwen3-VL-Ranker-2B | 2B | 90.2 | 72.5 | 90.5 | 65.2 | 60.8 | 80.9 | 76.7 |
| Qwen3-VL-Ranker-8B | 8B | 91.2 | 75.7 | 91.9 | 72.8 | 66.7 | 83.6 | 80.3 |

Table 3: Results on visual document retrieval benchmarks. All results are obtained from our experimental runs.

## 6.3 Text Benchmarks

Table 4 compares our Qwen3-VL-Embedding models with standard text-only embedding models on the MMTEB \[9\] benchmark. Compared to text-only Qwen3 embedding models of similar sizes, the Qwen3-VL-Embedding model series show slightly lower performance. Nevertheless, Qwen3-VL-Embedding maintains competitive performance on pure text tasks. Specifically, Qwen3-VL-Embedding-8B achieves a mean task score of 67.9 on MMTEB, performing on par with other similarly sized text-only embedding models.

| **Model** | **Size** |  |  |  |  |  |  |  |  | **Rerank** | **Retrieval** | **STS** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| ***Open-Source Models*** |  |  |  |  |  |  |  |  |  |  |  |  |
| KaLM-Embedding-Gemma3-12B-2511 \[48\] | 12B | 72.3 | 62.5 | 83.8 | 77.9 | 55.8 | 5.5 | 33.0 | 84.7 | 67.3 | 75.7 | 79.0 |
| llama-embed-nemotron-8b \[4\] | 8B | 69.5 | 61.1 | 81.7 | 73.2 | 54.4 | 10.8 | 29.9 | 84.0 | 67.8 | 68.7 | 79.4 |
| NV-Embed-v2 \[22\] | 7B | 56.3 | 49.6 | 57.8 | 57.3 | 40.8 | 1.0 | 18.6 | 78.9 | 63.8 | 56.7 | 71.1 |
| GritLM-7B \[31\] | 7B | 60.9 | 53.7 | 70.5 | 61.8 | 49.8 | 3.5 | 22.8 | 80.9 | 63.8 | 58.3 | 73.3 |
| BGE-M3 \[6\] | 0.6B | 59.6 | 52.2 | 79.1 | 60.4 | 40.9 | -3.1 | 20.1 | 80.8 | 62.8 | 54.6 | 74.1 |
| multilingual-e5-large-instruct \[41\] | 0.6B | 63.2 | 55.1 | 80.1 | 64.9 | 50.8 | -0.4 | 22.9 | 80.9 | 62.6 | 57.1 | 76.8 |
| gte-Qwen2-1.5B-instruct \[24\] | 1.5B | 59.5 | 52.7 | 62.5 | 58.3 | 52.1 | 0.74 | 24.0 | 81.6 | 62.6 | 60.8 | 71.6 |
| gte-Qwen2-7b-instruct \[24\] | 7B | 62.5 | 55.9 | 73.9 | 61.6 | 52.8 | 4.9 | 25.5 | 85.1 | 65.6 | 60.1 | 74.0 |
| Qwen3-Embedding-0.6B \[34\] | 0.6B | 64.3 | 56.0 | 72.2 | 66.8 | 52.3 | 5.1 | 24.6 | 80.8 | 61.4 | 64.6 | 76.2 |
| Qwen3-Embedding-4B \[34\] | 4B | 69.5 | 60.9 | 79.4 | 72.3 | 57.2 | 11.6 | 26.8 | 85.1 | 65.1 | 69.6 | 80.9 |
| Qwen3-Embedding-8B \[34\] | 8B | 70.6 | 61.7 | 80.9 | 74.0 | 57.7 | 10.1 | 28.7 | 86.4 | 65.6 | 70.9 | 81.1 |
| ***Closed-Source Models*** |  |  |  |  |  |  |  |  |  |  |  |  |
| text-embedding-3-large [$\textsuperscript{\dag}$](https://platform.openai.com/docs/models/text-embedding-3-large) | \- | 58.9 | 51.4 | 62.2 | 60.3 | 46.9 | -2.7 | 22.0 | 79.2 | 63.9 | 59.3 | 71.7 |
| Cohere-embed-multilingual-v3.0 [$\textsuperscript{\dag}$](https://cohere.com/blog/introducing-embed-v3) | \- | 61.1 | 53.2 | 70.5 | 63.0 | 46.9 | -1.9 | 22.7 | 79.9 | 64.1 | 59.2 | 74.8 |
| Gemini Embedding \[23\] | \- | 68.4 | 59.6 | 79.3 | 71.8 | 54.6 | 5.2 | 29.2 | 83.6 | 65.6 | 67.7 | 79.4 |
| Seed-1.6-embedding-1215[$\textsuperscript{\dag}$](https://seed1-6-embedding.github.io/) | \- | 70.3 | 61.3 | 78.7 | 76.8 | 56.8 | -0.0 | 46.2 | 85.5 | 66.2 | 66.1 | 75.9 |
| ***Qwen3 VL Embedding Models*** |  |  |  |  |  |  |  |  |  |  |  |  |
| Qwen3-VL-Embeddnig-2B | 2B | 63.9 | 55.8 | 69.5 | 65.9 | 52.5 | 3.9 | 26.1 | 78.5 | 64.8 | 67.1 | 74.3 |
| Qwen3-VL-Embeddnig-8B | 8B | 67.9 | 58.9 | 77.5 | 72.0 | 55.8 | 4.5 | 28.6 | 81.1 | 65.7 | 69.4 | 75.4 |

Table 4: Performance on MTEB Multilingual \[8\]. For compared models, the scores are retrieved from MTEB online leaderboard on December 25th, 2025.

## 6.4 Evaluation for Reranking Model

Table 5 presents the evaluation results across various reranking tasks. For multimodal retrieval, we utilize the MMEB-v2 suite, covering image, video (including moment retrieval), and visual document tasks. Text retrieval is evaluated using MMTEB, while visual document retrieval is further assessed on MMEB-v2, JinaVDR, and ViDoRe v3. To ensure a fair comparison, we use Qwen3-VL-Embedding-2B to retrieve the top 100 candidates before applying the reranking models for refinement. Our results demonstrate that all three Qwen3-VL-Reranker models consistently outperform the base embedding model and baseline rerankers, with the 8B variant achieving the best performance across most tasks.

| **Model** | **Size** | **MMEB-v2(Retrieval)** | **MMTEB(Retrieval)** | **JinaVDR** | **ViDoRe(v3)** |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-6 |  | **Avg** | **Image** | **Video** | **VisDoc** |  |  |  |  |
| Qwen3-VL-Embedding-2B | 2B | 73.4 | 74.8 | 53.6 | 79.2 | 68.1 | 71.0 | 52.9 |  |
| jina-reranker-m0 [$\textsuperscript{\dag}$](https://huggingface.co/jinaai/jina-reranker-m0) | 2B | \- | 68.2 | \- | 85.2 | \- | 82.2 | 57.8 |  |
| Qwen3-VL-Reranker-2B | 2B | 75.2 | 74.0 | 53.2 | 83.2 | 70.0 | 80.9 | 60.8 |  |
| Qwen3-VL-Reranker-8B | 8B | 79.2 | 78.2 | 61.0 | 85.8 | 74.9 | 83.6 | 66.7 |  |

Table 5: Evaluation results for reranking models and baselines. All scores are obtained from our experimental runs.

# 7 Analysis

## 7.1 Efficacy of Matryoshka Representation Learning and Embedding Quantization

![](images/9ac31d3e7bb426c50c34c4930a5d0759ca97afdc1ecc6229e355b66f77847571.webp)

Figure 6: Performance analysis of different embedding dimensions and embedding quantization on MSMARCO Passage Dataset (text to text retrieval) and VL3-Syn Dataset (text to image retrieval).

Embedding models are foundational to modern retrieval systems, spanning both unimodal tasks (e.g., text retrieval) and cross-modal scenarios (e.g., text to image retrieval). In large-scale production environments, the corpus size often reaches millions or even billions of entries. Consequently, optimizing storage requirements for the corpus while enhancing computational efficiency by reducing retrieval latency is a critical challenge. The Qwen3-VL-Embedding series addresses these needs by integrating Matryoshka Representation Learning (MRL) and Quantization-Aware Training (QAT) into its training pipeline.

To evaluate the practical impact of these strategies on retrieval performance, we conduct benchmarks across two representative tasks. The first is a text retrieval task utilizing the MSMARCO Passage Ranking dataset \[30\], where we sample 10,000 queries and use all passages from the training dataset as our test corpus. The second is a cross-modal text to image retrieval task based on the VL3-Syn \[39\] dataset, featuring 10,000 captions as queries and a corpus of 2,000,000 images. We adopt the Qwen3-VL-Embedding-2B model for experimentation and utilize MRR@10 as our primary evaluation metric. Furthermore, we provide a comprehensive analysis of index storage overhead and retrieval latency across varying embedding dimensions and quantization schemes to demonstrate the tradeoffs between accuracy and efficiency.

As illustrated in Figure 6, we observe consistent patterns in both text retrieval and text to image cross-modal retrieval. Regarding embedding dimensionality, retrieval performance degrades as dimensions decrease; however, within a reasonable range, this degradation is acceptable given the substantial savings in storage and retrieval latency. For instance, in text retrieval tasks, reducing the embedding dimension from 1024 to 512 results in only a 1.4% decrease in retrieval performance while achieving 50% storage reduction and doubling retrieval speed. Regarding embedding quantization, we find that int8 quantization preserves retrieval performance with negligible degradation, whereas binary quantization significantly impairs retrieval effectiveness. Moreover, this performance loss becomes increasingly pronounced as embedding dimensionality decreases.

## 7.2 Impact of Spatial and Temporal Granularity

![](images/05cd6b4f1db3c6061d9b083219215a0b4dc1bf0d1b5680a9bdcc969713a91b68.webp)

Figure 7: Impact of visual granularity on model performance across different domains.

In this section, we investigate how model performance scales with visual granularity across different dimensions. Specifically, for the image modality, we examine the impact of spatial resolution as measured by the number of visual tokens. For video, we decouple our analysis into two axes: (i) temporal granularity, measured by the number of frames, and (ii) spatial resolution, quantified by the aggregate token budget across all frames.

We first analyzed the distribution of image/video resolutions and frame counts across the MMEB-v2 benchmarks, selecting several high-resolution tasks from the Image, Video, and Visual Document domains for our experiments. The results are illustrated in Figure 7. Our findings indicate a consistent trend where performance improves with increased resource consumption across all task categories. However, we observe a pronounced diminishing return as resource allocation grows, with a slight performance regression occurring at the highest levels of consumption. A potential explanation for this decline is the inherent performance degradation that the model encounters when processing excessively long contexts.

## 7.3 Performance Across Training Stages

<table>
<caption>Table 6: Performance of Qwen3-VL-Embedding-2B across different training stages on the MMEB-V2. </caption>
<thead>
<tr>
<th style="text-align: left;"><table>
<caption>Table 6: Performance of Qwen3-VL-Embedding-2B across different training stages on the MMEB-V2. </caption>
<tbody>
<tr>
<td style="text-align: left;">Model</td>
</tr>
<tr>
<td style="text-align: left;">Stage</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Image</strong></th>
<th style="text-align: center;"><strong>Video</strong></th>
<th style="text-align: center;"><strong>VisDoc</strong></th>
<th style="text-align: center;"><strong>All</strong></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-6</span> (lr)<span>7-11</span> (lr)<span>12-16</span></td>
<td style="text-align: center;">CLS</td>
<td style="text-align: center;">QA</td>
<td style="text-align: center;">RET</td>
<td style="text-align: center;">GD</td>
<td style="text-align: center;">Overall</td>
<td style="text-align: center;">CLS</td>
<td style="text-align: center;">QA</td>
<td style="text-align: center;">RET</td>
<td style="text-align: center;">MRET</td>
<td style="text-align: center;">Overall</td>
<td style="text-align: center;">VDRv1</td>
<td style="text-align: center;">VDRv2</td>
<td style="text-align: center;">VR</td>
<td style="text-align: center;">OOD</td>
<td style="text-align: center;">Overall</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">s0</td>
<td style="text-align: center;">62.2</td>
<td style="text-align: center;">63.7</td>
<td style="text-align: center;">65.9</td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;">65.8</td>
<td style="text-align: center;">60.8</td>
<td style="text-align: center;">65.9</td>
<td style="text-align: center;">51.1</td>
<td style="text-align: center;">48.4</td>
<td style="text-align: center;">57.5</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">59.8</td>
<td style="text-align: center;">79.5</td>
<td style="text-align: center;">64.3</td>
<td style="text-align: center;">74.8</td>
<td style="text-align: center;">66.6</td>
</tr>
<tr>
<td style="text-align: left;">s1</td>
<td style="text-align: center;">71.2</td>
<td style="text-align: center;">75.8</td>
<td style="text-align: center;">72.4</td>
<td style="text-align: center;">88.3</td>
<td style="text-align: center;">74.8</td>
<td style="text-align: center;">73.0</td>
<td style="text-align: center;">67.7</td>
<td style="text-align: center;">51.3</td>
<td style="text-align: center;">41.6</td>
<td style="text-align: center;">60.3</td>
<td style="text-align: center;">83.5</td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;">84.9</td>
<td style="text-align: center;">66.4</td>
<td style="text-align: center;">77.1</td>
<td style="text-align: center;">72.1</td>
</tr>
<tr>
<td style="text-align: left;">s2</td>
<td style="text-align: center;">61.8</td>
<td style="text-align: center;">69.8</td>
<td style="text-align: center;">78.8</td>
<td style="text-align: center;">76.3</td>
<td style="text-align: center;">71.3</td>
<td style="text-align: center;">63.9</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">55.6</td>
<td style="text-align: center;">57.8</td>
<td style="text-align: center;">59.5</td>
<td style="text-align: center;">84.2</td>
<td style="text-align: center;">72.4</td>
<td style="text-align: center;">87.9</td>
<td style="text-align: center;">70.6</td>
<td style="text-align: center;">80.9</td>
<td style="text-align: center;">71.5</td>
</tr>
<tr>
<td style="text-align: left;">s3</td>
<td style="text-align: center;">70.3</td>
<td style="text-align: center;">74.3</td>
<td style="text-align: center;">74.8</td>
<td style="text-align: center;">88.5</td>
<td style="text-align: center;">75.0</td>
<td style="text-align: center;">71.9</td>
<td style="text-align: center;">64.9</td>
<td style="text-align: center;">53.9</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;">61.9</td>
<td style="text-align: center;">84.4</td>
<td style="text-align: center;">65.3</td>
<td style="text-align: center;">86.4</td>
<td style="text-align: center;">69.4</td>
<td style="text-align: center;">79.2</td>
<td style="text-align: center;">73.2</td>
</tr>
</tbody>
</table>

In our multi-stage training pipeline, a total of four embedding models were produced. Table 6 details the performance of these four models at the 2B size. The results indicate that by distilling from a reranking model, the embedding model achieves a substantial performance boost in retrieval-oriented tasks. Although a slight decline is observed in other task categories during this process, the final model merging stage successfully reconciles these trade-offs, leading to a robust and superior overall performance across all benchmarks.

# 8 Conclusion

In this work, we present Qwen3-VL-Embedding and Qwen3-VL-Reranker, a state-of-the-art model series for multimodal retrieval. By integrating a multi-stage training pipeline with high-quality multimodal data while maximally leveraging the multimodal knowledge and general understanding capabilities of Qwen3-VL Foundation models, Qwen3-VL-Embedding and Qwen3-VL-Reranker model series achieve unprecedented performance across a broad spectrum of multimodal retrieval benchmarks while maintaining strong pure-text capabilities. Furthermore, through matryoshka representation learning and quantization-aware training, the Qwen3-VL-Embedding series offers excellent practical deployment characteristics, significantly reducing computational costs for downstream tasks while preserving superior performance. Looking forward, promising directions include extending support to additional modalities, developing more efficient training paradigms, enhancing compositional reasoning capabilities, and establishing more comprehensive evaluation protocols. We believe these models represent a significant advancement in multimodal retrieval technology and hope they will facilitate further innovation in this rapidly evolving field.

## References

[1] Xiang Huang, Hao Peng, Dongcheng Zou, Zhiwei Liu, Jianxin Li, Kay Liu, Jia Wu, Jianlin Su, and Philip S. Yu. Cosent: Consistent sentence embedding via similarity ranking. , 32:2800–2813, May 2024.

[2] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. Lora: Low-rank adaptation of large language models. In *The Tenth International Conference on Learning Representations, ICLR 2022, Virtual Event, April 25-29, 2022*. OpenReview.net, 2022.

[3] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, Wenbin Ge, Zhifang Guo, Qidong Huang, Jie Huang, Fei Huang, Binyuan Hui, Shutong Jiang, Zhaohai Li, Mingsheng Li, Mei Li, Kaixin Li, Zicheng Lin, Junyang Lin, Xuejing Liu, Jiawei Liu, Chenglong Liu, Yang Liu, Dayiheng Liu, Shixuan Liu, Dunjie Lu, Ruilin Luo, Chenxu Lv, Rui Men, Lingchen Meng, Xuancheng Ren, Xingzhang Ren, Sibo Song, Yuchong Sun, Jun Tang, Jianhong Tu, Jianqiang Wan, Peng Wang, Pengfei Wang, Qiuyue Wang, Yuxuan Wang, Tianbao Xie, Yiheng Xu, Haiyang Xu, Jin Xu, Zhibo Yang, Mingkun Yang, Jianxin Yang, An Yang, Bowen Yu, Fei Zhang, Hang Zhang, Xi Zhang, Bo Zheng, Humen Zhong, Jingren Zhou, Fan Zhou, Jing Zhou, Yuanzhi Zhu, and Ke Zhu. Qwen3-vl technical report. , 2025.

[4] Yauhen Babakhin, Radek Osmulski, Ronay Ak, Gabriel Moreira, Mengyao Xu, Benedikt Schifferer, Bo Liu, and Even Oldridge. Llama-embed-nemotron-8b: A universal text embedding model for multilingual and cross-lingual tasks, 2025.

[5] Yoshua Bengio, Nicholas Léonard, and Aaron Courville. Estimating or propagating gradients through stochastic neurons for conditional computation. , 2013.

[6] Jianlyu Chen, Shitao Xiao, Peitian Zhang, Kun Luo, Defu Lian, and Zheng Liu. 3-embedding: Multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar, editors, *Findings of the Association for Computational Linguistics: ACL 2024*, pages 2318–2335, Bangkok, Thailand, August 2024. Association for Computational Linguistics.

[7] Ziqi Dai, Xin Zhang, Mingxin Li, Yanzhao Zhang, Dingkun Long, Pengjun Xie, Meishan Zhang, Wenjie Li, and Min Zhang. Supervised fine-tuning or contrastive learning? towards better multimodal llm reranking. , 2025.

[8] Kenneth Enevoldsen, Isaac Chung, Imene Kerboua, Márton Kardos, Ashwin Mathur, David Stap, Jay Gala, Wissam Siblini, Dominik Krzeminski, Genta Indra Winata, et al. Mmteb: Massive multilingual text embedding benchmark. In *International Conference on Learning Representations*. International Conference on Learning Representations, 2025.

[9] Kenneth Enevoldsen, Isaac Chung, Imene Kerboua, Márton Kardos, Ashwin Mathur, David Stap, Jay Gala, Wissam Siblini, Dominik Krzemiński, Genta Indra Winata, Saba Sturua, Saiteja Utpala, Mathieu Ciancone, Marion Schaeffer, Gabriel Sequeira, Diganta Misra, Shreeya Dhakal, Jonathan Rystrøm, Roman Solomatin, Ömer Çağatan, Akash Kundu, Martin Bernstorff, Shitao Xiao, Akshita Sukhlecha, Bhavish Pahwa, Rafał Poświata, Kranthi Kiran GV, Shawon Ashraf, Daniel Auras, Björn Plüster, Jan Philipp Harries, Loïc Magne, Isabelle Mohr, Mariya Hendriksen, Dawei Zhu, Hippolyte Gisserot-Boukhlef, Tom Aarsen, Jan Kostkan, Konrad Wojtasik, Taemin Lee, Marek Šuppa, Crystina Zhang, Roberta Rocca, Mohammed Hamdy, Andrianos Michail, John Yang, Manuel Faysse, Aleksei Vatolin, Nandan Thakur, Manan Dey, Dipam Vasani, Pranjal Chitale, Simone Tedeschi, Nguyen Tai, Artem Snegirev, Michael Günther, Mengzhou Xia, Weijia Shi, Xing Han Lù, Jordan Clive, Gayatri Krishnakumar, Anna Maksimova, Silvan Wehrli, Maria Tikhonova, Henil Panchal, Aleksandr Abramov, Malte Ostendorff, Zheng Liu, Simon Clematide, Lester James Miranda, Alena Fenogenova, Guangyu Song, Ruqiya Bin Safi, Wen-Ding Li, Alessia Borghini, Federico Cassano, Hongjin Su, Jimmy Lin, Howard Yen, Lasse Hansen, Sara Hooker, Chenghao Xiao, Vaibhav Adlakha, Orion Weller, Siva Reddy, and Niklas Muennighoff. Mmteb: Massive multilingual text embedding benchmark, 2025.

[10] Steven K Esser, Jeffrey L McKinstry, Deepika Bablani, Rathinakumar Appuswamy, and Dharmendra S Modha. Learned step size quantization. In *International Conference on Learning Representations*, 2020.

[11] Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud, Céline Hudelot, and Pierre Colombo. Colpali: Efficient document retrieval with vision language models. In *ICLR*, 2025.

[12] Chenghan Fu, Daoze Zhang, Yukang Lin, Zhanheng Nie, Xiang Zhang, Jianyu Liu, Yueran Liu, Wanxian Guan, Pengjie Wang, Jian Xu, et al. Moon embedding: Multimodal representation learning for e-commerce search advertising. , 2025.

[13] Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, and Devi Parikh. Making the v in vqa matter: Elevating the role of image understanding in visual question answering. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 6904–6913, 2017.

[14] Michael Günther, Saba Sturua, Mohammad Kalim Akram, Isabelle Mohr, Andrei Ungureanu, Sedigheh Eslami, Scott Martens, Bo Wang, Nan Wang, and Han Xiao. jina-embeddings-v4: Universal embeddings for multimodal multilingual retrieval, 2025.

[15] Xin Huang and Kye Min Tan. Beyond text: Unlocking true multimodal, end-to-end rag with tomoro colqwen3, 2025.

[16] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. Gpt-4o system card. , 2024.

[17] Weijian Jian, Yajun Zhang, Dawei Liang, Chunyu Xie, Yixiao He, Dawei Leng, and Yuhui Yin. Rzenembed: Towards comprehensive multimodal retrieval. , 2025.

[18] Ting Jiang, Minghui Song, Zihan Zhang, Haizhen Huang, Weiwei Deng, Feng Sun, Qi Zhang, Deqing Wang, and Fuzhen Zhuang. E5-v: Universal embeddings with multimodal large language models. , 2024.

[19] Ziyan Jiang, Rui Meng, Xinyi Yang, Semih Yavuz, Yingbo Zhou, and Wenhu Chen. Vlm2vec: Training vision-language models for massive multimodal embedding tasks. In *ICLR*, 2025.

[20] Alex Krizhevsky, Geoffrey Hinton, et al. Learning multiple layers of features from tiny images. .

[21] Aditya Kusupati, Gantavya Bhatt, Aniket Rege, Matthew Wallingford, Aditya Sinha, Vivek Ramanujan, William Howard-Snyder, Kaifeng Chen, Sham Kakade, Prateek Jain, et al. Matryoshka representation learning. , 35:30233–30249, 2022.

[22] Chankyu Lee, Rajarshi Roy, Mengyao Xu, Jonathan Raiman, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. Nv-embed: Improved techniques for training llms as generalist embedding models. , 2024.

[23] Jinhyuk Lee, Feiyang Chen, Sahil Dua, Daniel Cer, Madhuri Shanbhogue, Iftekhar Naim, Gustavo Hernández Ábrego, Zhe Li, Kaifeng Chen, Henrique Schechter Vera, et al. Gemini embedding: Generalizable embeddings from gemini. , 2025.

[24] Zehan Li, Xin Zhang, Yanzhao Zhang, Dingkun Long, Pengjun Xie, and Meishan Zhang. Towards general text embeddings with multi-stage contrastive learning. , 2023.

[25] Mingxin Li, Zhijie Nie, Yanzhao Zhang, Dingkun Long, Richong Zhang, and Pengjun Xie. Improving general text embedding model: Tackling task conflict and data imbalance through model merging. , 2024.

[26] Tsung-Yi Lin, Michael Maire, Serge Belongie, James Hays, Pietro Perona, Deva Ramanan, Piotr Dollár, and C Lawrence Zitnick. Microsoft coco: Common objects in context. In *European conference on computer vision*, pages 740–755. Springer, 2014.

[27] Muhammad Arslan Manzoor, Sarah Albarri, Ziting Xian, Zaiqiao Meng, Preslav Nakov, and Shangsong Liang. Multimodality representation learning: A survey on evolution, pretraining and its applications. , 20(3):1–34, 2023.

[28] Lang Mei, Siyu Mo, Zhihan Yang, and Chong Chen. A survey of multimodal retrieval-augmented generation. , 2025.

[29] Rui Meng, Ziyan Jiang, Ye Liu, Mingyi Su, Xinyi Yang, Yuepeng Fu, Can Qin, Zeyuan Chen, Ran Xu, Caiming Xiong, et al. Vlm2vec-v2: Advancing multimodal embedding for videos, images, and visual documents. , 2025.

[30] Payal Bajaj, Daniel Campos, Nick Craswell, Li Deng, Jianfeng Gao, Xiaodong Liu, Rangan Majumder, Andrew McNamara, Bhaskar Mitra, Tri Nguyen, et al. Ms marco: A human generated machine reading comprehension dataset. , 2016.

[31] Niklas Muennighoff, Hongjin Su, Liang Wang, Nan Yang, Furu Wei, Tao Yu, Amanpreet Singh, and Douwe Kiela. Generative representational instruction tuning, 2024.

[32] Nomic Team. Nomic embed multimodal: Interleaved text, image, and screenshots for visual document retrieval, 2025.

[33] Aaron van den Oord, Yazhe Li, and Oriol Vinyals. Representation learning with contrastive predictive coding. , 2018.

[34] Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, Baosong Yang, Pengjun Xie, An Yang, Dayiheng Liu, Junyang Lin, Fei Huang, and Jingren Zhou. Qwen3 embedding: Advancing text embedding and reranking through foundation models. , 2025.

[35] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In *International conference on machine learning*, pages 8748–8763. PmLR, 2021.

[36] Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang. Squad: 100,000+ questions for machine comprehension of text. , 2016.

[37] Joshua Robinson, Ching-Yao Chuang, Suvrit Sra, and Stefanie Jegelka. Contrastive learning with hard negative samples. In *International Conference on Learning Representations (ICLR)*, 2021.

[38] Khurram Soomro, Amir Roshan Zamir, and Mubarak Shah. Ucf101: A dataset of 101 human actions classes from videos in the wild. , 2012.

[39] Boqiang Zhang, Kehan Li, Zesen Cheng, Zhiqiang Hu, Yuqian Yuan, Guanzheng Chen, Sicong Leng, Yuming Jiang, Hang Zhang, Xin Li, et al. Videollama 3: Frontier multimodal foundation models for image and video understanding. , 2025.

[40] Liang Wang, Nan Yang, Xiaolong Huang, Binxing Jiao, Linjun Yang, Daxin Jiang, Rangan Majumder, and Furu Wei. Text embeddings by weakly-supervised contrastive pre-training. , 2022.

[41] Liang Wang, Nan Yang, Xiaolong Huang, Linjun Yang, Rangan Majumder, and Furu Wei. Multilingual e5 text embeddings: A technical report. , 2024.

[42] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, et al. Qwen2-vl: Enhancing vision-language model’s perception of the world at any resolution. , 2024.

[43] Junbin Xiao, Xindi Shang, Angela Yao, and Tat-Seng Chua. Next-qa: Next phase of question-answering to explaining temporal actions. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 9777–9786, 2021.

[44] Jun Xu, Tao Mei, Ting Yao, and Yong Rui. Msr-vtt: A large video description dataset for bridging video and language. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 5288–5296, 2016.

[45] Mengyao Xu, Gabriel Moreira, Ronay Ak, Radek Osmulski, Yauhen Babakhin, Zhiding Yu, Benedikt Schifferer, and Even Oldridge. Llama nemoretriever colembed: Top-performing text-image retrieval model, 2025.

[46] Xiang Zhang, Junbo Zhao, and Yann LeCun. Character-level convolutional networks for text classification. , 28, 2015.

[47] Xin Zhang, Yanzhao Zhang, Wen Xie, Mingxin Li, Ziqi Dai, Dingkun Long, Pengjun Xie, Meishan Zhang, Wenjie Li, and Min Zhang. Bridging modalities: Improving universal multimodal retrieval by multimodal large language models. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 9274–9285, 2025.

[48] Xinping Zhao, Xinshuo Hu, Zifei Shan, Shouzheng Huang, Yao Zhou, Xin Zhang, Zetian Sun, Zhenyu Liu, Dongfang Li, Xinyuan Wei, Youcheng Pan, Yang Xiang, Meishan Zhang, Haofen Wang, Jun Yu, Baotian Hu, and Min Zhang. Kalm-embedding-v2: Superior training techniques and data inspire a versatile embedding model, 2025.

[49] Junjie Zhou, Yongping Xiong, Zheng Liu, Ze Liu, Shitao Xiao, Yueze Wang, Bo Zhao, Chen Jason Zhang, and Defu Lian. Megapairs: Massive data synthesis for universal multimodal retrieval. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 19076–19095, 2025.

# A Dataset Examples

l Z **Dataset** & Docmatix\
**Instruction** & Find a screenshot that relevant to the user’s question.\

l Z p0cm **Queries ($Q_i$)**\
q_01 & &\

l p1.2cm Z **Corpus ($C_i$)**\
d_01 & &\
d_02 & &\
d_03 & &\

l Z **Relevance ($R_i$)** & ` {q_01: ``pos: [d_01]``, neg: [d_02, d_03]}; `\

l Z **Dataset** & MS-COCO\
**Instruction** & Find an image caption describing the following everyday image.\

l p8cm Z **Queries ($Q_i$)**\
q_01 & &\

l Z p0cm **Corpus ($C_i$)**\
d_01 & &\
d_02 & &\
d_03 & &\

l Z **Relevance ($R_i$)** & ` {q_01: ``pos: [d_01]``, neg: [d_02, d_03]}; `\

# B Examples of Data Synthesis Prompts

Image Question Answering Prompt

    You are given an image. Your job is to create ONE high-quality multimodal training example for an Image Question Answering (IQA) dataset.
    The final answer MUST be a single JSON object and nothing else.

    STEP 1 - Visual Description (less or equal than 500 {language} words)
    - General scene summary and object-level details (attributes, positions, relations).
    - Contextual features (environment, lighting, actions).
    - Brainstorm the types of reasoning enabled (e.g., spatial, comparative, predictive).

    STEP 2 - Task Selection
    Choose ONE task type from the list below that best fits the image content:
    - Factoid Identification: Questions about specific entities, brands, or basic facts (e.g., "What brand is the watch?").
    - Visual Reasoning: Questions requiring logical inference or analysis (e.g., "How many rats were fed the control diet?").
    - OCR-based Data Extraction: Questions targeting text, tables, or document info (e.g., "Who is the author of the book?").
    - Domain-specific Knowledge Inquiry: Questions requiring specialized background knowledge (e.g., "What style of architecture is this?").

    STEP 3 - Populate the Example
    Fill every key below using double quotes. Do not add extra keys.
    {
     "description": "<STEP 1 output>",
     "task_type": "<Task selected in STEP 2>",
     "question": "<A visually grounded question in {language}>",
     "positive_answer": "<Concise, correct answer in {language}>",
     "hard_negative_answer": "<A plausible but deceptive incorrect answer in {language}>"
    }

    Hard Constraints:
    - "task_type" must be exactly chosen from the list in STEP 2.
    - Ensure the question is directly answerable from the visual or embedded textual content.
    - Output ONLY the JSON object.

Video Classification Prompt

    You are given a video. Your job is to create ONE high-quality multimodal training example for a video classification dataset.  
    The final answer MUST be a single JSON object and nothing else.

    STEP 1 - Visual Analysis (less or equal than 300 {language} words)
    - General overview of the video content.
    - Identify primary actions, environmental settings, and the overall event type.
    - Brainstorm potential ways this video could support the classification tasks listed in STEP 2.

    STEP 2 - Task Selection
    Choose ONE task type from the list below that best fits the video:
    - Activity Recognition: Identifying the main activity or action being performed.
    - Scene Parsing: Determining the primary environment or setting of the video.
    - Event Categorization: Classifying the video into a specific event type or intended purpose.
    - Sentiment/Intent Analysis: Recognizing the dominant emotional tone or the sentiment expressed.

    STEP 3 - Populate the Example
    Fill every key below using double quotes. Do not add extra keys.
    {
      "description": "<STEP 1 output>",
      "task_type": "<Task Selected in STEP 2>",
      "label": "<Correct label in {language}>",
      "misleading_label": "<Plausible but incorrect label in {language} for hard negative mining>"
    }

    Hard Constraints:
    - "task_type" must be exactly chosen from the list in STEP 2.
    - "description", "label", and "misleading_label" must be in {language}.
    - Output ONLY the JSON object—no extra text or explanations.

# C Model Applications and Examples

In this section, we present several real-world application scenarios to demonstrate the practical utility of Qwen3-VL-Embedding. The showcases in Table Table 8 and Table 9 and Table 10 and Table 11 illustrate how the model handles diverse queries and complex visual data, providing a clearer understanding of its integration into downstream tasks.

l Y **Task** & **AG News \[46\]**\
**Instruction** & Classify the news article.\

| **Ex.** | **Query** | **Document** | **Sim.** |
|:--------|:----------|:-------------|:--------:|
| 1       |           |              |   0.55   |
| 2       |           |              |   0.57   |

l Y **Task** & **SQuAD \[36\]**\
**Instruction** & Retrieve passages that answer this question.\

| **Ex.** | **Query** | **Document** | **Sim.** |
|:--------|:----------|:-------------|:--------:|
| 1       |           |              |   0.81   |
| 2       |           |              |   0.75   |

l Y **Task** & **MS MARCO \[26\]**\
**Instruction** & Retrieve relevant passages.\

| **Ex.** | **Query** | **Document** | **Sim.** |
|:--------|:----------|:-------------|:--------:|
| 1       |           |              |   0.77   |
| 2       |           |              |   0.81   |

l Y **Task** & **CIFAR-10 \[20\]**\
**Instruction** & Classify the object in this image.\

| **Ex.** | **Query** | **Document** | **Sim.** |
|:---|:---|:---|:--:|
| 1 |  |  |  |
| ![image](images/c8e60c0c82b10a3569ae047a5d18844ce858aa26ed6f0355d761bee1ce7ebf19.webp) |  | 0.67 |  |
| 2 |  |  |  |
| ![image](images/b64334d59ceb32bea86631117e6809a13595c1c1db0d4394955a2d96119c24ba.webp) |  | 0.69 |  |

l Y **Task** & **VQAv2 \[13\]**\
**Instruction** & Find the answer to this question about the image.\

| **Ex.** | **Query** | **Document** | **Sim.** |
|:---|:---|:---|:--:|
| 1 |  |  |  |
|  |  |  |  |
| ![image](images/dc63fb97a77f6caad5826ad437056f88457acffa91127156fe47ae485f60c682.webp) |  | 0.54 |  |
| 2 |  |  |  |
|  |  |  |  |
| ![image](images/dc63fb97a77f6caad5826ad437056f88457acffa91127156fe47ae485f60c682.webp) |  | 0.67 |  |

l Y **Task** & **MS COCO \[26\]**\
**Instruction** & Find images matching this description.\

| **Ex.** | **Query** | **Document** | **Sim.** |
|:---|:---|:---|:--:|
| 1 |  |  |  |
| ![image](images/18aadbec994c04004e07e9c9181da4b2f113ae3fe0d9a58581f5677790c12b71.webp) | 0.52 |  |  |
| 2 |  |  |  |
| ![image](images/cbb0f9ba12b206db57ecade64ee0f22e026c65b6824b18fb358dc15657444a62.webp) | 0.46 |  |  |

l Y **Task** & **UCF101 \[38\]**\
**Instruction** & Classify the action in this video.\

| **Ex.** | **Query** | **Document** | **Sim.** |
|:---|:---|:---|:--:|
| 1 |  |  |  |
| ![image](images/230b322b836e1b730135415838fe68319c57fec61dd365f3b3d99846456259a0.webp) |  | 0.66 |  |

l Y **Task** & **NExTQA \[43\]**\
**Instruction** & Find the answer to this question about the video.\

| **Ex.** | **Query** | **Document** | **Sim.** |
|:---|:---|:---|:--:|
| 1 |  |  |  |
|  |  |  |  |
| ![image](images/36b9618c38402e8f8d888e33664fda143f42848b31ca834352fdcb18861ac5a0.webp) |  | 0.64 |  |

l Y **Task** & **MST-VTT \[44\]**\
**Instruction** & Find videos matching this description.\

| **Ex.** | **Query** | **Document** | **Sim.** |
|:---|:---|:---|:--:|
| 1 |  |  |  |
| ![image](images/972c884c8f28b927bb866eaf90929b8a2f2e1ebb65f70197cad19fc79efc3b98.webp) | 0.80 |  |  |

l Y **Task** & **ViDoRe_ArxivQA \[11\]**\
**Instruction** & Find documents that answer this question.\

| **Ex.** | **Query** | **Document** | **Sim.** |
|:---|:---|:---|:--:|
| 1 |  |  |  |
| ![image](images/9a180a7bdc53b0e4ade9c6fc84116819a22a0f83b830ee5e2326ffc5dbae95e8.webp) | 0.63 |  |  |
| 2 |  |  |  |
| ![image](images/db812a9d93e7e228f24fe85955d56d980e1656b4a7a9c56b34196997202efa6a.webp) | 0.55 |  |  |

[^1]: <https://huggingface.co/spaces/TIGER-Lab/MMEB-Leaderboard>

[^2]: <https://huggingface.co/datasets/VLM2Vec/MMLongBench-page-fixed>,\
    <https://huggingface.co/datasets/VLM2Vec/ViDoSeek-page-fixed>

[^3]: <https://huggingface.co/collections/vidore/vidore-benchmark-v3>
