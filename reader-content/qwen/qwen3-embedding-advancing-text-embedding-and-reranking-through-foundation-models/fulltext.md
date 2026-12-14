---
id: qwen:qwen3-embedding-advancing-text-embedding-and-reranking-through-foundation-models
title: Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models
source_url: https://arxiv.org/abs/2506.05176v3
source_sha256: fd45f8821766118a2cc49e27d301a0a34f0f31f5aafb8f4318e7848c7ddbfa33
arxiv_id: 2506.05176
arxiv_version: v3
arxiv_eprint_sha256: d629ae43bb5f6e5f36461d73019192606934ec6f856955bf56e47417f640218d
arxiv_main_tex: main.tex
---
# Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models

\
Yanzhao Zhang\*Mingxin Li\*Dingkun Long\*Xin Zhang\*\
Huan LinBaosong YangPengjun XieAn Yang\
Dayiheng LiuJunyang LinFei HuangJingren Zhou\
**Tongyi LabAlibaba Group**

**Abstract**

In this work, we introduce the Qwen3 Embedding series, a significant advancement over its predecessor, the GTE-Qwen series, in text embedding and reranking capabilities, built upon the Qwen3 foundation models. Leveraging the Qwen3 LLMs’ robust capabilities in multilingual text understanding and generation, our innovative multi-stage training pipeline combines large-scale unsupervised pre-training with supervised fine-tuning on high-quality datasets. Effective model merging strategies further ensure the robustness and adaptability of the Qwen3 Embedding series. During the training process, the Qwen3 LLMs serve not only as backbone models but also play a crucial role in synthesizing high-quality, rich, and diverse training data across multiple domains and languages, thus enhancing the training pipeline. The Qwen3 Embedding series offers a spectrum of model sizes (0.6B, 4B, 8B) for both embedding and reranking tasks, addressing diverse deployment scenarios where users can optimize for either efficiency or effectiveness. Empirical evaluations demonstrate that the Qwen3 Embedding series achieves state-of-the-art results across diverse benchmarks. Notably, it excels on the multilingual evaluation benchmark MTEB for text embedding, as well as in various retrieval tasks, including code retrieval, cross-lingual retrieval and multilingual retrieval. To facilitate reproducibility and promote community-driven research and development, the Qwen3 Embedding models are publicly available under the Apache 2.0 license.

|     |                                             |
|----:|:--------------------------------------------|
|     | <https://huggingface.co/Qwen>               |
|     | <https://modelscope.cn/organization/qwen>   |
|     | <https://github.com/QwenLM/Qwen3-Embedding> |

[^1]

# 1 Introduction

Text embedding and reranking are fundamental components in numerous natural language processing and information retrieval applications, including web search, question answering, recommendation systems, and beyond \[6, 4, 27, 26\]. High-quality embeddings enable models to capture semantic relationships between texts, while effective reranking mechanisms ensure that the most relevant results are prioritized. Recently, emerging application paradigms such as Retrieval-Augmented Generation (RAG) and agent systems, driven by the advancement of large language models (e.g., Qwen3 \[23\], GPT-4o \[5\]), have introduced new requirements and challenges for text embedding and reranking, both in terms of model training paradigms and application scenarios. Despite significant advancements, training embedding and reranking models that perform well in scalability, contextual understanding, and alignment with specific downstream tasks remains challenging.

The emergence of large language models (LLMs) has significantly advanced the development of text embedding and reranking models. Prior to the introduction of LLMs, the predominant approach involved using encoder-only pretrained language models like BERT as the foundational model for training \[17\]. The richer world knowledge, text understanding, and reasoning abilities inherent in LLMs have led to further enhancements in models trained on these architectures. Additionally, there has been considerable research facilitating the integration of LLMs into processes such as training data synthesis and quality data filtering \[20, 7, 9\]. The fundamental characteristics of LLMs have also inspired the introduction of new training paradigms. For instance, during the embedding model training process, incorporating differentiated tasks across aspects such as instruction type, domain, and language has yielded improved performance in downstream tasks \[18\]. Similarly, for reranking model training, advancements have been realized through both zero-shot methods based on user prompts and approaches combining supervised fine-tuning \[12, 16, 24, 28\].

In this work, we introduce the Qwen3 Embedding series models, which are constructed on top of the Qwen3 foundation models. The Qwen3 foundation has simultaneously released base and instruct model versions, and we exploit the robust multilingual text understanding and generation capabilities of these models to fully realize their potential in training embedding and reranking models. To train the embedding models, we implement a multi-stage training pipeline that involves large-scale unsupervised pre-training followed by supervised fine tuning on high-quality datasets. We also employ model merging with various model checkpoints to enhance robustness and generalization. The Qwen3 instruct model allows for efficient synthesis of a vast, high-quality, multilingual, and multi-task text relevance dataset. This synthetic data is utilized in the initial unsupervised training stage, while a subset of high-quality, small-scale data is selected for the second stage of supervised training. For the reranking models, we adopt a two-stage training scheme in a similar manner, consisting of high-quality supervised fine tuning and a model merging stage. Based on different sizes of the Qwen3 backbone models (including 0.6B, 4B, and 8B), we ultimately trained three text embedding models and three text reranking models. To facilitate their application in downstream tasks, the Qwen3 Embedding series supports several practical features, such as flexible dimension representation for embedding models and customizable instructions for both embedding and reranking models.

We evaluate the Qwen3 Embedding series across a comprehensive set of benchmarks spanning multiple tasks and domains. Experimental results demonstrate that our embedding and reranking models achieve state-of-the-art performance, performing competitively against leading proprietary models in several retrieval tasks. For example, the flagship model Qwen3-8B-Embedding attains a score of 70.58 on the MTEB Multilingual benchmark \[2\] and 80.68 on the MTEB Code benchmark \[2\], surpassing the previous state-of-the-art proprietary embedding model, Gemini-Embedding \[9\]. Moreover, our reranking model delivers competitive results across a range of retrieval tasks. The Qwen3-Reranker-0.6B model exceeds previously top-performing models in numerous retrieval tasks, while the larger Qwen3-Reranker-8B model demonstrates even superior performance, improving ranking results by 3.0 points over the 0.6B model across multiple tasks. Furthermore, we include a constructive ablation study to elucidate the key factors contributing to the superior performance of the Qwen3 Embedding series, providing insights into its effectiveness.

In the following sections, we describe the design of the model architecture, detail the training procedures, present the experimental results for both the embedding and reranking models of the Qwen3 Embedding Series, and conclude this technical report by summarizing the key findings and outlining potential directions for future research.

![](images/3c9b222309e05cbca7a701c7f66bb17130054890edb0ee69a53aba840a9040d9.webp)

Figure 1: Model architecture of Qwen3-Embedding (left) and Qwen3-Reranker (right).

# 2 Model Architecture

The core idea behind embedding and reranking models is to evaluate relevance in a task-aware manner. Given a query $q$ and a document $d$, embedding and reranking models assess their relevance based on a similarity criterion defined by instruction $I$. To enable the models for task-aware relevance estimation, training data is often organized as $\{I_i, q_i, d_i^+, d_{i,1}^-, \cdots, d_{i, n}^-\}$, where $d_i^+$ represents a positive (relevant) document for query $q_i$, and $d_{i,j}^-$ are negative (irrelevant) documents. Training the model on diverse text pairs broadens its applicability to a range of downstream tasks, including retrieval, semantic textual similarity, classification, and clustering.

#### Architecture

The Qwen3 embedding and reranking models are built on the dense version of Qwen3 foundation models and are available in three sizes: 0.6B, 4B, and 8B parameters. We initialize these models using the Qwen3 foundation models to leverage their capabilities in text modeling and instruction following. The model layers, hidden size, and context length for each model configuration are detailed in Table 1.

#### Embedding Models

For text embeddings, we utilize LLMs with causal attention, appending an `[EOS]` token at the end of the input sequence. The final embedding is derived from the hidden state of the last layer corresponding to this `[EOS]` token.

To ensure embeddings follow instructions during downstream tasks, we concatenate the instruction and the query into a single input context, while leaving the document unchanged before processing with LLMs. The input format for queries is as follows:

    {Instruction} {Query}<|endoftext|>

#### Reranking Models

To more accurately evaluate text similarity, we employ LLMs for point-wise reranking within a single context. Similar to the embedding model, to enable instruction-following capability, we include the instruction in the input context. We use the LLM chat template and frame the similarity assessment task as a binary classification problem. The input to LLMs adheres to the template shown below:

    <|im_start|>system
    Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
    <|im_start|>user
    <Instruct>: {Instruction}
    <Query>: {Query}
    <Document>: {Document}<|im_end|>
    <|im_start|>assistant
    <think>\n\n</think>\n\n

To calculate the relevance score based on the given input, we assess the likelihood of the next token being "yes" or "no." This is expressed mathematically as follows: $$\begin{equation*}
    \textrm{score}(q,d) = \frac{e^{P(\text{yes}|I,q,d)}}{e^{P(\text{yes}|I,q,d)}+e^{P(\text{no}|I,q,d)}}
\end{equation*}$$

<table>
<caption>Table 1: Model architecture of Qwen3 Embedding models. “MRL Support” indicates whether the embedding model supports custom dimensions for the final embedding. “Instruction Aware” notes whether the embedding or reranker model supports customizing the input instruction according to different tasks.</caption>
<thead>
<tr>
<th style="text-align: center;">Model Type</th>
<th style="text-align: left;">Models</th>
<th style="text-align: right;">Size</th>
<th style="text-align: center;">Layers</th>
<th style="text-align: center;"><table>
<caption>Table 1: Model architecture of Qwen3 Embedding models. “MRL Support” indicates whether the embedding model supports custom dimensions for the final embedding. “Instruction Aware” notes whether the embedding or reranker model supports customizing the input instruction according to different tasks.</caption>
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
<caption>Table 1: Model architecture of Qwen3 Embedding models. “MRL Support” indicates whether the embedding model supports custom dimensions for the final embedding. “Instruction Aware” notes whether the embedding or reranker model supports customizing the input instruction according to different tasks.</caption>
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
<caption>Table 1: Model architecture of Qwen3 Embedding models. “MRL Support” indicates whether the embedding model supports custom dimensions for the final embedding. “Instruction Aware” notes whether the embedding or reranker model supports customizing the input instruction according to different tasks.</caption>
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
<caption>Table 1: Model architecture of Qwen3 Embedding models. “MRL Support” indicates whether the embedding model supports custom dimensions for the final embedding. “Instruction Aware” notes whether the embedding or reranker model supports customizing the input instruction according to different tasks.</caption>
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
<td style="text-align: center;">Text Embedding</td>
<td style="text-align: left;">Qwen3-Embedding-0.6B</td>
<td style="text-align: right;">0.6B</td>
<td style="text-align: center;">28</td>
<td style="text-align: center;">32K</td>
<td style="text-align: center;">1024</td>
<td style="text-align: center;">Yes</td>
<td style="text-align: center;">Yes</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen3-Embedding-4B</td>
<td style="text-align: right;">4B</td>
<td style="text-align: center;">36</td>
<td style="text-align: center;">32K</td>
<td style="text-align: center;">2560</td>
<td style="text-align: center;">Yes</td>
<td style="text-align: center;">Yes</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen3-Embedding-8B</td>
<td style="text-align: right;">8B</td>
<td style="text-align: center;">36</td>
<td style="text-align: center;">32K</td>
<td style="text-align: center;">4096</td>
<td style="text-align: center;">Yes</td>
<td style="text-align: center;">Yes</td>
</tr>
<tr>
<td style="text-align: center;">Text Reranking</td>
<td style="text-align: left;">Qwen3-Reranker-0.6B</td>
<td style="text-align: right;">0.6B</td>
<td style="text-align: center;">28</td>
<td style="text-align: center;">32K</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">Yes</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen3-Reranker-4B</td>
<td style="text-align: right;">4B</td>
<td style="text-align: center;">36</td>
<td style="text-align: center;">32K</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">Yes</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen3-Reranker-8B</td>
<td style="text-align: right;">8B</td>
<td style="text-align: center;">36</td>
<td style="text-align: center;">32K</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">Yes</td>
</tr>
</tbody>
</table>

![](images/19a080ed3f2655c2636783bb7942f9ed11e366633cac4a713260966266949eac.webp)

Figure 2: Training pipeline of Qwen3 Embedding and Reranking models.

# 3 Models Training

In this section, we describe the multi-stage training pipeline adopted and present the key elements of this training recipe, including training objective, training data synthesis, and filtering of high-quality training data.

## 3.1 Training Objective

Before introducing our training pipeline, we first outline the optimized loss functions used for the embedding and reranking models during the training process. For the embedding model, we utilize an improved contrastive loss based on the InfoNCE framework \[15\]. Given a batch of $N$ training instances, the loss is defined as: $$\begin{equation}

    L_\textrm{embedding} = - \frac{1}{N} \sum_i^N \log\frac{e^{(s(q_i, d_i^+)/\tau)}}{Z_i},
\end{equation}$$ where $s(\cdot, \cdot)$ is a similarity function (we use cosine similarity), $\tau$ is a temperature parameter, and $Z_i$ is the normalization factor that aggregates the similarity scores of the positive pair against various negative pairs: $$\begin{equation*}
    Z_i = e^{(s(q_i, d_i^+) / \tau)}  + \sum_k^K m_{ik}e^{(s(q_i, d_{i,k}^-)/\tau)} + \sum_{j\neq i} m_{ij}e^{(s(q_i, q_j) / \tau)} + \sum_{j\neq i} m_{ij}e^{(s(d_i^+, d_j) / \tau)} + \sum_{j\neq i} m_{ij}e^{(s(q_i, d_j) / \tau)}
\end{equation*}$$ where these terms represent similarities with: (1) the positive document $d_i^+$, (2) $K$ hard negatives $d_{i,k}^-$, (3) other in-batch queries $q_j$, (4) other in-batch documents $d_j$ compared against the positive document $d_i^+$. (5) other in-batch documents $d_j$ compared against the query $q_i$. The mask factor $m_{ij}$ is designed to mitigate the impact of false negatives and is defined as: $$\begin{equation*}
 m_{ij} = 
\begin{cases} 
0 & \text{if } s_{ij} > s(q_i, d_i^+) + 0.1 \text{ or } d_j == d_i^+, \\
1 & \text{otherwise},
\end{cases}
\end{equation*}$$ among which $s_{ij}$ is the corresponding score of $q_i, d_j$ or $q_i, q_j$.

For the reranking model, we optimize the Supervised Fine-Tuning (SFT) loss defined as: $$\begin{equation}

        L_\textrm{reranking} = -\log p(l|\mathcal{P}(q,d)),
\end{equation}$$ where $p(\cdot|*)$ denotes the probability assigned by LLM. The label $l$ is “yes” for positive documents and “no” for negatives. This loss function encourages the model to assign higher probabilities to correct labels, thereby improving the ranking performance.

## 3.2 Multi-stage Training

The multi-stage training approach is a common practice for training text embedding models \[11, 19, 1\]. This strategy typically begins with initial training on large-scale, semi-supervised data that includes noise, followed by fine-tuning using smaller, high-quality supervised datasets. This two-step process enhances the performance and generalization capabilities of embedding models. Large-scale weakly supervised training data contribute significantly to the model’s generalization, while fine-tuning with high-quality data in subsequent stages further improves model performance. Both stages of training for embedding models utilize the optimization objective defined in Equation 1, whereas the reranking model training employs the loss function defined in Equation 2 as the optimization target.

Building upon the existing multi-stage training framework, the Qwen3 Embedding series introduces the following key innovations:

- Large-Scale Synthetic Data-Driven Weak Supervision Training: Unlike previous works (e.g., GTE, E5, BGE models), where weakly supervised training data are primarily collected from open-source communities such as Q$\&$A forums or academic papers, we propose leveraging the text understanding and generation capabilities of foundation models to synthesize pair data directly. This approach allows for arbitrary definition of various dimensions of the desired pair data, such as task, language, length, and difficulty within the synthesis prompts. Compared to data collection from open-domain sources, foundation model-driven data synthesis offers greater controllability, enabling precise management of the quality and diversity of the generated data, particularly in low-resource scenarios and languages.

- High-Quality Synthetic Data Utilization in Supervised Fine Tuning: Due to the exceptional performance of the Qwen3 Foundation model, the synthesized data is of notably high quality. Therefore, in the second stage of supervised training, selective incorporation of this high-quality synthetic data further enhances the overall model performance and generalization capabilities.

- Model Merging: Inspired by previous work \[10\], after completing the supervised fine-tuning, we applied a model merging technique based on spherical linear interpolation (slerp). This technique involves merging multiple model checkpoints saved during the fine-tuning process. This step aims to boost the model’s robustness and generalization performance across various data distributions.

It is important to note that the reranking model’s training process does not include a first-stage weakly supervised training phase.

## 3.3 Synthetic Dataset

To create a robust synthetic dataset for training models on various similarity tasks, we generate diverse text pairs spanning categories such as retrieval, bitext mining, classification, and semantic textual similarity (STS). The quality of these synthetic data pairs is ensured by utilizing the Qwen3-32B model as the foundational model for data synthesis. We have designed a diverse prompting strategy to improve the variety and authenticity of the generated data. For instance, in the text retrieval task, we synthesize data using the multilingual pre-training corpus from Qwen3. During the data synthesis process, specific roles are assigned to each document to simulate potential users querying that document. This injection of user perspectives enhances the diversity and realism of the synthetic queries. Specifically, we utilize a retrieval model to identify the top five role candidates for each document from a role library and present these documents along with their role candidates to the prompt. This guides the model in outputting the most suitable role configuration for query generation. Moreover, the prompt incorporates various dimensions such as query type (e.g., keyword, factual, summary, judgment), query length, difficulty, and language. This multidimensional approach ensures the quality and diversity of the synthetic data.

Finally, we create a total of approximately 150 million pairs of multi-task weak supervision training data. Our experiments reveal that the embedding model trained with these synthetic data performs exceptionally well in downstream evaluations, particularly surpassing many previously supervised models in the MTEB Multilingual benchmarks. This motivates us to filter the synthetic data to identify high-quality pairs for inclusion in a second stage of supervised training. We employ a simple cosine similarity calculation to select data pairs, retaining those with a cosine similarity greater than 0.7 from randomly sampled data. Ultimately, approximately 12 million high-quality supervised training data pairs are selected for further training.

<table>
<caption>Table 2: Performance on MTEB Multilingual [2]. For compared models, the scores are retrieved from MTEB online <a href="https://huggingface.co/spaces/mteb/leaderboard">leaderboard</a> on June 4th, 2025.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Model</strong></th>
<th style="text-align: right;"><strong>Size</strong></th>
<th style="text-align: center;"><table>
<caption>Table 2: Performance on MTEB Multilingual [2]. For compared models, the scores are retrieved from MTEB online <a href="https://huggingface.co/spaces/mteb/leaderboard">leaderboard</a> on June 4th, 2025.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Mean</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>(Task)</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 2: Performance on MTEB Multilingual [2]. For compared models, the scores are retrieved from MTEB online <a href="https://huggingface.co/spaces/mteb/leaderboard">leaderboard</a> on June 4th, 2025.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Mean</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>(Type)</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 2: Performance on MTEB Multilingual [2]. For compared models, the scores are retrieved from MTEB online <a href="https://huggingface.co/spaces/mteb/leaderboard">leaderboard</a> on June 4th, 2025.</caption>
<tbody>
<tr>
<td style="text-align: center;">Bitext</td>
</tr>
<tr>
<td style="text-align: center;">Mining</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 2: Performance on MTEB Multilingual [2]. For compared models, the scores are retrieved from MTEB online <a href="https://huggingface.co/spaces/mteb/leaderboard">leaderboard</a> on June 4th, 2025.</caption>
<tbody>
<tr>
<td style="text-align: center;">Class-</td>
</tr>
<tr>
<td style="text-align: center;">ification</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 2: Performance on MTEB Multilingual [2]. For compared models, the scores are retrieved from MTEB online <a href="https://huggingface.co/spaces/mteb/leaderboard">leaderboard</a> on June 4th, 2025.</caption>
<tbody>
<tr>
<td style="text-align: center;">Clus-</td>
</tr>
<tr>
<td style="text-align: center;">tering</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 2: Performance on MTEB Multilingual [2]. For compared models, the scores are retrieved from MTEB online <a href="https://huggingface.co/spaces/mteb/leaderboard">leaderboard</a> on June 4th, 2025.</caption>
<tbody>
<tr>
<td style="text-align: center;">Inst.</td>
</tr>
<tr>
<td style="text-align: center;">Retrieval</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 2: Performance on MTEB Multilingual [2]. For compared models, the scores are retrieved from MTEB online <a href="https://huggingface.co/spaces/mteb/leaderboard">leaderboard</a> on June 4th, 2025.</caption>
<tbody>
<tr>
<td style="text-align: center;">Multilabel</td>
</tr>
<tr>
<td style="text-align: center;">Class.</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 2: Performance on MTEB Multilingual [2]. For compared models, the scores are retrieved from MTEB online <a href="https://huggingface.co/spaces/mteb/leaderboard">leaderboard</a> on June 4th, 2025.</caption>
<tbody>
<tr>
<td style="text-align: center;">Pair</td>
</tr>
<tr>
<td style="text-align: center;">Class.</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">Rerank</th>
<th style="text-align: center;">Retrieval</th>
<th style="text-align: center;">STS</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><strong>Selected Open-Source Models</strong></td>
<td style="text-align: right;"></td>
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
<td style="text-align: left;">NV-Embed-v2</td>
<td style="text-align: right;">7B</td>
<td style="text-align: center;">56.29</td>
<td style="text-align: center;">49.58</td>
<td style="text-align: center;">57.84</td>
<td style="text-align: center;">57.29</td>
<td style="text-align: center;">40.80</td>
<td style="text-align: center;">1.04</td>
<td style="text-align: center;">18.63</td>
<td style="text-align: center;">78.94</td>
<td style="text-align: center;">63.82</td>
<td style="text-align: center;">56.72</td>
<td style="text-align: center;">71.10</td>
</tr>
<tr>
<td style="text-align: left;">GritLM-7B</td>
<td style="text-align: right;">7B</td>
<td style="text-align: center;">60.92</td>
<td style="text-align: center;">53.74</td>
<td style="text-align: center;">70.53</td>
<td style="text-align: center;">61.83</td>
<td style="text-align: center;">49.75</td>
<td style="text-align: center;">3.45</td>
<td style="text-align: center;">22.77</td>
<td style="text-align: center;">79.94</td>
<td style="text-align: center;">63.78</td>
<td style="text-align: center;">58.31</td>
<td style="text-align: center;">73.33</td>
</tr>
<tr>
<td style="text-align: left;">BGE-M3</td>
<td style="text-align: right;">0.6B</td>
<td style="text-align: center;">59.56</td>
<td style="text-align: center;">52.18</td>
<td style="text-align: center;">79.11</td>
<td style="text-align: center;">60.35</td>
<td style="text-align: center;">40.88</td>
<td style="text-align: center;">-3.11</td>
<td style="text-align: center;">20.1</td>
<td style="text-align: center;">80.76</td>
<td style="text-align: center;">62.79</td>
<td style="text-align: center;">54.60</td>
<td style="text-align: center;">74.12</td>
</tr>
<tr>
<td style="text-align: left;">multilingual-e5-large-instruct</td>
<td style="text-align: right;">0.6B</td>
<td style="text-align: center;">63.22</td>
<td style="text-align: center;">55.08</td>
<td style="text-align: center;">80.13</td>
<td style="text-align: center;">64.94</td>
<td style="text-align: center;">50.75</td>
<td style="text-align: center;">-0.40</td>
<td style="text-align: center;">22.91</td>
<td style="text-align: center;">80.86</td>
<td style="text-align: center;">62.61</td>
<td style="text-align: center;">57.12</td>
<td style="text-align: center;">76.81</td>
</tr>
<tr>
<td style="text-align: left;">gte-Qwen2-1.5B-instruct</td>
<td style="text-align: right;">1.5B</td>
<td style="text-align: center;">59.45</td>
<td style="text-align: center;">52.69</td>
<td style="text-align: center;">62.51</td>
<td style="text-align: center;">58.32</td>
<td style="text-align: center;">52.05</td>
<td style="text-align: center;">0.74</td>
<td style="text-align: center;">24.02</td>
<td style="text-align: center;">81.58</td>
<td style="text-align: center;">62.58</td>
<td style="text-align: center;">60.78</td>
<td style="text-align: center;">71.61</td>
</tr>
<tr>
<td style="text-align: left;">gte-Qwen2-7b-Instruct</td>
<td style="text-align: right;">7B</td>
<td style="text-align: center;">62.51</td>
<td style="text-align: center;">55.93</td>
<td style="text-align: center;">73.92</td>
<td style="text-align: center;">61.55</td>
<td style="text-align: center;">52.77</td>
<td style="text-align: center;">4.94</td>
<td style="text-align: center;">25.48</td>
<td style="text-align: center;">85.13</td>
<td style="text-align: center;">65.55</td>
<td style="text-align: center;">60.08</td>
<td style="text-align: center;">73.98</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Commercial APIs</strong></td>
<td style="text-align: right;"></td>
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
<td style="text-align: left;">text-embedding-3-large</td>
<td style="text-align: right;">-</td>
<td style="text-align: center;">58.93</td>
<td style="text-align: center;">51.41</td>
<td style="text-align: center;">62.17</td>
<td style="text-align: center;">60.27</td>
<td style="text-align: center;">46.89</td>
<td style="text-align: center;">-2.68</td>
<td style="text-align: center;">22.03</td>
<td style="text-align: center;">79.17</td>
<td style="text-align: center;">63.89</td>
<td style="text-align: center;">59.27</td>
<td style="text-align: center;">71.68</td>
</tr>
<tr>
<td style="text-align: left;">Cohere-embed-multilingual-v3.0</td>
<td style="text-align: right;">-</td>
<td style="text-align: center;">61.12</td>
<td style="text-align: center;">53.23</td>
<td style="text-align: center;">70.50</td>
<td style="text-align: center;">62.95</td>
<td style="text-align: center;">46.89</td>
<td style="text-align: center;">-1.89</td>
<td style="text-align: center;">22.74</td>
<td style="text-align: center;">79.88</td>
<td style="text-align: center;">64.07</td>
<td style="text-align: center;">59.16</td>
<td style="text-align: center;">74.80</td>
</tr>
<tr>
<td style="text-align: left;">Gemini Embedding</td>
<td style="text-align: right;">-</td>
<td style="text-align: center;">68.37</td>
<td style="text-align: center;">59.59</td>
<td style="text-align: center;">79.28</td>
<td style="text-align: center;">71.82</td>
<td style="text-align: center;">54.59</td>
<td style="text-align: center;">5.18</td>
<td style="text-align: center;"><strong><span>29.16</span></strong></td>
<td style="text-align: center;">83.63</td>
<td style="text-align: center;">65.58</td>
<td style="text-align: center;">67.71</td>
<td style="text-align: center;">79.40</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3 Embedding Models</strong></td>
<td style="text-align: right;"></td>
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
<td style="text-align: left;"><strong>Qwen3-Embedding-0.6B</strong></td>
<td style="text-align: right;">0.6B</td>
<td style="text-align: center;">64.33</td>
<td style="text-align: center;">56.00</td>
<td style="text-align: center;">72.22</td>
<td style="text-align: center;">66.83</td>
<td style="text-align: center;">52.33</td>
<td style="text-align: center;">5.09</td>
<td style="text-align: center;">24.59</td>
<td style="text-align: center;">80.83</td>
<td style="text-align: center;">61.41</td>
<td style="text-align: center;">64.64</td>
<td style="text-align: center;">76.17</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3-Embedding-4B</strong></td>
<td style="text-align: right;">4B</td>
<td style="text-align: center;">69.45</td>
<td style="text-align: center;">60.86</td>
<td style="text-align: center;">79.36</td>
<td style="text-align: center;">72.33</td>
<td style="text-align: center;">57.15</td>
<td style="text-align: center;"><strong><span>11.56</span></strong></td>
<td style="text-align: center;">26.77</td>
<td style="text-align: center;">85.05</td>
<td style="text-align: center;">65.08</td>
<td style="text-align: center;">69.60</td>
<td style="text-align: center;">80.86</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3-Embedding-8B</strong></td>
<td style="text-align: right;">8B</td>
<td style="text-align: center;"><strong><span>70.58</span></strong></td>
<td style="text-align: center;"><strong><span>61.69</span></strong></td>
<td style="text-align: center;"><strong><span>80.89</span></strong></td>
<td style="text-align: center;"><strong><span>74.00</span></strong></td>
<td style="text-align: center;"><strong><span>57.65</span></strong></td>
<td style="text-align: center;">10.06</td>
<td style="text-align: center;">28.66</td>
<td style="text-align: center;"><strong><span>86.40</span></strong></td>
<td style="text-align: center;"><strong><span>65.63</span></strong></td>
<td style="text-align: center;"><strong><span>70.88</span></strong></td>
<td style="text-align: center;"><strong><span>81.08</span></strong></td>
</tr>
</tbody>
</table>

# 4 Evaluation

We conduct comprehensive and fair evaluations across multiple benchmarks to assess the capabilities of Qwen3 Embedding models.

## 4.1 Settings

For the text embedding models, we utilize the Massive Multilingual Text Embedding Benchmark (MMTEB) \[2\] for evaluation. MMTEB is a large-scale, community-driven expansion of MTEB \[13\], covering over 500 quality-controlled evaluation tasks across more than 250 languages. In addition to classic text tasks such as as a variety of retrieval, classification, and semantic textual similarity, MMTEB includes a diverse set of challenging and novel tasks, such as instruction following, long-document retrieval, and code retrieval, representing the largest multilingual collection of evaluation tasks for embedding models to date. Our MMTEB evaluations encompass 216 individual evaluation tasks, consisting of 131 tasks for MTEB (Multilingual) \[2\], 41 tasks for MTEB (English, v2) \[13\], 32 tasks for CMTEB \[22\], and 12 code retrieval tasks for MTEB (Code) \[2\].

Moreover, we select a series of text retrieval tasks to assess the text reranking capabilities of our models. We explore three types of retrieval tasks: (1) Basic Relevance Retrieval, categorized into English, Chinese, and Multilingual, evaluated on MTEB \[13\], CMTEB \[22\], MMTEB \[2\], and MLDR \[1\], respectively; (2) Code Retrieval, evaluated on MTEB-Code \[2\], which comprises only code-related retrieval data.; and (3) Complex Instruction Retrieval, evaluated on FollowIR \[21\].

#### Compared Methods

We compare our models with the most prominent open-source text embedding models and commercial API services. The open-source models include the GTE \[11, 25\], E5 \[19\], and BGE \[22\] series, as well as NV-Embed-v2 \[8\], GritLM-7B \[14\]. The commercial APIs evaluated are text-embedding-3-large from OpenAI, Gemini-embedding from Google, and Cohere-embed-multilingual-v3.0. For reranking, we compare with the rerankers of jina[^2], mGTE \[25\] and BGE-m3 \[1\].

| Model | Size | Dim | MTEB (Eng, v2) | CMTEB | MTEB (Code) |  |  |
|:---|---:|:--:|:--:|:--:|:--:|:--:|:--:|
|  |  |  | Mean (Task) | Mean (Type) | Mean (Task) | Mean (Type) |  |
| **Selected Open-Source Models** |  |  |  |  |  |  |  |
| NV-Embed-v2 | 7B | 4096 | 69.81 | 65.00 | 63.0 | 62.0 | \- |
| GritLM-7B | 7B | 4096 | 67.07 | 63.22 | \- | \- | 73.6$^\alpha$ |
| multilingual-e5-large-instruct | 0.6B | 1024 | 65.53 | 61.21 | \- | \- | 65.0$^\alpha$ |
| gte-Qwen2-1.5b-instruct | 1.5B | 1536 | 67.20 | 63.26 | 67.12 | 67.79 | \- |
| gte-Qwen2-7b-instruct | 7B | 3584 | 70.72 | 65.77 | 71.62 | 72.19 | 56.41$^\gamma$ |
| **Commercial APIs** |  |  |  |  |  |  |  |
| text-embedding-3-large | \- | 3072 | 66.43 | 62.15 | \- | \- | 58.95$^\gamma$ |
| cohere-embed-multilingual-v3.0 | \- | 1024 | 66.01 | 61.43 | \- | \- | 51.94$^\gamma$ |
| Gemini Embedding | \- | 3072 | 73.30 | 67.67 | \- | \- | 74.66$^\gamma$ |
| **Qwen3 Embedding Models** |  |  |  |  |  |  |  |
| **Qwen3-Embedding-0.6B** | 0.6B | 1024 | 70.70 | 64.88 | 66.33 | 67.44 | 75.41 |
| **Qwen3-Embedding-4B** | 4B | 2560 | 74.60 | 68.09 | 72.26 | 73.50 | 80.06 |
| **Qwen3-Embedding-8B** | 8B | 4096 | **75.22** | **68.70** | **73.83** | **75.00** | **80.68** |

Table 3: Performance on MTEB Engilish, MTEB Chinese, MTEB Code. $^\alpha$Taken from \[2\]. $^\gamma$Taken from \[9\]. For other compared models, the scores are retrieved from MTEB online [leaderboard](https://huggingface.co/spaces/mteb/leaderboard) on June 4th, 2025.

## 4.2 Main Results

#### Embedding

In Table 2, we present the evaluation results on MMTEB \[2\], which comprehensively covers a wide range of embedding tasks across multiple languages. Our Qwen3-Embedding-4B/8B models achieve the best performance, and our smallest model, Qwen3-Embedding-0.6B, only lags behind the best-performing baseline method (Gemini-Embedding), despite having only 0.6B parameters. In Table 3, we present the evaluation results on MTEB (English, v2) \[13\], CMTEB \[22\], and MTEB (Code) \[2\]. The scores reflect similar trends as MMTEB, with our Qwen3-Embedding-4B/8B models consistently outperforming others. Notably, the Qwen3-Embedding-0.6B model ranks just behind the Gemini-Embedding, while being competitive with the gte-Qwen2-7B-instruct.

#### Reranking

In Table 4, we present the evaluation results on various reranking tasks (§4.1). We utilize the Qwen3-Embedding-0.6B model to retrieve the top-100 candidates and then apply different reranking models for further refinement. This approach ensures a fair evaluation of the reranking models. Our results indicate that all three Qwen3-Reranker models enhance performance compared to the embedding model and surpass all baseline reranking methods, with Qwen3-Reranker-8B achieving the highest performance across most tasks.

|  |  | Basic Relevance Retrieval |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-6(lr)7-7(lr)8-8 Model | Param | MTEB-R | CMTEB-R | MMTEB-R | MLDR | MTEB-Code | FollowIR |
| **Qwen3-Embedding-0.6B** | 0.6B | 61.82 | 71.02 | 64.64 | 50.26 | 75.41 | 5.09 |
| Jina-multilingual-reranker-v2-base | 0.3B | 58.22 | 63.37 | 63.73 | 39.66 | 58.98 | -0.68 |
| gte-multilingual-reranker-base | 0.3B | 59.51 | 74.08 | 59.44 | 66.33 | 54.18 | -1.64 |
| BGE-reranker-v2-m3 | 0.6B | 57.03 | 72.16 | 58.36 | 59.51 | 41.38 | -0.01 |
| **Qwen3-Reranker-0.6B** | 0.6B | 65.80 | 71.31 | 66.36 | 67.28 | 73.42 | 5.41 |
| **Qwen3-Reranker-4B** | 4B | **69.76** | 75.94 | 72.74 | 69.97 | 81.20 | **14.84** |
| **Qwen3-Reranker-8B** | 8B | 69.02 | **77.45** | **72.94** | **70.19** | **81.22** | 8.05 |

Table 4: Evaluation results for reranking models. We use the retrieval subsets of MTEB(eng, v2), MTEB(cmn, v1) and MMTEB, which are MTEB-R, CMTEB-R and MMTEM-R. The rest are all retrieval tasks. All scores are our runs based on the retrieval top-$100$ results from the first row.

## 4.3 Analysis

To further analyze and explore the key elements of the Qwen3 Embedding model training framework, we conduct an analysis from the following dimensions:

**Effectiveness of Large-Scale Weakly Supervised Pre-Training** We first analyze the effectiveness of the large-scale weak supervised training stage for the embedding models. As shown in Table 5, the Qwen3-Embedding-0.6B model trained solely on synthetic data (without subsequent training stages, as indicated in the first row) achieves reasonable and strong performance compared to the final Qwen3-Embedding-0.6B model (as shown in the last row). If we further remove the weak supervised training stage (i.e., without synthetic data training, as seen in the second row), the final performance shows a clear decline. This indicates that the large-scale weak supervised training stage is crucial for achieving superior performance.

**Effectiveness of Model Merging** Next, we compare the performance differences arising from the model merging stage. As shown in Table 5, the model trained without model merging techniques (the third row, which uses data sampling to balance various tasks) performs considerably worse than the final Qwen3-Embedding-0.6B model (which employs model merging, as shown in the last row). This indicates that the model merging stage is also critical for developing strong models.

| Model | MMTEB | MTEB (Eng, v2) | CMTEB | MTEB (Code, v1) |
|:---|:--:|:--:|:--:|:--:|
| **Qwen3-Embedding-0.6B w/ only synthetic data** | 58.49 | 60.63 | 59.78 | 66.79 |
| **Qwen3-Embedding-0.6B w/o synthetic data** | 61.21 | 65.59 | 63.37 | 74.58 |
| **Qwen3-Embedding-0.6B w/o model merge** | 62.56 | 68.18 | 64.76 | 74.89 |
| **Qwen3-Embedding-0.6B** | 64.33 | 70.70 | 66.33 | 75.41 |

Table 5: Performance (mean task) on MMTEB, MTEB(eng, v2), CMTEB and MTEB(code, v1) for Qwen3-Embedding-0.6B model with different training setting.

# 5 Conclusion

In this technical report, we present the Qwen3-Embedding series, a comprehensive suite of text embedding and reranking models based on the Qwen3 foundation models. These models are designed to excel in a wide range of text embedding and reranking tasks, including multilingual retrieval, code retrieval, and complex instruction following. The Qwen3-Embedding models are built upon a robust multi-stage training pipeline that combines large-scale weakly supervised pre-training on synthetic data with supervised fine-tuning and model merging on high-quality datasets. The Qwen3 LLMs play a crucial role in synthesizing diverse training data across multiple languages and tasks, thereby enhancing the models’ capabilities. Our comprehensive evaluations demonstrate that the Qwen3-Embedding models achieve state-of-the-art performance across various benchmarks, including MTEB, CMTEB, MMTEB, and several retrieval benchmarks. We are pleased to open-source the Qwen3-Embedding and Qwen3-Reranker models (0.6B, 4B, and 8B), making them available for the community to use and build upon.

## References

[1] Jianlyu Chen, Shitao Xiao, Peitian Zhang, Kun Luo, Defu Lian, and Zheng Liu. 3-embedding: Multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation. In *Findings of the Association for Computational Linguistics: ACL 2024*, pp. 2318–2335, Bangkok, Thailand, August 2024. Association for Computational Linguistics. URL <https://aclanthology.org/2024.findings-acl.137/>.

[2] Kenneth Enevoldsen, Isaac Chung, Imene Kerboua, Márton Kardos, Ashwin Mathur, David Stap, Jay Gala, Wissam Siblini, Dominik Krzemiński, Genta Indra Winata, et al. : Massive multilingual text embedding benchmark. In *The Thirteenth International Conference on Learning Representations*, 2025. URL <https://openreview.net/forum?id=zl3pfz4VCV>.

[3] Tao Ge, Xin Chan, Xiaoyang Wang, Dian Yu, Haitao Mi, and Dong Yu. Scaling synthetic data creation with 1,000,000,000 personas. *arXiv preprint arXiv:2406.20094*, 2024.

[4] Jui-Ting Huang, Ashish Sharma, Shuying Sun, Li Xia, David Zhang, Philip Pronin, Janani Padmanabhan, Giuseppe Ottaviano, and Linjun Yang. Embedding-based retrieval in facebook search. In *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, pp. 2553–2561, 2020.

[5] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. Gpt-4o system card. *arXiv preprint arXiv:2410.21276*, 2024.

[6] Vladimir Karpukhin, Barlas Oguz, Sewon Min, Patrick SH Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, and Wen-tau Yih. Dense passage retrieval for open-domain question answering. In *EMNLP (1)*, pp. 6769–6781, 2020.

[7] Chankyu Lee, Rajarshi Roy, Mengyao Xu, Jonathan Raiman, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. Nv-embed: Improved techniques for training llms as generalist embedding models. *arXiv preprint arXiv:2405.17428*, 2024.

[8] Chankyu Lee, Rajarshi Roy, Mengyao Xu, Jonathan Raiman, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. -embed: Improved techniques for training LLMs as generalist embedding models. In *The Thirteenth International Conference on Learning Representations*, 2025. URL <https://openreview.net/forum?id=lgsyLSsDRe>.

[9] Jinhyuk Lee, Feiyang Chen, Sahil Dua, Daniel Cer, Madhuri Shanbhogue, Iftekhar Naim, Gustavo Hernández Ábrego, Zhe Li, Kaifeng Chen, Henrique Schechter Vera, et al. Gemini embedding: Generalizable embeddings from gemini. *arXiv preprint arXiv:2503.07891*, 2025.

[10] Mingxin Li, Zhijie Nie, Yanzhao Zhang, Dingkun Long, Richong Zhang, and Pengjun Xie. Improving general text embedding model: Tackling task conflict and data imbalance through model merging. *arXiv preprint arXiv:2410.15035*, 2024.

[11] Zehan Li, Xin Zhang, Yanzhao Zhang, Dingkun Long, Pengjun Xie, and Meishan Zhang. Towards general text embeddings with multi-stage contrastive learning, 2023. URL <https://arxiv.org/abs/2308.03281>.

[12] Xueguang Ma, Xinyu Zhang, Ronak Pradeep, and Jimmy Lin. Zero-shot listwise document reranking with a large language model. *arXiv preprint arXiv:2305.02156*, 2023.

[13] Niklas Muennighoff, Nouamane Tazi, Loic Magne, and Nils Reimers. : Massive text embedding benchmark. In *Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics*, pp. 2014–2037, Dubrovnik, Croatia, May 2023. Association for Computational Linguistics. URL <https://aclanthology.org/2023.eacl-main.148/>.

[14] Niklas Muennighoff, Hongjin SU, Liang Wang, Nan Yang, Furu Wei, Tao Yu, Amanpreet Singh, and Douwe Kiela. Generative representational instruction tuning. In *The Thirteenth International Conference on Learning Representations*, 2025. URL <https://openreview.net/forum?id=BC4lIvfSzv>.

[15] Aaron van den Oord, Yazhe Li, and Oriol Vinyals. Representation learning with contrastive predictive coding. *arXiv preprint arXiv:1807.03748*, 2018.

[16] Ronak Pradeep, Sahel Sharifymoghaddam, and Jimmy Lin. Rankvicuna: Zero-shot listwise document reranking with open-source large language models. *arXiv preprint arXiv:2309.15088*, 2023.

[17] Nils Reimers and Iryna Gurevych. Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, pp. 3982–3992, Hong Kong, China, November 2019. Association for Computational Linguistics. URL <https://aclanthology.org/D19-1410/>.

[18] Hongjin Su, Weijia Shi, Jungo Kasai, Yizhong Wang, Yushi Hu, Mari Ostendorf, Wen-tau Yih, Noah A Smith, Luke Zettlemoyer, and Tao Yu. One embedder, any task: Instruction-finetuned text embeddings. In *Findings of the Association for Computational Linguistics: ACL 2023*, pp. 1102–1121, 2023.

[19] Liang Wang, Nan Yang, Xiaolong Huang, Binxing Jiao, Linjun Yang, Daxin Jiang, Rangan Majumder, and Furu Wei. Text embeddings by weakly-supervised contrastive pre-training, 2022. URL <https://arxiv.org/abs/2212.03533>.

[20] Liang Wang, Nan Yang, Xiaolong Huang, Linjun Yang, Rangan Majumder, and Furu Wei. Improving text embeddings with large language models. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 11897–11916, Bangkok, Thailand, August 2024. Association for Computational Linguistics. URL <https://aclanthology.org/2024.acl-long.642/>.

[21] Orion Weller, Benjamin Chang, Sean MacAvaney, Kyle Lo, Arman Cohan, Benjamin Van Durme, Dawn Lawrie, and Luca Soldaini. Followir: Evaluating and teaching information retrieval models to follow instructions. *arXiv preprint arXiv:2403.15246*, 2024.

[22] Shitao Xiao, Zheng Liu, Peitian Zhang, Niklas Muennighoff, Defu Lian, and Jian-Yun Nie. C-pack: Packed resources for general chinese embeddings. In *Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval*, SIGIR ’24, pp. 641–649, New York, NY, USA, 2024. Association for Computing Machinery. URL <https://doi.org/10.1145/3626772.3657878>.

[23] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. *arXiv preprint arXiv:2505.09388*, 2025.

[24] Longhui Zhang, Yanzhao Zhang, Dingkun Long, Pengjun Xie, Meishan Zhang, and Min Zhang. A two-stage adaptation of large language models for text ranking. In *Findings of the Association for Computational Linguistics ACL 2024*, pp. 11880–11891, 2024.

[25] Xin Zhang, Yanzhao Zhang, Dingkun Long, Wen Xie, Ziqi Dai, Jialong Tang, Huan Lin, Baosong Yang, Pengjun Xie, Fei Huang, Meishan Zhang, Wenjie Li, and Min Zhang. : Generalized long-context text representation and reranking models for multilingual text retrieval. In Franck Dernoncourt, Daniel Preoţiuc-Pietro, and Anastasia Shimorina (eds.), *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: Industry Track*, pp. 1393–1412, Miami, Florida, US, November 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.emnlp-industry.103/>.

[26] Wayne Xin Zhao, Jing Liu, Ruiyang Ren, and Ji-Rong Wen. Dense text retrieval based on pretrained language models: A survey. *ACM Transactions on Information Systems*, 42 (4): 1–60, 2024.

[27] Xiangyu Zhao, Maolin Wang, Xinjian Zhao, Jiansheng Li, Shucheng Zhou, Dawei Yin, Qing Li, Jiliang Tang, and Ruocheng Guo. Embedding in recommender systems: A survey. *arXiv preprint arXiv:2310.18608*, 2023.

[28] Shengyao Zhuang, Honglei Zhuang, Bevan Koopman, and Guido Zuccon. A setwise approach for effective and highly efficient zero-shot ranking with large language models. In *Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval*, pp. 38–47, 2024.

# A Appendix

## A.1 Synthetic Data

We construct four types of synthetic data—retrieval, bitext mining, semantic textual similarity, and classification to enable the model to adapt to various similarity tasks during pre-training. To ensure both multilingual and cross-lingual diversity, the data is generated using Qwen3 32B. Below is an example of a synthetic retrieval text pair. The retrieval data is synthesized using a document-to-query approach. We collect a multilingual corpus from the pre-training corpus of the Qwen3 base model to serve as the document source. A two-stage generation pipeline is then applied, consisting of: (1) configuration and (2) query generation. In the configuration stage, we use large language models (LLMs) to determine the “Question Type”, “Difficulty”, and “Character” for the synthetic query. The candidate characters are retrieved from Persona Hub \[3\], selecting the top five most relevant to the given document. This step aims to enhance the diversity of the generated queries. The template used is as follows:

    Given a **Passage** and **Character**, select the appropriate option from three fields: Character, Question_Type, Difficulty, and return the output in JSON format.
    First, select the Character who are likely to be interested in the Passage from the candidates. Then select the Question_Type that the Character might ask about the Passage; Finally, choose the Difficulty of the possible question based on the Passage, the Character, and the Question_Type.
    Character: Given by input **Character**

    Question_Type:
    - keywords: ...
    - acquire_knowledge: ...
    - summary: ...
    - yes_or_no: ...
    - background: ...

    Difficulty:
    - high_school: ...
    - university: ...
    - phd: ...

    Here are some examples
    <Example1> <Example2> <Example3>

    Now, generate the **output** based on the **Passage** and **Character** from user, the **Passage** will be in {language} language and the **Character** will be in English.
    Ensure to generate only the JSON output with content in English.

    **Passage**:
    {passage}
    **Character**:
    {character}

In the query generation stage, we use the configuration selected in the first stage to guide the generation of queries. Additionally, we explicitly specify the desired length and language of the generated query. The template used is as follows:

    Given a **Character**, **Passage**, and **Requirement**, generate a query from the **Character**'s perspective that satisfies the **Requirement** and can be used to retrieve the **Passage**. Please return the result in JSON format.

    Here is an example:
    <example>

    Now, generate the **output** based on the **Character**, **Passage** and **Requirement** from user, the **Passage** will be in {corpus_language} language, the **Character** and **Requirement** will be in English.
    Ensure to generate only the JSON output, with the key in English and the value in {queries_language} language.

    **Character**
    {character}
    **Passage**
    {passage}
    **Requirment**
    - Type: {type};
    - Difficulty: {difficulty};
    - Length: the length of the generated sentences should be {length} words;
    - Languange: the language in which the results are generated should be {language} language;

<table>
<thead>
<tr>
<th style="text-align: left;"><strong>Stage</strong></th>
<th style="text-align: center;"><strong>Dataset</strong></th>
<th style="text-align: center;"><strong>Size</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Weakly Supervised Pre-Training</td>
<td style="text-align: center;">Synthetic Data</td>
<td style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo><mn>150</mn><mtext mathvariant="normal">M</mtext></mrow><annotation encoding="application/x-tex">\sim 150\text{M}</annotation></semantics></math></td>
</tr>
</tbody>
</table></td>
</tr>
<tr>
<td style="text-align: left;">Supervised Fine Tuning</td>
<td style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">MS MARCO, NQ, HotpotQA, NLI,</td>
</tr>
<tr>
<td style="text-align: center;">Dureader, T<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mn>2</mn></msup><annotation encoding="application/x-tex">^2</annotation></semantics></math>-Ranking, SimCLUE,</td>
</tr>
<tr>
<td style="text-align: center;">MIRACL, MLDR, Mr.TyDi,</td>
</tr>
<tr>
<td style="text-align: center;">Multi-CPR, CodeSearchNet .etc</td>
</tr>
<tr>
<td style="text-align: center;">+ High-quality Synthetic Data</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Labeled Data: <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo><mn>7</mn><mtext mathvariant="normal">M</mtext></mrow><annotation encoding="application/x-tex">\sim 7\text{M}</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: center;">Synthetic Data: <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo><mn>12</mn><mtext mathvariant="normal">M</mtext></mrow><annotation encoding="application/x-tex">\sim 12\text{M}</annotation></semantics></math></td>
</tr>
</tbody>
</table></td>
</tr>
</tbody>
</table>

## A.2 Detail Results

<table>
<thead>
<tr>
<th style="text-align: left;"><strong>MTEB(eng, v2)</strong></th>
<th style="text-align: center;"><strong>Param</strong></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;"><strong>Mean</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>(Task)</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;"><strong>Mean</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>(Type)</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Class-</td>
</tr>
<tr>
<td style="text-align: center;">ification</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Clus-</td>
</tr>
<tr>
<td style="text-align: center;">tering</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Pair</td>
</tr>
<tr>
<td style="text-align: center;">Class.</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">Rerank</th>
<th style="text-align: center;">Retrieval</th>
<th style="text-align: center;">STS</th>
<th style="text-align: center;">Summ.</th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">multilingual-e5-large-instruct</td>
<td style="text-align: center;">0.6B</td>
<td style="text-align: center;">65.53</td>
<td style="text-align: center;">61.21</td>
<td style="text-align: center;">75.54</td>
<td style="text-align: center;">49.89</td>
<td style="text-align: center;">86.24</td>
<td style="text-align: center;">48.74</td>
<td style="text-align: center;">53.47</td>
<td style="text-align: center;">84.72</td>
<td style="text-align: center;">29.89</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">NV-Embed-v2</td>
<td style="text-align: center;">7.8B</td>
<td style="text-align: center;">69.81</td>
<td style="text-align: center;">65.00</td>
<td style="text-align: center;">87.19</td>
<td style="text-align: center;">47.66</td>
<td style="text-align: center;">88.69</td>
<td style="text-align: center;">49.61</td>
<td style="text-align: center;">62.84</td>
<td style="text-align: center;">83.82</td>
<td style="text-align: center;">35.21</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">GritLM-7B</td>
<td style="text-align: center;">7.2B</td>
<td style="text-align: center;">67.07</td>
<td style="text-align: center;">63.22</td>
<td style="text-align: center;">81.25</td>
<td style="text-align: center;">50.82</td>
<td style="text-align: center;">87.29</td>
<td style="text-align: center;">49.59</td>
<td style="text-align: center;">54.95</td>
<td style="text-align: center;">83.03</td>
<td style="text-align: center;">35.65</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">gte-Qwen2-1.5B-instruct</td>
<td style="text-align: center;">1.5B</td>
<td style="text-align: center;">67.20</td>
<td style="text-align: center;">63.26</td>
<td style="text-align: center;">85.84</td>
<td style="text-align: center;">53.54</td>
<td style="text-align: center;">87.52</td>
<td style="text-align: center;">49.25</td>
<td style="text-align: center;">50.25</td>
<td style="text-align: center;">82.51</td>
<td style="text-align: center;">33.94</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">stella_en_1.5B_v5</td>
<td style="text-align: center;">1.5B</td>
<td style="text-align: center;">69.43</td>
<td style="text-align: center;">65.32</td>
<td style="text-align: center;">89.38</td>
<td style="text-align: center;">57.06</td>
<td style="text-align: center;">88.02</td>
<td style="text-align: center;">50.19</td>
<td style="text-align: center;">52.42</td>
<td style="text-align: center;">83.27</td>
<td style="text-align: center;">36.91</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">gte-Qwen2-7B-instruct</td>
<td style="text-align: center;">7.6B</td>
<td style="text-align: center;">70.72</td>
<td style="text-align: center;">65.77</td>
<td style="text-align: center;">88.52</td>
<td style="text-align: center;">58.97</td>
<td style="text-align: center;">85.9</td>
<td style="text-align: center;">50.47</td>
<td style="text-align: center;">58.09</td>
<td style="text-align: center;">82.69</td>
<td style="text-align: center;">35.74</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">gemini-embedding-exp-03-07</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">67.67</td>
<td style="text-align: center;">90.05</td>
<td style="text-align: center;">59.39</td>
<td style="text-align: center;">87.7</td>
<td style="text-align: center;">48.59</td>
<td style="text-align: center;">64.35</td>
<td style="text-align: center;">85.29</td>
<td style="text-align: center;">38.28</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-0.6B</td>
<td style="text-align: center;">0.6B</td>
<td style="text-align: center;">70.70</td>
<td style="text-align: center;">64.88</td>
<td style="text-align: center;">85.76</td>
<td style="text-align: center;">54.05</td>
<td style="text-align: center;">84.37</td>
<td style="text-align: center;">48.18</td>
<td style="text-align: center;">61.83</td>
<td style="text-align: center;">86.57</td>
<td style="text-align: center;">33.43</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-4B</td>
<td style="text-align: center;">4B</td>
<td style="text-align: center;">74.60</td>
<td style="text-align: center;">68.09</td>
<td style="text-align: center;">89.84</td>
<td style="text-align: center;">57.51</td>
<td style="text-align: center;">87.01</td>
<td style="text-align: center;">50.76</td>
<td style="text-align: center;">68.46</td>
<td style="text-align: center;">88.72</td>
<td style="text-align: center;">34.39</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-8B</td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">75.22</td>
<td style="text-align: center;">68.70</td>
<td style="text-align: center;">90.43</td>
<td style="text-align: center;">58.57</td>
<td style="text-align: center;">87.52</td>
<td style="text-align: center;">51.56</td>
<td style="text-align: center;">69.44</td>
<td style="text-align: center;">88.58</td>
<td style="text-align: center;">34.83</td>
<td style="text-align: center;"></td>
</tr>
</tbody>
</table>

<table>
<thead>
<tr>
<th style="text-align: left;"><strong>MTEB(cmn, v1)</strong></th>
<th style="text-align: center;"><strong>Param</strong></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;"><strong>Mean</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>(Task)</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;"><strong>Mean</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>(Type)</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Class-</td>
</tr>
<tr>
<td style="text-align: center;">ification</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Clus-</td>
</tr>
<tr>
<td style="text-align: center;">tering</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Pair</td>
</tr>
<tr>
<td style="text-align: center;">Class.</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">Rerank</th>
<th style="text-align: center;">Retrieval</th>
<th style="text-align: center;">STS</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">multilingual-e5-large-instruct</td>
<td style="text-align: center;">0.6B</td>
<td style="text-align: center;">58.08</td>
<td style="text-align: center;">58.24</td>
<td style="text-align: center;">69.80</td>
<td style="text-align: center;">48.23</td>
<td style="text-align: center;">64.52</td>
<td style="text-align: center;">57.45</td>
<td style="text-align: center;">63.65</td>
<td style="text-align: center;">45.81</td>
</tr>
<tr>
<td style="text-align: left;">gte-Qwen2-7B-instruct</td>
<td style="text-align: center;">7.6B</td>
<td style="text-align: center;">71.62</td>
<td style="text-align: center;">72.19</td>
<td style="text-align: center;">75.77</td>
<td style="text-align: center;">66.06</td>
<td style="text-align: center;">81.16</td>
<td style="text-align: center;">69.24</td>
<td style="text-align: center;">75.70</td>
<td style="text-align: center;">65.20</td>
</tr>
<tr>
<td style="text-align: left;">gte-Qwen2-1.5B-instruct</td>
<td style="text-align: center;">1.5B</td>
<td style="text-align: center;">67.12</td>
<td style="text-align: center;">67.79</td>
<td style="text-align: center;">72.53</td>
<td style="text-align: center;">54.61</td>
<td style="text-align: center;">79.5</td>
<td style="text-align: center;">68.21</td>
<td style="text-align: center;">71.86</td>
<td style="text-align: center;">60.05</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-0.6B</td>
<td style="text-align: center;">0.6B</td>
<td style="text-align: center;">66.33</td>
<td style="text-align: center;">67.44</td>
<td style="text-align: center;">71.40</td>
<td style="text-align: center;">68.74</td>
<td style="text-align: center;">76.42</td>
<td style="text-align: center;">62.58</td>
<td style="text-align: center;">71.03</td>
<td style="text-align: center;">54.52</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-4B</td>
<td style="text-align: center;">4B</td>
<td style="text-align: center;">72.26</td>
<td style="text-align: center;">73.50</td>
<td style="text-align: center;">75.46</td>
<td style="text-align: center;">77.89</td>
<td style="text-align: center;">83.34</td>
<td style="text-align: center;">66.05</td>
<td style="text-align: center;">77.03</td>
<td style="text-align: center;">61.26</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-8B</td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">73.84</td>
<td style="text-align: center;">75.00</td>
<td style="text-align: center;">76.97</td>
<td style="text-align: center;">80.08</td>
<td style="text-align: center;">84.23</td>
<td style="text-align: center;">66.99</td>
<td style="text-align: center;">78.21</td>
<td style="text-align: center;">63.53</td>
</tr>
</tbody>
</table>

<table>
<thead>
<tr>
<th style="text-align: left;">MTEB(Code, v1)</th>
<th style="text-align: center;">Avg.</th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Apps</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">COIR-</td>
</tr>
<tr>
<td style="text-align: center;">CodeSearch-</td>
</tr>
<tr>
<td style="text-align: center;">Net</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Code-</td>
</tr>
<tr>
<td style="text-align: center;">Edit-</td>
</tr>
<tr>
<td style="text-align: center;">Search</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Code-</td>
</tr>
<tr>
<td style="text-align: center;">Feedback-</td>
</tr>
<tr>
<td style="text-align: center;">MT</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Code-</td>
</tr>
<tr>
<td style="text-align: center;">Feedback-</td>
</tr>
<tr>
<td style="text-align: center;">ST</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Code-</td>
</tr>
<tr>
<td style="text-align: center;">SearchNet-</td>
</tr>
<tr>
<td style="text-align: center;">CCR</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Code-</td>
</tr>
<tr>
<td style="text-align: center;">SearchNet</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Code-</td>
</tr>
<tr>
<td style="text-align: center;">Trans-</td>
</tr>
<tr>
<td style="text-align: center;">Ocean-</td>
</tr>
<tr>
<td style="text-align: center;">Contest</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Code-</td>
</tr>
<tr>
<td style="text-align: center;">Trans-</td>
</tr>
<tr>
<td style="text-align: center;">Ocean-DL</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">CosQA</th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Stack-</td>
</tr>
<tr>
<td style="text-align: center;">Overflow-</td>
</tr>
<tr>
<td style="text-align: center;">QA</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<tbody>
<tr>
<td style="text-align: center;">Synthetic-</td>
</tr>
<tr>
<td style="text-align: center;">Text2SQL</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">BGE<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="normal">multilingual</mtext></msub><annotation encoding="application/x-tex">_\text{multilingual}</annotation></semantics></math></td>
<td style="text-align: center;">62.04</td>
<td style="text-align: center;">22.93</td>
<td style="text-align: center;">68.14</td>
<td style="text-align: center;">60.48</td>
<td style="text-align: center;">60.52</td>
<td style="text-align: center;">76.70</td>
<td style="text-align: center;">73.23</td>
<td style="text-align: center;">83.43</td>
<td style="text-align: center;">86.84</td>
<td style="text-align: center;">32.64</td>
<td style="text-align: center;">27.93</td>
<td style="text-align: center;">92.93</td>
<td style="text-align: center;">58.67</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">NV-Embed-v2</td>
<td style="text-align: center;">63.74</td>
<td style="text-align: center;">29.72</td>
<td style="text-align: center;">61.85</td>
<td style="text-align: center;">73.96</td>
<td style="text-align: center;">60.27</td>
<td style="text-align: center;">81.72</td>
<td style="text-align: center;">68.82</td>
<td style="text-align: center;">86.61</td>
<td style="text-align: center;">89.14</td>
<td style="text-align: center;">33.40</td>
<td style="text-align: center;">34.82</td>
<td style="text-align: center;">92.36</td>
<td style="text-align: center;">60.90</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">gte-Qwen2-7B-instruct</td>
<td style="text-align: center;">62.17</td>
<td style="text-align: center;">28.39</td>
<td style="text-align: center;">71.79</td>
<td style="text-align: center;">67.06</td>
<td style="text-align: center;">57.66</td>
<td style="text-align: center;">85.15</td>
<td style="text-align: center;">66.24</td>
<td style="text-align: center;">86.96</td>
<td style="text-align: center;">81.83</td>
<td style="text-align: center;">32.17</td>
<td style="text-align: center;">31.26</td>
<td style="text-align: center;">84.34</td>
<td style="text-align: center;">53.22</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">gte-Qwen2-1.5B-instruct</td>
<td style="text-align: center;">61.98</td>
<td style="text-align: center;">28.91</td>
<td style="text-align: center;">71.56</td>
<td style="text-align: center;">59.60</td>
<td style="text-align: center;">49.92</td>
<td style="text-align: center;">81.92</td>
<td style="text-align: center;">72.08</td>
<td style="text-align: center;">91.08</td>
<td style="text-align: center;">79.02</td>
<td style="text-align: center;">32.73</td>
<td style="text-align: center;">32.23</td>
<td style="text-align: center;">90.27</td>
<td style="text-align: center;">54.49</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">BGE-M3 (Dense)</td>
<td style="text-align: center;">58.22</td>
<td style="text-align: center;">14.77</td>
<td style="text-align: center;">58.07</td>
<td style="text-align: center;">59.83</td>
<td style="text-align: center;">47.86</td>
<td style="text-align: center;">69.27</td>
<td style="text-align: center;">53.55</td>
<td style="text-align: center;">61.98</td>
<td style="text-align: center;">86.22</td>
<td style="text-align: center;">29.37</td>
<td style="text-align: center;">27.36</td>
<td style="text-align: center;">80.71</td>
<td style="text-align: center;">49.65</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Jina-v3</td>
<td style="text-align: center;">58.85</td>
<td style="text-align: center;">28.99</td>
<td style="text-align: center;">67.83</td>
<td style="text-align: center;">57.24</td>
<td style="text-align: center;">59.66</td>
<td style="text-align: center;">78.13</td>
<td style="text-align: center;">54.17</td>
<td style="text-align: center;">85.50</td>
<td style="text-align: center;">77.37</td>
<td style="text-align: center;">30.91</td>
<td style="text-align: center;">35.15</td>
<td style="text-align: center;">90.79</td>
<td style="text-align: center;">41.49</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-0.6B</td>
<td style="text-align: center;">75.41</td>
<td style="text-align: center;">75.34</td>
<td style="text-align: center;">84.69</td>
<td style="text-align: center;">64.42</td>
<td style="text-align: center;">90.82</td>
<td style="text-align: center;">86.39</td>
<td style="text-align: center;">91.72</td>
<td style="text-align: center;">91.01</td>
<td style="text-align: center;">86.05</td>
<td style="text-align: center;">31.36</td>
<td style="text-align: center;">36.48</td>
<td style="text-align: center;">89.99</td>
<td style="text-align: center;">76.74</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-4B</td>
<td style="text-align: center;">80.06</td>
<td style="text-align: center;">89.18</td>
<td style="text-align: center;">87.93</td>
<td style="text-align: center;">76.49</td>
<td style="text-align: center;">93.21</td>
<td style="text-align: center;">89.51</td>
<td style="text-align: center;">95.59</td>
<td style="text-align: center;">92.34</td>
<td style="text-align: center;">90.99</td>
<td style="text-align: center;">35.04</td>
<td style="text-align: center;">37.98</td>
<td style="text-align: center;">94.32</td>
<td style="text-align: center;">78.21</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-8B</td>
<td style="text-align: center;">80.68</td>
<td style="text-align: center;">91.07</td>
<td style="text-align: center;">89.51</td>
<td style="text-align: center;">76.97</td>
<td style="text-align: center;">93.70</td>
<td style="text-align: center;">89.93</td>
<td style="text-align: center;">96.35</td>
<td style="text-align: center;">92.66</td>
<td style="text-align: center;">93.73</td>
<td style="text-align: center;">32.81</td>
<td style="text-align: center;">38.04</td>
<td style="text-align: center;">94.75</td>
<td style="text-align: center;">78.75</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Reranker-0.6B</td>
<td style="text-align: center;">73.42</td>
<td style="text-align: center;">69.43</td>
<td style="text-align: center;">85.09</td>
<td style="text-align: center;">72.37</td>
<td style="text-align: center;">83.83</td>
<td style="text-align: center;">78.05</td>
<td style="text-align: center;">94.76</td>
<td style="text-align: center;">88.8</td>
<td style="text-align: center;">84.69</td>
<td style="text-align: center;">33.94</td>
<td style="text-align: center;">36.83</td>
<td style="text-align: center;">93.24</td>
<td style="text-align: center;">62.48</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Reranker-4B</td>
<td style="text-align: center;">81.20</td>
<td style="text-align: center;">94.25</td>
<td style="text-align: center;">90.91</td>
<td style="text-align: center;">82.53</td>
<td style="text-align: center;">95.25</td>
<td style="text-align: center;">88.54</td>
<td style="text-align: center;">97.58</td>
<td style="text-align: center;">92.48</td>
<td style="text-align: center;">93.66</td>
<td style="text-align: center;">36.78</td>
<td style="text-align: center;">35.14</td>
<td style="text-align: center;">97.11</td>
<td style="text-align: center;">75.06</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Reranker-8B</td>
<td style="text-align: center;">81.22</td>
<td style="text-align: center;">94.55</td>
<td style="text-align: center;">91.88</td>
<td style="text-align: center;">84.58</td>
<td style="text-align: center;">95.64</td>
<td style="text-align: center;">88.43</td>
<td style="text-align: center;">95.67</td>
<td style="text-align: center;">92.78</td>
<td style="text-align: center;">90.83</td>
<td style="text-align: center;">34.89</td>
<td style="text-align: center;">37.43</td>
<td style="text-align: center;">97.3</td>
<td style="text-align: center;">73.4</td>
<td style="text-align: center;"></td>
</tr>
</tbody>
</table>

[^1]: $^{*}$ Equal contribution

[^2]: <https://hf.co/jinaai/jina-reranker-v2-base-multilingual>
