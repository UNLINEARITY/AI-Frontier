---
id: nvidia:nemotron-3-5-embed-and-rerank
title: Nemotron 3.5 Embed and Rerank: Open State-of-the-Art Models for Multimodal and Multilingual Retrieval
source_url: https://arxiv.org/abs/2612.02850v1
source_sha256: 59eeb7f7b12008e82ac2f83915546a63e3c9bd7a5a5b8bb27fbda3bb4431170b
arxiv_id: 2612.02850
arxiv_version: v1
arxiv_eprint_sha256: e1a1da6abbba009584592aa98fcc68ffac18641e564596f38a8dc6ee73923421
arxiv_main_tex: main.tex
---
# Nemotron 3.5 Embed and Rerank: Open State-of-the-Art Models for Multimodal and Multilingual Retrieval

Yauhen Babakhin, Jiarui Cai, Ronay Ak, Gabriel Moreira, Vinay Raman,\
Oliver Holworthy, Radek Osmulski, Bo Liu, Even Oldridge\

October 2026

**Abstract**

We present Nemotron 3 Embed and Nemotron 3.5 Embed and Rerank, a family of open-weight retrieval models spanning multilingual text retrieval, visual document retrieval, and reranking. The family provides embedding and reranking models at 8B and 1B scales. Nemotron 3 Embed establishes multilingual text representations through backbone adaptation and retrieval training. Nemotron 3.5 Embed extends these models to document images while preserving their text embeddings, allowing existing text indexes to be reused. Retrieval-aware pruning and knowledge distillation produce compact models that retain strong retrieval quality while reducing model size and inference cost. Nemotron 3.5 Rerank complements the embedding models with pointwise relevance scoring over text, image, and the combined modalities. We document the architectures, training data, and training procedures, and evaluate retrieval quality and serving efficiency across the family. The family achieves state-of-the-art results on RTEB, on ViDoRe v3 among single-vector retrieval models, and on the ViDoRe v3.1 reranking evaluation *(leaderboard standing as of 11-30-2026)*. Experiments further show that adding reranking improves retrieval accuracy while reducing agent inference token usage. We release the model weights under licenses permitting commercial use, together with recipes for domain adaptation.

[Model Collection on Hugging Face](https://huggingface.co/collections/nvidia/nemotron-35-retriever)

# 1 Introduction

![](images/603566d6eb34df0a259f01e938fdde39491b3e8da9935ec54942e597d8510622.webp)

Figure 1: Text retrieval (a), multimodal retrieval (b), and reranking (c) accuracy, measured by nDCG@10 (higher is better). Reranking results are based on Nemotron 3.5 Embed 1B embeddings. ViDoRe v3.1 extends ViDoRe v3 by supporting document text extracted through OCR in addition to page images; see Section 6.2 for details.

Retrieval is a core component of AI systems that rely on external knowledge, including retrieval-augmented generation \[33\] and autonomous agents \[17\]. In multi-step workflows, retrieved evidence informs both the final response and subsequent decisions: what to investigate, whether to search again, and when sufficient information has been gathered. Missing evidence can lead to additional searches, while irrelevant results consume context and require further inspection. Retrieval quality can therefore affect both task performance and the computation needed to complete a task.

Real-world document collections span languages and domains, with information distributed across text, tables, charts, and diagrams. Embedding models make these collections searchable by representing queries and documents as vectors, while rerankers jointly examine queries and retrieved candidates to refine their relevance rankings. Recent model families have advanced multilingual text embedding and reranking \[59, 28, 54\], and extended retrieval to visually rich documents \[13, 27\]. Lightweight models such as EmbeddingGemma \[70\] have also demonstrated strong embedding performance at smaller model sizes. These advances motivate further work on retrieval models that combine broad coverage of document types, high retrieval quality, and efficient inference.

Developing a retrieval model family involves a sequence of choices: how to establish strong text representations, how to extend them to visual documents, and how to retain retrieval quality as model size is reduced. These choices connect model architecture, training data, supervision, and deployment requirements. We examine them throughout the report, tracing how the text models are extended to visual documents and compressed into smaller retrieval models.

In this report, we present **Nemotron 3 Embed and Nemotron 3.5 Embed and Rerank**, a family of open-weight retrieval models. Nemotron 3 Embed establishes the multilingual text retrieval foundation, which Nemotron 3.5 Embed extends to support document images. Nemotron 3.5 Rerank further improves retrieval accuracy by providing relevance scoring over text, image, and the combined modalities. The family includes 8B and 1B embedding and rerankers, providing options for different retrieval workloads and computational budgets.

This report describes the development of the model family and evaluates the resulting models across text retrieval, visual document retrieval, and reranking. Our main contributions are:

- We document the backbone adaptation, training data construction, and retrieval training procedures used to establish multilingual text representations and extend them to multimodal retrieval and reranking.

- We report an incremental approach that adds visual retrieval capabilities while preserving the corresponding text models’ embeddings. This allows existing text indexes to be reused when introducing a multimodal embedding model.

- We develop compact models through a novel retrieval-aware pruning followed by knowledge distillation, retaining strong retrieval performance while reducing model size and inference cost.

- We establish state-of-the-art results on RTEB \[61\] with Nemotron 3 Embed, on ViDoRe v3 \[2\] among single-vector retrieval models with Nemotron 3.5 Embed, and on the ViDoRe v3.1 \[71\] reranking evaluation with Nemotron 3.5 Rerank (Leaderboard standings as of November 30, 2026). The family also achieves strong results across additional multilingual \[40, 31, 42\], long-document \[76\], and visual retrieval benchmarks \[14\]. Experiments further show that adding reranking improves retrieval accuracy while reducing agent inference token usage.

We release the model weights under licenses permitting commercial use, together with recipes for domain adaptation. These resources allow researchers and developers to evaluate, adapt, and deploy the models on their own infrastructure. Figure 1 summarizes representative benchmark results, that demonstrate the multimodal effectiveness of Nemotron 3/3.5 models when compared to embedding models of their size.

The following sections detail the model architectures (sec. 3), training procedures (sec. 4) and data (sec. 5), evaluations of retrieval quality, and downstream agent behavior (sec. 6).

# 2 Related Works

## 2.1 Multilingual Text Embeddings

The idea of converting a decoder-only LLM to an encoder model has led to high-performing dense text embedding models in different sizes, such as NV-Retriever \[55\], llama-embed-nemotron-8b \[35\], Qwen3-Embedding \[59\], jina-embeddings-v5-text \[28\], and harrier-oss-v1 \[21\], which achieve strong results on benchmarks like the Massive Text Embedding Benchmark (MTEB) \[44\], MMTEB \[42\], or RTEB \[61\].

Beyond backbone selection and model scale, dense embedding models differ in their training objectives, architectural designs, and output representation format (single-vector or multi-vector). One architectural modification for adapting decoder-only LLMs to text embedding is to replace causal attention with bidirectional attention, allowing each token to incorporate information from both preceding and succeeding tokens during contrastive training \[35, 55\].

Another direction moves beyond single-vector representations to multi-vector representations: late-interaction models, such as ColBERT \[12\] and Nemotron ColEmbed V2 \[47\], independently encode queries and documents into contextualized token-level embeddings. At retrieval time, the query–document relevance score is computed using the MaxSim operator \[12\]: for each query-token embedding, the maximum similarity score across all document-token embeddings is selected, and these maxima are summed across query tokens. This enables fine-grained token-level matching at the cost of increased storage and retrieval overhead compared with single-vector representations.

To balance model capacity and computational efficiency, mixture-of-experts (MoE) architectures have also been introduced for text embedding. These models activate only a subset of expert parameters for each input, enabling greater total parameter capacity without requiring all parameters to participate in every forward pass \[52\].

Knowledge distillation (KD) offers another approach to improving efficiency by transferring knowledge from high-capacity teacher models to compact student models \[22\]. Standard formulations supervise this transfer by matching similarity distributions via Kullback–Leibler (KL) divergence, minimizing mean squared error (MSE) over representations, or leveraging contrastive objectives to align the student’s semantic geometry with the teacher’s. This allows compact embedding models \[28, 5, 49\] to retain competitive retrieval performance across standard benchmarks while substantially reducing memory footprint and inference latency.

Following this strategy, the ***Nemotron-3-Embed-1B*** model was developed through structured pruning followed by knowledge distillation, resulting in a single-vector dense embedding model designed for efficient indexing and storage. To recover accuracy lost during compression, we distilled knowledge from the fine-tuned ***Nemotron-3-Embed-8B*** \[50\] teacher model using a combination of cosine distance and mean squared error (MSE) losses over a multilingual retrieval data blend.

## 2.2 Visual Document Retrieval and Reranking

Enterprise documents combine text, tables, images, and complex page layouts, ranging from business reports and spreadsheets to scanned forms and visually rich presentations. Retrieving relevant information from these documents requires understanding both their textual content and visual structure. Conventional text-based retrieval pipelines often rely on document parsing, chunking, layout detection, and optical character recognition (OCR), which can be computationally expensive, introduce errors, or discard visual information. Image-based visual document retrieval (VDR) approaches encode pages directly from document images, preserving layout and graphical information. These approaches represent each page with either a single-vector embedding or multiple visual-token embeddings for late interaction \[13\].

Multi-stage retrieval pipelines have been effective in balancing scalability to large corpora and retrieval accuracy. First, an embedding model \[57, 36, 27\] maps textual queries and document page images into a shared representation space for efficient candidate retrieval. A multimodal reranker then jointly processes the query and candidate pages to refine their ordering based on textual content, spatial layout, and visual elements. In retrieval-augmented generation (RAG) pipelines, this refinement helps select relevant context for downstream generation.

Recent multimodal rerankers leverage vision-language models (VLMs) with different ranking strategies and relevance-scoring mechanisms to assess the relevance of visual content to a query. Pointwise methods \[37, 29, 60\] evaluate each query–candidate pair independently. Relevance scores may be produced by dedicated scoring heads applied to model representations \[37, 29\], or derived from output-token logits or probabilities, such as those associated with “Yes” and “No” \[60, 1\]. Listwise methods instead process multiple candidates together to determine their relative ordering. Among them, ZipRerank \[77\] ranks candidates by sorting their identifier-token logits at the first output position in descending order, whereas MM-R5 \[75\] generates relevance reasoning followed by an ordered list of candidate page identifiers.

Within this landscape, we introduce the ***Nemotron 3.5 Retriever*** \[48\] family of production-ready multimodal retrieval models for high-accuracy enterprise RAG and agentic retrieval pipelines. The family includes *Nemotron-3.5* Embed and Rerank models in multiple sizes and variants for candidate retrieval and pointwise reranking, respectively. To deliver state-of-the-art 1B multimodal embedding and reranking models, we used knowledge distillation. The Nemotron-3.5-Embed-1B model shares the same language model as the Nemotron-3-Embed-1B model. Then the vision encoder and multimodal projector were distilled from the Nemotron-3.5-Embed-8B teacher model. The Nemotron-3.5-Rerank-1B model was distilled from the Nemotron-3.5-Rerank-8B teacher model (see details in the section 4).

# 3 Model Families

Our models are derived from the Ministral 3 family of dense vision language models \[34\], which combine a decoder-only language transformer with a 410M-parameter, Pixtral-based vision encoder \[3\] and a multimodal projector. We use the instruction-tuned checkpoints, which outperformed the corresponding base checkpoints in our preliminary experiments.

To adapt the language backbone for retrieval, we replace causal attention with bi-directional self-attention in every transformer layer. Each token can therefore attend to all other tokens in the input, allowing representations to incorporate context from the entire sequence. The resulting models operate as bi-directional encoders rather than autoregressive generators. During model training we didn’t utilize LoRA \[24\], relying on the full fine-tuning. All released models support input sequences of up to 32,768 tokens, including visual tokens where applicable. Table 1 summarizes the models described in this section.

## 3.1 Nemotron 3 Embed: Text Embedding Models

The Nemotron 3 Embed family comprises Nemotron-3-Embed-1B and Nemotron-3-Embed-8B. Both retain only the language component of Ministral 3, removing the vision encoder and multimodal projector. Nemotron-3-Embed-8B is initialized from Ministral-3-8B-Instruct-2512. Nemotron-3-Embed-1B is derived from Ministral-3-3B-Instruct-2512 through two rounds of pruning and distillation.

The models use a bi-encoder architecture: queries and documents are encoded independently using the same model. Given final-layer token representations we compute an embedding by taking global average pooling followed by $\ell_2$ normalization. The default output dimensionality is 2,048 for the 1B model and 4,096 for the 8B model. Smaller dimensionality can be obtained by slicing: retaining a leading subset of embedding dimensions and normalizing the resulting vector again.

Queries and documents use the following input templates:

listing only, listing options= basicstyle=, columns=fullflexible, breaklines=true, aboveskip=0pt, belowskip=0pt , colback=nvidiagreen!8, colframe=nvidiagreen!40, boxrule=0.4pt, arc=0pt, left=8pt, right=8pt, top=2pt, bottom=2pt, before skip=4pt, after skip=4pt query: query_text

listing only, listing options= basicstyle=, columns=fullflexible, breaklines=true, aboveskip=0pt, belowskip=0pt , colback=nvidiagreen!8, colframe=nvidiagreen!40, boxrule=0.4pt, arc=0pt, left=8pt, right=8pt, top=2pt, bottom=2pt, before skip=4pt, after skip=4pt passage: document_text

## 3.2 Nemotron 3.5 Embed: Multimodal Embedding Models

The Nemotron 3.5 Embed family comprises Nemotron-3.5-Embed-1B and Nemotron-3.5-Embed-8B. These models extend the corresponding Nemotron 3 Embed text encoders with a Pixtral-based vision encoder and a multimodal projector. The language component is initialized from the corresponding Nemotron 3 Embed model and remains frozen throughout multimodal training. Only the vision encoder and multimodal projector are updated.

Both 8B and 1B models accept text queries and documents containing text, an image, or a combination of image and text. Freezing the language component allowed us to keep the quality of the embedding models on text-only tasks, avoiding catastrophic forgetting. It also preserves the compatibility of text model’s embeddings with visual embeddings, so that indexed text document embeddings from Nemotron 3 Embed can be reused when upgrading to Nemotron 3.5 Embed models of the same size.

Text inputs retain the `query: ` and `passage: ` prefixes. For visual documents, the model processor inserts the image content before the optional document text:

listing only, listing options= basicstyle=, columns=fullflexible, breaklines=true, aboveskip=0pt, belowskip=0pt , colback=nvidiagreen!8, colframe=nvidiagreen!40, boxrule=0.4pt, arc=0pt, left=8pt, right=8pt, top=2pt, bottom=2pt, before skip=4pt, after skip=4pt query: query_text

listing only, listing options= basicstyle=, columns=fullflexible, breaklines=true, aboveskip=0pt, belowskip=0pt , colback=nvidiagreen!8, colframe=nvidiagreen!40, boxrule=0.4pt, arc=0pt, left=8pt, right=8pt, top=2pt, bottom=2pt, before skip=4pt, after skip=4pt passage: \[IMG\] optional_document_text

Here, `[IMG]` denotes an image placeholder that the processor expands into visual tokens. Image-only documents omit the text, whereas text-only documents omit the image placeholder.

## 3.3 Nemotron 3.5 Rerank: Multimodal Reranking

The Nemotron 3.5 Rerank family comprises Nemotron-3.5-Rerank-1B and Nemotron-3.5-Rerank-8B. The 8B model is initialized from Ministral-3-8B-Instruct-2512, while the 1B model is initialized from Nemotron-3.5-Embed-1B. As the embedding models do not provide the reranking scoring layer, it is initialized randomly.

Unlike the embedding models, the reranker uses cross-encoder architecture to encode jointly each query-document pair. The query is textual, while the document may contain text, an image, or a combination of both. Bidirectional attention enables interactions between query tokens and document representations throughout the language backbone. Both models use a pointwise reranker architecture where each candidate document is scored independently. In the retrieval pipeline, scored candidates are reranked in descending order of their relevance scores.

Each model applies global average pooling to the final-layer representations of the joint input. A learned scoring linear head maps the pooled representation (2,048-dimensional for the 1B model and 4,096-dimensional for the 8B model) to a scalar relevance logit. The output is not a normalized probability, but rather a monotonically increasing score that can be used for ranking.

For text-only documents, the input template is:

listing only, listing options= basicstyle=, columns=fullflexible, breaklines=true , colback=nvidiagreen!8, colframe=nvidiagreen!40, boxrule=0.4pt, arc=0pt, left=8pt, right=8pt, top=1pt, bottom=1pt query: query_text passage: document_text

For image or combined image-text documents, the image placeholder precedes the query-document text:

listing only, listing options= basicstyle=, columns=fullflexible, breaklines=true , colback=nvidiagreen!8, colframe=nvidiagreen!40, boxrule=0.4pt, arc=0pt, left=8pt, right=8pt, top=1pt, bottom=1pt \[IMG\] query: query_text passage: optional_document_text

The checkpoint processor expands the image placeholder into visual tokens before the joint sequence is encoded.

| Model | Params | Vision | Output dimension | Max input tokens |
|:------|:------:|:------:|:----------------:|:----------------:|
| Nemotron-3-Embed-1B | 1.14B | No | 2,048 | 32,768 |
| Nemotron-3-Embed-8B | 7.95B | No | 4,096 | 32,768 |
| Nemotron-3.5-Embed-1B | 1.55B | Yes | 2,048 | 32,768 |
| Nemotron-3.5-Embed-8B | 8.38B | Yes | 4,096 | 32,768 |
| Nemotron-3.5-Rerank-1B | 1.55B | Yes | 1 | 32,768 |
| Nemotron-3.5-Rerank-8B | 8.38B | Yes | 1 | 32,768 |

Table 1: Overview of the model families. Parameter counts are rounded totals, including the vision encoder, multimodal projector, and scoring head where present. All models use bidirectional attention. Embedding models use a bi-encoder architecture and produce $\ell_2$-normalized vectors; the listed dimensions are their default full output dimensions. Rerankers use a cross-encoder architecture and map the mean-pooled representation through a learned linear head to a single relevance logit.

# 4 Training Methodology

Figure 2 summarizes the development of the embedding and reranking families. We first establish text retrieval capabilities and construct compact models through pruning and distillation. We then extend the text embedding models to visual documents while freezing their language backbones, and develop multimodal rerankers with teacher supervision for the 1B model.

![](images/1aa0bfb58af26354e8e4df8d463dd59516403bd32637c184384ac409a8765df1.webp)

Figure 2: Overview of the model development and training paths. Nemotron 3 Embed provides the text embedding foundation for multimodal extension, with its 1B variant constructed through iterative pruning and distillation. Nemotron 3.5 Embed retains the corresponding frozen language backbones while acquiring visual retrieval capabilities. The 1B multimodal embedding and reranking models receive distillation supervision from their respective 8B teachers. Solid green arrows denote training or pruning, dashed green arrows denote initialization, and dashed gray arrows denote distillation. Snowflakes identify frozen language backbones.

## 4.1 Nemotron 3 Embed

We establish the text retrieval foundation of this family by training Nemotron-3-Embed-8B via contrastive learning. This model subsequently serves as the teacher for the pruning and distillation procedure used to construct Nemotron-3-Embed-1B.

### 4.1.1 8B Teacher Training

We initialize the language backbone from Ministral-3-8B-Instruct-2512 and adapt it into a bi-directional retrieval encoder, as described in Section 3. Queries and documents share the same encoder, and all model parameters are updated during training.

Following the contrastive training framework used for llama-embed-nemotron-8b \[35\], we train the encoder to assign higher similarity to a query’s relevant document than to negative documents. Let $E_\theta$ denote the normalized embedding function and define $$\begin{equation}
    s_\theta(q,d)
    = E_\theta(q)^\top E_\theta(d).
\end{equation}$$ Because the embeddings are normalized, this dot product is the cosine similarity. For a batch of $B$ queries, each associated with a positive document $d_i^+$ and a candidate set $\mathcal{C}_i$, we minimize the InfoNCE loss \[25\]: $$\begin{equation}
    \mathcal{L}_{\mathrm{embed}}
    =
    -\frac{1}{B}
    \sum_{i=1}^{B}
    \log
    \frac{
        \exp\!\left(s_\theta(q_i,d_i^+)/\tau\right)
    }{
        \sum_{d\in\mathcal{C}_i}
        \exp\!\left(s_\theta(q_i,d)/\tau\right)
    },
\end{equation}$$ where $\tau$ is the temperature. The candidate set contains the positive document and sampled negatives. The selected negatives are different for the two training stages, as described below.

#### Stage 1: Retrieval pretraining.

The first stage adapts the instruction-tuned language backbone to bi-directional encoding and retrieval. We train on a broad multilingual mixture of query-document pairs derived from web, document, and code collections, including synthetically generated retrieval examples. Further details about the data sources and construction procedures are provided in Section 5.

For each query, we use one positive document, two sampled hard negatives, and in-batch negatives drawn from the documents associated with other queries in the batch. Together, these documents form the candidate set $\mathcal{C}_i$ in Equation 2. The hard-negative mining procedure is described in Section 5.4.

#### Stage 2: Retrieval fine-tuning.

We continue training on a multilingual mixture of retrieval datasets and synthetic examples. In this stage, we use one positive and four hard negative documents per query. The smaller learning rate and larger number of hard-negatives allowed further adaptation to the fine-tuning mixture. Representative pretraining and fine-tuning settings for Nemotron-3-Embed-8B are provided in Table 8 in Appendix A.1.

### 4.1.2 1B Pruning and Distillation

Nemotron-3-Embed-1B was developed through iterative pruning and distillation. We first applied our bi-directional adaptation recipe to the Ministral-3-3B-Instruct-2512 backbone to establish a 3B retriever. Using NVIDIA ModelOpt’s mcore_minitron Neural Architecture Search (NAS) engine \[56\], we prune this model to a 2B intermediate architecture and restore retrieval quality through distillation from an 8B teacher checkpoint. We then repeat the pruning and distillation procedure to obtain the final 1B model. Both distillation rounds use the same teacher and a combination of cosine distance and mean squared error (MSE) losses over a multilingual, in-domain retrieval data mixture.

#### Retrieval-aware NAS-based structured-pruning.

Conventional NAS-based structured-pruning pipelines developed for causal language models are not directly suited to bidirectional retrieval encoders. Causal calibration restricts the context available to each token, while language-modeling objectives do not measure preservation of the embedding geometry used for retrieval. To address these limitations, we develop a retrieval-aware NAS approach that collects calibration statistics under bidirectional self-attention and scores candidate architectures by their preservation of the parent model’s pairwise similarity ordering.

We use separate data streams for estimating structural importance and scoring NAS candidates. The importance-calibration stream contains broad, in-distribution text and is used to collect activation statistics. The scoring-calibration stream contains examples representative of the downstream retrieval domain. NAS candidates are scored using the Spearman rank correlation between their pairwise cosine similarities and those of the parent model.

Specifically, for $n$ calibration texts, let $e_i^{(p)}$ and $e_i^{(c)}$ denote the parent and candidate embeddings of text $i$. We first form vectors containing the $m=n(n-1)/2$ unique pairwise cosine similarities:

$$\begin{equation}
    \mathbf{s}^{(M)}
    =
    \left[
        \frac{
            {\mathbf{e}_i^{(M)}}^\top \mathbf{e}_j^{(M)}
        }{
            \lVert \mathbf{e}_i^{(M)} \rVert_2
            \lVert \mathbf{e}_j^{(M)} \rVert_2
        }
    \right]_{i<j},
    \qquad M \in \{p,c\}.
\end{equation}$$ The candidate score is $$\begin{equation}
    \rho_{\mathrm{rank}}
    =
    \operatorname{Spearman}
    \left(\mathbf{s}^{(p)}, \mathbf{s}^{(c)}\right),
\end{equation}$$ with average ranks assigned to ties. Higher scores indicate better preservation of the parent’s pairwise similarity ordering. Because this comparison operates on similarities rather than embedding coordinates, it supports candidates with different embedding dimensions without truncation or projection.

Then in the first round of pruning, under the target parameter budget, NAS selected a width-pruned architecture that reduced the hidden size from 3072 to 2048 and the feed-forward-network (FFN) intermediate size from 9216 to 7168 while retaining all 26 transformer layers and 32 attention heads. We then distilled this 2B intermediate model before proceeding to the second pruning round. In the next round, NAS searched over hidden size, FFN dimension, layer count, and attention-head count under a parameter budget, with `embedding_rank` selecting the final candidate. The selected architecture retained a hidden size of 2048 and 24 attention heads, reduced the FFN dimension from 7168 to 6144 and the number of layers from 26 to 16, and used 8 key–value heads with a head dimension of 128, resulting in a 1.14B-parameter model. We again applied distillation to recover retrieval quality after pruning.

For both distillation rounds, we use a frozen Nemotron-3-Embed-8B teacher and combine cosine alignment with mean squared error (MSE) to align student and teacher representations. Let $\mathbf{q}_i^S,\mathbf{d}_i^S$ and $\mathbf{q}_i^T,\mathbf{d}_i^T$ denote the pooled query and document embeddings produced by the student and teacher for training example $i$. A learned projection $\psi$ maps student embeddings into the teacher space, accommodating differences in embedding dimension. For a batch of $B$ examples and teacher embedding dimension $D_T$. The alignment losses are defined as follows: $$\begin{equation}
    \mathcal{L}_{\mathrm{cos}}
    = \frac{1}{B}
      \sum_{i=1}^{B}
      \sum_{\mathbf{z}\in\{\mathbf{q},\mathbf{d}\}}
      \left[
      1-
      \frac{\psi(\mathbf{z}_i^S)^\top\mathbf{z}_i^T}
      {\lVert\psi(\mathbf{z}_i^S)\rVert_2\lVert\mathbf{z}_i^T\rVert_2}
      \right],
\end{equation}$$ $$\begin{equation}
    \mathcal{L}_{\mathrm{MSE}}
    = \frac{1}{BD_T}
     \sum_{i=1}^{B}
      \sum_{\mathbf{z}\in\{\mathbf{q},\mathbf{d}\}}
      \left\lVert\psi(\mathbf{z}_i^S)-\mathbf{z}_i^T\right\rVert_2^2,
\end{equation}$$ where the cosine term aligns embedding direction, while MSE penalizes coordinate-wise differences between projected student and teacher representations, constraining both direction and magnitude. We combine the losses as:

$$\begin{equation}
    \mathcal{L}
    = \lambda_{\mathrm{cos}}\mathcal{L}_{\mathrm{cos}}
    + \lambda_{\mathrm{MSE}}\mathcal{L}_{\mathrm{MSE}}
\end{equation}$$ where $\lambda_{\mathrm{cos}}=\lambda_{\mathrm{MSE}}=1$.

## 4.2 Nemotron 3.5 Embed

We extend the Nemotron 3 Embed models with visual document retrieval capabilities while preserving their text representations. The language component is initialized from the corresponding text embedding checkpoint and remains frozen throughout multimodal training. The visual components originate from the Ministral 3 family: a 410M-parameter, Pixtral-based vision encoder \[3\] and a multimodal projector, as described in Section 3. Training adapts the visual components to the existing text embedding space. Consequently, Nemotron 3 Embed and Nemotron 3.5 Embed models of the same size can share a retrieval index, allowing previously computed text document embeddings to be reused.

We train Nemotron-3.5-Embed-8B using the contrastive objective in Equation 2. Queries remain textual, while positive and negative documents are represented by page images or combined image-text inputs. Gradients propagate through the frozen bi-directional language encoder to update the trainable visual components. Further details about the visual document data and hard-negative construction are provided in Section 5.

We explore both projector-only training, which keeps the vision encoder frozen, and joint training of the vision encoder and multimodal projector. Some runs begin with projector-only alignment and subsequently update both visual components. Variations in data mixtures, hyperparameters, and visual-component freezing produce complementary checkpoints for subsequent model merging. Table 8 reports representative fine-tuning settings for Nemotron-3.5-Embed-8B.

For Nemotron-3.5-Embed-1B, we initialize the language component from Nemotron-3-Embed-1B and further distill visual retrieval capabilities from the Nemotron-3.5-Embed-8B teacher model using techniques similar to those described in Section 4.1.2. The student language component remains frozen during distillation, preserving compatibility with the corresponding text embedding model.

## 4.3 Nemotron 3.5 Rerank

We train the Nemotron 3.5 Rerank family to jointly encode textual queries and candidate documents containing text, images, or both. The 8B model establishes multimodal ranking capabilities and subsequently provides supervision for distilling the 1B reranker.

### 4.3.1 8B Teacher Training

We initialize Nemotron-3.5-Rerank-8B from Ministral-3-8B-Instruct-2512 and adapt it into a bidirectional cross-encoder with a scalar relevance-scoring head, as described in Section 3. Each query-document pair is encoded independently, while the training objective compares the scores of positive and negative documents associated with the same query.

For a query $q_i$, let $\mathcal{C}_i$ contain a labeled positive document $d_i^+$ and sampled hard negatives. The cross-encoder produces a scalar relevance score $f_\theta(q_i,d)$ for each candidate. We optimize supervised listwise cross-entropy: $$\begin{equation}
    \mathcal{L}_{\mathrm{ce}}
    =
    -\frac{1}{B}
    \sum_{i=1}^{B}
    \log
    \frac{
        \exp\!\left(f_\theta(q_i,d_i^+)/\tau_r\right)
    }{
        \sum_{d\in\mathcal{C}_i}
        \exp\!\left(f_\theta(q_i,d)/\tau_r\right)
    },
\end{equation}$$ where $B$ is the number of query groups and $\tau_r$ controls the temperature of the candidate-score distribution.

### 4.3.2 1B Distillation

To develop a strong and efficient 1B reranker, we follow the knowledge distillation paradigm to transfer ranking capabilities from our state-of-the-art Nemotron-3.5-Rerank-8B teacher. We train the 1B cross-encoder using a weighted sum of KL divergence and supervised listwise cross-entropy losses. For each query, the student and frozen teacher score the same candidate passages: the KL term aligns the student’s probability distribution over candidates with the teacher’s soft target distribution, while the cross-entropy term encourages the student to rank the labeled positive above the negatives.

For a query $q$ and a list of candidate documents $\mathcal{D}_q=\{d_1,d_2,\ldots,d_k\}$, let $\mathbf{s}=[f_S(q,d_j)]_{j=1}^{k}$ and $\mathbf{t}=[f_T(q,d_j)]_{j=1}^{k}$ denote the relevance scores computed from the student and teacher rerankers, respectively. We train the student to match the frozen teacher’s distribution over candidates by minimizing $$\begin{equation}
    \mathcal{L}_{\mathrm{KL}}
    = {\mathrm{KL}}\!\left(
        \operatorname{softmax}\!\left(\frac{\alpha\mathbf{t}}{\tau}\right)
        \,\middle\|\,
        \operatorname{softmax}\!\left(\frac{\mathbf{s}}{\tau}\right)
      \right),
\end{equation}$$ where $\tau$ is the distillation temperature and $\alpha$ scales the teacher scores.

The overall training loss is defined as $$\begin{equation}
    \mathcal{L}
    = c\,\lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}}
    + \lambda_{\mathrm{ce}}\mathcal{L}_{\mathrm{ce}},
\end{equation}$$ where $\lambda_{\mathrm{KL}}$ and $\lambda_{\mathrm{ce}}$ are loss weights and the factor $c$ compensates for the effect of the distillation temperature on the KL gradient scale. Our final recipe used $\lambda_{\mathrm{KL}}=0.8$ and $\lambda_{\mathrm{ce}}=0.2$ weights, and ${\mathrm{alpha}}=0.2$ based on the results of our experiments.

### 4.3.3 Multi-stage Training

The Nemotron-3.5-Rerank 1B and 8B models are trained in two-stages.

#### Stage 1: Text modality training.

We first train the language backbone and scoring head on multilingual text retrieval mixtures while keeping the vision encoder and multimodal projector frozen. Training examples contain a query, a relevant document, and sampled hard negatives.

#### Stage 2: Multimodal adaptation.

We extend the text-trained rerankers to visual documents using page images and, where available, associated OCR-extracted text. The ranking objective remains unchanged, with a multimodal training configuration consisting of one positive document and sampled hard negatives per query. Details about the data and negative construction are provided in Section 5.

Representative pretraining and fine-tuning settings for Nemotron-3.5-Rerank-8B are provided in Table 8.

## 4.4 Checkpoint Selection and Model Merging

We evaluate candidate checkpoints and their merged combinations across text-only, image-only, and combined image-text settings, seeking complementary improvements across domains and modalities. To obtain diverse components, we vary data mixtures and training hyperparameters. We also vary which components are frozen during training, including projector-only adaptation and joint visual component training. Distilled models additionally benefit from variations in teacher checkpoints.

We combine compatible checkpoints in parameter space, following the general approach of consolidating multiple fine-tuned models into a single model \[43\]. Specifically, we use the tensor-wise weighted Karcher spherical mean \[30\]. For each parameter tensor, we compute the spherical mean of the normalized component directions and rescale it by the weighted arithmetic mean of their original norms. The mean direction is refined iteratively using spherical logarithmic and exponential maps, with at most 10 iterations and a tangent-update tolerance of $10^{-5}$. Merging is performed in FP32 before restoring the checkpoint BF16 precision.

The resulting checkpoint retains the architecture and parameter count of an individual component, requiring no additional model evaluations at inference.

# 5 Datasets

Our training data combines existing datasets with synthetically generated examples across two modalities: text and visual documents. The text data provides supervision for multilingual retrieval, including general-purpose search, domain-specific question answering, and code retrieval. The visual document data extends this coverage to document pages containing text, tables, charts, and other graphical content. We describe the sources for each modality below, followed by the synthetic data generation procedures. We use only the training splits where predefined splits are available. All data sources are reviewed for applicable access and licensing requirements.

## 5.1 Text Data

The text corpus contains 51.13M training examples drawn from public datasets, web and document collections, and synthetic data. The mixtures used for the embedding models, compact-model distillation, and reranker training draw on these sources, with their composition depending on the training stage.

Existing sources cover a range of languages, domains, and retrieval tasks. General question-answering and retrieval datasets include Natural Questions \[53\], SQuAD \[64\], HotpotQA \[23\], and Stack Exchange \[65\], while MIRACL \[39\], MLQA \[41\], and MLDR \[5\] provide multilingual, cross-lingual, and long-document supervision. Domain-specific sources include financial question answering, such as FinQA \[20\] and TAT-QA \[68\], and biomedical question answering, such as PubMedQA \[58\] and MedQuAD \[38\]. Code-related data includes CoIR collections \[11\] and SWE-bench \[66\]. The text embedding training data also draws on collections such as Wikipedia \[72\], CCNews \[8\], and S2ORC \[62\].

We supplement these sources with synthetic query–document pairs to expand the available retrieval supervision. These examples include queries generated from existing documents as well as fully generated text pairs, as described in Section 5.3.

## 5.2 Visual Document Data

The visual document corpus contains 6.15M training examples with document images, either alone or accompanied by text. It supports retrieval over information conveyed through page content and layout, including tables, charts, infographics, and diagrams. Existing sources include ArxivQA \[4\], ColPali-PDF \[13\], InfoVQA \[26\], TAT-DQA \[67\], Docmatix \[15\], docmatix-ir \[16\], and wiki-ss-nq \[73\]. Together, these datasets provide examples from scientific documents, financial reports, infographics, and other document collections. We combine them with synthetic retrieval examples derived from additional document sources, broadening the range of content available for multimodal training.

Each example associates a text query with a relevant document page. The document can be represented by its image or by combined image and text inputs. These sources support the development of both the multimodal embedding models and the reranker; their use in each training procedure is described in the corresponding model sections.

## 5.3 Synthetic Data Generation

We use synthetic data generation (SDG) to supplement existing supervision for both text and visual document retrieval. Our data construction follows two approaches: generating queries from existing source material and generating complete text question–answer pairs.

For document-grounded generation, a language or vision-language model receives source content and produces queries associated with that content. Text sources provide passages or longer documents, while visual sources provide document pages containing textual and graphical information. Seed collections include FinePdfs \[19\], CentralActs \[9\], MultiHiertt \[46\], Digital Corpora \[14\], BRIGHT \[7\] and multilingual visual document collections \[69\]. This approach adds retrieval supervision to documents that do not already have associated queries.

![](images/4738bb771252613ee254d09adc8832c50d0e83402f2cbd6229a14c67782125c7.webp)

Figure 3: Training data composition by modality and source.

We also generate complete question–answer pairs through model prompting, providing additional text pairs beyond those derived from fixed source documents.

Generation uses models from the Nemotron, Qwen, Gemma, gpt-oss, and Pixtral families, selected according to the source modality and generation task. The resulting synthetic examples are incorporated into the text and visual document mixtures used throughout model development.

## 5.4 Hard Negative Mining

Contrastive learning trains retrieval models to assign higher scores to relevant documents than to negatives for the same query \[25\]. The choice of negatives is important: documents that are easily distinguished from the positive provide limited training signal, whereas hard negatives require the model to make finer-grained relevance distinctions.

Hard-negative mining identifies such examples by retrieving high-scoring documents that are not labeled as relevant to the query \[74\]. However, relevance annotations may be incomplete, so these candidates can also include false negatives. Effective mining therefore requires selecting challenging examples while limiting the inclusion of unlabeled relevant documents.

We use the positive-aware hard negative mining method *TopK-MarginPos* \[55\] to select challenging negatives while reducing the risk of including false negatives. It consists of using a dense embedding model to retrieve from the corpus the top-k most similar documents to the query. The embedding model can be a pre-trained existing model or a preliminary checkpoint from the model being trained, in an iterative approach. We then filter candidates according to their similarity to the query relative to that of the labeled positive document. Specifically, a candidate document $d^{-}$ is eligible as a negative only if $$\begin{equation}
    s(q,d^{-}) < 0.95\,s(q,d^{+}),
\end{equation}$$ where $s$ denotes cosine similarity and $d^{+}$ is the labeled positive document. This threshold excludes candidates whose similarity approaches or exceeds that of the positive document.

For selected datasets, we additionally use a reranker to refine the mined negatives. The embedding model retrieves the top-20 candidates per query, and candidates that pass the positive-aware filter are reranked. We select the highest-scoring remaining candidates as hard negatives for training.

# 6 Evaluation

We evaluate the model family on multilingual text retrieval, visual document retrieval, reranking, and agentic retrieval. Unless otherwise specified, retrieval quality is measured by nDCG@10 and reported on a 0–100 scale.

## 6.1 Text benchmarks

Nemotron-3/3.5-Embed models were evaluated on established retrieval benchmarks: RTEB(beta) \[61\], ViDoRe-V3 \[2\] (text only modality), MMTEB \[42\] and LongEmbed \[76\]. Because the corresponding Nemotron 3 and 3.5 models preserve the same text embeddings, we report their text retrieval results jointly.

The Retrieval Embedding Benchmark (RTEB) \[61\] is designed to evaluate the retrieval accuracy of embedding models for real-world applications, with an emphasis on enterprise use cases. The RTEB(beta) leaderboard evaluates models across 30 tasks: 17 public and 13 private. Models are ranked using the Borda count method \[45\], which awards points based on each model’s relative performance on each task and aggregates these points across tasks. Our comparison reports mean nDCG@10 separately over the 17 public and 13 private tasks.

Table 2 shows that Nemotron Embed 8B achieves average nDCG@10 scores of 74.57 and 86.13, respectively, with the highest private-task average among the listed models. The compact 1B model achieves 68.60 on public tasks and 81.50 on private tasks; its private-task average exceeds those of the Qwen3 models evaluated, including the 8B variant. See Table 9 in the Appendix for per-task results.

<table>
<thead>
<tr>
<th style="text-align: left;">Model</th>
<th style="text-align: right;"># Params</th>
<th style="text-align: right;">Avg. Public</th>
<th style="text-align: right;">Avg. Private</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Nemotron-3/3.5-Embed-8B</td>
<td style="text-align: right;">7.95B</td>
<td style="text-align: right;">74.57</td>
<td style="text-align: right;"><strong>86.13</strong></td>
</tr>
<tr>
<td style="text-align: left;">Nemotron-3/3.5-Embed-1B</td>
<td style="text-align: right;">1.14B</td>
<td style="text-align: right;">68.60</td>
<td style="text-align: right;">81.50</td>
</tr>
<tr>
<td style="text-align: left;">Octen-Embedding-8B</td>
<td style="text-align: right;">7.57B</td>
<td style="text-align: right;"><strong>75.36</strong></td>
<td style="text-align: right;">81.57</td>
</tr>
<tr>
<td style="text-align: left;">voyage-4-large (2048, evolved prompts)</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">74.61</td>
<td style="text-align: right;">–</td>
</tr>
<tr>
<td style="text-align: left;">voyage-4-large (2048)</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">73.15</td>
<td style="text-align: right;">84.85</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-8B</td>
<td style="text-align: right;">7.57B</td>
<td style="text-align: right;">69.37</td>
<td style="text-align: right;">78.38</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-4B</td>
<td style="text-align: right;">4.02B</td>
<td style="text-align: right;">67.07</td>
<td style="text-align: right;">77.11</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-0.6B</td>
<td style="text-align: right;">596M</td>
<td style="text-align: right;">61.04</td>
<td style="text-align: right;">71.17</td>
</tr>
<tr>
<td style="text-align: left;">EmbeddingGemma-300M</td>
<td style="text-align: right;">308M</td>
<td style="text-align: right;">60.92</td>
<td style="text-align: right;">–</td>
</tr>
</tbody>
</table>

Table 2: RTEB(beta) nDCG@10 scores averaged separately over 17 public and 13 private tasks. Results combine leaderboard scores exported on November 30, 2026, with our evaluations of open-weight models on public tasks whose scores were unavailable on the leaderboard. A dash indicates unavailable information. Bold indicates the highest average among the listed models.

Table 3 extends the comparison to multilingual retrieval, text-based document retrieval, and long-context retrieval. ViDoRe v3.1 text-only results use the Mean (Public) scores reported on the leaderboard \[71\] as of Nov 30, 2026; for models absent from the leaderboard, we evaluated them on the same public tasks. Nemotron Embed 8B achieves the highest average score among the listed models on all three benchmarks: 75.45 on MMTEB Retrieval, 60.65 on ViDoRe v3.1 text-only, and 88.53 on LongEmbed with a 32k tokens context window. The 1B model also performs strongly, exceeding the listed non-Nemotron models on ViDoRe v3.1 text-only and LongEmbed. These results indicate that its retrieval capabilities extend beyond the domains covered by RTEB.

<table>
<thead>
<tr>
<th style="text-align: left;">Model</th>
<th style="text-align: right;"># Params</th>
<th style="text-align: right;">MMTEB<br>Retrieval</th>
<th style="text-align: right;">ViDoRe v3.1<br>Text-only</th>
<th style="text-align: right;">LongEmbed</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Nemotron-3/3.5-Embed-8B</td>
<td style="text-align: right;">7.95B</td>
<td style="text-align: right;"><strong>75.45</strong></td>
<td style="text-align: right;"><strong>60.65</strong></td>
<td style="text-align: right;"><strong>88.53</strong></td>
</tr>
<tr>
<td style="text-align: left;">Nemotron-3/3.5-Embed-1B</td>
<td style="text-align: right;">1.14B</td>
<td style="text-align: right;">71.04</td>
<td style="text-align: right;">57.80</td>
<td style="text-align: right;">85.04</td>
</tr>
<tr>
<td style="text-align: left;">Octen-Embedding-8B</td>
<td style="text-align: right;">7.57B</td>
<td style="text-align: right;">71.61</td>
<td style="text-align: right;">52.98</td>
<td style="text-align: right;">78.00</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-8B</td>
<td style="text-align: right;">7.57B</td>
<td style="text-align: right;">70.88</td>
<td style="text-align: right;">54.17</td>
<td style="text-align: right;">80.12</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-4B</td>
<td style="text-align: right;">4.02B</td>
<td style="text-align: right;">69.60</td>
<td style="text-align: right;">51.37</td>
<td style="text-align: right;">80.93</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-0.6B</td>
<td style="text-align: right;">596M</td>
<td style="text-align: right;">64.65</td>
<td style="text-align: right;">44.39</td>
<td style="text-align: right;">74.05</td>
</tr>
<tr>
<td style="text-align: left;">EmbeddingGemma-300M</td>
<td style="text-align: right;">308M</td>
<td style="text-align: right;">62.49</td>
<td style="text-align: right;">47.83</td>
<td style="text-align: right;">75.92</td>
</tr>
</tbody>
</table>

Table 3: Average nDCG@10 scores of open models on MMTEB Retrieval, ViDoRe v3.1 (public) text-only, and LongEmbed with a 32k context window. Bold indicates the highest reported score among the listed models.

## 6.2 Text + Image benchmarks

ViDoRe v3.1[^1] is a visual document retrieval benchmark that includes enterprise documents spanning finance, industrial, computer science, pharmaceutical, and other professional domains. ViDoRe v3.1 is an extension of the ViDoRe v3 benchmark\[2\], that allows models to leverage not only the page image but also its text (obtained from OCR). It addresses a key challenge in production RAG systems: retrieving accurate information from complex, visually rich documents. The benchmark includes 10 challenging, real-world datasets across diverse industrial domains, with 8 publicly released and 2 kept private. It contains 26,000 pages in English and French and 3,099 queries translated into 6 languages.

As presented in Table 4, we can see that our Nemotron 3.5 Embed 8B and 1B models are the leading single-vector models. In particular, Nemotron 3.5 Embed 1B reaches higher accuracy than much larger models like *Qwen3-VL-Embedding-8B*.

<table>
<thead>
<tr>
<th style="text-align: left;">Model</th>
<th style="text-align: right;">Avg.<br>Public</th>
<th style="text-align: right;">Comp.<br>Science</th>
<th style="text-align: right;">Energy</th>
<th style="text-align: right;">Finance<br>(en)</th>
<th style="text-align: right;">Finance<br>(fr)</th>
<th style="text-align: right;">HR</th>
<th style="text-align: right;">Industr.</th>
<th style="text-align: right;">Pharma.</th>
<th style="text-align: right;">Physics</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Nemotron-3.5-Embed-8B</td>
<td style="text-align: right;"><strong>61.47</strong></td>
<td style="text-align: right;">77.64</td>
<td style="text-align: right;">68.43</td>
<td style="text-align: right;">63.95</td>
<td style="text-align: right;">47.60</td>
<td style="text-align: right;">63.39</td>
<td style="text-align: right;">51.69</td>
<td style="text-align: right;">68.01</td>
<td style="text-align: right;">51.05</td>
</tr>
<tr>
<td style="text-align: left;">Nemotron-3.5-Embed-1B</td>
<td style="text-align: right;">58.82</td>
<td style="text-align: right;">75.52</td>
<td style="text-align: right;">65.74</td>
<td style="text-align: right;">62.34</td>
<td style="text-align: right;">44.60</td>
<td style="text-align: right;">61.30</td>
<td style="text-align: right;">48.97</td>
<td style="text-align: right;">64.29</td>
<td style="text-align: right;">47.79</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-VL-Embedding-8B</td>
<td style="text-align: right;">57.03</td>
<td style="text-align: right;">75.04</td>
<td style="text-align: right;">61.80</td>
<td style="text-align: right;">60.85</td>
<td style="text-align: right;">41.57</td>
<td style="text-align: right;">58.19</td>
<td style="text-align: right;">46.17</td>
<td style="text-align: right;">63.65</td>
<td style="text-align: right;">48.95</td>
</tr>
<tr>
<td style="text-align: left;">llama-nemotron-embed-vl-1b-v2</td>
<td style="text-align: right;">52.03</td>
<td style="text-align: right;">70.57</td>
<td style="text-align: right;">58.19</td>
<td style="text-align: right;">55.89</td>
<td style="text-align: right;">35.95</td>
<td style="text-align: right;">53.01</td>
<td style="text-align: right;">38.16</td>
<td style="text-align: right;">59.95</td>
<td style="text-align: right;">44.49</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-VL-Embedding-2B</td>
<td style="text-align: right;">51.98</td>
<td style="text-align: right;">72.08</td>
<td style="text-align: right;">57.41</td>
<td style="text-align: right;">54.92</td>
<td style="text-align: right;">32.40</td>
<td style="text-align: right;">51.54</td>
<td style="text-align: right;">42.08</td>
<td style="text-align: right;">59.12</td>
<td style="text-align: right;">46.26</td>
</tr>
<tr>
<td style="text-align: left;">nomic-embed-multimodal-7b</td>
<td style="text-align: right;">50.97</td>
<td style="text-align: right;">69.13</td>
<td style="text-align: right;">57.79</td>
<td style="text-align: right;">50.74</td>
<td style="text-align: right;">36.89</td>
<td style="text-align: right;">49.16</td>
<td style="text-align: right;">39.32</td>
<td style="text-align: right;">59.12</td>
<td style="text-align: right;">45.62</td>
</tr>
<tr>
<td style="text-align: left;">nomic-embed-multimodal-3b</td>
<td style="text-align: right;">49.10</td>
<td style="text-align: right;">67.40</td>
<td style="text-align: right;">55.80</td>
<td style="text-align: right;">48.86</td>
<td style="text-align: right;">33.56</td>
<td style="text-align: right;">47.92</td>
<td style="text-align: right;">37.64</td>
<td style="text-align: right;">56.82</td>
<td style="text-align: right;">44.82</td>
</tr>
<tr>
<td style="text-align: left;">jina-embeddings-v5-omni-nano</td>
<td style="text-align: right;">45.69</td>
<td style="text-align: right;">65.64</td>
<td style="text-align: right;">50.16</td>
<td style="text-align: right;">47.60</td>
<td style="text-align: right;">25.45</td>
<td style="text-align: right;">45.94</td>
<td style="text-align: right;">35.60</td>
<td style="text-align: right;">56.93</td>
<td style="text-align: right;">38.23</td>
</tr>
</tbody>
</table>

Table 4: ViDoRe v3.1 leaderboard - Visual document retrieval performance on ViDoRe v3.1 public datasets, measured by nDCG@10. Models are ordered by their public-dataset average; bold indicates the highest average among the listed models. We report in this table the multimodal models (excluding text-only models) submitted to the leaderboard that output a single vector for each query or page. Late-interaction models are excluded from this table, as it is well known that their deployment is challenging in a production environment, although their accuracy is higher than that of embedding models that output a single vector \[47\].

We also evaluate retrieval accuracy of multimodal embedding models on multilingual visual document retrieval benchmarks: MIRACL-Vision\[40\], Korean ViDoRe (KoViDoRe)\[31\] and Chinese ViDoRe (private). MIRACL-Vision corpus comprises screenshots of Wikipedia pages in 18 different languages, while the Korean and Chinese ViDoRe corpuses are composed of documents from those languages. As shown in Table 5, we can see that Nemotron 3.5 Embed 8B and 1B are also state-of-the-art on multilingual visual document retrieval.

<table>
<thead>
<tr>
<th style="text-align: left;">Model</th>
<th style="text-align: right;">Avg.</th>
<th style="text-align: right;">MIRACL-Vision</th>
<th style="text-align: right;">Korean<br>ViDoRe</th>
<th style="text-align: right;">Chinese<br>ViDoRe</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Nemotron-3.5-Embed-8B</td>
<td style="text-align: right;"><strong>67.78</strong></td>
<td style="text-align: right;">72.64</td>
<td style="text-align: right;">65.36</td>
<td style="text-align: right;">65.33</td>
</tr>
<tr>
<td style="text-align: left;">Nemotron-3.5-Embed-1B</td>
<td style="text-align: right;">65.19</td>
<td style="text-align: right;">68.93</td>
<td style="text-align: right;">62.59</td>
<td style="text-align: right;">64.06</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-VL-Embedding-8B</td>
<td style="text-align: right;">62.59</td>
<td style="text-align: right;">68.33</td>
<td style="text-align: right;">61.24</td>
<td style="text-align: right;">58.21</td>
</tr>
<tr>
<td style="text-align: left;">Embedding-Gemma-2</td>
<td style="text-align: right;">55.83</td>
<td style="text-align: right;">64.66</td>
<td style="text-align: right;">49.15</td>
<td style="text-align: right;">53.67</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-VL-Embedding-2B</td>
<td style="text-align: right;">55.07</td>
<td style="text-align: right;">58.42</td>
<td style="text-align: right;">55.00</td>
<td style="text-align: right;">51.80</td>
</tr>
</tbody>
</table>

Table 5: Retrieval accuracy (nDCG@10) of multimodal embedding models on multilingual document retrieval benchmarks. Available modalities are used for retrieval - Korean ViDoRe and Chinese ViDoRe provide page image and text, MIRACL-Vision provide only images. Bold indicates the highest reported average score among the listed models.

Vidore v3.1 Reranking[^2] is a benchmark for visual document reranking. In retrieval pipelines, reranking is a second-stage after a retriever returns top-k candidates from a large corpus. In this benchmark, four retrievers are used to return candidates: *BM25s* (sparse model), *BGE-M3* (text embedding model), *Qwen3-VL-Embedding-2B* and *Nemotron-3.5-Embed-8B* (multimodal embedding models). The evaluated rerankers task is to rerank the top-50 candidates of each of those models and the nDCG@10 is averaged across the four retrievers. We can see in Table 6 that Nemotron 3.5 Rerank 8B and 1B are state-of-the-art in visual/multimodal document reranking at their model size.

<table>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: right;" colspan="3">Mean nDCG@10</th>
<th style="text-align: right;" colspan="4">First-stage retriever</th>
</tr>
<tr>
<th style="text-align: left;">Reranker</th>
<th style="text-align: right;">All</th>
<th style="text-align: right;">Public</th>
<th style="text-align: right;">Private</th>
<th style="text-align: right;">BM25s</th>
<th style="text-align: right;">BGE-M3</th>
<th style="text-align: right;">Qwen3-VL<br>Embedding-2B</th>
<th style="text-align: right;">Nemotron-3.5<br>Embed-8B</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Nemotron-3.5-Rerank-8B</td>
<td style="text-align: right;"><strong>60.49</strong></td>
<td style="text-align: right;">60.30</td>
<td style="text-align: right;">61.23</td>
<td style="text-align: right;">47.34</td>
<td style="text-align: right;">60.94</td>
<td style="text-align: right;">65.90</td>
<td style="text-align: right;">67.76</td>
</tr>
<tr>
<td style="text-align: left;">Nemotron-3.5-Rerank-1B</td>
<td style="text-align: right;">58.35</td>
<td style="text-align: right;">58.18</td>
<td style="text-align: right;">59.05</td>
<td style="text-align: right;">46.05</td>
<td style="text-align: right;">59.10</td>
<td style="text-align: right;">63.40</td>
<td style="text-align: right;">64.85</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-VL-Reranker-8B</td>
<td style="text-align: right;">59.17</td>
<td style="text-align: right;">59.07</td>
<td style="text-align: right;">59.58</td>
<td style="text-align: right;">46.57</td>
<td style="text-align: right;">59.64</td>
<td style="text-align: right;">64.40</td>
<td style="text-align: right;">66.06</td>
</tr>
<tr>
<td style="text-align: left;">KaLM-Reranker-V1-Large-R2</td>
<td style="text-align: right;">56.23</td>
<td style="text-align: right;">56.20</td>
<td style="text-align: right;">56.33</td>
<td style="text-align: right;">44.64</td>
<td style="text-align: right;">57.26</td>
<td style="text-align: right;">60.95</td>
<td style="text-align: right;">62.06</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-VL-Reranker-2B</td>
<td style="text-align: right;">55.14</td>
<td style="text-align: right;">54.87</td>
<td style="text-align: right;">56.20</td>
<td style="text-align: right;">44.18</td>
<td style="text-align: right;">55.89</td>
<td style="text-align: right;">59.79</td>
<td style="text-align: right;">60.70</td>
</tr>
<tr>
<td style="text-align: left;">llama-nemotron-rerank-vl-1b-v2</td>
<td style="text-align: right;">53.72</td>
<td style="text-align: right;">53.41</td>
<td style="text-align: right;">54.97</td>
<td style="text-align: right;">43.64</td>
<td style="text-align: right;">54.58</td>
<td style="text-align: right;">58.06</td>
<td style="text-align: right;">58.61</td>
</tr>
<tr>
<td style="text-align: left;">KaLM-Reranker-V1-Small-R2</td>
<td style="text-align: right;">52.97</td>
<td style="text-align: right;">52.62</td>
<td style="text-align: right;">54.39</td>
<td style="text-align: right;">43.01</td>
<td style="text-align: right;">54.17</td>
<td style="text-align: right;">56.88</td>
<td style="text-align: right;">57.85</td>
</tr>
<tr>
<td style="text-align: left;">KaLM-Reranker-V1-Nano-R2</td>
<td style="text-align: right;">48.21</td>
<td style="text-align: right;">47.62</td>
<td style="text-align: right;">50.58</td>
<td style="text-align: right;">40.33</td>
<td style="text-align: right;">49.30</td>
<td style="text-align: right;">51.24</td>
<td style="text-align: right;">51.98</td>
</tr>
<tr>
<td style="text-align: left;">bge-reranker-v2-m3</td>
<td style="text-align: right;">46.60</td>
<td style="text-align: right;">45.74</td>
<td style="text-align: right;">50.00</td>
<td style="text-align: right;">38.32</td>
<td style="text-align: right;">47.84</td>
<td style="text-align: right;">49.75</td>
<td style="text-align: right;">50.47</td>
</tr>
<tr>
<td style="text-align: left;">Baseline (no reranking)</td>
<td style="text-align: right;">45.43</td>
<td style="text-align: right;">45.19</td>
<td style="text-align: right;">46.39</td>
<td style="text-align: right;">27.52</td>
<td style="text-align: right;">41.33</td>
<td style="text-align: right;">51.68</td>
<td style="text-align: right;">61.18</td>
</tr>
</tbody>
</table>

Table 6: Reranking performance on ViDoRe v3.1, measured by nDCG@10. Each reranker reorders the top-50 candidates returned by each first-stage retriever. Vision-capable rerankers use combined image-text inputs. Mean scores aggregate results across the four retrievers over all, public, or private tasks. Bold indicates the highest overall mean among the listed models.

In Table 7 we present an analysis of the retrieval accuracy of our Nemotron 3.5 Embed and Rerank models for the different document modalities: image, text and image+text. This analysis comprises public benchmarks - Vidore v3.1, KoViDore and DC10k (based on Digital Corpora \[14\])[^3] - and a private Chinese ViDoRe dataset. We can see that, in most cases, using image+text modalities leads to better accuracy. The text modality is, in general, better than the image modality for text-heavy datasets, i.e., where most page content is text. Although for DC10k, where many documents contain visual elements like tables and charts, image modality provides better retrieval accuracy than text, which makes sense. Finally, we observe that the retrieval pipeline composed of the smaller models *Nemotron-3.5- Embed-1B* (for candidates retrieval) + *Nemotron-3.5- Rerank-1B* can achieve better accuracy than the larger embedding model *Nemotron-3.5- Embed-8B* alone, for the three modalities.

<table>
<thead>
<tr>
<th style="text-align: left;">Model</th>
<th style="text-align: left;">Modality</th>
<th style="text-align: right;">Avg.</th>
<th style="text-align: right;">ViDoRe v3.1<br>Public</th>
<th style="text-align: right;">Korean<br>ViDoRe</th>
<th style="text-align: right;">Chinese<br>ViDoRe</th>
<th style="text-align: right;">DC10k</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;" rowspan="3">Nemotron-3.5-Embed-8B</td>
<td style="text-align: left;">Image</td>
<td style="text-align: right;">62.95</td>
<td style="text-align: right;">60.39</td>
<td style="text-align: right;">60.39</td>
<td style="text-align: right;">51.29</td>
<td style="text-align: right;">79.74</td>
</tr>
<tr>
<td style="text-align: left;">Text</td>
<td style="text-align: right;">66.76</td>
<td style="text-align: right;">60.65</td>
<td style="text-align: right;">65.34</td>
<td style="text-align: right;"><strong>65.86</strong></td>
<td style="text-align: right;">75.19</td>
</tr>
<tr>
<td style="text-align: left;">Image + text</td>
<td style="text-align: right;"><strong>68.06</strong></td>
<td style="text-align: right;"><strong>61.47</strong></td>
<td style="text-align: right;"><strong>65.36</strong></td>
<td style="text-align: right;">65.33</td>
<td style="text-align: right;"><strong>80.10</strong></td>
</tr>
<tr>
<td style="text-align: left;" rowspan="3">Nemotron-3.5-Embed-1B</td>
<td style="text-align: left;">Image</td>
<td style="text-align: right;">60.80</td>
<td style="text-align: right;">58.02</td>
<td style="text-align: right;">56.08</td>
<td style="text-align: right;">50.23</td>
<td style="text-align: right;"><strong>78.88</strong></td>
</tr>
<tr>
<td style="text-align: left;">Text</td>
<td style="text-align: right;">63.57</td>
<td style="text-align: right;">57.80</td>
<td style="text-align: right;">60.49</td>
<td style="text-align: right;">63.55</td>
<td style="text-align: right;">72.44</td>
</tr>
<tr>
<td style="text-align: left;">Image + text</td>
<td style="text-align: right;"><strong>66.03</strong></td>
<td style="text-align: right;"><strong>58.82</strong></td>
<td style="text-align: right;"><strong>62.59</strong></td>
<td style="text-align: right;"><strong>64.06</strong></td>
<td style="text-align: right;">78.66</td>
</tr>
<tr>
<td style="text-align: left;" rowspan="3">Nemotron-3.5-Rerank-1B</td>
<td style="text-align: left;">Image</td>
<td style="text-align: right;">66.79</td>
<td style="text-align: right;">63.50</td>
<td style="text-align: right;">62.20</td>
<td style="text-align: right;">55.71</td>
<td style="text-align: right;">85.74</td>
</tr>
<tr>
<td style="text-align: left;">Text</td>
<td style="text-align: right;">70.75</td>
<td style="text-align: right;">64.65</td>
<td style="text-align: right;">67.37</td>
<td style="text-align: right;">67.15</td>
<td style="text-align: right;">83.81</td>
</tr>
<tr>
<td style="text-align: left;">Image + text</td>
<td style="text-align: right;"><strong>71.89</strong></td>
<td style="text-align: right;"><strong>64.79</strong></td>
<td style="text-align: right;"><strong>68.63</strong></td>
<td style="text-align: right;"><strong>67.63</strong></td>
<td style="text-align: right;"><strong>86.51</strong></td>
</tr>
<tr>
<td style="text-align: left;" rowspan="3">Nemotron-3.5-Rerank-8B</td>
<td style="text-align: left;">Image</td>
<td style="text-align: right;">71.34</td>
<td style="text-align: right;">67.22</td>
<td style="text-align: right;">69.34</td>
<td style="text-align: right;">61.16</td>
<td style="text-align: right;"><strong>87.64</strong></td>
</tr>
<tr>
<td style="text-align: left;">Text</td>
<td style="text-align: right;">73.46</td>
<td style="text-align: right;">66.89</td>
<td style="text-align: right;">71.04</td>
<td style="text-align: right;"><strong>70.68</strong></td>
<td style="text-align: right;">85.22</td>
</tr>
<tr>
<td style="text-align: left;">Image + text</td>
<td style="text-align: right;"><strong>74.46</strong></td>
<td style="text-align: right;"><strong>67.56</strong></td>
<td style="text-align: right;"><strong>72.16</strong></td>
<td style="text-align: right;">70.59</td>
<td style="text-align: right;">87.53</td>
</tr>
</tbody>
</table>

Table 7: Retrieval and reranking performance by document input modality, measured by nDCG@10. Avg. is the mean across the four benchmarks. Rerankers reorder the top-50 candidates from Nemotron-3.5-Embed-1B. Bold indicates the best modality for each model and column.

## 6.3 Agentic Retrieval Evaluation

### 6.3.1 Pipeline and Experimental Setup

We evaluate how embedding and reranking quality affects retrieval accuracy and downstream agent inference cost. We use Nemotron 3 Ultra \[51\] as the agent in a ReAct-based retrieval harness \[18\], with the explicit `think` tool disabled. The agent iteratively issues searches through `retrieve(query, top_k)`, inspects the returned evidence, and refines its queries before submitting a ranked list of documents through `final_results`.

For embedding-only configurations, the retriever returns the top 10 documents directly to the agent. For configurations with reranking, the retriever supplies the top 50 candidates, which the reranker reorders to return the top 10 documents to the agent. The agent therefore receives the same number of documents per search in both settings.

We compare Nemotron embedding-only and embedding-plus-reranking configurations with BM25 \[6\] and Qwen3-VL \[60\] baselines. Evaluation covers ViDoRe v3.1 with combined text-and-image inputs, BRIGHT \[7\] and BrowseComp-Plus \[10\] with text-only inputs.

We measure retrieval quality using nDCG@10 and estimate agent inference cost from cumulative prompt and completion tokens across the full agent trajectory, using fixed reference rates of \$5 per million prompt tokens and \$30 per million completion tokens, without caching discounts. These rates provide a common cost model rather than a measurement of Nemotron 3 Ultra serving cost. Indexing, embedding inference, and reranking compute are excluded. For both quality and cost, we report an equal-weight mean of the three benchmark-level averages.

### 6.3.2 Retrieval Quality and Agent Token Usage

Figure 4 shows that stronger retrieval and reranking improve the accuracy–cost tradeoff of agentic search. Nemotron-3.5-Embed-8B paired with Nemotron-3.5-Rerank-8B achieves the highest average nDCG@10 and lowest estimated agent token cost among the evaluated configurations.

Adding Nemotron-3.5-Rerank-8B improves average nDCG@10 by approximately 2.1 points on a 0–100 scale for both the 8B and 1B embedding models, while reducing estimated agent token cost per query by approximately 14% and 13%, respectively. With Nemotron-3.5-Embed-8B as the retriever, the Nemotron reranker also achieves approximately 0.9 points higher nDCG@10 than Qwen3-VL-Reranker-8B at a similar agent token cost.

The compact configuration also benefits from reranking. Adding Nemotron-3.5-Rerank-1B to Nemotron-3.5-Embed-1B improves average nDCG@10 by approximately 1.8 points and reduces estimated agent token cost by 9%.

These results show that better retrieval can improve the final document ranking while reducing downstream LLM token expenditure. They are consistent with stronger retrieval components surfacing useful evidence earlier and reducing the agent’s need for additional search and evidence inspection. Retrieval and reranking quality therefore matter not only for standalone benchmark accuracy, but also for the inference efficiency of the agentic workflow they support.

![](images/1af6ad697166783eefeb7452cc81badc488363b19da74b19f8e301a97ffa61bb.webp)

Figure 4: Agentic retrieval quality versus estimated agent LLM token cost per query, using Nemotron 3 Ultra as the agent. Both axes report equal-weight means across ViDoRe v3.1, BRIGHT, and BrowseComp-Plus. Higher nDCG@10 and lower cost are better. Adding rerankers improves retrieval quality while reducing downstream agent token cost for both embedding model sizes.

# 7 Vector Dimensionality and Quantization

Vector storage requirements grow with the number of stored embeddings, their dimensionality, and the bits used to represent each dimension. Methods for reducing embedding dimensionality or numerical precision have attracted growing interest as ways to balance storage requirements and retrieval accuracy. Matryoshka Representation Learning (MRL) \[32\] supports truncation to smaller dimensions, while post-training embedding quantization \[63\] represents output vectors at lower precision, such as INT8 or binary, to reduce storage requirements. We compare FP32, INT8, and binary embedding representations on ViDoRe v3.1 \[2\] to examine the tradeoff between storage and retrieval accuracy, and evaluate how reranking can help recover accuracy lost through embedding quantization.

We compare FP32, INT8 and binary embedding outputs on the eight public domains of ViDoRe v3.1 \[2\], holding each model’s checkpoint, preprocessing and BF16 weights fixed. We use text queries and image+text documents. Query and document embeddings use the same representation. Reduced-dimensional embeddings retain the leading coordinates and are L2-normalized before conversion; INT8 uses the same conversion across models and dimensions.[^4] Nemotron 3.5 Rerank 8B reranks each configuration’s own top-50 candidates. First-stage retrieval is exhaustive, with full-corpus relevance judgments.

Figure 5 reports equal-domain mean nDCG@10 on a 0–100 scale. At full dimensionality, INT8 reduces vector storage by $4\times$ relative to the same model’s FP32 outputs, with retrieval score changes below 0.02 points. Binary reduces storage by $32\times$; the 1B retrieval gap narrows from 2.58 points to 0.31 after reranking, and the 8B gap from 1.86 to 0.12. All reported gaps use this ablation’s full-dimensional FP32 baseline at the corresponding retrieval or reranking stage.

Precision and dimensionality should be chosen jointly. At the same storage cost of 512 bytes per document vector, the 8B model’s full-dimensional binary embeddings reach reranked nDCG@10 of 67.97, versus 66.74 for 512D INT8. More aggressive compression leaves larger residual losses. After reranking, 256D binary trails the corresponding full-dimensional FP32 pipelines by 8.71 points for 1B and 14.41 points for 8B. Reranking mitigates compression loss but cannot recover relevant pages excluded from the top-50.

![](images/1414af48d454e08075d464f5a63fe7dfc8191b2c6f207320e591db50ce9989bb.webp)

Figure 5: Embedding storage–accuracy tradeoffs: equal-domain mean nDCG@10 (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>×</mi><mn>100</mn></mrow><annotation encoding="application/x-tex">\times100</annotation></semantics></math>) over eight public ViDoRe v3.1 domains. Solid curves with hollow markers show retrieval; dashed curves with filled markers add Rerank 8B over each configuration’s own top-50. Labels on retrieval points give dimensions; corresponding reranked points use the same dimensions. Full dimensions are 2,048 for 1B and 4,096 for 8B. All 27 configurations are shown. For <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>d</mi><annotation encoding="application/x-tex">d</annotation></semantics></math> coordinates, FP32, INT8 and binary require <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>4</mn><mi>d</mi></mrow><annotation encoding="application/x-tex">4d</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>d</mi><annotation encoding="application/x-tex">d</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>d</mi><mi>/</mi><mn>8</mn></mrow><annotation encoding="application/x-tex">d/8</annotation></semantics></math> bytes per document vector, respectively, excluding index overhead, model weights and working memory. Reranking inference cost is not shown.

# 8 Conclusion

In this work, we introduce the Nemotron 3 and 3.5 Retriever families of open, commercially available models, comprising Nemotron 3 Embed and Nemotron 3.5 Embed and Rerank, each available in 1B and 8B sizes.

These models achieve state-of-the-art performance on leading retrieval benchmarks: Nemotron-3-Embed-8B ranked first on the RTEB leaderboard, Nemotron-3.5-Embed-8B ranked first among single-vector retrieval models on the ViDoRe v3 leaderboard, and Nemotron-3.5-Rerank-8B ranked first on the ViDoRe v3.1 reranking leaderboard, as of November 30, 2026.

Together, these models power enterprise agentic RAG through high-quality multimodal retrieval across complex knowledge sources. This performance is enabled by adapting the strong Ministral-3-3B and Ministral-3-8B foundation models into bidirectional encoders and training them on diverse multimodal data using retrieval-aware pruning and distillation. Promising directions might include using domain-specific or multiple teachers for distillation and exploring how the choice of teacher interacts with the training objectives. Our pruning decisions rely on text retrieval signals; incorporating visual retrieval signals into the architecture search process could further improve compact models for multimodal retrieval.

## References

[1] Antoine Chaffin and Aurélien Lac. Monoqwen: Visual document reranking, 2024.

[2] António Loison, Quentin Macé, Antoine Edy, Victor Xing, Tom Balough, Gabriel de Souza P. Moreira, Bo Liu, Manuel Faysse, Celine Hudelot, and Gautier Viaud. Vidore v3: A comprehensive evaluation of retrieval augmented generation in complex real-world scenarios. In *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 16570–16600, San Diego, California, United States, 2026. Association for Computational Linguistics.

[3] Pravesh Agrawal, Szymon Antoniak, Emma Bou Hanna, Baptiste Bout, Devendra Chaplot, Jessica Chudnovsky, Diogo Costa, Baudouin De Monicault, Saurabh Garg, Theophile Gervet, Soham Ghosh, Amélie Héliou, Paul Jacob, Albert Q. Jiang, Kartik Khandelwal, Timothée Lacroix, Guillaume Lample, Diego Las Casas, Thibaut Lavril, Teven Le Scao, Andy Lo, William Marshall, Louis Martin, Arthur Mensch, Pavankumar Muddireddy, Valera Nemychnikova, Marie Pellat, Patrick Von Platen, Nikhil Raghuraman, Baptiste Rozière, Alexandre Sablayrolles, Lucile Saulnier, Romain Sauvestre, Wendy Shang, Roman Soletskyi, Lawrence Stewart, Pierre Stock, Joachim Studnia, Sandeep Subramanian, Sagar Vaze, Thomas Wang, and Sophia Yang. Pixtral 12b, 2024.

[4] Lei Li, Yuqi Wang, Runxin Xu, Peiyi Wang, Xiachong Feng, Lingpeng Kong, and Qi Liu. Multimodal arxiv: A dataset for improving scientific comprehension of large vision-language models. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 14369–14387, 2024.

[5] Jianlv Chen, Shitao Xiao, Peitian Zhang, Kun Luo, Defu Lian, and Zheng Liu. M3-Embedding: Multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation. *arXiv preprint arXiv:2402.03216v5*, 2024.

[6] K Sparck Jones, Steve Walker, and Stephen E. Robertson. A probabilistic model of information retrieval: development and comparative experiments: Part 2. *Information processing & management*, 36(6):809–840, 2000.

[7] Hongjin Su, Howard Yen, Mengzhou Xia, Weijia Shi, Niklas Muennighoff, Han-yu Wang, Liu Haisu, Quan Shi, Zachary Siegel, Michael Tang, et al. Bright: A realistic and challenging benchmark for reasoning-intensive retrieval. In *International Conference on Learning Representations*, volume 2025, pages 48941–48991, 2025.

[8] Felix Hamborg, Norman Meuschke, Corinna Breitinger, and Bela Gipp. news-please: A generic news crawler and extractor.(march 2017). *URL https://doi. org/10.5281/zenodo*, 4120316, 2017.

[9] Sakshi Parashar, Namita Mittal, and Parth Mehta. Casrank: A ranking algorithm for legal statute retrieval. *Multimedia Tools and Applications*, 83(2):5369–5386, 2024.

[10] Zijian Chen, Xueguang Ma, Shengyao Zhuang, Ping Nie, Kai Zou, Andrew Liu, Joshua Green, Kshama Patel, Ruoxi Meng, Mingyi Su, Sahel Sharifymoghaddam, Yanxi Li, Haoran Hong, Xinyu Shi, Xuye Liu, Nandan Thakur, Crystina Zhang, Luyu Gao, Wenhu Chen, and Jimmy Lin. Browsecomp-plus: A more fair and transparent evaluation benchmark of deep-research agent, 2025.

[11] Xiangyang Li, Kuicai Dong, Yi Quan Lee, Wei Xia, Hao Zhang, Xinyi Dai, Yasheng Wang, and Ruiming Tang. Coir: A comprehensive benchmark for code information retrieval models. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 22074–22091, 2025.

[12] Omar Khattab and Matei Zaharia. Colbert: Efficient and effective passage search via contextualized late interaction over bert. In *Proceedings of the 43rd International ACM SIGIR conference on research and development in Information Retrieval*, pages 39–48, 2020.

[13] Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud, Céline Hudelot, and Pierre Colombo. Colpali: Efficient document retrieval with vision language models, 2024.

[14] Simson Garfinkel, Paul Farrell, Vassil Roussev, and George Dinolt. Bringing science to digital forensics with standardized forensic corpora. *digital investigation*, 6:S2–S11, 2009.

[15] Hugo Laurençon, Andrés Marafioti, Victor Sanh, and Léo Tronchon. Building and better understanding vision-language models: insights and future directions., 2024.

[16] Xueguang Ma, Sheng-Chieh Lin, Minghan Li, Wenhu Chen, and Jimmy Lin. Unifying multimodal retrieval via document screenshot embedding. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pages 6492–6505, 2024.

[17] Reza Esfandiarpoor, Radek Osmulski, Yauhen Babakhin, Gabriel de Souza P Moreira, Oliver Holworthy, Jie He, Ronay Ak, Jiarui Cai, Ryan Chesler, Bo Liu, et al. Beyond semantic similarity: Performance and costs of agentic retrieval for complex tasks. *arXiv preprint arXiv:2610.05750*, 2026.

[18] Reza Esfandiarpoor, Radek Osmulski, Yauhen Babakhin, Gabriel de Souza P. Moreira, Oliver Holworthy, Jie He, Ronay Ak, Jiarui Cai, Ryan Chesler, Bo Liu, and Even Oldridge. Beyond semantic similarity: Performance and costs of agentic retrieval for complex tasks, 2026.

[19] Hynek Kydlı́ček, Guilherme Penedo, and Leandro von Werra. Finepdfs. <https://huggingface.co/datasets/HuggingFaceFW/finepdfs>, 2025.

[20] Zhiyu Chen, Wenhu Chen, Charese Smiley, Sameena Shah, Iana Borova, Dylan Langdon, Reema Moussa, Matt Beane, Ting-Hao Huang, Bryan R Routledge, et al. Finqa: A dataset of numerical reasoning over financial data. In *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing*, pages 3697–3711, 2021.

[21] Microsoft. harrier-oss-v1, 2026. Accessed October 28, 2026.

[22] Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. Distilling the knowledge in a neural network. *arXiv preprint arXiv:1503.02531*, 2015.

[23] Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William W Cohen, Ruslan Salakhutdinov, and Christopher D Manning. Hotpotqa: A dataset for diverse, explainable multi-hop question answering. *arXiv preprint arXiv:1809.09600*, 2018.

[24] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, et al. Lora: Low-rank adaptation of large language models. *ICLR*, 1(2):3, 2022.

[25] Ting Chen, Simon Kornblith, Mohammad Norouzi, and Geoffrey Hinton. A simple framework for contrastive learning of visual representations. In *International conference on machine learning*, pages 1597–1607. PmLR, 2020.

[26] Minesh Mathew, Viraj Bagal, Rubèn Tito, Dimosthenis Karatzas, Ernest Valveny, and CV Jawahar. Infographicvqa. In *2022 IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, pages 2582–2591. IEEE, 2022.

[27] Michael Günther, Saba Sturua, Mohammad Kalim Akram, Isabelle Mohr, Andrei Ungureanu, Bo Wang, Sedigheh Eslami, Scott Martens, Maximilian Werk, Nan Wang, and Han Xiao. jina-embeddings-v4: Universal embeddings for multimodal multilingual retrieval, 2025.

[28] Mohammad Kalim Akram, Saba Sturua, Nastia Havriushenko, et al. jina-embeddings-v5-text: Task-targeted embedding distillation, 2026.

[29] Jina AI. jina-reranker-m0: Multilingual multimodal document reranker. <https://jina.ai/models/jina-reranker-m0/>, April 2025.

[30] Hermann Karcher. Riemannian center of mass and mollifier smoothing. *Communications on Pure and Applied Mathematics*, 30(5):509–541, 1977.

[31] Yongbin Choi, Yongwoo Song, and Mujeen Sung. Kovidore: A benchmark for korean visual document retrieval. In *Proceedings of the 2nd Workshop on Multimodal Augmented Generation via Multimodal Retrieval (MAGMaR 2026)*, pages 54–80, 2026.

[32] Aditya Kusupati, Gantavya Bhatt, Aniket Rege, Matthew Wallingford, Aditya Sinha, Vivek Ramanujan, William Howard-Snyder, Kaifeng Chen, Sham Kakade, Prateek Jain, and Ali Farhadi. Matryoshka representation learning. In *Advances in Neural Information Processing Systems*, volume 35, 2022.

[33] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, et al. Retrieval-augmented generation for knowledge-intensive nlp tasks. *Advances in neural information processing systems*, 33:9459–9474, 2020.

[34] Alexander H. Liu, Kartik Khandelwal, Sandeep Subramanian, Victor Jouault, Abhinav Rastogi, Adrien Sadé, Alan Jeffares, Albert Jiang, Alexandre Cahill, Alexandre Gavaudan, Alexandre Sablayrolles, Amélie Héliou, Amos You, Andy Ehrenberg, Andy Lo, Anton Eliseev, Antonia Calvi, Avinash Sooriyarachchi, Baptiste Bout, Baptiste Rozière, Baudouin De Monicault, Clémence Lanfranchi, Corentin Barreau, Cyprien Courtot, Daniele Grattarola, Darius Dabert, Diego de las Casas, Elliot Chane-Sane, Faruk Ahmed, Gabrielle Berrada, Gaëtan Ecrepont, Gauthier Guinet, Georgii Novikov, Guillaume Kunsch, Guillaume Lample, Guillaume Martin, Gunshi Gupta, Jan Ludziejewski, Jason Rute, Joachim Studnia, Jonas Amar, Joséphine Delas, Josselin Somerville Roberts, Karmesh Yadav, Khyathi Chandu, Kush Jain, Laurence Aitchison, Laurent Fainsin, Léonard Blier, Lingxiao Zhao, Louis Martin, Lucile Saulnier, Luyu Gao, Maarten Buyl, Margaret Jennings, Marie Pellat, Mark Prins, Mathieu Poirée, Mathilde Guillaumin, Matthieu Dinot, Matthieu Futeral, Maxime Darrin, Maximilian Augustin, Mia Chiquier, Michel Schimpf, Nathan Grinsztajn, Neha Gupta, Nikhil Raghuraman, Olivier Bousquet, Olivier Duchenne, Patricia Wang, Patrick von Platen, Paul Jacob, Paul Wambergue, Paula Kurylowicz, Pavankumar Reddy Muddireddy, Philomène Chagniot, Pierre Stock, Pravesh Agrawal, Quentin Torroba, Romain Sauvestre, Roman Soletskyi, Rupert Menneer, Sagar Vaze, Samuel Barry, Sanchit Gandhi, Siddhant Waghjale, Siddharth Gandhi, Soham Ghosh, Srijan Mishra, Sumukh Aithal, Szymon Antoniak, Teven Le Scao, Théo Cachet, Theo Simon Sorg, Thibaut Lavril, Thiziri Nait Saada, Thomas Chabal, Thomas Foubert, Thomas Robert, Thomas Wang, Tim Lawson, Tom Bewley, Tom Bewley, Tom Edwards, Umar Jamil, Umberto Tomasini, Valeriia Nemychnikova, Van Phung, Vincent Maladière, Virgile Richard, Wassim Bouaziz, Wen-Ding Li, William Marshall, Xinghui Li, Xinyu Yang, Yassine El Ouahidi, Yihan Wang, Yunhao Tang, and Zaccharie Ramzi. Ministral 3, 2026.

[35] Yauhen Babakhin, Radek Osmulski, Ronay Ak, et al. Llama-Embed-Nemotron-8B: A universal text embedding model for multilingual and cross-lingual tasks, 2025.

[36] NVIDIA. llama-nemotron-embed-vl-1b-v2: Multimodal question-answering dense text-image bi-encoder. <https://huggingface.co/nvidia/llama-nemotron-embed-vl-1b-v2>, 2025.

[37] NVIDIA. llama-nemotron-rerank-vl-1b-v2: Multimodal question-answering cross-encoder reranker. <https://huggingface.co/nvidia/llama-nemotron-rerank-vl-1b-v2>, 2025.

[38] Asma Ben Abacha and Dina Demner-Fushman. A question-entailment approach to question answering. *BMC bioinformatics*, 20(1):511, 2019.

[39] Xinyu Zhang, Nandan Thakur, Odunayo Ogundepo, Ehsan Kamalloo, David Alfonso-Hermelo, Xiaoguang Li, Qun Liu, Mehdi Rezagholizadeh, and Jimmy Lin. Miracl: A multilingual retrieval dataset covering 18 diverse languages. *Transactions of the Association for Computational Linguistics*, 11:1114–1131, 2023.

[40] Radek Osmulsk, Gabriel de Souza P Moreira, Ronay Ak, Mengyao Xu, Benedikt Schifferer, and Even Oldridge. Miracl-vision: A large, multilingual, visual document retrieval benchmark. *arXiv preprint arXiv:2505.11651*, 2025.

[41] Patrick Lewis, Barlas Oguz, Ruty Rinott, Sebastian Riedel, and Holger Schwenk. Mlqa: Evaluating cross-lingual extractive question answering. In *Proceedings of the 58th annual meeting of the association for computational linguistics*, pages 7315–7330, 2020.

[42] Kenneth Enevoldsen, Isaac Chung, Imene Kerboua, Márton Kardos, et al. MMTEB: Massive multilingual text embedding benchmark. *arXiv preprint arXiv:2502.13595*, 2025.

[43] Mitchell Wortsman, Gabriel Ilharco, Samir Yitzhak Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S. Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, and Ludwig Schmidt. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time, 2022.

[44] Niklas Muennighoff, Nouamane Tazi, Loı̈c Magne, and Nils Reimers. Mteb: Massive text embedding benchmark. *arXiv preprint arXiv:2210.07316*, 2022.

[45] Kenneth Enevoldsen, Isaac Chung, Imene Kerboua, Márton Kardos, Ashwin Mathur, David Stap, Jay Gala, Wissam Siblini, Dominik Krzemiński, Genta Indra Winata, Saba Sturua, Saiteja Utpala, Mathieu Ciancone, Marion Schaeffer, Gabriel Sequeira, Diganta Misra, Shreeya Dhakal, Jonathan Rystrøm, Roman Solomatin, Ömer Çağatan, Akash Kundu, Martin Bernstorff, Shitao Xiao, Akshita Sukhlecha, Bhavish Pahwa, Rafał Poświata, Kranthi Kiran GV, Shawon Ashraf, Daniel Auras, Björn Plüster, Jan Philipp Harries, Loïc Magne, Isabelle Mohr, Mariya Hendriksen, Dawei Zhu, Hippolyte Gisserot-Boukhlef, Tom Aarsen, Jan Kostkan, Konrad Wojtasik, Taemin Lee, Marek Šuppa, Crystina Zhang, Roberta Rocca, Mohammed Hamdy, Andrianos Michail, John Yang, Manuel Faysse, Aleksei Vatolin, Nandan Thakur, Manan Dey, Dipam Vasani, Pranjal Chitale, Simone Tedeschi, Nguyen Tai, Artem Snegirev, Michael Günther, Mengzhou Xia, Weijia Shi, Xing Han Lù, Jordan Clive, Gayatri Krishnakumar, Anna Maksimova, Silvan Wehrli, Maria Tikhonova, Henil Panchal, Aleksandr Abramov, Malte Ostendorff, Zheng Liu, Simon Clematide, Lester James Miranda, Alena Fenogenova, Guangyu Song, Ruqiya Bin Safi, Wen-Ding Li, Alessia Borghini, Federico Cassano, Hongjin Su, Jimmy Lin, Howard Yen, Lasse Hansen, Sara Hooker, Chenghao Xiao, Vaibhav Adlakha, Orion Weller, Siva Reddy, and Niklas Muennighoff. Mmteb: Massive multilingual text embedding benchmark, 2025.

[46] Yilun Zhao, Yunxiang Li, Chenying Li, and Rui Zhang. MultiHiertt: Numerical reasoning over multi hierarchical tabular and textual data. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 6588–6600, Dublin, Ireland, May 2022. Association for Computational Linguistics.

[47] Gabriel de Souza P. Moreira, Ronay Ak, Mengyao Xu, Oliver Holworthy, Benedikt Schifferer, Zhiding Yu, Yauhen Babakhin, Radek Osmulski, Jiarui Cai, Ryan Chesler, Bo Liu, and Even Oldridge. Nemotron ColEmbed V2: Top-performing late interaction embedding models for visual document retrieval, 2026.

[48] NVIDIA. Nemotron 3.5 Retriever: Open, production-ready retrieval models for enterprise RAG and agentic retrieval.

<https://huggingface.co/collections/nvidia/nemotron-35-retriever>, October 2026.

[49] NVIDIA. Nemotron-3-Embed-1B-BF16: Multilingual dense text embedding model. <https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16>, 2026.

[50] NVIDIA. Nemotron-3-Embed-8B-BF16: Multilingual dense text embedding model. <https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16>, 2026.

[51] Aaron Blakeman, Aaron Thomas, Aastha Jhunjhunwala, Abhibha Gupta, Abhinav Khattar, Adam Rajfer, Adi Renduchintala, Adil Asif, Aditya Vavre, Adriana Flores Miranda, et al. Nemotron 3 ultra: Open, efficient mixture-of-experts hybrid mamba-transformer model for agentic reasoning. *arXiv preprint arXiv:2606.15007*, 2026.

[52] Zach Nussbaum and Brandon Duderstadt. Training sparse mixture of experts text embedding models. *arXiv preprint arXiv:2502.07972*, 2025.

[53] Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, et al. Natural questions: a benchmark for question answering research. *Transactions of the Association for Computational Linguistics*, 7:453–466, 2019.

[54] Chankyu Lee, Rajarshi Roy, Mengyao Xu, Jonathan Raiman, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. Nv-embed: Improved techniques for training llms as generalist embedding models, 2025.

[55] Gabriel de Souza P Moreira, Radek Osmulski, Mengyao Xu, Ronay Ak, Benedikt Schifferer, and Even Oldridge. Improving text embedding models with positive-aware hard-negative mining. In *Proceedings of the 34th ACM International Conference on Information and Knowledge Management*, pages 2169–2178, 2025.

[56] NVIDIA Corporation. NVIDIA Model Optimizer. <https://github.com/NVIDIA/Model-Optimizer>, 2024–2026. GitHub repository.

[57] Mengyao Xu, Wenfei Zhou, Yauhen Babakhin, Gabriel Moreira, Ronay Ak, Radek Osmulski, Bo Liu, Even Oldridge, and Benedikt Schifferer. Omni-embed-nemotron: A unified multimodal retrieval model for text, image, audio, and video, 2025.

[58] Qiao Jin, Bhuwan Dhingra, Zhengping Liu, William Cohen, and Xinghua Lu. Pubmedqa: A dataset for biomedical research question answering. In *Proceedings of the 2019 conference on empirical methods in natural language processing and the 9th international joint conference on natural language processing (EMNLP-IJCNLP)*, pages 2567–2577, 2019.

[59] Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, Baosong Yang, Pengjun Xie, An Yang, Dayiheng Liu, Junyang Lin, Fei Huang, and Jingren Zhou. Qwen3 embedding: Advancing text embedding and reranking through foundation models. *arXiv preprint arXiv:2506.05176*, 2025.

[60] Mingxin Li, Yanzhao Zhang, Dingkun Long, Keqin Chen, Sibo Song, Shuai Bai, Zhibo Yang, Pengjun Xie, An Yang, Dayiheng Liu, Jingren Zhou, and Junyang Lin. Qwen3-VL-Embedding and Qwen3-VL-Reranker: A unified framework for state-of-the-art multimodal retrieval and ranking. *arXiv preprint arXiv:2601.04720*, 2026.

[61] Frank Liu, Kenneth Enevoldsen, Roman Solomatin, Isaac Chung, Tom Aarsen, and Zoltán Fődi. Introducing RTEB: A new standard for retrieval evaluation. Hugging Face Blog, October 2025. Published October 1, 2025.

[62] Kyle Lo, Lucy Lu Wang, Mark Neumann, Rodney Kinney, and Daniel Weld. S2ORC: The semantic scholar open research corpus. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pages 4969–4983, Online, July 2020. Association for Computational Linguistics.

[63] Aamir Shakir, Tom Aarsen, and Sean Lee. Binary and scalar embedding quantization for significantly faster & cheaper retrieval. *Hugging Face Blog*, March 2024.

[64] Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang. Squad: 100,000+ questions for machine comprehension of text. *arXiv preprint arXiv:1606.05250*, 2016.

[65] Stack-Exchange-Community. Stack exchange data dump, 2023.

[66] Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik Narasimhan. Swe-bench: Can language models resolve real-world github issues? In *International Conference on Learning Representations*, volume 2024, pages 54107–54157, 2024.

[67] Fengbin Zhu, Wenqiang Lei, Fuli Feng, Chao Wang, Haozhou Zhang, and Tat-Seng Chua. Towards complex document understanding by discrete reasoning. In *Proceedings of the 30th ACM International Conference on Multimedia*, pages 4857–4866, 2022.

[68] Fengbin Zhu, Wenqiang Lei, Youcheng Huang, Chao Wang, Shuo Zhang, Jiancheng Lv, Fuli Feng, and Tat-Seng Chua. Tat-qa: A question answering benchmark on a hybrid of tabular and textual content in finance. In *Proceedings of the 59th annual meeting of the Association for Computational Linguistics and the 11th international joint conference on natural language processing (volume 1: long papers)*, pages 3277–3287, 2021.

[69] Marco Cimolai and Logan Markewich. llamaindex/vdr-multilingual-train, 2025.

[70] Henrique Schechter Vera, Sahil Dua, Jovan Andonov, Sara Smoot, Sebastian Russo, Ivan Llanos, Max Matveev, Jae Hyeon Yoo, Kat Black, Shih-Cheng Huang, et al. Embeddinggemma 2: Unified and efficient multimodal representations. *arXiv preprint arXiv:2610.37364*, 2026.

[71] MTEB. ViDoRe v3.1 Leaderboard. <https://mteb-leaderboard.hf.space/benchmark/ViDoRe(v3.1)>. Accessed: November 19, 2026.

[72] Wikimedia Foundation. Wikimedia downloads.

[73] et al. Xueguang Ma. Tevatron/wiki-ss-nq, 2024.

[74] Lee Xiong, Chenyan Xiong, Ye Li, Kwok-Fung Tang, Jialin Liu, Paul Bennett, Junaid Ahmed, and Arnold Overwijk. Approximate nearest neighbor negative contrastive learning for dense text retrieval. *arXiv preprint arXiv:2007.00808*, 2020.

[75] Mingjun Xu, Jinhan Dong, Jue Hou, Zehui Wang, Sihang Li, Zhifeng Gao, Renxin Zhong, and Hengxing Cai. MM-R5: Multimodal reasoning-enhanced reranker via reinforcement learning for document retrieval, 2025.

[76] Dawei Zhu, Liang Wang, Nan Yang, Yifan Song, Wenhao Wu, Furu Wei, and Sujian Li. Longembed: Extending embedding models for long context retrieval. *arXiv preprint arXiv:2404.12096*, 2024.

[77] Yiqun Sun, Pengfei Wei, and Lawrence B. Hsieh. Very efficient listwise multimodal reranking for long documents. In *Forty-third International Conference on Machine Learning*, 2026.

# A Appendix

## A.1 Training Hyperparameters

<table>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;" colspan="2">Nemotron-3-Embed-8B</th>
<th style="text-align: center;">Nemotron-3.5-<br>Embed-8B</th>
<th style="text-align: center;" colspan="2">Nemotron-3.5-Rerank-8B</th>
</tr>
<tr>
<th style="text-align: left;">Setting</th>
<th style="text-align: center;">Pretraining</th>
<th style="text-align: center;">Fine-tuning</th>
<th style="text-align: center;">Fine-tuning</th>
<th style="text-align: center;">Pretraining</th>
<th style="text-align: center;">Fine-tuning</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Optimizer</td>
<td style="text-align: center;">AdamW</td>
<td style="text-align: center;">AdamW</td>
<td style="text-align: center;">AdamW</td>
<td style="text-align: center;">AdamW</td>
<td style="text-align: center;">AdamW</td>
</tr>
<tr>
<td style="text-align: left;">Peak learning rate</td>
<td style="text-align: center;">$5\times10^{-6}$</td>
<td style="text-align: center;">$2\times10^{-6}$</td>
<td style="text-align: center;">$2\times10^{-6}$</td>
<td style="text-align: center;">$2.5\times10^{-6}$</td>
<td style="text-align: center;">$2.5\times10^{-6}$</td>
</tr>
<tr>
<td style="text-align: left;">Weight decay</td>
<td style="text-align: center;">0.01</td>
<td style="text-align: center;">0.01</td>
<td style="text-align: center;">0.01</td>
<td style="text-align: center;">0.01</td>
<td style="text-align: center;">0.01</td>
</tr>
<tr>
<td style="text-align: left;">Global batch size (queries)</td>
<td style="text-align: center;">1,024</td>
<td style="text-align: center;">128</td>
<td style="text-align: center;">128</td>
<td style="text-align: center;">1,024</td>
<td style="text-align: center;">256</td>
</tr>
<tr>
<td style="text-align: left;">Positive documents per query</td>
<td style="text-align: center;">1</td>
<td style="text-align: center;">1</td>
<td style="text-align: center;">1</td>
<td style="text-align: center;">1</td>
<td style="text-align: center;">1</td>
</tr>
<tr>
<td style="text-align: left;">Sampled hard negatives per query</td>
<td style="text-align: center;">2</td>
<td style="text-align: center;">4</td>
<td style="text-align: center;">4</td>
<td style="text-align: center;">2</td>
<td style="text-align: center;">3</td>
</tr>
<tr>
<td style="text-align: left;">In-batch negatives</td>
<td style="text-align: center;">Yes</td>
<td style="text-align: center;">No</td>
<td style="text-align: center;">No</td>
<td style="text-align: center;">No</td>
<td style="text-align: center;">No</td>
</tr>
<tr>
<td style="text-align: left;">Temperature $\tau$</td>
<td style="text-align: center;">0.02</td>
<td style="text-align: center;">0.02</td>
<td style="text-align: center;">0.02</td>
<td style="text-align: center;">0.1</td>
<td style="text-align: center;">0.1</td>
</tr>
<tr>
<td style="text-align: left;">Maximum length</td>
<td style="text-align: center;">512</td>
<td style="text-align: center;">1,024</td>
<td style="text-align: center;">3,072</td>
<td style="text-align: center;">1,024</td>
<td style="text-align: center;">4,096</td>
</tr>
<tr>
<td style="text-align: left;">Warmup steps</td>
<td style="text-align: center;">50</td>
<td style="text-align: center;">100</td>
<td style="text-align: center;">100</td>
<td style="text-align: center;">200</td>
<td style="text-align: center;">200</td>
</tr>
<tr>
<td style="text-align: left;">Learning-rate decay</td>
<td style="text-align: center;">Cosine</td>
<td style="text-align: center;">Cosine</td>
<td style="text-align: center;">Cosine</td>
<td style="text-align: center;">Cosine</td>
<td style="text-align: center;">Cosine</td>
</tr>
<tr>
<td style="text-align: left;">Epochs</td>
<td style="text-align: center;">1</td>
<td style="text-align: center;">1</td>
<td style="text-align: center;">1</td>
<td style="text-align: center;">1</td>
<td style="text-align: center;">1</td>
</tr>
<tr>
<td style="text-align: left;">Model precision</td>
<td style="text-align: center;">BF16</td>
<td style="text-align: center;">BF16</td>
<td style="text-align: center;">BF16</td>
<td style="text-align: center;">BF16</td>
<td style="text-align: center;">BF16</td>
</tr>
</tbody>
</table>

Table 8: Representative training settings for Nemotron-3-Embed-8B, Nemotron-3.5-Embed-8B, and Nemotron-3.5-Rerank-8B models.

## A.2 Evaluation Results

<table>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: right;">Public tasks</th>
<th style="text-align: right;">Private tasks</th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
<th style="text-align: right;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><p><span>2-18</span> (l)<span>19-31</span></p>
<p>Model</p></td>
<td style="text-align: right;">AILACasedocs</td>
<td style="text-align: right;">AILAStatutes</td>
<td style="text-align: right;">AppsRetrieval</td>
<td style="text-align: right;">ChatDoctorRetrieval</td>
<td style="text-align: right;">CUREv1</td>
<td style="text-align: right;">DS1000Retrieval</td>
<td style="text-align: right;">FinanceBenchRetrieval</td>
<td style="text-align: right;">FinQARetrieval</td>
<td style="text-align: right;">FreshStackRetrieval</td>
<td style="text-align: right;">HC3FinanceRetrieval</td>
<td style="text-align: right;">HumanEvalRetrieval</td>
<td style="text-align: right;">LegalQuAD</td>
<td style="text-align: right;">LegalSummarization</td>
<td style="text-align: right;">MBPPRetrieval</td>
<td style="text-align: right;">MIRACLRetrievalHardNegatives</td>
<td style="text-align: right;">SWEbenchCodeRetrieval</td>
<td style="text-align: right;">WikiSQLRetrieval</td>
<td style="text-align: right;">Code1Retrieval</td>
<td style="text-align: right;">EnglishFinance1Retrieval</td>
<td style="text-align: right;">EnglishFinance2Retrieval</td>
<td style="text-align: right;">EnglishFinance3Retrieval</td>
<td style="text-align: right;">EnglishFinance4Retrieval</td>
<td style="text-align: right;">EnglishHealthcare1Retrieval</td>
<td style="text-align: right;">French1Retrieval</td>
<td style="text-align: right;">FrenchLegal1Retrieval</td>
<td style="text-align: right;">German1Retrieval</td>
<td style="text-align: right;">GermanHealthcare1Retrieval</td>
<td style="text-align: right;">GermanLegal1Retrieval</td>
<td style="text-align: right;">JapaneseCode1Retrieval</td>
<td style="text-align: right;">JapaneseLegal1Retrieval</td>
</tr>
<tr>
<td style="text-align: left;">Nemotron-3/3.5-Embed-8B</td>
<td style="text-align: right;">49.42</td>
<td style="text-align: right;">58.26</td>
<td style="text-align: right;">95.92</td>
<td style="text-align: right;">76.90</td>
<td style="text-align: right;">65.49</td>
<td style="text-align: right;">76.46</td>
<td style="text-align: right;">95.27</td>
<td style="text-align: right;">88.71</td>
<td style="text-align: right;">48.53</td>
<td style="text-align: right;">79.81</td>
<td style="text-align: right;">100.00</td>
<td style="text-align: right;">77.18</td>
<td style="text-align: right;">76.66</td>
<td style="text-align: right;">95.60</td>
<td style="text-align: right;">71.71</td>
<td style="text-align: right;">12.21</td>
<td style="text-align: right;">99.50</td>
<td style="text-align: right;">95.52</td>
<td style="text-align: right;">87.21</td>
<td style="text-align: right;">91.19</td>
<td style="text-align: right;">85.56</td>
<td style="text-align: right;">60.45</td>
<td style="text-align: right;">71.30</td>
<td style="text-align: right;">90.03</td>
<td style="text-align: right;">96.39</td>
<td style="text-align: right;">98.00</td>
<td style="text-align: right;">88.48</td>
<td style="text-align: right;">77.65</td>
<td style="text-align: right;">86.72</td>
<td style="text-align: right;">91.17</td>
</tr>
<tr>
<td style="text-align: left;">Nemotron-3/3.5-Embed-1B</td>
<td style="text-align: right;">43.28</td>
<td style="text-align: right;">56.66</td>
<td style="text-align: right;">85.57</td>
<td style="text-align: right;">68.08</td>
<td style="text-align: right;">58.12</td>
<td style="text-align: right;">65.07</td>
<td style="text-align: right;">85.09</td>
<td style="text-align: right;">82.48</td>
<td style="text-align: right;">41.73</td>
<td style="text-align: right;">64.50</td>
<td style="text-align: right;">98.86</td>
<td style="text-align: right;">73.15</td>
<td style="text-align: right;">72.77</td>
<td style="text-align: right;">94.94</td>
<td style="text-align: right;">68.70</td>
<td style="text-align: right;">8.22</td>
<td style="text-align: right;">99.03</td>
<td style="text-align: right;">93.65</td>
<td style="text-align: right;">85.28</td>
<td style="text-align: right;">85.32</td>
<td style="text-align: right;">74.93</td>
<td style="text-align: right;">53.43</td>
<td style="text-align: right;">67.19</td>
<td style="text-align: right;">88.75</td>
<td style="text-align: right;">94.57</td>
<td style="text-align: right;">96.46</td>
<td style="text-align: right;">78.10</td>
<td style="text-align: right;">74.90</td>
<td style="text-align: right;">81.45</td>
<td style="text-align: right;">85.40</td>
</tr>
<tr>
<td style="text-align: left;">Octen-Embedding-8B</td>
<td style="text-align: right;">65.41</td>
<td style="text-align: right;">93.13</td>
<td style="text-align: right;">92.21</td>
<td style="text-align: right;">73.21</td>
<td style="text-align: right;">62.50</td>
<td style="text-align: right;">71.03</td>
<td style="text-align: right;">94.59</td>
<td style="text-align: right;">78.92</td>
<td style="text-align: right;">57.76</td>
<td style="text-align: right;">76.05</td>
<td style="text-align: right;">99.77</td>
<td style="text-align: right;">74.05</td>
<td style="text-align: right;">77.73</td>
<td style="text-align: right;">93.64</td>
<td style="text-align: right;">63.60</td>
<td style="text-align: right;">8.56</td>
<td style="text-align: right;">98.92</td>
<td style="text-align: right;">93.80</td>
<td style="text-align: right;">79.67</td>
<td style="text-align: right;">81.58</td>
<td style="text-align: right;">80.00</td>
<td style="text-align: right;">55.40</td>
<td style="text-align: right;">65.30</td>
<td style="text-align: right;">86.04</td>
<td style="text-align: right;">93.75</td>
<td style="text-align: right;">97.44</td>
<td style="text-align: right;">87.73</td>
<td style="text-align: right;">69.76</td>
<td style="text-align: right;">83.07</td>
<td style="text-align: right;">86.89</td>
</tr>
<tr>
<td style="text-align: left;">voyage-4-large (2048)</td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
</tr>
<tr>
<td style="text-align: left;">(evolved prompts)</td>
<td style="text-align: right;">47.94</td>
<td style="text-align: right;">56.13</td>
<td style="text-align: right;">97.46</td>
<td style="text-align: right;">77.62</td>
<td style="text-align: right;">70.43</td>
<td style="text-align: right;">71.52</td>
<td style="text-align: right;">94.04</td>
<td style="text-align: right;">89.33</td>
<td style="text-align: right;">52.42</td>
<td style="text-align: right;">78.67</td>
<td style="text-align: right;">100.00</td>
<td style="text-align: right;">76.92</td>
<td style="text-align: right;">79.66</td>
<td style="text-align: right;">96.33</td>
<td style="text-align: right;">67.58</td>
<td style="text-align: right;">13.13</td>
<td style="text-align: right;">99.14</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
</tr>
<tr>
<td style="text-align: left;">voyage-4-large (2048)</td>
<td style="text-align: right;">47.49</td>
<td style="text-align: right;">50.29</td>
<td style="text-align: right;">97.29</td>
<td style="text-align: right;">77.22</td>
<td style="text-align: right;">67.82</td>
<td style="text-align: right;">71.29</td>
<td style="text-align: right;">93.16</td>
<td style="text-align: right;">88.97</td>
<td style="text-align: right;">50.79</td>
<td style="text-align: right;">77.39</td>
<td style="text-align: right;">99.36</td>
<td style="text-align: right;">74.96</td>
<td style="text-align: right;">78.46</td>
<td style="text-align: right;">96.08</td>
<td style="text-align: right;">63.15</td>
<td style="text-align: right;">13.13</td>
<td style="text-align: right;">96.63</td>
<td style="text-align: right;">94.52</td>
<td style="text-align: right;">84.28</td>
<td style="text-align: right;">91.37</td>
<td style="text-align: right;">83.61</td>
<td style="text-align: right;">62.41</td>
<td style="text-align: right;">68.28</td>
<td style="text-align: right;">86.53</td>
<td style="text-align: right;">94.26</td>
<td style="text-align: right;">97.97</td>
<td style="text-align: right;">91.23</td>
<td style="text-align: right;">75.82</td>
<td style="text-align: right;">86.26</td>
<td style="text-align: right;">86.45</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-8B</td>
<td style="text-align: right;">46.32</td>
<td style="text-align: right;">85.09</td>
<td style="text-align: right;">91.07</td>
<td style="text-align: right;">73.22</td>
<td style="text-align: right;">60.85</td>
<td style="text-align: right;">67.61</td>
<td style="text-align: right;">82.75</td>
<td style="text-align: right;">63.43</td>
<td style="text-align: right;">43.02</td>
<td style="text-align: right;">71.91</td>
<td style="text-align: right;">99.22</td>
<td style="text-align: right;">66.85</td>
<td style="text-align: right;">70.74</td>
<td style="text-align: right;">92.07</td>
<td style="text-align: right;">70.58</td>
<td style="text-align: right;">9.63</td>
<td style="text-align: right;">84.86</td>
<td style="text-align: right;">93.80</td>
<td style="text-align: right;">75.38</td>
<td style="text-align: right;">64.95</td>
<td style="text-align: right;">78.06</td>
<td style="text-align: right;">55.38</td>
<td style="text-align: right;">63.54</td>
<td style="text-align: right;">86.75</td>
<td style="text-align: right;">89.59</td>
<td style="text-align: right;">96.97</td>
<td style="text-align: right;">87.62</td>
<td style="text-align: right;">69.77</td>
<td style="text-align: right;">78.77</td>
<td style="text-align: right;">78.41</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-4B</td>
<td style="text-align: right;">39.83</td>
<td style="text-align: right;">81.19</td>
<td style="text-align: right;">89.18</td>
<td style="text-align: right;">71.42</td>
<td style="text-align: right;">56.86</td>
<td style="text-align: right;">63.62</td>
<td style="text-align: right;">77.14</td>
<td style="text-align: right;">63.44</td>
<td style="text-align: right;">43.30</td>
<td style="text-align: right;">68.66</td>
<td style="text-align: right;">98.12</td>
<td style="text-align: right;">66.59</td>
<td style="text-align: right;">66.39</td>
<td style="text-align: right;">91.44</td>
<td style="text-align: right;">69.49</td>
<td style="text-align: right;">8.74</td>
<td style="text-align: right;">84.74</td>
<td style="text-align: right;">93.08</td>
<td style="text-align: right;">76.42</td>
<td style="text-align: right;">63.44</td>
<td style="text-align: right;">75.13</td>
<td style="text-align: right;">52.22</td>
<td style="text-align: right;">63.24</td>
<td style="text-align: right;">85.63</td>
<td style="text-align: right;">85.81</td>
<td style="text-align: right;">96.52</td>
<td style="text-align: right;">84.80</td>
<td style="text-align: right;">70.47</td>
<td style="text-align: right;">75.54</td>
<td style="text-align: right;">80.07</td>
</tr>
<tr>
<td style="text-align: left;">Qwen3-Embedding-0.6B</td>
<td style="text-align: right;">34.47</td>
<td style="text-align: right;">79.02</td>
<td style="text-align: right;">75.34</td>
<td style="text-align: right;">62.12</td>
<td style="text-align: right;">46.05</td>
<td style="text-align: right;">60.47</td>
<td style="text-align: right;">74.01</td>
<td style="text-align: right;">57.32</td>
<td style="text-align: right;">37.63</td>
<td style="text-align: right;">54.48</td>
<td style="text-align: right;">94.28</td>
<td style="text-align: right;">52.50</td>
<td style="text-align: right;">62.30</td>
<td style="text-align: right;">88.20</td>
<td style="text-align: right;">61.23</td>
<td style="text-align: right;">5.75</td>
<td style="text-align: right;">92.58</td>
<td style="text-align: right;">92.52</td>
<td style="text-align: right;">72.14</td>
<td style="text-align: right;">56.83</td>
<td style="text-align: right;">65.62</td>
<td style="text-align: right;">48.03</td>
<td style="text-align: right;">58.95</td>
<td style="text-align: right;">84.50</td>
<td style="text-align: right;">73.41</td>
<td style="text-align: right;">95.34</td>
<td style="text-align: right;">71.35</td>
<td style="text-align: right;">61.80</td>
<td style="text-align: right;">70.56</td>
<td style="text-align: right;">74.14</td>
</tr>
<tr>
<td style="text-align: left;">EmbeddingGemma-300M</td>
<td style="text-align: right;">32.77</td>
<td style="text-align: right;">37.37</td>
<td style="text-align: right;">84.39</td>
<td style="text-align: right;">63.38</td>
<td style="text-align: right;">57.16</td>
<td style="text-align: right;">56.98</td>
<td style="text-align: right;">77.87</td>
<td style="text-align: right;">54.61</td>
<td style="text-align: right;">30.36</td>
<td style="text-align: right;">59.86</td>
<td style="text-align: right;">98.98</td>
<td style="text-align: right;">60.37</td>
<td style="text-align: right;">68.50</td>
<td style="text-align: right;">88.32</td>
<td style="text-align: right;">66.20</td>
<td style="text-align: right;">6.98</td>
<td style="text-align: right;">91.47</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
<td style="text-align: right;">–</td>
</tr>
</tbody>
</table>

Table 9: Per-task nDCG@10 scores for nine embedding models on 17 public and 13 private RTEB tasks. A dash indicates an unavailable score. Both voyage-4-large variants use 2048-dimensional embeddings; evolved prompts are enabled only for the explicitly labeled variant.

[^1]: <https://mteb-leaderboard.hf.space/benchmark/ViDoRe-v3.1>

[^2]: <https://mteb-leaderboard.hf.space/benchmark/ViDoRe-v3.1-reranking>

[^3]: <https://github.com/NVIDIA/NeMo-Retriever/blob/main/data/digital_corpora_10k_annotations_dataset_card.md> and <https://github.com/NVIDIA/NeMo-Retriever/blob/main/data/digital_corpora_10k_annotations.csv>

[^4]: For a normalized component $x$, the INT8 code is $\min(255,\max(0,\lfloor512(x+1/4)\rfloor))-128$. Binary codes use one bit per coordinate, $\mathbf{1}[x\geq0]$. Ranking uses dot products of signed INT8 codes or ascending Hamming distance for binary. No post-conversion normalization is applied.
