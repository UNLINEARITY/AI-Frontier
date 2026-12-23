# Nemotron 3.5 Embed and Rerank: Open State-of-the-Art Models for Multimodal and Multilingual Retrieval

[Official source](https://arxiv.org/abs/2612.02850)

## Abstract

We present Nemotron 3 Embed and Nemotron 3.5 Embed and Rerank, a family of open- weight retrieval models spanning multilingual text retrieval, visual document retrieval, and reranking. The family provides embedding and reranking models at 8B and 1B scales. Nemotron 3 Embed establishes multilingual text representations through backbone adap- tation and retrieval training. Nemotron 3.5 Embed extends these models to document images while preserving their text embeddings, allowing existing text indexes to be reused. Retrieval-aware pruning and knowledge distillation produce compact models that retain strong retrieval quality while reducing model size and inference cost. Nemotron 3.5 Rerank complements the embedding models with pointwise relevance scoring over text, image, and the combined modalities. We document the architectures, training data, and training procedures, and evaluate retrieval quality and serving efficiency across the family. The family achieves state-of-the-art results on RTEB, on ViDoRe v3 among single-vector re- trieval models, and on the ViDoRe v3.1 reranking evaluation (leaderboard standing as of 11-30-2026). Experiments further show that adding reranking improves retrieval accuracy while reducing agent inference token usage. We release the model weights under licenses permitting commercial use, together with recipes for domain adaptation.

Model Collection on Hugging Face

[License OpenMDW-1.1]

![Figure 1](../../figures/nvidia/nemotron-3-5-embed-and-rerank/figure-01.png)

Figure 1: Text retrieval (a), multimodal retrieval (b), and reranking (c) accuracy, measured by nDCG@10 (higher is better). Reranking results are based on Nemotron 3.5 Embed 1B embeddings. ViDoRe v3.1 extends ViDoRe v3 by supporting document text extracted through OCR in addition to page images; see Section 6.2 for details.

p. 2

![Figure 2](../../figures/nvidia/nemotron-3-5-embed-and-rerank/figure-02.png)

Figure 2: Overview of the model development and training paths. Nemotron 3 Embed provides the text embedding foundation for multimodal extension, with its 1B variant constructed through iterative pruning and distillation. Nemotron 3.5 Embed retains the corresponding frozen language backbones while acquiring visual retrieval capabilities. The 1B multimodal embedding and reranking models receive distillation supervision from their respective 8B teachers. Solid green arrows denote training or pruning, dashed green arrows denote initialization, and dashed gray arrows denote distillation. Snowflakes identify frozen language backbones.

p. 7

![Figure 4](../../figures/nvidia/nemotron-3-5-embed-and-rerank/figure-03.png)

Figure 4: Agentic retrieval quality versus estimated agent LLM token cost per query, using Nemotron 3 Ultra as the agent. Both axes report equal-weight means across ViDoRe v3.1, BRIGHT, and BrowseComp-Plus. Higher nDCG@10 and lower cost are better. Adding rerankers improves retrieval quality while reducing downstream agent token cost for both embedding model sizes.

p. 18

![Figure 5](../../figures/nvidia/nemotron-3-5-embed-and-rerank/figure-04.png)

Figure 5: Embedding storage–accuracy tradeoffs: equal-domain mean nDCG@10 (×100) over eight public ViDoRe v3.1 domains. Solid curves with hollow markers show retrieval; dashed curves with filled markers add Rerank 8B over each configuration’s own top-50. Labels on retrieval points give dimensions; corresponding reranked points use the same dimensions. Full dimensions are 2,048 for 1B and 4,096 for 8B. All 27 configurations are shown. For d coordinates, FP32, INT8 and binary require 4d, d and d/8 bytes per document vector, respectively, excluding index overhead, model

p. 19
