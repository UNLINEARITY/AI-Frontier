# Gemini Embedding 2: A Native Multimodal Embedding Model from Gemini

[Official source](https://arxiv.org/abs/2605.27295)

We introduce Gemini Embedding 2, a native multimodal embedding model that allows embedding video, audio, image, and text modalities in a unified representation space. We leverage the multimodal capabilities of Gemini to produce embeddings for arbitrary combinations of interleaved inputs across all these modalities that generalize well across a wide variety of tasks. Applying large-scale contrastive learning in a multi-task multi-stage training setup, we achieve state-of-the-art performance on key embedding benchmarks including unimodal, cross-modal, and multimodal retrieval spanning a diverse set of tasks. We show that our embedding model demonstrates strong performance (with a score of 62.9 R@1 on MSCOCO, 68.8 NDCG@10 on Vatex, 69.9 on MTEB multilingual and 84.0 on MTEB Code) across a variety of tasks surpassing the performance of specialized models. These unified capabilities make Gemini Embedding 2 a promising candidate for downstream use cases such as RAG, recommendation and search. Furthermore, its robust zero-shot performance across distinct fields – from astronomy and bioscience to fine arts and the culinary arts – establishes it as a highly reliable, out-of-the-box representation even for specialized domains.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/e658239442ffe11253a9afc7f99f903e5b95e1de/objects/sha256/cb/cb1802ff9b3407855eb5b4f187d36708f81e4eed449c84876054b9a86dfd62de.png)

Figure 1 | Conceptual overview of the Gemini Embedding 2 workflow. The model natively processes heterogeneous inputs—text, images, video, audio, documents, and their combinations—mapping them into a single, unified high-dimensional vector space where cross-modal semantic relationships are preserved.

p. 2

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/950756bd9c197187301451eaf652cc31b0cfbbd0/objects/sha256/27/27e2aec373aae4c46b92a638f2c71e63294c480512e36736114114445df02a2b.png)

Figure 2 | Gemini Embedding 2 shows strong performance across multimodal retrieval tasks spanning image, text, video, and document modalities. ∗MTEB number is reported for Voyage-3.5 since Voyage-3.5-multimodal does not report MTEB.

p. 3
