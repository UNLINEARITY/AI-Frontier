# EmbeddingGemma 2 Model Card

[Official source](https://ai.google.dev/gemma/docs/embeddinggemma/model_card_2?hl=en)

## EmbeddingGemma 2 model card

EmbeddingGemma 2 is an open multimodal embedding model built by Google DeepMind which maps text (incl. code), images, video, and audio inputs---and combinations thereof---into a single, unified 768-dimensional vector space. The model has 740M total parameters, combining a 270M parameter text model with modular vision (170M) and audio (300M) encoders.

Designed to run on consumer hardware such as mobile devices and laptops, EmbeddingGemma 2 delivers low-latency semantic representations for on-device applications, like search, retrieval-augmented generation (RAG), classification, and clustering.

EmbeddingGemma 2 was evaluated across text, code, vision, visual document, video, and audio embedding benchmarks. All results reported below use the full-precision checkpoint.

EmbeddingGemma 2 is among the strongest multimodal embedding models under 1B parameters. We're excited to see how developers will use and adapt this model for on-device or edge AI applications.
