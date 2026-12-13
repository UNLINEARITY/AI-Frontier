# Embed 5

[Official source](https://cohere.com/blog/embed-5)

Embed 5 supports multimodal inputs and retrieval, 100+ languages, and a 128K-token context window for longer documents. More efficient at scale: Matryoshka representations and lower-precision outputs reduce vector storage and search costs, while quantized weights lower serving requirements for private deployments.

Embed 5 delivers stronger retrieval across complex enterprise data while giving teams more control over latency, cost, and deployment. Embed 5 Pro is optimized for maximum quality across multimodal, multilingual, financial, code, and parsed-document retrieval. Embed 5 Fast brings highly competitive performance to latency- and cost-sensitive workloads. Both tiers share a single embedding space, so teams can index with Pro and query with either model without rebuilding the index.

Embed 5 Pro delivers our strongest retrieval performance to date. It achieves the highest average score of any model we tested across ViDoRe V3, financial documents, parsed PDFs, image retrieval, and across key business languages.

Pro ranks first on three leading public financial benchmarks, with Fast second on each despite being considerably smaller than its peers: FinanceBench (80.1 Pro, 80.0 Fast), FinQA (90.0, 88.8), and ViDoRe V3 Finance (85.0, 83.9).

Most enterprise search pipelines still convert PDFs to text before embedding them, but that process can strip away structure. Tables lose row and column relationships, multi-column layouts can scramble reading order, repeated headers add noise, and charts often disappear entirely. That makes parsed-document retrieval a harder test than clean-text benchmarks suggest.

Some documents are better represented visually. Scanned pages, slide decks, schematics, and charts contain information that text extraction may miss. Embed 5 can embed page images directly (page-image), or combine an image with its metadata into a single vector (fused text-image).

Embed 5 is trained on more than 100 languages, with particular focus on the languages most used by our global customer base.

Embed 5 Fast is a lighter weight model built for latency-sensitive, high-volume retrieval. It costs a third less than Pro while retaining the same 128K-token context, multimodal inputs, multilingual coverage, and multiple compressed output formats.

Pro and Fast share a single embedding space, so vectors from either model can be compared directly. We tested every corpus/query pairing across 40 development datasets spanning text, image, fused, and parsed-document retrieval.

At enterprise scale, the vector index can cost more to operate than the model that generates it. Embed 5 supports Matryoshka representation learning and lower-precision outputs, letting teams shrink vectors and finely control the tradeoff between quality, storage, and search cost. These savings can be substantial: a 2,048-dimensional float32 vector requires 8 KB; a 1,024-dimensional int8 vector uses 1 KB; and a 256-dimensional binary vector just 32 bytes — a 256x reduction. Across 100 million chunks, that cuts raw vector storage from roughly 819 GB to 3.2 GB.

![Bar chart comparing average ViDoRe V3 retrieval quality across seven embedding models. Cohere Embed 5 Pro scores 85.8, Cohere Embed 5 Fast 84.5, Voyage 4 Large 83.7, Gemini Embedding 2 83.2, Cohere Embed 4 77.0, OpenAI text-embedding-3-large 75.5, and Jina Embeddings v5 Text Small 74.5.](../../figures/cohere/embed-5-model-card/figure-01.png)

Retrieval quality (RCP-nDCG@10) across eight visually rich document domains. Evaluations consisted of parsed text outputs, curated by the authors of ViDoRe.

![Chart comparing retrieval quality versus relative vector storage cost for Cohere Embed 5 Pro/Fast and Voyage 4 Large across FP32, INT8, and binary precisions.](../../figures/cohere/embed-5-model-card/figure-02.png)

Retrieval quality (RCP-nDCG@10) against storage cost at different vector dimensions and precisions. Storage cost is given relative to a 2048-dimension FP32 vector. Farther left is more efficient. Retrieval was evaluated using ViDoRe V3 (eight datasets).
