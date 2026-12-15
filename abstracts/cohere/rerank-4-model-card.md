# Rerank 4

[Official source](https://cohere.com/blog/rerank-4)

## Rerank 4 Fast & Pro

Rerank 4 is the most advanced set of reranker models available today, purpose-built to meet the realities and challenges of enterprise AI search. It delivers best-in-class retrieval, outperforming the likes of MongoDB’s Voyage models and ElasticSearch’s Jina rerankers in overall search relevance, as well as improved latency, flexible deployment options, deep customizability and robust multilingual performance. Designed for business-critical applications across key industries and domains, Rerank 4 sets a new standard for accuracy and adaptability in enterprise search.

Rerankers significantly enhance the accuracy of enterprise AI search by refining initial retrieval results. After a fast but broad candidate-generation step using methods like BM25 or bi-encoder embeddings, the system is left with documents, passages, or product listings that approximate relevance but often miss the nuance of the user’s intent. Rerank 4 addresses this gap using a cross-encoder architecture that processes queries and candidates jointly, capturing subtle semantic relationships and reordering results to surface the most relevant items. This approach balances speed and accuracy, delivering high-quality results without evaluating the entire corpus.

Rerank 4 is a key component of North, Cohere’s agentic AI platform, which combines intelligent search (Embed, Rerank), large language models (our Command series), and customizable AI agents to automate tasks and accelerate decision-making. It integrates seamlessly into existing AI search solutions, including hybrid, vector, and keyword-based systems, with minimal code changes. Beyond improving retrieval-augmented generation (RAG) pipelines, Rerank 4 is critical in agentic AI systems, providing distilled, high-quality information for stronger reasoning and context-aware agent performance. By filtering out irrelevant content before it reaches the generative model, Rerank 4 reduces token usage and minimizes the number of costly retries an agent might otherwise need to “get it right,” sparing the user both pennies and latency. This is especially impactful for agentic AI, where complex, multi-step interactions can quickly drive up model calls and saturate context windows.

Rerank 4 boasts a 32K context window - the largest of our Rerank series to date and a four-fold increase over the previous generation. This enables the model to handle longer documents, evaluate multiple passages simultaneously, and capture relationships across sections that shorter windows would miss. This expanded capacity therefore improves ranking accuracy for realistic document types and increases confidence in the relevance of retrieved results.

To support different search workloads, Rerank 4 is available in two versions. Fast is a smaller model designed for use cases where both speed and accuracy are important. Pro, meanwhile, is optimized for tasks that require deeper reasoning, analysis and ironclad precision.

E-commerce. Prospective customers benefit from high relevance product recommendations as well as the option to explore online catalogues with semantic search. Here, faster results equal a better shopping experience and higher conversion rates.

Finance. When generating risk models, analysts rely on troves of market reports, regulatory filings, and transaction histories. More retrieval time means richer data analysis and more accurate scenarios modeled.

Benchmarking against industry standards confirms that Rerank 4 outperforms all current competitive alternatives in a broad array of enterprise domains, such as finance, healthcare, manufacturing and others.

Rerank 4 also leads the pack in multilingual performance. Users can deploy Rerank in over 100 world languages, including state-of-the-art retrieval in 10 major business languages (Arabic, Chinese, French, German, Hindi, Japanese, Korean, Portuguese, Russian, and Spanish).

Rerank 4 is our first reranking model with self-learning capability. In partnership with Cohere, users can customize their model for certain use cases - such as those they encounter most frequently - without the need for further annotated data. This might involve stating preferences for particular content types, for use of prescribed language or terminology, or directing the model to specific document corpora.

Rerank 4 moves towards overcoming this tradeoff in speed and quality through Self Learning. With automated adaptation to domain-specific use cases, the accuracy of Rerank 4 Fast iteratively improves to become competitive with much larger market alternatives. In many of our tests, Rerank 4 Fast began to converge and even surpass out-of-the-box Pro performance. Self-Learning Rerank will soon bring continuous RAG optimization to North, advancing precision and robustness in domain‑specific workflows.

Rerank 4 is now available on Cohere’s Platform, Amazon SageMaker AI (Fast & Pro) and Microsoft Foundry, with additional platform support coming soon.
