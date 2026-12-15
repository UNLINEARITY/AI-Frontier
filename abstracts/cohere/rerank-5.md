# Rerank 5 (pro / fast)

[Official source](https://cohere.com/blog/rerank-5)

## Introducing Rerank 5: precise, efficient enterprise document retrieval

Rerank 5 helps teams find the right information, send the most relevant context to their LLMs, and give customers more tailored search experiences. With Rerank 5 Pro, we’ve set a new standard in reranking quality, especially on reasoning-intensive search, visually rich documents, and key enterprise domains. Rerank 5 Fast brings that quality to latency- and cost-sensitive workloads. Both models introduce Context Focus, which pinpoints the most relevant spans of text within documents, going beyond document- or chunk-level retrieval to surface precisely the information that matters.

Every token your LLM reads is a token you pay for, and retrieval decides which tokens those are. As agents run more searches over longer documents, retrieval has become a key lever enterprises have over their AI cost, latency, and answer quality.

Rerank 5 joins Embed 5 and Parse 5 as part of our latest generation of search models. It is generally available today on the Cohere API and Model Vault, Microsoft Foundry, Amazon SageMaker, and to all North users. API pricing is $0.05 per 1M tokens for Pro and $0.02 for Fast.

Rerank 5 Pro leads public benchmarks such as ViDoRe V3, nanoMTEB, BRIGHT, and BEIR - outperforming every competing model tested. Of the 46 composite datasets evaluated, Rerank 5 Pro ranked first on 39 and placed at least second in 43. Models are evaluated using RCP-nDCG@10, a Cohere-developed methodology designed to address limitations in traditional nDCG caused by incomplete relevance judgments (qrel coverage).

The advantage is particularly pronounced on BRIGHT, a benchmark testing reasoning-intensive retrieval, where identifying relevant documents requires deeper understanding beyond keyword or semantic similarity. Rerank 5 Pro scores 82.2, outperforming Voyage AI Rerank 3 by 5.8 points and Rerank 4 Pro by 12.4 points, its largest generational gain across the four headline benchmarks. Pro also leads the strongest external competitor by 1.6 points on ViDoRe V3, 1.8 on BEIR, and 3.4 on nanoMTEB. These gains are increasingly important for agentic workflows, where complex, multi-step queries demand the ability to reason about relevance and return evidence that may not closely resemble the original query.

Rerank 5 Fast delivers substantial quality gains in the speed-optimized tier. In all four benchmarks, it outperforms Voyage AI Rerank 3 Lite and Qwen3-Reranker-0.6B, as well as the much larger Qwen3-Reranker-8B and previous-generation Rerank 4 Pro.

Across specialized enterprise domains, Rerank 5 demonstrates consistent leadership. In finance and economics, Rerank 5 Pro leads competition on visual retrieval from financial documents (ViDoRe Finance), numerical reasoning over financial reports (FinQA), and complex economics questions (BRIGHT Economics). This is where its lead is largest, outperforming Voyage AI Rerank 3 by 9.6 points.

Similar results extend across healthcare, scientific research, and energy-focused retrieval, where benchmarks test the ability to surface relevant information from specialized scientific literature, biomedical research, and climate-related content. See the full list of results here.

Rerank 5 Pro improves on Rerank 4 Pro in every language we evaluated, with gains of at least two points in Spanish, French, German, Arabic and Korean. It ranks first on 14 of the 19 non-English languages in our internal evaluation suite, including all six of the priority business languages shown below.

On retrieval tasks involving content extracted from PDFs, an important capability for enterprise document search, Pro achieves the highest average score of 89.9 in the evaluated suite. This puts it ahead of Voyage AI Rerank 3 (88.4) and Rerank 4 Pro (88.3). Fast follows closely at 88.5, marginally outperforming both models.

Rerank 5 Fast is built for volume. Under sustained load, Fast reranks about 187 standard-length documents (1,000 tokens) per second on an NVIDIA A100 GPU - delivering 2.9x the throughput of Pro.

Fast also delivers nearly 3x faster response times than Pro, making it ideal for latency-sensitive applications and agents that run many searches per task. Pro remains best suited for applications where ranking quality takes priority over speed.

As documents grow longer and AI agents retrieve information from more sources, the amount of context passed to LLMs continues to increase. Yet, often only a few sentences within each document are relevant to the query. Processing unnecessary content drives up token costs, increases latency and can introduce noise that reduces answer quality.

Context Focus, a new optional capability launching with Rerank 5, goes beyond identifying relevant documents to pinpoint the specific passages that matter most. Configurable thresholds let developers balance context reduction with evidence retention, while a single Rerank API call returns both document-level relevance scores and scored text spans. Applications can then pass only the most relevant evidence to an LLM, without adding steps to the retrieval pipeline.

Every reranker returns a relevance score, but until now those scores were mostly good for sorting. What counted as a "good" score changed from model to model. Teams had to tune a cutoff for each model and re-tune it on every upgrade.
