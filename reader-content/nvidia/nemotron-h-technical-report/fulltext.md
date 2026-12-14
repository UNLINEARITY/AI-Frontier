---
id: nvidia:nemotron-h-technical-report
title: Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models
source_url: https://arxiv.org/abs/2504.03624v4
source_sha256: 14b26ba4fa89e51f884790e200d660d409e61fc86db5c8396c0627b6c0c8cd42
arxiv_id: 2504.03624
arxiv_version: v4
arxiv_eprint_sha256: ce84d8caca7871500edabc1f051055fbf707cdfa831528b51e668b862f66f1bf
arxiv_main_tex: main.tex
---
# Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models

NVIDIA

**Abstract**

**Abstract.**

As inference-time scaling becomes critical for enhanced reasoning capabilities, it is increasingly becoming important to build models that are efficient to infer. We introduce Nemotron-H, a family of 8B and 56B/47B hybrid Mamba-Transformer models designed to reduce inference cost for a given accuracy level. To achieve this goal, we replace the majority of self-attention layers in the common Transformer model architecture with Mamba layers that perform constant computation and require constant memory per generated token. We show that Nemotron-H models offer either better or on-par accuracy compared to other similarly-sized state-of-the-art open-sourced Transformer models (e.g., Qwen-2.5-7B/72B and Llama-3.1-8B/70B), while being up to 3$\times$ faster at inference. To further increase inference speed and reduce the memory required at inference time, we created Nemotron-H-47B-Base from the 56B model using a new compression via pruning and distillation technique called MiniPuzzle. Nemotron-H-47B-Base achieves similar accuracy to the 56B model, but is 20% faster to infer. In addition, we introduce an FP8-based training recipe and show that it can achieve on par results with BF16-based training. This recipe is used to train the 56B model. We are releasing Nemotron-H base model checkpoints with support in Hugging Face and NeMo.

# 1 Introduction

Attention \[81\] traditionally has been the powerhouse of large language models (LLMs). Yet, to generate one token during auto-regressive inference, the self-attention layer must perform computation that scales linearly with the number of tokens seen so far since it models interactions between all pairs of tokens in a sequence (potentially in a causal way); as a result, self-attention layers also have to store state in a KV cache during inference that is linearly proportional to the number of tokens in the sequence \[37\]. Recent reasoning LLMs, however, exhibit *inference-time scaling*, where generating more tokens at inference time can improve the quality of model responses \[63, 19\]. Thus, attention layers can fundamentally limit overall model intelligence.

To address this issue, much recent work has proposed alternative architectures \[33, 7, 25, 16\]. One such example is a series of *hybrid models* that replace the majority of the self-attention layers in the standard Transformer architecture with more efficient layers (e.g., Mamba, Mamba-2, or sliding-window attention layers) that have sub-linear or even constant compute and memory requirements. Recent work has shown hybrid models to be competitive with more traditional Transformer architectures \[83, 41, 17\].

Motivated by improving inference efficiency, we introduce the Nemotron-H family of hybrid Mamba-Transformer models. The Nemotron-H models consist of a mixture of Mamba-2, self-attention and MLP layers, and achieve state-of-the-art accuracy and improved inference speed when compared to open-sourced Transformer models of similar size (Figure 1). The Nemotron-H family has a series of 8-billion-parameter models (Nemotron-H-8B-Base, Nemotron-H-8B-Instruct, Nemotron-H-8B-VLM), and a series of 47/56-billion-parameter models (Nemotron-H-47B-Base, Nemotron-H-56B-Base, Nemotron-H-56B-VLM) that offer either better or on-par accuracy compared to Qwen-2.5-7B/Llama-3.1-8B and Qwen-2.5-72B/Llama-3.1-70B, respectively. For example, Nemotron-H-56B-Base outperforms Llama-3.1-70B on 16 out of 17 tasks that we evaluated (§2.5). With larger sequences (65536 input sequence length, 1024 output tokens), we measure up to 3$\times$ higher inference throughput on NVIDIA H100 GPUs.

![](images/d890c1c825058cb7b6c558e79ed61078cc54fc851d3b8fc38ac3530659448ff1.webp)

Figure 1: MMLU-Pro accuracy [84] versus per-GPU inference throughput for Nemotron-H-56B/47B-Base compared to existing similarly-sized Transformer models. Nemotron-H models provide state-of-the-art accuracy and inference time speedups.

To achieve the above results, we pre-train Nemotron-H models on up to 20 trillion tokens of high-quality curated and synthetically-generated data \[77, 2\]. Nemotron-H-56B-Base is the first Nemotron model to be fully pre-trained using a FP8-based recipe. Our recipe, called per-tensor current scaling, is coarse grained and involves quantizing entire tensors using a single scaling factor. This factor is chosen to preserve the largest value in the given tensor; any value too small to fit in the desired FP8 format is flushed to zero. In addition, we find it important for training stability and convergence to leave the first and last 4 GEMMs of the model in BF16. In smaller ablations with 8B-parameter models on token horizons up to 15 trillion tokens, we show that FP8 per-tensor scaling can reach equal or better downstream task accuracy compared to BF16.

To efficiently tailor Nemotron-H models for different deployment scenarios, we introduce a new compression via pruning and distillation paradigm, called MiniPuzzle, that combines the simplicity of Minitron \[76\] and the versatility of Puzzle \[8\]. MiniPuzzle can be used to turn a larger model into a smaller model satisfying specific memory, parameter count, or latency constraints. We use MiniPuzzle to distill Nemotron-H-56B-Base to Nemotron-H-47B-Base, using only 63 billion training tokens and FP8 training. Nemotron-H-47B-Base can be deployed in FP4 precision on a single NVIDIA RTX 5090 GPU with 32GiB of memory (Nemotron-H-56B-Base’s model weights would require roughly 29.5GiB alone, limiting maximum context size).

The Nemotron-H base models can also be effectively post-trained to produce models with high accuracies on vision-language, instruction following, and long-context (e.g., RULER) benchmarks. Vision-Language Models (VLMs) based on both Nemotron-H-8B and Nemotron-H-56B have already been used to develop very strong reasoning models for physical AI as part of the Cosmos-Reason1 project \[62\].

Overall, the Nemotron-H family of models demonstrates that hybrid models can be state-of-the-art in terms of capabilities while offering improved inference speed. Moreover, we believe FP8 pre-training and compression techniques like MiniPuzzle make it cheaper and more efficient to create such models.

To enable further research, we have released the following base model checkpoints in Hugging Face and NeMo formats on the Hugging Face and NGC model repositories:

- **Nemotron-H-56B-Base.** [Hugging Face](https://huggingface.co/nvidia/Nemotron-H-56B-Base-8K) and [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/nemotron-h-56b-base-8k).

- **Nemotron-H-47B-Base.** [Hugging Face](https://huggingface.co/nvidia/Nemotron-H-47B-Base-8K) and [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/nemotron-h-47b-base-8k).

- **Nemotron-H-8B-Base.** [Hugging Face](https://huggingface.co/nvidia/Nemotron-H-8B-Base-8K) and [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/nemotron-h-8b-base-8k).

The rest of this technical report is organized as follows:

- In §2, we discuss the Nemotron-H model architecture and the pre-training process (including details on the pre-training dataset and FP8 recipe used).

- In §3, we describe the pruning and distillation methods used for model compression.

- In §4, we introduce the vision-language models based on the Nemotron-H models.

- In §5, we show that Nemotron-H models can be extended to create competitive instruct and long-context versions.

# 2 Base Models and Pre-Training

In this section, we discuss the Nemotron-H-8B-Base and Nemotron-H-56B-Base model architectures, as well as key details in the pre-training process used to produce these models. We also compare Nemotron-H-8B/56B-Base with existing open-source state-of-the-art Transformer models on both accuracy (on common benchmark tasks used for base models) and inference speed.

![](images/34e1d4b1f157a3ff09068b36c85a10954186af2574b7aafe51d311eb9aa727d7.webp)

Figure 2: Nemotron-H-8B/56B model architectures. Roughly 8% of the total layers in the model are self-attention layers; these layers are evenly dispersed throughout the model. The rest of the model is made up of alternating Mamba-2 and FFN layers.

## 2.1 Model Architecture

Nemotron-H models consist of a mixture of Mamba-2 \[16\], self-attention, and FFN layers as summarized in Figure 2 and Table 1. As suggested by prior work \[83\], we set the number of attention layers to be roughly 8% of the total number of layers and evenly disperse them throughout the model. This amounts to 4 self-attention layers (out of 52 layers) for Nemotron-H-8B and 10 for Nemotron-H-56B (out of 118 layers). The rest of the layers consist of an even split between FFN and Mamba-2 layers. We also ensure that a) the first layer in the model is a Mamba-2 layer, b) the last layer in the model is a FFN layer, and c) self-attention layers always precede FFN layers (as they do in a standard Transformer block like in \[81\]).

We use a hidden dimension of 4096 for Nemotron-H-8B and 8192 for Nemotron-H-56B. For our smaller model, we use FFN hidden dimension of 21504, 32 attention query heads, and Mamba-2 state dimension of 128; for the larger model, we use FFN hidden dimension of 32768, 64 attention query heads, and Mamba-2 state dimension of 256. Both models use Grouped-Query Attention \[1\] with 8 key-value heads, 8 Mamba-2 groups, and squared ReLU \[75\] activation for FFN layers. We do not use any position embeddings. For Mamba-2 layers, we retain the default values for head dimension (64), expansion factor (2), and window size for convolution (4). We also use RMSNorm \[90\] for normalization, separate embedding and output layer weights, and no dropout. We do not use bias weights for linear layers. We include a residual skip connection around each Mamba-2, self-attention, and FFN layer in the architecture.

| **Model**      |     |      |       |     |     |     |     |     |
|:---------------|:---:|:----:|:-----:|:---:|:---:|:---:|:---:|:---:|
| Nemotron-H-8B  | 52  | 4096 | 21504 | 32  |  8  | 128 |  8  |     |
| Nemotron-H-56B | 118 | 8192 | 32768 | 64  |  8  | 256 |  8  |     |

Table 1: Summary of the Nemotron-H hybrid Mamba-Transformer architectures.

#### Nemotron-T-8B Transformer baseline.

To compare Nemotron-H-8B-Base to a Transformer model in an apples-to-apples fashion, we also trained Nemotron-T-8B-Base on exactly the same data. The Nemotron-T-8B architecture follows the style of GPT-3 \[10\]. We use 32 Transformer layers (each has a self-attention layer followed by a FFN layer). As for Nemotron-H-8B, we use a hidden dimension of 4096, 32 query heads, GQA with 8 kev-value heads, a FFN hidden dimension of 21504, squared ReLU activation, RMSNorm, no bias weights for linear layers, no dropout, and separate parameters for model embeddings and output layer weights. We use RoPE for position embeddings \[78\].

## 2.2 Pre-Training Data

Nemotron-H-8B-Base and Nemotron-H-56B-Base are pre-trained on a large corpus of high-quality curated and synthetically-generated data.

### 2.2.1 Curated Data

We have separate data curation pipelines for four broad data categories: general web crawl data, math data, code data, and “academic” data. We discuss each in turn next.

**Web crawl data.** For Nemotron-H, we made several key innovations in our processing of English Common Crawl data compared to Nemotron-4 \[65, 61\]; these innovations substantially improved data quality. For full details on how this dataset was prepared and various ablations, please refer to the dedicated paper \[77\]. We provide a brief summary here.

We focus primarily on extracting as many high quality tokens as possible, so that we can train Nemotron-H for long token horizons (e.g., 15 trillion or more tokens). As is common, we begin with HTML-to-text extraction, language filtering, global fuzzy de-duplication, and exact substring de-duplication. At this stage, however, we deviate from the norm and employ an ensemble of three model-based classifiers to bucket each document into five quality categories. By using an ensemble, we obtain a larger and more diverse set of high-quality tokens compared to approaches that use a single model-based classifier. To retain as many high-quality tokens as possible, we apply heuristic and perplexity filters to the low, medium-low, and medium quality buckets. We also rephrase the low-quality tokens to boost their quality; §2.2.2 describes the synthetic data generation pipeline.

| **Quality label** | **Tokens (billions)** | **Tokens (%)** |
|:------------------|:---------------------:|:--------------:|
| High              |          554          |      8.8       |
| Medium-High       |          505          |      8.1       |
| Medium            |         2026          |      32.4      |
| Medium-Low        |          896          |      14.3      |
| Low               |          403          |      6.4       |
| Synthetic-High    |         1536          |      24.6      |
| Synthetic-Low     |          336          |      5.4       |

Table 2: Quality distribution of the 6.3 trillion English Common Crawl tokens.

![](images/562b283b5f31954d1bc5c7d508113f1340a6e54987daaec3e53a5c75a8d5e0e2.webp)

Figure 3: MMLU scores for 8B-parameter models trained for 1 trillion tokens. Compared to DCLM, our methods enable us to either create a 4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math> larger dataset of similar quality or increase the MMLU using a high quality subset of the tokens. Having a larger dataset (in terms of unique tokens), is crucial when training over long horizons (e.g., 15 or 20 trillion tokens).

The resulting dataset consists of 6.3 trillion tokens, including 4.4 trillion globally de-duplicated “real” tokens and 1.9 trillion tokens of rephrased synthetic data. The quality distribution is shown in Table 2. As shown in Figure 3, our dataset results in higher-quality models compared to other leading English Common Crawl preparations like DCLM \[38\] and FineWeb-Edu \[67\]: using a high-quality subset increases MMLU by 5.6 points over DCLM, whereas using the full dataset without any weighting of quality buckets achieves comparable accuracy to DCLM while having $4\times$ more unique tokens. Having more unique tokens enables pre-training over longer token horizons without having to do more than 4 to 8 epochs over the full dataset. Higher epoch counts lead to diminishing returns \[59, 22\].

For the benefit of the community, we have publicly released the dataset (as Nemotron-CC[^1]) under the Common Crawl terms of use.

**Math data.** To ensure that technical pages in Common Crawl retain their mathematical content, we leverage the recipe and code base from  \[66\]. We also find it essential to apply this recipe to other high-quality data sources such as Wikipedia. We found that a smaller, higher-quality dataset led to a larger improvement on relevant benchmarks, similar to FineMath \[4\].

**Code data.** We pre-train Nemotron-H models with a considerable number of code tokens. We started from our previous work on Nemotron-4 \[65, 61\], and chose to reduce the number of tokens in markup and configuration languages such as HTML, Markdown, YAML, CSS, JSON, and Makefile. Tokens that would have previously come from these languages are instead taken from popular languages like Python, C++, C, and Java.

**Academic data.** The Nemotron-H pre-training dataset contains additional tokens gathered from “high information” English texts, including permissively-licensed books and articles. We utilize examples across a wide variety of domains (e.g., science, math, humanities, law, and engineering) and a large range of document types including peer-reviewed journal publications, textbooks, published novels, and patent documents.

As the original data formats of these documents range widely—including EPuB, HTML, XML, plain text, PDF, LaTeX, and markdown—we write custom functions to parse text from the input format into a standardized output format. We maintain appropriate formatting in markdown or LaTeX for complex segments like tables, lists, and equations. We utilize Éclair \[32\] for PDF-to-text extraction. We also develop specialized heuristic filters to remove extraneous information contained within headers or footers of pages. We then apply the Nemotron-4 heuristic and perplexity filters to remove low-quality documents from the set of documents used for pre-training.

In order to better weight examples from these sources in our final data blend, we developed classifiers to rate documents on their educational content and difficulty. We also try to determine each document’s domain (one of biology, business, chemistry, computer science, economics, engineering, history, law, mathematics, medicine, philosophy, physics, psychology, or other). For educational content, we rated all documents on a numerical scale from 0 (no educational information) to 3 (highly relevant educational information). For educational difficulty, we categorized documents with high educational content into the following levels: elementary school, middle school, high school, undergraduate, and graduate. We were able to use these buckets (e.g., “biology at the undergraduate level with high educational content”) to determine document weights (§2.2.3). As expected, we found increasing the weight of highly educational content in important domains at the high school / undergraduate levels to be most helpful.

### 2.2.2 Synthetically-Generated Data

We also synthetically generate data to de-noise low-quality data and to increase the diversity of tokens given to the model. We use different processing pipelines to synthetically re-write web crawl, math, and code data.

| **Source** | **Raw tokens** | **Prompt** | **Synthetic tokens** |
|:---|:--:|:---|:--:|
| Low | 403.0 | Wikipedia | 336.3 |
| <span class="roman">High</span> | 451.3 | Wikipedia | 372.9 |
|  |  | Diverse QA Pairs | 499.5 |
|  |  | Distill | 157.6 |
|  |  | Extract Knowledge | 303.6 |
|  |  | Knowledge List | 203.2 |

Table 3: Synthetic data token counts (billions) for web crawl, generated with the instruct version of Mistral NeMo 12B.

#### Web crawl data.

We found rephrasing text by LLMs to be an effective way to reduce noise and errors in low-quality crawl data, and produce additional variants of high-quality data with new unique tokens. This leads to better results on downstream tasks.

We rephrased our low-quality data using the “medium Wikipedia” prompt from \[49\]. For high-quality documents, we generated synthetic data using four additional prompts:

1.  **Diverse question-answer (QA) pairs.** Ask questions in various forms (e.g., yes/no question, open-ended question, multi-choice question) about factual information in the text.

2.  **Distill.** Rewrite the text into a concise and clear passage.

3.  **Extract knowledge.** Rewrite knowledge from the text and disregard uninformative content.

4.  **Knowledge list.** Extract key information from the text as an organized list.

These prompts required the model to provide clear and concise responses while preserving factual information and concrete details such as numbers. In total, we generated over 1.8 trillion synthetic tokens using the instruct version of Mistral NeMo 12B. The breakdown of source and generated tokens by quality and prompt is shown in Table 3. The full details of this synthetic data generation, including the prompts used, have been published separately in \[77\].

**Math data.** We use synthetic data to enhance mathematical reasoning benchmarks like GSM8K and MATH \[14, 27\], as detailed in \[2\]. We expand OpenWebMath \[66\] from 14 billion to over 100 billion tokens using Nemotron-4-340B \[61\], yielding an 18-point improvement on GSM8K in controlled experiments.

To achieve this, we start with technical pre-training documents from Common Crawl and leverage Nemotron-4-340B to generate dialogues, where a knowledgeable persona guides a less-experienced one (e.g., an interaction between student and teacher). This approach aligns with insights from the Physics of Language Models series \[5\], and incorporates strategies such as presenting incorrect answers alongside corrections. By structuring content as learning interactions, our method distills broad knowledge from public language models without overfitting to benchmarks.

**Code data.** With the goal of adding diverse code data centered around problem solving, we chose to synthetically generate mixed natural language and code datasets across 11 programming languages, e.g., Python, C++, C, C#, and Java. To do this, we prompted Mixtral 8x22B to generate a programming problem inspired by sampled pieces of source code from our curated code dataset. The samples range from 1 to 15 lines of code (LOC), and typically are just a small function. We also prompted Mixtral 8x22B to solve the generated problems and removed clearly invalid solutions on a minimal-effort basis. For example, we extracted the Python code generated by the model and attempted to parse it into an abstract syntax tree (AST), discarding samples which fail to parse. Finally, to form a sample for training, we combined the generated problem and answer into a single sample which is a mix of natural language instruction, generated code (typically enclosed in a markdown code block), and usually an explanation of the approach.

**SFT-style data.** We further add synthetic SFT-style data to the pre-training corpus; this improves the ability of base models to follow instructions. We use the Qwen2.5 series, Mixtral 8x22B, Nemotron-4-340B, and DeepSeek-R1 (only for 56B) models to produce these datasets. We improve math abilities following the pipeline presented in OpenMathInstruct-2 \[80\] using carefully curated seed data such as AoPS[^2]. We also synthesize code data using the approach proposed in Genetic Instruct \[50\], with `tigerbot-leetcode`[^3] and `the-stack-v2`[^4] as seed data. In order to equip the base model with high-quality general knowledge, we generate question-solution pairs with selected topics and domain-specific documents. In total, we add 230 billion synthetic SFT-style tokens (174 billion math tokens, 35 billion code tokens, and 21 billion tokens with general knowledge) to the training corpus.

![](images/149674e314aec1690d97c769e21f9cb3b0a61583112d3dcd511b50807fa6be13.webp)

Figure 4a: Data mixture of Phase 1.

![](images/ebf60cdbff85ebad9ea5c80278ce8b0cecaedacb6a14b54ff4f98dba74d70b01.webp)

Figure 4b: Data mixture of Phase 2.

![](images/c3e7f0efb10e4704480fe942a9b058982655ac0490b6d3c6501d890d5b9a3549.webp)

Figure 4c: Data mixture of Phase 3.

![](images/33b66feb4532fdaf54a86a108486f9d37909259cec7573176b8445ce315f9287.webp)

Figure 4d: Data mixture of Phase 4.

Figure 4: Data mixtures for each phase of Nemotron-H pre-training.

### 2.2.3 Data Mixture and Ordering

Our data mixture consists of seven high-level data categories: web crawl, math, wikipedia, code, academic, crawl++, multilingual, and synthetic SFT-style data. Crawl++ consists of web-crawl derivatives like OpenWebText, BigScience and Reddit. Our multilingual data has nine languages: German, Spanish, French, Italian, Portuguese, Chinese, Japanese, Korean, and Russian. We design the data mixtures in such a way that all data sources of a given quality are weighed similarly, and data sources of higher quality are weighed higher than data sources of lower quality. We provide more details on estimating the quality of datasets in \[22\].

We use a phased data-blending approach \[22\] to pre-train both Nemotron-H base models. In the first phase, we use a data mixture that promotes diversity in data; in the second and third phases, we primarily use high-quality datasets (e.g., Wikipedia). We switch to the second phase at the 60% point of training, and to the third phase at the 80% point of training. The fourth phase is performed for the last 380 billion training tokens. The data mixtures used in each phase are shown in Figure 4. Our initial experiments on a 8-billion-parameter model trained on 1 trillion tokens show that a phased approach for pre-training outperforms random data ordering by 3.4%.

## 2.3 FP8 Recipe

Nemotron-H-56B-Base was pre-trained using layer-wise mixed precision: all linear layers in the model (including both linear layers in FFN blocks and the QKV / output projection in the attention block) were computed in FP8 precision, except the first 4 and last 4 layers, which were kept in BF16. We quantized both the forward and backward passes of the linear layers. As in \[56\], we use a hybrid FP8 approach which uses E4M3 for weight and activation tensors, and E5M2 for the gradient tensors.

We used FP8 per-tensor dynamic quantization, which has several steps: we first compute a quantization scale (with a check for division by zero); then, we multiply the input tensor with the quantization scale and cast it to the desired FP8 format. The quantization scale is computed as a ratio of the maximum representable value for that FP8 data format divided by the maximum absolute value of the input tensor.

We observed that the log-likelihood loss curves for FP8 pre-training experiments were almost always higher than for their BF16 counterparts, but by a surprisingly small amount, with typical relative gaps less than 0.1% on both training and validation. This loss gap tended to decrease as training progressed but then widened in the last quarter of training. We conjecture that this is because extremely small gradient updates, which dominate the latter parts of training, get flushed to zero despite operating in E5M2. Figure 5 shows a typical relative loss gap between a BF16 and FP8 experiment during pre-training.

![](images/2f71751a4ceec9bfdc55e91e1e1435953397b4be71ad445e30d4b8614874295d.webp)

Figure 5: The relative training loss gap between a pair of 8B-parameter Transformer models trained for 3 trillion tokens in BF16 and FP8. The gap is initially large, then shrinks, and then grows again in the last stage of training.

Despite the marginally worse loss curves, we observed that downstream evaluations for models trained with FP8 were as good or better than BF16 experiments. Log likelihood, which has traditionally served as a proxy for downstream task, was not a reliable predictor in our experiments; in fact, we often observed models with better loss curves to perform worse on downstream evaluation tasks.

![](images/08cc12e9ecef3e75963861c1a8ac852f4531d6af4304d9a5be47de640ec6ac6e.webp)

Figure 6: Downstream task accuracies for a pair of 8B-parameter Transformer models trained on 15 trillion tokens with BF16 and mixed precision FP8. FP8 accuracies are consistently equal to or better than BF16 ones. The jump in accuracies at 9 trillion tokens is a result of switching data mixtures from Phase 1 to Phase 2.

For coding and math tasks, experiments using per-tensor current scaling often had results that were substantially better than BF16 experiments. Figure 6 shows the accuracy gap between two 8B-parameter Transformers trained for 15 trillion tokens, with one trained in FP8 and the other in BF16. Because of the equal or better downstream results on the same token horizon, we never had to overtrain FP8 models relative to BF16 ones. We ran evaluations in both BF16 and FP8 precision for models trained in FP8; they were typically the same, with BF16 evaluations usually slightly better. However, for the 56B model, the FP8 evaluations eventually outperformed the BF16 ones.

We found it very important to do verification on a minimum of 8B parameters when constructing our FP8 recipe, as results with smaller models did not generalize. All experiments used token horizons of at least 1 trillion tokens.

## 2.4 Pre-Training

We trained Nemotron-H-8B-Base on a token horizon of 15 trillion tokens and Nemotron-H-56B-Base on a token horizon of 20 trillion tokens. We used a sequence length of 8192 and global batch size of 768 (6291456 tokens per batch). We do not use any batch size ramp-up. For Nemotron-H-8B-Base, we used a peak learning rate of $8\cdot10^{-4}$ and warmup over 8.3 billion tokens; for Nemotron-H-56B-Base, we used a peak learning rate of $4\cdot10^{-4}$ and warmup over 25 billion tokens. In both cases, we used cosine learning rate decay with a minimum value equal to 1% of the peak value, weight decay of 0.1, and 0.9 and 0.95 for Adam $\beta_1$ and $\beta_2$, respectively

We pre-train Nemotron-H using Megatron-LM[^5]; we rely on Transformer Engine[^6] for FP8 support. We use 8-way tensor model parallelism \[73\] with sequence parallelism \[35\] for additional memory savings, and 768-way data parallelism with optimizer state distributed over the data-parallel replicas \[69\].

### 2.4.1 Resiliency

We also focus heavily on minimizing downtime when training models at scale: over long training jobs on a large number of GPUs, job failures and slowdowns are inevitable, leading to lost training productivity. Failures can occur due to GPU-related errors (e.g., uncorrectable ECC errors or GPUs falling off the bus), errors in shared infrastructure like the network fabric or Lustre, or application-induced failures (e.g., numerical instability in certain operations or “bad” data). We can also experience job slowdowns due to a variety of reasons (e.g., single-GPU throttling or slower communication collectives).

To minimize the impact of the above issues, we focus on a) accurately attributing failures to the correct infrastructure and application components to prevent repeated disruptions, and b) reducing the recovery overhead of each failure. To do so, we leverage the DGX Cloud Resilience service[^7] to ensure failures are correctly attributed and the appropriate hardware component (e.g., particular HGX node with failing GPU) is not included in the next instance of the training job, preventing repeated failures. With DGX Cloud Resilience enabled, we obtained a 3.3$\times$ improvement in mean time between failures (MTBF) in our cluster.

We also proactively save checkpoints frequently in order to minimize the amount of work lost when a failure occurs (weight updates from the last checkpoint save to the failure are lost). We use NVRx[^8] to facilitate checkpointing with low overhead by asynchronously saving checkpoints without blocking training. We also optimized job restart times (i.e., the set of operations needed by Megatron-LM before training iterations can start like distributed runtime initialization and checkpoint loading).

Altogether, the above components enable us to train Nemotron-H-56B-Base with high efficiency on 6144 NVIDIA H100 GPUs.

## 2.5 Base Model Evaluations

We run evaluations of all models ourselves unless otherwise stated. Our evaluation setup is built on top of `lm-evaluation-harness`[^9] for fair comparisons, with the following changes:

1.  For mathematical reasoning, we evaluate on the GSM8K and MATH \[14, 27\] benchmarks. We also highlight the competition-level slice of the MATH benchmark as “MATH Level 5”. After carefully looking through disagreeing cases, we use a combination of `Math-Verify`[^10] and the math grading utilities of `NeMo-Skills`[^11] to grade solutions.

2.  We also include a MATH-R1 version of the MATH task, where we provide few-shot examples generated by DeepSeek-R1 \[19\]. Both Nemotron-H and the Qwen 2.5 models show significant improvement on the benchmark by simply changing the prompt.

3.  For code tasks (HumanEval \[11\], MBPP \[6\] and their EvalPlus variants), we always sanitize the generations using EvalPlus \[45\].

4.  General reasoning benchmarks (OpenBookQA \[57\], PIQA \[9\], Hellaswag \[89\], Winogrande \[70\]) are unchanged except for ARC-Challenge \[13\], where we present all options at the same time, similar to MMLU \[26\].

|  |  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|:---|
| **Task** |  |  |  |  |  |  |
| 56B-Base |  |  |  |  |  |  |
| 47B-Base |  |  |  |  |  |  |
| 72B-Base |  |  |  |  |  |  |
| 70B-Base |  |  |  |  |  |  |
| 671B-Base |  |  |  |  |  |  |
| 405B-Base |  |  |  |  |  |  |
| **General** |  |  |  |  |  |  |
| MMLU-Pro (5-shot COT) |  | **61.8** |  |  | *64.4* | *52.8* |
| MMLU (5-shot) |  |  | **86.1** |  | *87.1* | *84.4* |
| **Math** |  |  |  |  |  |  |
| GSM8k (8-shot COT) | **93.7** |  |  |  | *89.3* | *83.5* |
| MATH (4-shot COT) |  |  | **64.6** |  | *61.6* | *49.0* |
| MATH Level 5 (4-shot COT) |  |  | **41.2** |  |  |  |
| MMLU STEM (5-shot) |  |  | **84.9** |  |  |  |
| **Code** |  |  |  |  |  |  |
| HumanEval (0-shot greedy pass@1) |  | **61.0** |  |  | *65.2* | *54.9* |
| HumanEval+ (0-shot greedy pass@1) |  | **56.1** |  |  |  |  |
| MBPP sanitized (3-shot greedy pass@1) |  |  | **78.2** |  | *75.4* | *68.4* |
| MBPP+ (0-shot greedy pass@1) |  |  | **71.7** |  |  |  |
| **Commonsense understanding** |  |  |  |  |  |  |
| Arc-Challenge (25-shot) |  |  | **95.8** |  | *95.3* | *95.3* |
| Hellaswag (10-shot) | **89.0** |  |  |  | *88.9* | *89.2* |
| Winogrande (5-shot) |  |  |  | **85.6** | *84.9* | *85.2* |
| PIQA (0-shot) | **85.0** |  |  |  | *84.7* | *85.9* |
| OpenbookQA (0-shot) |  | **48.8** |  |  |  |  |
| **Long-thought reasoning** |  |  |  |  |  |  |
| MATH (R1-style 4-shot COT) | **87.8** |  |  |  |  |  |
| MATH Level 5 (R1-style 4-shot COT) | **74.8** |  |  |  |  |  |

Table 4: Accuracy of Nemotron-H-56B-Base (and its distilled version Nemotron-H-47B-Base, discussed in §3) versus existing SoTA models. N-H is short for Nemotron-H, DS is short for DeepSeek. Numbers in italics are from the DeepSeek-V3 report \[20\], all other numbers are run by us. We bold the highest accuracy in each row, excluding italicized numbers.

Accuracy results for Nemotron-H-56B-Base and Nemotron-H-8B-Base on common benchmark tasks are shown in Table 4 and Table 5. Nemotron-H-56B-Base and Nemotron-H-47B-Base are both evaluated in FP8, and all other models are evaluated in BF16. Across both model sizes, Nemotron-H base models reach comparable or better accuracy relative to similarly-sized state-of-the-art Transformer models.

We compare Nemotron-H-56B-Base directly with Qwen-2.5-72B-Base \[68\] and Llama-3.1-70B-Base \[55\]. Out of the 17 task we evaluate, Nemotron-H-56B-Base achieves the highest accuracy of the three models on 9 tasks, Qwen-2.5-72B-Base achieves the highest accuracy on 7 tasks, and Llama-3.1-70B-Base achieves the highest accuracy on 1 task; Nemotron-H-56B-Base outperforms Llama-3.1-70B-Base on all but that single task (Winogrande). We further compare Nemotron-H-56B-Base with two much larger state-of-the-art models, DeepSeek-V3-671B-Base \[20\] and Llama-3.1-405B-Base \[55\]; we use publicly-reported numbers for these two models on the subset of common tasks where numbers are reported. Surprisingly, Nemotron-H-56B-Base remains competitive with these models, outperforming DeepSeek-V3-671B-Base and Llama-3.1-405B-Base on 4 and 5 out of the 10 overlapping tasks respectively.

|  |  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|:---|
| **Task** |  |  |  |  |  |  |
| 8B-Base |  |  |  |  |  |  |
| 8B-Base |  |  |  |  |  |  |
| 7B-Base |  |  |  |  |  |  |
| 8B-Base |  |  |  |  |  |  |
| 12B-Base |  |  |  |  |  |  |
| **General** |  |  |  |  |  |  |
| MMLU-Pro (5-shot COT) |  |  | **48.3** |  |  |  |
| MMLU (5-shot) |  |  | **74.2** |  | *74.5* |  |
| **Math** |  |  |  |  |  |  |
| GSM8k (8-shot COT) |  | **89.0** |  |  |  |  |
| MATH (4-shot COT) |  |  | **49.8** |  |  |  |
| MATH Level 5 (4-shot COT) |  | **25.8** |  |  |  |  |
| MMLU STEM (5-shot) |  |  | **71.2** |  |  |  |
| **Code** |  |  |  |  |  |  |
| HumanEval (0-shot greedy pass@1) |  | **59.8** |  |  |  |  |
| HumanEval+ (0-shot greedy pass@1) | **55.5** |  |  |  |  |  |
| MBPP sanitized (3-shot greedy pass@1) |  |  | **69.3** |  |  |  |
| MBPP+ (0-shot greedy pass@1) |  |  | **65.3** |  |  |  |
| **Commonsense understanding** |  |  |  |  |  |  |
| Arc-Challenge (25-shot) |  |  | **89.2** |  |  |  |
| Hellaswag (10-shot) | **83.2** |  |  |  | *84.2* |  |
| Winogrande (5-shot) | **80.5** |  |  |  | *74.3* |  |
| PIQA (0-shot) | **82.2** |  |  |  | *81.8* |  |
| OpenbookQA (0-shot) | **47.2** |  |  |  |  |  |

Table 5: Accuracy of Nemotron-H-8B-Base versus existing SoTA models and a Transformer (Nemotron-T-8B-Base) trained on exactly the same data. Likelihood-based evaluations of the Gemma 3 model are based on the Gemma 3 report \[17\], all other numbers are run by us. We bold the highest accuracy in each row, excluding italicized numbers.

We observe similar accuracy results for Nemotron-H-8B-Base compared to Qwen-2.5-7B-Base and Llama-3.1-8B-Base (Table 5). Out of the 15 tasks used for evaluation, Nemotron-H-8B-Base, Qwen-2.5-7B-Base, and Llama-3.1-8B-Base achieve the highest accuracy of the three models on 7, 8, and 0 tasks respectively. Nemotron-H-8B-Base is particularly strong on commonsense understanding tasks, achieving the highest accuracy on 4 out of 5 tasks in this category. As above, we also include comparisons to a larger model, Gemma-3-12B-Base \[17\]; Nemotron-H-8B-Base is competitive with the larger model.

Table 5 additionally includes the largest apples-to-apples comparison of a hybrid Mamba-Transformer and pure Transformer model to date (Nemotron-H-8B-Base versus Nemotron-T-8B-Base). Nemotron-H-8B-Base reaches higher accuracy than the Transformer trained on exactly the same data on 7 out of 15 tasks, and is within one point on an additional 4 tasks. Overall, this experiment shows that hybrid models can reach equal or better accuracy compared to Transformer models when trained at state-of-the-art scales.

![](images/c93b89024e4cbca9ff2a62edc75406405acb930b9ee65a350f9472f230720fbf.webp)

Figure 7: MMLU-Pro accuracy versus inference throughput (normalized by number of GPUs used) for Nemotron-H-8B-Base compared to existing similarly-sized Transformer models.

## 2.6 Inference Speed

Due to the reduction in self-attention layers, Nemotron-H-8B/56B-Base provide inference-time speedups compared to the alternative Transformer models in Tables 4 and 5 above. To quantify these speedups, we plot the MMLU-Pro accuracy versus inference throughput for Nemotron-H-56B-Base and similarly-sized Transformer models in Figure 1 and for Nemotron-H-8B-Base and relevant baselines in Figure 7. We use an input sequence length of 65536 and ask the models to generate 1024 output tokens. We use an initial Megatron-LM implementation for Nemotron-H inference and vLLM v0.7.3[^12] for baselines. In these experiments, we try to maximize per-GPU inference throughput by using as large a batch size as possible, and we run all experiments on NVIDIA H100 GPUs. We report results normalized by the number of GPUs used (i.e., output tokens per second per GPU).

In the setting described above, Nemotron-H-56B-Base can generate 2.4$\times$ more output tokens per second per GPU compared to Qwen-2.5-72B and Llama-3.1-70B (and 2.9$\times$ more after distillation to Nemotron-H-47B-Base, see §3). Compared to Llama-3.1-405B, Nemotron-H-56B-Base achieves 19.6$\times$ higher throughput. Similar to the larger models, Nemotron-H-8B-Base is also faster to infer than corresponding Transformer models. As shown in Figure  7, on longer contexts, we measure a 1.8$\times$ and 3$\times$ speedup compared to Qwen-2.5-7B and Llama-3.1-8B. Inference speedups are a byproduct of two factors: a) constant computation in the Mamba-2 layers as opposed to linear computation in self-attention layers, b) lower memory footprint from Mamba-2 layers facilitates using higher batch sizes, increasing efficiency. We expect further optimizing Nemotron-H inference to lead to additional speedups compared to Transformers, which have been heavily optimzed over the last couple of years.

# 3 Compression and Distillation

Efficient deployment of LLMs often requires tailoring the model architecture to specific constraints imposed by hardware. In this section, we describe the pruning and distillation process used to compress the 56B model to 47B parameters with the goal of running longer context inference on the NVIDIA GeForce RTX 5090 GPU (storing the weights of a 56B parameter model in FP4 precision on a RTX 5090 GPU with 32GiB of memory will require 29.5GiB, leaving only 2.5GiB for KV cache and activation buffers). We introduce a novel model compression framework called MiniPuzzle that combines the simplicity of Minitron \[76, 60\] with the versatility of Puzzle \[8\]. Our approach uses roughly 300$\times$ fewer tokens to obtain a 47B model compared to training from scratch. Our compressed 47B model achieves a 1.2$\times$ inference speedup (Figure 1) while achieving accuracy on par with the original 56B model.

## 3.1 MiniPuzzle Overview

![](images/80fd7af333132303d8d776d6ad3cdb57f7674804a1829dafafa1cb8ff6706013.webp)

Figure 8: MiniPuzzle’s optimization process: a) estimate layer and FFN importance scores, b) search for the best model candidates using the conditional Neural Architecture Search (NAS) framework, considering the 32GiB GPU memory constraint, c) select the best candidate with lightweight distillation and recover the accuracy lost due to pruning with longer distillation.

MiniPuzzle combines lightweight pruning with neural architecture search (NAS) to produce efficient compressed models that meet specific target deployment constraints. Figure 8 provides a high-level overview of the framework. MiniPuzzle’s optimization process consists of three stages: a) importance estimation (§3.2), b) conditional NAS (§3.3), and c) knowledge distillation (§3.4).

## 3.2 Importance Estimation

MiniPuzzle first collects importance or sensitivity scores for each model component (e.g., layers, FFN neurons) to help decide which components to remove; this is the *importance estimation* phase. The scores computed in this phase are used to decide which model components can be pruned. We note that sensitivity analysis based on gradient information is typically impractical at modern LLM scale \[60\]; instead, we rely on a lightweight strategy that uses only on forward passes. In this work, we use a simplified approach that works well in our ablation studies: a) prune layers, and b) prune FFN hidden dimensions (effectively neurons). We also experimented with pruning Mamba heads and Mamba head dimension; unfortunately, both axes caused severe accuracy degradation (particularly head dimension pruning).

We now describe how we compute the importance of each layer and FFN neuron.

#### Layer importance.

We use the scoring method from Puzzle to estimate the importance of each layer in the model. Given an input tensor, layer importance is computed as the Mean Squared Error (MSE) between the intermediate activation tensor just before the LM head of the full model and the same activation tensor for a model with the particular layer removed. We average these rankings over a small random subset of the training data (128 samples in our case) to obtain a reliable estimate of importance that takes into account sample variability.

![](images/836ea8b3c6f6d64320bbd513f613f2bff982f065b6117469533d4be7c0e39812.webp)

Figure 9: Layer importance measured as the MSE between the full model and a model with that layer removed, averaged over a small training subset. Vertical dotted lines indicate layer types: self-attention (green), FFN (blue), and Mamba-2 (red).

Figure 9 plots average importance scores of each layer in Nemotron-H-56B-Base. The green, blue and red dotted lines correspond to self-attention, FFN and Mamba layers. We notice from the figure that the 56B model follows a typical pattern observed in Minitron: the most important layers are concentrated at the beginning and end of the model. Additionally, MSE importance reveals that even though the 56B model only has 10 self-attention layers, some self-attention layers are ranked among the least important, particularly the 84th (7th self-attention layer). However, layers 40, 51, 62 and 73 seem to be more important compared to the other layers in their immediate vicinity.

#### FFN importance.

FFN layers internally are composed of two linear operators with a non-linear activation in between: $$\operatorname{FFN}(\mathbf{X}) = \delta\bigg(\mathbf{X} \cdot \boldsymbol{W}^{T}_{1}\bigg) \cdot \boldsymbol{W}_{2}.$$ Here, $\mathbf{X}$ denotes the input, and $\boldsymbol{W}_{1}$ and $\boldsymbol{W}_{2}$ are the two associated weight matrices in the FFN layer. $\boldsymbol{W}_{1}, \boldsymbol{W}_{2} \in \mathbb{R}^{d_{ffn}\times d_{model}}$, where $d_{model}$ and $d_{ffn}$ are the model hidden dimension and FFN hidden dimension respectively (Table 1). $\delta(\cdot)$ refers to the non-linear activation function (squared ReLU in this work).

Following the same procedure as Minitron, we compute the importance of each neuron in the first linear operator of each FFN layer by examining the set of outputs it produces. We use a small calibration dataset of 1024 samples for this purpose. Formally, we compute each neuron’s importance score by aggregating its outputs given an input batch $X$: $$F_{\text{neuron}}^{(i)} = \sum_{\mathbf{B,S}} \delta\bigg(\mathbf{X} \big(\boldsymbol{W}_{1}^{i}\big)^T\bigg).$$ Here, $\boldsymbol{W}_{1}^{i}$ refers to the $i^\text{th}$ row of the weight matrix $\boldsymbol{W_{1}}$. $\sum_{\mathbf{B, S}}$ refers to aggregation along the batch and sequence dimensions. We use the `mean` and `l2-norm` aggregation functions along the batch and sequence dimensions, following the observations in the Minitron paper \[60\]. For a sequence of scores $\mathbf{S}$, `mean` aggregation is defined as $\frac{1}{n}\sum_{i=1}^{n}|\mathbf{S}_i|$, and `l2-norm` is $\sqrt{\sum_{i=1}^{n}\mathbf{S}_i^2}$.

## 3.3 Conditional NAS

MiniPuzzle’s conditional NAS utilizes the importance scores of every layer and FFN neuron (computed as described in §3.2) to identify architectures that meet memory constraints while preserving the most critical components. This process allows us to efficiently explore the vast search space of possible layer configurations, and consists of three steps:

![](images/2023b6286f620d4bfff8fc206ac936633b4825726fb273d525c96186c95984dc.webp)

Figure 10: Average benchmark score for pruned candidates with different memory budgets. Each dot represents a different candidate, i.e., model with different set of layers pruned with respect to how much memory it consumes. The green dotted line marks the upper memory limit we consider and the dots marked with red circles are the candidates selected for further distillation.

![](images/ae8965f3f8b50b076ef6c229ea1c72c587cd038bc2ecd5dbae5490060d34e0d7.webp)

Figure 11: Pruned layers for the top three candidates. Each row represents a candidate, with dots indicating dropped layers. Vertical dotted lines denote layer types: green for self-attention, blue for FFN, and red for Mamba.

1.  **Pruned candidate enumeration.** We iterate over a grid of possible layer counts for each layer type (i.e., number of self-attention, FFN, and Mamba-2 layers), and FFN hidden dimension (24576, 25600, …, 32768). For each target layer count and FFN hidden dimension size, we select the top layers and neurons based on their respective importance scores (see §3.2 for details on importance estimation) and realize the corresponding architecture; i.e., we drop the irrelevant layers and prune all FFN layers to the same target width. Only architectures that meet the target memory constraint of less than 31.7 GiB (computed as the total memory required for FP4 inference on a context of size 1 million tokens) are retained, resulting in around 400 candidate architectures.

2.  **Architecture ranking.** We score the candidate architectures using a lightweight metric that compares them to the parent model (Nemotron-H-56B-Base) on a small validation corpus with 1 million tokens. Specifically, we use two different scores to estimate the quality of each candidate model: a) next-token accuracy which computes how often the child model correctly predicts the next ground-truth token, and b) next-token parent agreement which computes how often the child model agrees with the parent model about the greedy prediction of the next token. We rank all candidate architectures using both scoring metrics, and retain the top 130 performers.

3.  **Candidate selection.** We now refine the set of ranked architectures from 130 to a manageable 3 by benchmarking them on a subset of evaluation tasks. The first column of Table 6 lists the tasks we use to evaluate the final 3 candidates. We use the average scores across all these tasks for evaluation. Figure 10 plots the average benchmark scores for all 130 candidates, and Figure 11 illustrates the specific layers dropped by all three candidates. Candidates 1 and 2 achieve the highest benchmark scores and drop similar layers. Candidate 3, which drops a slightly different set of layers, performs significantly worse after pruning. However, we include it here to study the extent to which distillation can compensate for the loss.

## 3.4 Retraining with Distillation

To recover the accuracy lost due to pruning, the model undergoes continued training. Recent work has demonstrated that distilling knowledge from the original model to the pruned model outperforms conventional fine-tuning (as shown in Minitron and Puzzle); we thus adopt logit-based distillation for continued training, employing forward KL divergence loss exclusively during the accuracy recovery phase (see §3 of the Minitron paper for more details on the distillation loss formulation).

Following the initial candidate selection process described in §3.3, we perform short distillation of the top 3 candidates using $\sim$7B tokens, with the 56B model as the teacher. We observe from our experiments that this step is crucial for picking the best possible final candidate. Table 6 details the benchmark scores for the 3 candidates before and after short distillation. The most accurate candidate (averaged across all benchmarks) of the three is chosen for an extended distillation run using 63 billion tokens to produce the final 47B model; in our case, Candidate 2 performs best, as shown in Table 6. We observe that the choice of the final candidate varies based on the ultimate objective; for instance, prioritizing accuracy in coding tasks versus commonsense reasoning tasks. All distillation runs use FP8 precision, a softmax temperature of 1.0, which controls the softness of the probability distribution during knowledge distillation \[28\], sequence length of 8192, and a batch size of 768 samples.

| **Benchmark** |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|
| MMLU | 84.2 | **81.5** $\rightarrow$ **83.7** | 80.8 $\rightarrow$ 83.2 | 81.3 $\rightarrow$ 83.6 |
| Commonsense understanding (average) | 67.6 | 64.2 $\rightarrow$ 66.6 | 63.8 $\rightarrow$ **67.2** | **64.5** $\rightarrow$ 66.8 |
| GSM8k | 91.4 | **67.9** $\rightarrow$ 89.2 | 60.7 $\rightarrow$ **91.1** | 19.5 $\rightarrow$ 90.5 |
| Code (average) | 67.0 | 52.0 $\rightarrow$ 64.9 | **52.7** $\rightarrow$ 64.6 | 23.0 $\rightarrow$ **64.9** |
| AVERAGE | 70.6 | **63.3** $\rightarrow$ 69.3 | 62.1 $\rightarrow$ **69.6** | 53.7 $\rightarrow$ 69.5 |

Table 6: Comparison of benchmark scores for pruned candidates before and after lightweight distillation. Scores might be slightly different to those presented in Table 4 due to minor differences in evaluation settings and averages over different sets of tasks.

## 3.5 Results

Using the MiniPuzzle approach, we efficiently compress the 56B model to 47B parameters by pruning full layers (depth) and FFN hidden dimension size, improving inference speed and enabling longer-context inference on a 32GiB NVIDIA GeForce RTX 5090 GPU. The 47B model retains half the self-attention layers of 56B (5 instead of 10), along with 44 Mamba-2 layers (down from 54) and 49 FFN layers (down from 54). Additionally, the FFN intermediate size was pruned from 32768 to 30720. As shown in Figure 1 and Table 4, the resulting 47B model achieves a 1.2$\times$ faster inference on long contexts and near-lossless accuracy on benchmarks while requiring roughly $300\times$ fewer tokens compared to training from scratch.

# 4 Vision-Language Models

In this section, we introduce Nemotron-H-8B-VLM and Nemotron-H-56B-VLM, which are built on Nemotron-H-8B-Instruct and Nemotron-H-56B-Base. Vision-Language Models (VLMs) are generally recommended to be built on aligned models to enhance instruction-following capabilities \[15\]. In this work, we chose to build Nemotron-H-8B-VLM and Nemotron-H-56B-VLM on Nemotron-H-8B-Instruct and Nemotron-H-56B-Base (since Nemotron-H-56B-Instruct was unavailable). Both Nemotron-H-8B-VLM and Nemotron-H-56B-VLM have been used as the base models for building Cosmos-Reason1 \[62\], a family of frontier reasoning models for physical AI.

## 4.1 Model Architecture

In previous studies, VLMs were constructed by integrating a text-only LLM with a vision encoder. Two prevalent architectures for this integration are the decoder-only architecture \[44\] and the cross-attention-based architecture \[3\]. We use the decoder-only NVLM-D architecture \[15\] due to its simplicity, parameter efficiency, ability to process high-resolution image inputs, and unified handling of multiple modalities by mapping non-text tokens (e.g., images, audio, videos) into the same embedding space as text tokens. Nemotron-H-VLM comprises a vision encoder, a projector (a two-layer FFN), and the Nemotron-H LLM backbone.

#### Vision encoder.

For both the 8B and 56B VLMs, we use InternViT-300M-V2.5 \[12\] as the vision encoder. It processes static 448$\times$448 pixel images as input with patch size 14$\times$14, and generates 1024 visual tokens in total. Each visual token is represented by a 1024-dimensional vector. Following the NVLM design \[15\], we dynamically resize the input image to the closest predefined aspect ratio $\{a~:~b\}$ ($a$ and $b$ are integers) based on its resolution and segment it into $a\times b\le$ 12 tiles[^13], each corresponding to a 448$\times$448-pixel image tile. To preserve global context, we also generate a thumbnail 448$\times$448 tile, which is a scaled-down version of the whole image. For example, given a 1920×1080 image, the closest predefined aspect ratio is $3:2$. The image is resized to 1344×896 and divided into $3\times2+1=7$ tiles, including one thumbnail tile.

To reduce processing overhead for the LLM, we downsample 1024 tokens to 256 by grouping four neighboring image tokens and concatenating them along the channel dimension. The image tokens from multiple tiles are concatenated with an interleaved tile ID tag in raw text format, which gives the downstream LLM information about the dynamic tiling structure; we find this is crucial to improving accuracies on various vision-language benchmarks. For more details, see the NVLM technical report \[15\]. The concatenated visual tokens are processed by a two-layer FFN block, which maps each visual token into the text token embedding space. These embeddings are then fed into the LLM backbone.

## 4.2 Training Method and Data

Following NVLM \[15\], Nemotron-H-VLM is trained in two stages:

1.  **VL pre-training.** We train only the two-layer FFN for modality alignment while keeping both the Nemotron-H backbone and vision encoder frozen.

2.  **VL SFT.** We fine-tune the vision encoder, FFN projector, and Nemotron-H backbone end-to-end on various task-oriented SFT data.

For VL pre-training, we utilize a large and diverse image-text pre-training dataset from NVLM \[15\], including captioning \[42, 72, 64, 39\], visual question answering (VQA) on natural image \[24, 36\], visual chart \[31\] and document understanding \[51\], optical character recognition (OCR) \[58\] and scene-text recognition \[82\], and visual math reasoning \[43\] data. Overall, our VL pre-training dataset consists of 130 million samples. We apply careful sanitization to remove any potentially harmful content.

For VL SFT, we leverage diverse and high-quality datasets from NVLM \[15\] and Eagle2 \[40\]. In addition to the previously mentioned categories, the dataset also includes knowledge-based VQA \[52\], visual reasoning \[30\], science-related VQA \[47\], and visual instruction-following data. Overall, our VL SFT dataset consists of 6 million image-text samples. Dai et al. \[15\] and Li et al. \[40\] have more details.

| **Task**    |          |          |          |
|:------------|:--------:|:--------:|:--------:|
| MMMU (val)  | **51.3** |   44.8   |   51.1   |
| MathVista   |   62.5   |   61.7   | **63.8** |
| ChartQA     |   84.8   | **85.4** |   84.9   |
| AI2D        |   89.6   |   90.9   | **91.0** |
| OCRBench    |   840    | **847**  |   836    |
| TextVQA     |   76.2   | **76.4** |   76.1   |
| RealWorldQA | **62.2** |   60.9   |   60.6   |
| DocVQA      |   90.6   | **91.3** |   91.2   |

Table 7: Evaluation of Nemotron-H-8B-VLM on vision-language benchmarks. We compare to the VLMs built with Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct using the same training recipe.

| **Task**    |          |          |                 |
|:------------|:--------:|:--------:|:---------------:|
| MMMU (val)  |   63.6   | **65.1** | 62.6$^\text{†}$ |
| MathVista   | **70.7** |   70.5   | 66.7$^\text{†}$ |
| ChartQA     | **89.4** |   88.9   |      86.0       |
| AI2D        |   94.7   | **94.9** |      94.2       |
| OCRBench    |   862    | **869**  |       853       |
| TextVQA     |   81.1   | **83.5** |      82.1       |
| RealWorldQA |   68.4   | **71.4** |      69.7       |
| DocVQA      | **93.2** |   92.0   |      92.6       |

Table 8: We evaluate Nemotron-H-56B-VLM on a range of vision-language benchmarks, and compare it to a VLM built using Qwen2.5-72B-Instruct with the same training recipe. We also compare with NVLM-1.0-D 72B, a previous state-of-the-art VLM developed by NVIDIA. $^\text{†}$We evaluate NVLM-1.0-D 72B on MMMU and MathVista using VLMEvalKit \[21\]; this is the same evaluation setup used for other models and yields better results than the official numbers.

## 4.3 Vision-Language Benchmark Results

We evaluate Nemotron-H-8B-VLM and Nemotron-H-56B-VLM on a comprehensive set of vision-language benchmarks, including MMMU \[88\], MathVista \[48\], ChartQA \[53\], AI2D \[34\], OCRBench \[46\], TextVQA \[74\], RealWorldQA \[87\], and DocVQA \[54\]. These benchmarks assess a broad range of capabilities such as multimodal reasoning, mathematical reasoning in visual contexts, natural image understanding, scene-text recognition, chart & document understanding, real-world perception, and OCR.

We compare Nemotron-H-8B-VLM with VLMs built on LLaMA-3.1-8B-Instruct and Qwen2.5-7B-Instruct, using the same training methodology and dataset. As shown in Table 7, Nemotron-H-8B proves to be a strong LLM backbone for developing best-in-class VLMs. We further compare Nemotron-H-56B-VLM with NVLM-1.0-D \[15\] and the VLM built with Qwen2.5-72B-Instruct using the same training recipe in Table 8. Nemotron-H-56B-VLM achieves state-of-the-art results, demonstrating superior quality compared to previous models.

# 5 Nemotron-H Reasoning Models

## 5.1 Nemotron-H Vs. Transformer Model Alignment

We first study the extent to which our hybrid Mamba-Transformer models can be effectively post-trained into instruction-tuned and long-context variants. We conducted experiments on Transformer (Nemotron-T-8B-Exp-Base) and hybrid (Nemotron-H-8B-Exp-Base) models pretrained on identical data resulting in two models with very similar pretraining performance as seen in Table 9.

| **Task**                     |          |          |
|:-----------------------------|:--------:|:--------:|
| MMLU (5-shot)                | **70.3** |   69.9   |
| GSM8k                        | **64.8** |   64.1   |
| MBPP+ (0-shot greedy pass@1) |   53.7   | **54.5** |
| PIQA (0-shot)                |   81.1   | **82.8** |
| OpenBookQA (0-shot)          |   45.4   | **46.2** |

Table 9: Comparison of Transformer and hybrid base models on selected tasks.

We then post-trained both base models into instruction-tuned variants, Nemotron-T-8B-Exp-Instruct and Nemotron-H-8B-Exp-Instruct using a multistage training procedure. In `stage1`, we perform supervised fine-tuning (SFT) on a blend of 6 million samples including code, math, and general instruction-following tasks. To improve long-context performance, we include training on extended conversations up to 512k tokens by concatenating shorter samples. We further enhance context by inserting references to earlier turns and introducing semantically related segments across the conversation. This improves RULER \[29\] scores even at shorter context lengths (e.g., 128k).

In `stage2`, we switch to preference tuning using offline RPO \[79\] on general-domain prompts. We then perform an additional RPO round focused on narrow instruction following, following IFEval \[91\] style prompts. Samples are randomly extended to 32k tokens using conversations from `stage1`, preserving long-context capabilities.

In `stage3`, we apply on-policy RPO, generating both preferred and dispreferred completions using the `stage2` checkpoint. We incorporate safety data from AEGIS2.0 \[23\] and increase reward scaling, which improves performance on downstream benchmarks.

We experimented with multiple rounds of iterative offline RPO and DPO. Both yielded similar outcomes; we report results for the best model from either method. The best Transformer model used three RPO rounds; the best hybrid model used two DPO rounds.

Table 10 shows the results. These findings support that hybrid Mamba-Transformer models can be post-trained to match or exceed Transformer performance.

| **Benchmark**            |          |          |
|:-------------------------|:--------:|:--------:|
| MT-Bench                 |   7.9    | **8.0**  |
| MMLU (0-shot generative) | **68.0** |   67.4   |
| MBPP+                    |   65.6   | **66.9** |
| MATH                     | **68.8** |   68.5   |
| IFEval Prompt            |   74.3   | **74.7** |
| IFEval Instruct          |   81.8   | **82.1** |
| BFCL (V2)                |   64.3   | **65.4** |

Table 10: Comparison of instruction-tuned Transformer and hybrid models on alignment benchmarks.

## 5.2 Training Nemotron-H Reasoning Models

Following the pilot study in which we found that mamba2-hybrid models and pure transformer models have similar post-training properties we proceed to train our Nemotron-H 8B Reasoning and Nemotron-H 47B Reasoning models.

### 5.2.1 Supervised Finetuning Stages

The training pipeline began with supervised fine-tuning (SFT), using curated examples that include explicit reasoning traces—enclosed in `<think>...</think>` tags—to guide the model through step-by-step problem-solving before reaching a final answer. These traces often represent multiple possible solution paths and encourage the model to explore alternatives and iterate, improving accuracy. However, the added verbosity also increases inference cost, especially for longer traces. To balance this, we introduced paired examples with the reasoning stripped out, allowing the model to learn when and how to respond directly. This dual-format training helps the model adapt fluidly to different reasoning requirements.

#### Stage 1: Mastering Math, Code and Science Reasoning

The first phase of fine-tuning focused on math, science, and coding—domains where explicit reasoning is especially valuable. The training data here used a 5:1 ratio of reasoning to non-reasoning samples, and some of these examples are available publicly in the Llama-Nemotron-Post-Training-Dataset.

#### Stage 2: Expanding Instructional Coverage, Dialogue and Safety

The second phase shifted toward instruction following, safety alignment, and multi-turn dialogue—while continuing to sample from Stage 1 to retain strong STEM performance. This dataset was more compact—about 10× smaller—and offered a balanced mix of reasoning and non-reasoning samples. This helped the model generalize across a broader range of tasks while improving control over reasoning mode switching.

### 5.2.2 Long-Context Training

In order to improve long-context capabilities, we do additional training on an augmented version of our Stage 2 blend, consisting of samples up to 512k tokens each. The samples in this extended blend are created by concatenating the original Stage 2 SFT conversations, as well as adding several additional types of turns, with the goal of improving the long-range memory of the model. The added turns are constructed as follows:

1.  **Long-range references to existing conversations.** A random short conversation that appears earlier in the concatenated sample is selected; we then generate follow-up user queries that explicitly references this turn sequence by topic (e.g., “In the part of our conversation where we discussed modern authors...”). Both the referencing questions and answers are generated with DeepSeek-R1 \[18\] These reference pairs are inserted throughout conversations in both the reasoning and non-reasoning subsets of the data blend (see Figure 13). This method does not require relying on the generator model’s long context understanding, as we only need the referenced conversation as context.

2.  **Multi-turn references** In addition to turns referencing conversations from the short blend, we also generate multiple turns with a unified topic that may reference each other. Topics for these sequences are chosen as a combination of 3 random keywords. We then generate multiple follow-up turns that each reference one or more of these segments, requiring the model to determine which of these related segments is being referred to. All of these turns are then inserted randomly thoughout the extended conversations (see Figure 13). Similarly to the previous type, this does not require a long-context generator.

3.  **Document aggregation QA.** A user turn embeds a long document (up to 32k tokens) drawn from the pre-training data. The turn is followed by several questions whose answers require integrating information scattered across the long document.

4.  **Common-word retrieval with distractors.** To target the RULER “common-words” subtask, we insert user turns that list 30-80k tokens comprising a list of keywords interleaved with random distractors. The assistant is asked to return the $n$ most frequent words. This specialised task is used only in the non-CoT subset. It is created without the use of a language model.

We find that hybrid models can learn to operate on higher context length within just a few hundred steps of training on these 512k-token extended blends. We evaluated this capability using the RULER \[29\] benchmark in non-reasoning mode, with the model achieving an 83% RULER score on 128k sequence length after this stage.

![](images/31f2169fcf69491524df89c0ad1dccdf0e185c17f8c6bb3fd6bcd43391c81b74.webp)

### 5.2.3 Reinforcement Learning with GRPO

After SFT, we applied Group Relative Policy Optimization (GRPO) in multiple phases \[71\]. Each phase targeted specific skills—like instruction following or tool use—by creating task-specific datasets with automatic verifiers, followed by broader fine-tuning with a general reward model.

#### Instruction-Following Tuning

To strengthen instruction adherence, we sampled 16,000 prompts from the LMSYS Chat dataset and paired them with IFEval-style instructions. A rule-based verifier scored outputs based on how well they satisfied each instruction, creating a reward signal that prioritized following directions with precision. We have used TRT-LLM backend for policy rollouts. IFEval RL experiments provided significant boost to IFEval capabilities while the rest of the benchmarks fluctuated slightly requiring careful checkpoint selection. We have used a learning rate of $1\mathrm{e}{-6}$ which showed consistent improvement in instruction following capabilities without regressions in other model capabilities.

#### General Helpfulness via Reward Model

In the final RL phase, we introduced a Qwen-32B-based reward model (scoring 92.8 on RewardBench) to improve overall response helpfulness. We trained using GRPO and prompts from HelpSteer2 \[85\]. This final stage led to noticeable gains in output quality.

### 5.2.4 Controlled Reasoning Inference

Inference-time behavior can be customized using simple control tags in the system prompt:

- `` {`reasoning': True} `` triggers reasoning mode

- `` {`reasoning': False} `` triggers direct-answer mode

- Omitting the tag lets the model choose

Our Jinja chat template detects these control strings and modifies the assistant’s response accordingly. When `` {`reasoning': True} `` is present, the response is prefixed with `Assistant:<think>\n`, indicating the start of a reasoning trace. When `` {`reasoning': False} `` is found, the response is prefixed with `Assistant:<think></think>`, signaling a non-reasoning response. This mechanism resulted in near 100% control of reasoning or non-reasoning modes.

## 5.3 Results

### 5.3.1 Nemotron-H-47B-Reasoning-128K

Across benchmarks in math, coding, science, tool use, and dialogue, **Nemotron-H-47B-Reasoning-128K** achieves accuracy on par with or better than Llama-Nemotron Super 49B V1.0, and outperforms Qwen3 32B on all non-coding benchmarks. The model supports post-training quantization of all linear layers, enabling efficient deployment with minimal accuracy loss. We also provide the quantized checkpoint and its corresponding results to demonstrate effectiveness in practical settings.

| **Benchmark**      |      |          |          |          |
|:-------------------|:----:|:--------:|:--------:|:--------:|
| AIME25             | 53.0 |   54.2   |   54.2   | **55.8** |
| MATH500            | 96.6 |   96.2   | **96.8** |   91.4   |
| GPQA-D             | 65.1 | **65.7** |   64.6   |   65.2   |
| MBPP               | 90.2 |   91.8   |   91.9   | **95.5** |
| MBPP_PLUS          | 75.1 |   79.9   |   79.9   | **81.5** |
| LCB                | 41.2 |   50.2   |   53.4   | **64.2** |
| BFCL               | 72.7 |   72.9   | **73.2** |   71.3   |
| IFEVAL-Prompt      | 81.8 | **84.5** |   84.5   |   83.9   |
| IFEVAL-Instruction | 87.4 | **89.7** |   89.6   |   88.6   |
| Arena Hard         | 85.0 |   85.0   |   80.5   | **93.8** |

Table 11: Comparison of benchmark performance across multiple model variants. Best scores per row are shown in bold.

### 5.3.2 Nemotron-H-8B-Reasoning-128K

#### Checkpoint merging

We observed that the smaller 8B model struggled on internal safety benchmarks. To address this, we opted for checkpoint interpolation \[86\], blending in an earlier RL checkpoint aligned from a safer long-context extended checkpoint. Checkpoint interpolation is performed by linearly interpolating model weights: $(1-\alpha) * w_{model1} + \alpha * w_{model2}$. We experimented with a parameter sweep over $\alpha$ values from 0.1 to 0.9 in increments of 0.1, and found that values around 0.5 offered a good trade-off between reasoning capabilities and safe behavior.

Across benchmarks in AIME25, science, tool use, and instruction-following, **Nemotron-H-8B-Reasoning-128K** achieves accuracy on par with or better than Llama-Nemotron Nano 8B V1.0. The model supports post-training quantization of all linear layers, enabling efficient deployment with minimal accuracy loss. We also provide the FP8 quantized checkpoint and its corresponding results to demonstrate effectiveness in practical settings.

| **Benchmark**      |          |          |          |     |
|:-------------------|:--------:|:--------:|:--------:|:---:|
| AIME25             |   51.4   | **51.7** |   46.7   |     |
| MATH500            | **94.8** |   94.0   |   94.0   |     |
| GPQA-D             |   53.5   | **55.1** |   54.5   |     |
| MBPP               |   84.1   |   86.0   | **86.2** |     |
| MBPP_PLUS          |   71.4   | **74.1** |   73.3   |     |
| LCB                | **52.6** |   49.5   |   44.8   |     |
| BFCL               |   63.6   |   68.8   | **70.6** |     |
| IFEVAL-Prompt      | **71.8** |   71.4   |   71.5   |     |
| IFEVAL-Instruction |   79.3   |   79.6   | **79.9** |     |

Table 12: Comparison of benchmark performance across multiple 8B model variants. Best scores per row are bolded.

# 6 Conclusions

The Nemotron-H family of models demonstrates that hybrid model architectures can offer the best of both worlds: comparable to state-of-the-art Transformer models in terms of capabilities while offering improved inference speed. We find the Nemotron-H base models offer either better or on-par accuracy compared to other similarly-sized state-of-the-art open-sourced Transformer models (e.g., Qwen-2.5-7B/72B and Llama-3.1-8B/70B), while being up to 3$\times$ faster at inference. We also find these base models can be adapted to yield effective VLMs as well as instruction-tuned models. Additionally, both our FP8-based training recipe and MiniPuzzle can be used to reduce the cost of creating these models.

We have released the Nemotron-H base checkpoints described in this paper with support in Hugging Face and NeMo to facilitate further research:

- **Nemotron-H-56B-Base.** [Hugging Face](https://huggingface.co/nvidia/Nemotron-H-56B-Base-8K) and [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/nemotron-h-56b-base-8k).

- **Nemotron-H-47B-Base.** [Hugging Face](https://huggingface.co/nvidia/Nemotron-H-47B-Base-8K) and [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/nemotron-h-47b-base-8k).

- **Nemotron-H-8B-Base.** [Hugging Face](https://huggingface.co/nvidia/Nemotron-H-8B-Base-8K) and [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/nemotron-h-8b-base-8k).

Nemotron-H Reasoning checkpoints described are also available in Hugging Face:

- **Nemotron-H-47B-Reasoning.** [Hugging Face](https://huggingface.co/nvidia/Nemotron-H-47B-Reasoning-128K).

- **Nemotron-H-8B-Reasoning.** [Hugging Face](https://huggingface.co/nvidia/Nemotron-H-8B-Reasoning-128K).

# Contributors

We thank the following people for their invaluable contributions to Nemotron-H.

**Data.** Abhinav Khattar, Aleksander Ficek, Amala Sanjay Deshmukh, Andrew Tao, Ayush Dattagupta, Brandon Norick\*, Chengyu Dong\*, Dan Su\*, Daria Gitman, Evelina Bakhturina, Igor Gitman, Ilia Karmanov, Ivan Moshkov, Jane Polak Scowcroft, Jarno Seppanen, Jiaxuan You, Jocelyn Huang, John Kamalu\*, Joseph Jennings\*, Jupinder Parmar\*, Karan Sapra, Kateryna Chumachenko, Kezhi Kong\*, Lukas Voegtle, Lindsey Pavao, Markus Kliegl\*, Matvei Novikov, Mehrzad Samadi, Miguel Martinez, Mostofa Patwary\*, Osvald Nitski, Philipp Fischer, Pritam Gundecha, Rabeeh Karimi Mahabadi, Sean Narenthiran, Sanjeev Satheesh\*, Seungju Han, Shrimai Prabhumoye\*, Shubham Pachori, Shubham Toshniwal, Siddhartha Jain, Somshubra Majumdar, Syeda Nahida Akter\*, Timo Roman, Ushnish De, Vahid Noroozi, Vitaly Kurin, Wasi Uddin Ahmad, Wei Du, Yao Xu, Yejin Choi, Ying Lin\*.

**FP8 recipe.** Carlo del Mundo, Dusan Stosic, Eric Chung, Jinze Xue, John Kamalu, Kirthi Sivamani, Mike Chrzanowski\*, Mohammad Shoeybi, Mostofa Patwary, Oleg Rybakov\*, Paulius Micikevicius, Peter Dykas\*, Przemek Tredak, Zhongbo Zhu.

**Model architecture.** Brandon Norick\*, Duncan Riach\*, Roger Waleffe\*, Wonmin Byeon\*.

**Pre-training.** Deepak Narayanan\*, Hongbin Liu, Kunlun Li, Maciej Bala, Michael Andersch, Mikolaj Blaz, Oleg Rybakov, Peter Dykas, Roger Waleffe\*, Sangkug Lym, Selvaraj Anandaraj, Seonmyeong Bak, Slawek Kierat, Szymon Migacz, Xiaowei Ren.

**Infrastructure.** Aaron Blakeman, Aarti Basant, Ashwin Poojary, Brian Butterfield, Christine Harvey, Ding Ma, Dong Ahn, Gargi Prasad, Hui Li, Jason Sewall, Jing Zhang, Jining Huang, Kumar Anik, Maer Rodrigues de Melo, Mohamed Fawzy, Ning Xu, Pasha Shamis, Pierre-Yves Aquilanti, Rahul Kandu, Ruoxi Zhang, Sabrina Kavanaugh, Sergey Kashirsky, Shelby Thomas, Sirshak Das, Sriharsha Niverty, Stefania Alborghetti, Tal Shiri.

**Distillation.** Akhiad Bercovich\*, Ali Taghibakhshi\*, Daniel Korzekwa, Elad Segal\*, Izik Golan\*, Marcin Chochowski\*, Mostofa Patwary, Pavlo Molchanov\*, Ran El-Yaniv, Raviraj Joshi, Roger Waleffe, Saurav Muralidharan\*, Sharath Turuvekere Sreenivas\*, Tomer Ronen\*.

**VLM.** Andrew Tao, Boxin Wang\*, Danny Yin, Fuxiao Liu, Guilin Liu, Guo Chen, Jason Lu, Jon Barker, Lukas Voegtle, Matthieu Le, Mike Ranzinger, Nayeon Lee\*, Philipp Fischer, Song Han, Tuomas Rintamaki, Tyler Poon, Wei Ping\*, Wenliang Dai\*, Zhiding Yu, Zhiqi Li, Zhuolin Yang\*.

**Alignment and long context.** Adithya Renduchintala\*, Ali Taghibakhshi, Ameya Sunil Mahabaleshwarkar\*, Bilal Kartal\*, David Mosallanezhad, Dima Rekesh\*, Ellie Evans, Fei Jia\*, Felipe Sores\*, Gerald Shen\*, Haifeng Qian\*, Hoo Chang Shin, Jiaqi Zeng, Julien Veron Vialard\*, Luis Vega\*, Makesh Narsimhan Sreedhar, Michael Evans, Olivier Delalleau, Prasoon Varshney, Samuel Kriman\*, Shantanu Acharya\*, Soumye Singhal, Tugrul Konuk, Yian Zhang\*, Yoshi Suhara, Zijia Chen.

**Inference.** Helen Ngo\*, Keshav Santhanam\*, Vijay Korthikanti\*.

**Software support.** Adithya Renduchintala, Ali Taghibakhshi, Anna Shors, Ashwath Aithal, Balaram Buddharaju, Bobby Chen, Cyril Meurillon, David Mosallanezhad, Deepak Narayanan, Dmytro Pykhtar, Duncan Riach, Ellie Evans, Fei Jia, Felipe Sores, Gerald Shen, Helen Ngo, Jared Casper, Jimmy Zhang, Keshav Santhanam, Lawrence McAfee, Luis Vega, Michael Evans, Nima Tajbakhsh, Olivier Delalleau, Parth Chadha, Piotr Bialecki, Roger Waleffe, Sahil Jain, Terry Kong, Tyler Poon, Vijay Korthikanti, Yian Zhang, Yoshi Suhara, Zhiyu Li.

**Evaluations and safety.** Ameya Sunil Mahabaleshwarkar\*, Christopher Parisien, David Mosallanezhad\*, Denys Fridman, Eileen Long, Erick Galinkin, Ewa Dobrowolska, Katherine Luna, Leon Derczynski, Marta Stepniewska-Dziubinska, Michael Evans, Roger Waleffe\*, Sanjeev Satheesh\*, Shaona Ghosh, Shrimai Prabhumoye, Suseella Panguluri, Syeda Nahida Akter, Varun Singh.

**Program management.** Joey Conway, Krzysztof Pawelec, Shyamala Prayaga, Swetha Bhendigeri, Trisha Saar.

**Leadership.** Alexis Bjorlin, Andrew Tao\*, Boris Ginsburg\*, Bryan Catanzaro\*, Eric Chung, Jan Kautz, Jonathan Cohen\*, Kari Briski, Misha Smelyanskiy, Mohammad Shoeybi\*, Mostofa Patwary\*, Oleksii Kuchaiev\*, Sharon Clay, Song Han, Timo Roman, Wei Ping\*.

\* Core contributor.

## References

[1] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. , 2023. URL <https://arxiv.org/abs/2305.13245>.

[2] Syeda Nahida Akter, Shrimai Prabhumoye, John Kamalu, Sanjeev Satheesh, Eric Nyberg, Mostofa Patwary, Mohammad Shoeybi, and Bryan Catanzaro. , 2024. URL <https://arxiv.org/abs/2410.12881>.

[3] Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katherine Millican, Malcolm Reynolds, et al. . *Advances in Neural Information Processing Systems*, 35: 23716–23736, 2022.

[4] Loubna Ben Allal, Anton Lozhkov, Elie Bakouch, Gabriel Martín Blázquez, Guilherme Penedo, Lewis Tunstall, Andrés Marafioti, Hynek Kydlíček, Agustín Piqueres Lajarín, Vaibhav Srivastav, Joshua Lochner, Caleb Fahlgren, Xuan-Son Nguyen, Clémentine Fourrier, Ben Burtenshaw, Hugo Larcher, Haojun Zhao, Cyril Zakka, Mathieu Morlon, Colin Raffel, Leandro von Werra, and Thomas Wolf. , 2025. URL <https://arxiv.org/abs/2502.02737>.

[5] Zeyuan Allen-Zhu and Yuanzhi Li. , 2024. URL <https://arxiv.org/abs/2309.14402>.

[6] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, and Charles Sutton. , 2021. URL <https://arxiv.org/abs/2108.07732>.

[7] Iz Beltagy, Matthew E. Peters, and Arman Cohan. , 2020. URL <https://arxiv.org/abs/2004.05150>.

[8] Akhiad Bercovich, Tomer Ronen, Talor Abramovich, Nir Ailon, Nave Assaf, Mohammad Dabbah, Ido Galil, Amnon Geifman, Yonatan Geifman, Izhak Golan, Netanel Haber, Ehud Karpas, Roi Koren, Itay Levy, Pavlo Molchanov, Shahar Mor, Zach Moshe, Najeeb Nabwani, Omri Puny, Ran Rubin, Itamar Schen, Ido Shahaf, Oren Tropp, Omer Ullman Argov, Ran Zilberstein, and Ran El-Yaniv. , 2024. URL <https://arxiv.org/abs/2411.19146>.

[9] Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. , 2019. URL <https://arxiv.org/abs/1911.11641>.

[10] Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario Amodei. , 2020. URL <https://arxiv.org/abs/2005.14165>.

[11] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, et al. , 2021. URL <https://arxiv.org/abs/2107.03374>.

[12] Zhe Chen, Weiyun Wang, Yue Cao, Yangzhou Liu, Zhangwei Gao, Erfei Cui, Jinguo Zhu, Shenglong Ye, Hao Tian, Zhaoyang Liu, et al. . *arXiv preprint arXiv:2412.05271*, 2024.

[13] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. . *ArXiv*, abs/1803.05457, 2018.

[14] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. , 2021. URL <https://arxiv.org/abs/2110.14168>.

[15] Wenliang Dai, Nayeon Lee, Boxin Wang, Zhuolin Yang, Zihan Liu, Jon Barker, Tuomas Rintamaki, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. . *arXiv preprint arXiv:2409.11402*, 2024.

[16] Tri Dao and Albert Gu. , 2024. URL <https://arxiv.org/abs/2405.21060>.

[17] Gemma Team @ Google DeepMind. , 2025. URL <https://arxiv.org/abs/2503.19786>.

[18] DeepSeek-AI. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. *arXiv preprint arXiv:2501.12948*, 2025.

[19] DeepSeek-AI. , 2025. URL <https://arxiv.org/abs/2501.12948>.

[20] DeepSeek-AI. , 2025. URL <https://arxiv.org/abs/2412.19437>.

[21] Haodong Duan, Junming Yang, Yuxuan Qiao, Xinyu Fang, Lin Chen, Yuan Liu, Xiaoyi Dong, Yuhang Zang, Pan Zhang, Jiaqi Wang, et al. . In *Proceedings of the 32nd ACM International Conference on Multimedia*, pp. 11198–11201, 2024.

[22] Steven Feng, Shrimai Prabhumoye, Kezhi Kong, Dan Su, Mostofa Patwary, Mohammad Shoeybi, and Bryan Catanzaro. , 2024. URL <https://arxiv.org/abs/2412.15285>.

[23] Shaona Ghosh, Prasoon Varshney, Makesh Narsimhan Sreedhar, Aishwarya Padmakumar, Traian Rebedea, Jibin Rajan Varghese, and Christopher Parisien. . *arXiv preprint arXiv:2501.09004*, 2025.

[24] Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, and Devi Parikh. . In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pp. 6904–6913, 2017.

[25] Albert Gu and Tri Dao. , 2024. URL <https://arxiv.org/abs/2312.00752>.

[26] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. , 2021. URL <https://arxiv.org/abs/2009.03300>.

[27] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. , 2021. URL <https://arxiv.org/abs/2103.03874>.

[28] Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. , 2015.

[29] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. , 2024. URL <https://arxiv.org/abs/2404.06654>.

[30] Drew A Hudson and Christopher D Manning. . In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pp. 6700–6709, 2019.

[31] Kushal Kafle, Brian Price, Scott Cohen, and Christopher Kanan. . In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pp. 5648–5656, 2018.

[32] Ilia Karmanov, Amala Sanjay Deshmukh, Lukas Voegtle, Philipp Fischer, Kateryna Chumachenko, Timo Roman, Jarno Seppänen, Jupinder Parmar, Joseph Jennings, Andrew Tao, and Karan Sapra. , 2025. URL <https://arxiv.org/abs/2502.04223>.

[33] Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. , 2020. URL <https://arxiv.org/abs/2006.16236>.

[34] Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. . In *ECCV*, 2016.

[35] Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, and Bryan Catanzaro. , 2022. URL <https://arxiv.org/abs/2205.05198>.

[36] Ranjay Krishna, Yuke Zhu, Oliver Groth, Justin Johnson, Kenji Hata, Joshua Kravitz, Stephanie Chen, Yannis Kalantidis, Li-Jia Li, David A Shamma, et al. . *International Journal of Computer Vision*, 123: 32–73, 2017.

[37] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. , 2023. URL <https://arxiv.org/abs/2309.06180>.

[38] Jeffrey Li, Alex Fang, Georgios Smyrnis, Maor Ivgi, Matt Jordan, Samir Yitzhak Gadre, Hritik Bansal, Etash Guha, Sedrick Scott Keh, Kushal Arora, et al. . *Advances in Neural Information Processing Systems*, 37: 14200–14282, 2024.

[39] Junnan Li, Dongxu Li, Caiming Xiong, and Steven Hoi. . In *International Conference on Machine Learning*, pp. 12888–12900. PMLR, 2022.

[40] Zhiqi Li, Guo Chen, Shilong Liu, Shihao Wang, Vibashan VS, Yishen Ji, Shiyi Lan, Hao Zhang, Yilin Zhao, Subhashree Radhakrishnan, et al. . *arXiv preprint arXiv:2501.14818*, 2025.

[41] Opher Lieber, Barak Lenz, Hofit Bata, Gal Cohen, Jhonathan Osin, Itay Dalmedigos, Erez Safahi, Shaked Meirom, Yonatan Belinkov, Shai Shalev-Shwartz, Omri Abend, Raz Alon, Tomer Asida, Amir Bergman, Roman Glozman, Michael Gokhman, Avashalom Manevich, Nir Ratner, Noam Rozen, Erez Shwartz, Mor Zusman, and Yoav Shoham. , 2024. URL <https://arxiv.org/abs/2403.19887>.

[42] Tsung-Yi Lin, Michael Maire, Serge Belongie, Lubomir Bourdev, Ross Girshick, James Hays, Pietro Perona, Deva Ramanan, C. Lawrence Zitnick, and Piotr Dollár. , 2015. URL <https://arxiv.org/abs/1405.0312>.

[43] Adam Dahlgren Lindström and Savitha Sam Abraham. . *arXiv preprint arXiv:2208.05358*, 2022.

[44] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. . *Advances in Neural Information Processing Systems*, 36: 34892–34916, 2023.

[45] Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. . *arXiv preprint arXiv:2305.01210*, 2023. . URL <https://arxiv.org/abs/2305.01210>.

[46] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xucheng Yin, Cheng lin Liu, Lianwen Jin, and Xiang Bai. , 2024. URL <https://arxiv.org/abs/2305.07895>.

[47] Pan Lu, Swaroop Mishra, Tanglin Xia, Liang Qiu, Kai-Wei Chang, Song-Chun Zhu, Oyvind Tafjord, Peter Clark, and Ashwin Kalyan. . *Advances in Neural Information Processing Systems*, 35: 2507–2521, 2022.

[48] Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. . In *International Conference on Learning Representations (ICLR)*, 2024.

[49] Pratyush Maini, Skyler Seto, He Bai, David Grangier, Yizhe Zhang, and Navdeep Jaitly. . In *ICLR 2024 Workshop on Navigating and Addressing Data Problems for Foundation Models*, 2024.

[50] Somshubra Majumdar, Vahid Noroozi, Sean Narenthiran, Aleksander Ficek, Jagadeesh Balam, and Boris Ginsburg. . . URL <https://arxiv.org/abs/2407.21077>.

[51] Andres Marafioti and Hugo Laurencon. , 2024.

[52] Kenneth Marino, Mohammad Rastegari, Ali Farhadi, and Roozbeh Mottaghi. . In *Proceedings of the IEEE/cvf conference on computer vision and pattern recognition*, pp. 3195–3204, 2019.

[53] Ahmed Masry, Do Xuan Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. . *arXiv preprint arXiv:2203.10244*, 2022.

[54] Minesh Mathew, Dimosthenis Karatzas, and CV Jawahar. . In *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision*, pp. 2200–2209, 2021.

[55] Llama Team @ Meta. , 2024. URL <https://arxiv.org/abs/2407.21783>.

[56] Paulius Micikevicius, Dusan Stosic, Neil Burgess, Marius Cornea, Pradeep Dubey, Richard Grisenthwaite, Sangwon Ha, Alexander Heinecke, Patrick Judd, John Kamalu, Naveen Mellempudi, Stuart Oberman, Mohammad Shoeybi, Michael Siu, and Hao Wu. , 2022. URL <https://arxiv.org/abs/2209.05433>.

[57] Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. , 2018. URL <https://arxiv.org/abs/1809.02789>.

[58] Anand Mishra, Shashank Shekhar, Ajeet Kumar Singh, and Anirban Chakraborty. . In *2019 International Conference on Document Analysis and Recognition (ICDAR)*, pp. 947–952. IEEE, 2019.

[59] Niklas Muennighoff, Alexander Rush, Boaz Barak, Teven Le Scao, Nouamane Tazi, Aleksandra Piktus, Sampo Pyysalo, Thomas Wolf, and Colin A Raffel. . *Advances in Neural Information Processing Systems*, 36, 2024.

[60] Saurav Muralidharan, Sharath Turuvekere Sreenivas, Raviraj Joshi, Marcin Chochowski, Mostofa Patwary, Mohammad Shoeybi, Bryan Catanzaro, Jan Kautz, and Pavlo Molchanov. , 2024. URL <https://arxiv.org/abs/2407.14679>.

[61] NVIDIA. , 2024. URL <https://arxiv.org/abs/2406.11704>.

[62] NVIDIA, Alisson Azzolini, Hannah Brandon, Prithvijit Chattopadhyay, Huayu Chen, Jinju Chu, Yin Cui, Jenna Diamond, Yifan Ding, Francesco Ferroni, Rama Govindaraju, Jinwei Gu, Siddharth Gururani, Imad El Hanafi, Zekun Hao, Jacob Huffman, Jingyi Jin, Brendan Johnson, Rizwan Khan, George Kurian, Elena Lantz, Nayeon Lee, Zhaoshuo Li, Xuan Li, Tsung-Yi Lin, Yen-Chen Lin, Ming-Yu Liu, Andrew Mathau, Yun Ni, Lindsey Pavao, Wei Ping, David W. Romero, Misha Smelyanskiy, Shuran Song, Lyne Tchapmi, Andrew Z. Wang, Boxin Wang, Haoxiang Wang, Fangyin Wei, Jiashu Xu, Yao Xu, Xiaodong Yang, Zhuolin Yang, Xiaohui Zeng, and Zhe Zhang. , 2025. URL <https://arxiv.org/abs/2503.15558>.

[63] OpenAI. , 2025. URL <https://openai.com/index/learning-to-reason-with-llms/>.

[64] Vicente Ordonez, Girish Kulkarni, and Tamara Berg. . *Advances in Neural Information Processing Systems*, 24, 2011.

[65] Jupinder Parmar, Shrimai Prabhumoye, Joseph Jennings, Mostofa Patwary, Sandeep Subramanian, Dan Su, Chen Zhu, Deepak Narayanan, Aastha Jhunjhunwala, Ayush Dattagupta, Vibhu Jawa, Jiwei Liu, Ameya Mahabaleshwarkar, Osvald Nitski, Annika Brundyn, James Maki, Miguel Martinez, Jiaxuan You, John Kamalu, Patrick LeGresley, Denys Fridman, Jared Casper, Ashwath Aithal, Oleksii Kuchaiev, Mohammad Shoeybi, Jonathan Cohen, and Bryan Catanzaro. . *arXiv preprint arXiv:2402.16819*, 2024. URL <https://arxiv.org/abs/2402.16819>.

[66] Keiran Paster, Marco Dos Santos, Zhangir Azerbayev, and Jimmy Ba. , 2023.

[67] Guilherme Penedo, Hynek Kydlı́ček, Anton Lozhkov, Margaret Mitchell, Colin A Raffel, Leandro Von Werra, Thomas Wolf, et al. . *Advances in Neural Information Processing Systems*, 37: 30811–30849, 2024.

[68] Qwen. , 2025. URL <https://arxiv.org/abs/2412.15115>.

[69] Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, and Yuxiong He. , 2020. URL <https://arxiv.org/abs/1910.02054>.

[70] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. , 2019. URL <https://arxiv.org/abs/1907.10641>.

[71] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Y Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. *arXiv preprint arXiv:2402.03300*, 2024.

[72] Piyush Sharma, Nan Ding, Sebastian Goodman, and Radu Soricut. . In *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 2556–2565, 2018.

[73] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. , 2020. URL <https://arxiv.org/abs/1909.08053>.

[74] Amanpreet Singh, Vivek Natarajan, Meet Shah, Yu Jiang, Xinlei Chen, Dhruv Batra, Devi Parikh, and Marcus Rohrbach. . In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pp. 8317–8326, 2019.

[75] David R. So, Wojciech Mańke, Hanxiao Liu, Zihang Dai, Noam Shazeer, and Quoc V. Le. , 2022. URL <https://arxiv.org/abs/2109.08668>.

[76] Sharath Turuvekere Sreenivas, Saurav Muralidharan, Raviraj Joshi, Marcin Chochowski, Ameya Sunil Mahabaleshwarkar, Gerald Shen, Jiaqi Zeng, Zijia Chen, Yoshi Suhara, Shizhe Diao, Chenhan Yu, Wei-Chun Chen, Hayley Ross, Oluwatobi Olabiyi, Ashwath Aithal, Oleksii Kuchaiev, Daniel Korzekwa, Pavlo Molchanov, Mostofa Patwary, Mohammad Shoeybi, Jan Kautz, and Bryan Catanzaro. , 2024. URL <https://arxiv.org/abs/2408.11796>.

[77] Dan Su, Kezhi Kong, Ying Lin, Joseph Jennings, Brandon Norick, Markus Kliegl, Mostofa Patwary, Mohammad Shoeybi, and Bryan Catanzaro. , 2024. URL <https://arxiv.org/abs/2412.02595>.

[78] Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. , 2023. URL <https://arxiv.org/abs/2104.09864>.

[79] Shengyang Sun, Yian Zhang, Alexander Bukharin, David Mosallanezhad, Jiaqi Zeng, Soumye Singhal, Gerald Shen, Adithya Renduchintala, Tugrul Konuk, Yi Dong, Zhilin Wang, Dmitry Chichkov, Olivier Delalleau, and Oleksii Kuchaiev. , 2025. URL <https://arxiv.org/abs/2502.00203>.

[80] Shubham Toshniwal, Wei Du, Ivan Moshkov, Branislav Kisacanin, Alexan Ayrapetyan, and Igor Gitman. . *arXiv preprint arXiv:2410.01560*, 2024.

[81] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. , 2023. URL <https://arxiv.org/abs/1706.03762>.

[82] Andreas Veit, Tomas Matera, Lukas Neumann, Jiri Matas, and Serge Belongie. . . URL <https://arxiv.org/abs/1601.07140>.

[83] Roger Waleffe, Wonmin Byeon, Duncan Riach, Brandon Norick, Vijay Korthikanti, Tri Dao, Albert Gu, Ali Hatamizadeh, Sudhakar Singh, Deepak Narayanan, Garvit Kulshreshtha, Vartika Singh, Jared Casper, Jan Kautz, Mohammad Shoeybi, and Bryan Catanzaro. , 2024. URL <https://arxiv.org/abs/2406.07887>.

[84] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. , 2024. URL <https://arxiv.org/abs/2406.01574>.

[85] Zhilin Wang, Yi Dong, Olivier Delalleau, Jiaqi Zeng, Gerald Shen, Daniel Egert, Jimmy J. Zhang, Makesh Narsimhan Sreedhar, and Oleksii Kuchaiev. Helpsteer2: Open-source dataset for training top-performing reward models. *arXiv preprint arXiv:2406.08673*, 2024. .

[86] Mitchell Wortsman, Gabriel Ilharco, Samir Yitzhak Gadre, Rebecca Roelofs, Raphael Gontijo‐Lopes, Ari S. Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, and Ludwig Schmidt. Model soups: averaging weights of multiple fine‐tuned models improves accuracy without increasing inference time, 2022. URL <https://arxiv.org/abs/2203.05482>.

[87] xAI. , 2024.

[88] Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, Cong Wei, Botao Yu, Ruibin Yuan, Renliang Sun, Ming Yin, Boyuan Zheng, Zhenzhu Yang, Yibo Liu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen. . In *Proceedings of CVPR*, 2024.

[89] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. , 2019. URL <https://arxiv.org/abs/1905.07830>.

[90] Biao Zhang and Rico Sennrich. , 2019. URL <https://arxiv.org/abs/1910.07467>.

[91] Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. . *arXiv preprint arXiv:2311.07911*, 2023.

[^1]: <https://data.commoncrawl.org/contrib/Nemotron/Nemotron-CC/index.html>.

[^2]: <https://artofproblemsolving.com>.

[^3]: <https://huggingface.co/datasets/TigerResearch/tigerbot-kaggle-leetcodesolutions-en-2k>.

[^4]: <https://huggingface.co/datasets/bigcode/the-stack-v2>.

[^5]: <https://github.com/nvidia/megatron-lm>.

[^6]: <https://github.com/nvidia/transformerEngine>.

[^7]: <https://developer.nvidia.com/blog/ensuring-reliable-model-training-on-nvidia-dgx-cloud/>.

[^8]: <https://github.com/NVIDIA/nvidia-resiliency-ext>.

[^9]: <https://github.com/EleutherAI/lm-evaluation-harness>.

[^10]: <https://github.com/huggingface/math-verify>.

[^11]: <https://github.com/NVIDIA/NeMo-Skills/blob/main/nemo_skills/code_execution/math_grader.py>.

[^12]: <https://github.com/vllm-project/vllm/tree/v0.7.3>.

[^13]: The predefined ratios are $\{a~:~b\} = \{1:1,~ 1:2,~ 1:3,~ 1:4,~ 1:5,~ 1:6,~ 1:7,~ 1:8,~ 1:9,~ 1:10,~ 1:11,~ 1:2,~ 2:1,~ 2:2,~ 2:3,~ 2:4,~ 2:5,~ 2:6,~ 3:1,~ 3:2,~ 3:3,~ 3:4,~ 4:1,~ 4:2,~ 4:3,~ 5:1,~ 5:2,~ 6:1,~ 6:2,~ 7:1,~ 8:1,~ 9:1,~ 10:1,~ 11:1,~ 12:1\}$.
