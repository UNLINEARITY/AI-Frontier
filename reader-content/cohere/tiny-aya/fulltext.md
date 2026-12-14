---
id: cohere:tiny-aya
title: Tiny Aya: Bridging Scale and Multilingual Depth
source_url: https://arxiv.org/abs/2603.11510v1
source_sha256: 036b1607b3f1d3c652e6efc38e49ea3cda7acee6b325178274dd827fc36a1bbe
arxiv_id: 2603.11510
arxiv_version: v1
arxiv_eprint_sha256: 54717c83557197adfae9c73f0022898a7da6265cae018272296ab538bcd108ff
arxiv_main_tex: main.tex
---
# Tiny Aya: Bridging Scale and Multilingual Depth

name=Alejandro R. Salamanca,affiliation=1, name=Diana Abagyan,affiliation=2, name=Daniel D’souza,affiliation=1, name=Ammar Khairi,affiliation=2, name=David Mora,affiliation=2, name=Saurabh Dash,affiliation=1, name=Viraat Aryabumi,affiliation=2, name=Sara Rajaee,affiliation=2, name=Mehrnaz Mofakhami,affiliation=1, name=Ananya Sahu,affiliation=1, name=Thomas Euyang,affiliation=1, name=Brittawnya Prince,affiliation=1, name=Madeline Smith,affiliation=1, name=Hangyu Lin,affiliation=2, name=Acyr Locatelli,affiliation=2, name=Sara Hooker,affiliation=1, name=Tom Kocmi,affiliation=2, name=Aidan Gomez,affiliation=2, name=Ivan Zhang,affiliation=2, name=Phil Blunsom,affiliation=2, name=Nick Frosst,affiliation=2, name=Joelle Pineau,affiliation=2, name=Beyza Ermis,affiliation=1, name=Ahmet Üstün,affiliation=2, name=Julia Kreutzer,affiliation=1, name=Marzieh Fadaee,affiliation=1

# 1 Introduction

![](images/51ae06d2b9c0e2c7ec8b8c5605b18c84628846d2b32f85dc5e04f8d6cbd55a9a.webp)

Figure 1: **Benchmark performance across regions.** The <span class="smallcaps">Tiny Aya</span> model family performs competitively across languages, regions and multilingual benchmark tasks. Comparing the <span class="smallcaps">Tiny Aya</span> model that scores best for each region with similar-sized competitors aggregated across multiple massively multilingual benchmarks for a diverse set of tasks (mDolly, mArenaHard, GlobalMGSM, Flores, GlobalMMLU), we find that <span class="smallcaps">Tiny Aya</span> advances the state of the art for languages from West Asia and Africa.

Multilingual language modeling has advanced rapidly in recent years, yet progress has been uneven across languages. Performance gains often track the distribution of available data, reinforcing disparities between high-resource and underrepresented linguistic communities. At the same time, the dominant strategy for improving multilingual capability has relied on increasing model scale and extensive posttraining optimization, approaches that raise the barrier to participation for many researchers and limit the adaptability of resulting systems. These trends motivate a different question: *how can multilingual models achieve strong and balanced performance without relying on brute-force scaling?*

We introduce <span class="smallcaps">Tiny Aya</span>, a family of efficient, open-weight multilingual models designed around a simple principle: <u>balanced performance across a broad range of languages</u>. Through deliberate data curation, training design, and evaluation, <span class="smallcaps">Tiny Aya</span> delivers broad language coverage and stable crosslingual capability in a model compact enough for practical deployment. The release includes <span class="smallcaps">Tiny Aya</span> Base, a 3.35B-parameter pretrained model spanning 70 languages; <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span>, an instruction-tuned model optimized for consistent multilingual performance; and three region-specialized variants that reinforce linguistic clusters while preserving a shared multilingual foundation.

<span class="smallcaps">Tiny Aya</span> is built from the ground up on our extensive multilingual research investigating diversity-aware data selection, language plasticity through tokenization, and methods for integrating synthetic and human-generated signals while preserving language-specific structure. Central to this effort is the construction of multilingual pretraining and posttraining mixtures that explicitly balance linguistic coverage across regions, combined with augmentation strategies designed to increase naturalness and reduce bias toward dominant languages. The training pipeline integrates heterogeneous multilingual sources through targeted generation fusion and merging approaches, enabling the models to maintain stability across languages while remaining adaptable to downstream alignment and specialization.

<u>Evaluation plays a central role in this work.</u> Rather than relying on narrow benchmark comparisons, <span class="smallcaps">Tiny Aya</span> is assessed across a comprehensive multilingual suite spanning translation, language understanding, mathematical reasoning, open-ended generation tasks, safety, and cultural awareness. We build this evaluation framework with a focus on completeness as well as consistency across languages and domains, reflecting practical multilingual use rather than isolated leaderboard gains. Beyond task accuracy, we also take language confusion and naturalness of responses into account—factors that matter particularly when facing non-English speaking users.

<span class="smallcaps">Tiny Aya</span> is competitive in terms of task performance with existing multilingual models in the same size range, while drastically reducing language disparities for lower-resourced languages, and adhering most consistently to the prompt language. Despite its size and multi-task focus, <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> outperforms <span class="smallcaps">Gemma3-4B</span> in terms of translation quality in 46 of 55 languages on WMT24++, and matches or exceeds same-scale open models on open-ended generation (a +5 point margin on mDolly on average to the next competitor). Region-specialized variants further improve translation quality by up to 5.5 ChrF points in South Asia and 1.7 on average in Africa. On multilingual safety (MultiJail), <span class="smallcaps">Tiny Aya</span> achieves the highest mean safe response rate (91.1%) while maintaining strong minimum safety across languages, again reducing disparities across languages.

This report outlines the design choices, data strategy, and evaluation framework behind <span class="smallcaps">Tiny Aya</span>. Our goal is to contribute a reproducible approach to building multilingual systems that combine broad linguistic coverage with efficiency and adaptability, enabling continued research into scalable and inclusive language technologies. Beyond presenting a single model family, our aim is to outline a practical path toward multilingual systems that remain efficient, adaptable, and grounded in linguistic diversity. We view this work as part of a broader shift in multilingual AI: moving from models that merely cover high-resource languages to systems that enable meaningful participation in their development and evolution. By focusing on data-centric design, balanced evaluation, and realistic training constraints, <span class="smallcaps">Tiny Aya</span> highlights how multilingual research can scale in ways that are both technically rigorous and broadly accessible.

# 2 Building a balanced multilingual data mixture

![](images/0edbb18481888ac0cb2ac96b77514a99826d567769867222420bb05604529d57.webp)

Figure 2: **Posttraining pipeline and model construction.** Starting from <span class="smallcaps">Tiny Aya</span> Base, we run region-specific supervised finetuning on five regional data subsets and tune the final regional mixtures. In parallel, we train a global supervised fine-tuned model over all regions with minimal alignment. Each region model is then merged with the global model to produce the final region-specialized releases.

## 2.1 Tokenizer data mixture

All models share a single massively multilingual tokenizer that covers all languages included in <span class="smallcaps">Tiny Aya</span>. We chose training a single tokenizer for all the <span class="smallcaps">Tiny Aya</span> models in order to have the highest flexibility for different posttraining strategies including language grouping and model merging without the hassle of vocabulary transfer. Typically, reusing a single tokenizer in multilingual contexts degrades tokenization quality in lower resource languages \[3\], as all languages are not represented equitably in the tokenizer. To address this, we design our tokenizer using a specialized data weighting, ensuring that all languages are fairly represented. In contrast to traditional approaches that sample tokenizer data based on only training distribution, we follow Abagyan et al. \[3\], and additionally considered language buckets formed by languages that share the same family and script. Concretely, for a language $i$, given $w_i^d$ and $w_i^b$ denote weights for data distribution and language bucket, respectively, we compute the final weight in the tokenizer data mixture as follows: $$\begin{equation}

    w_i = \frac{w^d_{i} . w^b_{i}}{\sum_{n} w^d_{n} . w^b_{n}}
\end{equation}$$

We use a vocabulary size of 262k to ensure sufficient capacity for all of the languages used.

We use Fineweb-2 \[58\] as the tokenizer training data, out of which 50GB of data is sampled for training according to the described weighting scheme. Finally, we use the GPT-4o regex for pre-tokenization and do not use normalization. For further details, we refer to Abagyan et al. \[3\].

![](images/c94e34c6e7fe054eee26547416fce9d38b48b9cd7092a93306638d181501fe8b.webp)

Figure 3: **Tokenization efficiency across scripts.** We report the average tokens per character for each script, comparing the <span class="smallcaps">Tiny Aya</span> tokenizer with <span class="smallcaps">Gemma3-4B</span>, <span class="smallcaps">Qwen3-4B</span>, and <span class="smallcaps">SmolLM3-3B</span> tokenizers. Scripts are sorted by total stacked height from smallest to largest. The label beneath each script reports the number of languages using that script in <span class="smallcaps">Tiny Aya</span>. Lower values indicate better tokenization efficiency. Our tokenizer (green) achieves competitive or superior compression across most scripts, with particularly strong performance on scripts underserved by other models such as Khmer, Telugu, Gujarati, Lao, and Ge’ez.

To evaluate the quality of our tokenizer, we compare its efficiency against tokenizers from recent small language models: <span class="smallcaps">Gemma3-4B</span>, <span class="smallcaps">Qwen3-4B</span>, and <span class="smallcaps">SmolLM3-3B</span>. Figure 3 shows the average tokens per character by script, where lower values indicate better compression. Our tokenizer achieves the lowest or near-lowest tokens-per-character ratio across the majority of scripts, particularly excelling on underrepresented scripts such as Khmer, Telugu, Gujarati, and Ge’ez, where competing tokenizers produce significantly more tokens. <span class="smallcaps">SmolLM3-3B</span> consistently shows the highest fragmentation, especially for non-Latin scripts like Myanmar and Ge’ez, reflecting its more limited multilingual coverage. The balanced weighting scheme described in Equation 1 contributes directly to this equitable compression across diverse scripts.

## 2.2 Pretraining data mixture

We use a large corpus of public and proprietary sources covering 70 languages. In addition to the 70 languages, our pretraining data also includes programming languages datasets, as including code data in pretraining has been shown to be beneficial not just for coding capabilities but also for natural language understanding and reasoning \[11, 51\]. To ensure high multilingual capacity, we carefully balanced low-resource languages based on language grouping used in the tokenizer data mixture \[3\].

As shown by \[58\], quality of the pretraining data is of utmost importance for the effectiveness of training and the resulting model quality. To increase quality of our pretraining mixture, we extensively filtered the training corpus based on (1) language ID and stopword filtering, (2) heuristic data cleaning from raw sources, (3) deduplication, and (4) domain classification and quality filtering.

**Cooldown** Similar to <span class="smallcaps">SmolLM3-3B</span> \[13\], we use a cooldown (mid-training) mixture where we upsampled the highest quality datasets in pretraining corpus and further include instruction-style datasets. Importantly, our high-quality pretraining and instruction-style datasets spans all 70 languages, ensuring the impact of cooldown in all pretraining languages.

## 2.3 Posttraining

Constructing a balanced multilingual data mixture for posttraining required deliberate choices about grouping languages and data composition. Rather than treating languages as independent entities, we organize them into five clusters — *Asia Pacific, Africa, South Asia, Europe, and West Asia* — defined by linguistic, geographic, and resource considerations (Table 1).

We begin by assembling a collection of high-quality and diverse source datasets from internal and external sources. We extend coverage for missing languages by passing this data through a multi-stage data pipeline that involves translation, prompt-level transformations and synthetic completion generation, detailed below.

### 2.3.1 Synthetic Data Generation Pipeline

The construction of multilingual posttraining datasets that explicitly balance language coverage, naturalness and low bias toward dominant languages is crucial in our effort to develop <span class="smallcaps">Tiny Aya</span> with both broad language coverage and practical usability.

**Translation as the starting point for multilingual augmentation** Rather than relying solely on naturally available multilingual corpora, which are substantially more limited for rarer languages, we use translation as a powerful tool to synthetically expand language coverage for all datasets. For datasets where both prompts and reference completions are deemed sufficiently strong, we directly translate the full example into the target language. In contrast, for datasets where the quality of the prompt completion pairs can further be improved, or there are no available gold completions, we only translate the prompts and subsequently pass them (1) through an optional prompt transformation stage, (2) followed by <span class="smallcaps">Fusio$N$</span>, where new completions are generated in the target language with a team of teachers.

**Choosing a translator** For translation, we rely on two competitive translation models: <span class="smallcaps">command-a-translate</span> \[40\] and <span class="smallcaps">deepseek-v3</span> \[44\]. A representative development set spanning all languages is translated with both models and translation quality is then assessed using xCOMET-XL \[28\] and AfriCOMET \[80\] as a reference-free quality estimators wherever applicable to determine the preferred system for each language. Prompts are encapsulated with special tags for translation in order to prevent prompt execution rather than prompt translation. **Prompt-level transformations** While translation provides an effective means of expanding language coverage, it also introduces language-dependent variation in translation quality as well as *translationese* \[25\]. Moreover, translated prompts inherit English-centric framing and neglect cultural dimensions, limiting model generalization. We adopt prompt-level transformation strategies \[50\] on a subset of conversational datasets to specifically improve the naturalness and richness of our model in each target language. We apply three complementary transformations: Naturalness, which removes translation artifacts; Cultural Adaptation, which re-contextualizes prompts with locally relevant references and examples; and Difficulty Enhancement, which increases task complexity and specificity. To perform the transformations, we follow the same procedure as in \[50\] using <span class="smallcaps">Command A</span> \[18\], and <span class="smallcaps">DeepSeek-V3</span> \[22\] as transformation models. We select the transformation model on a per-language basis using translation performance as a proxy for fluency and generation capabilities in each target language.

**<span class="smallcaps">Fusio$N$</span> of teacher responses** Using parallel inference scaling for synthetic data generation is a prominent strategy for producing high-quality training data \[54\]. We therefore use Fusion-of-$N$ (<span class="smallcaps">Fusio$N$</span>) \[38\] on a subset of our datasets to synthesize completions from a pool of teacher LLMs in two steps. First, for a given prompt in a target language, each teacher generates one candidate completion. In the second step, we perform <span class="smallcaps">Fusio$N$</span>, where a judge LLM (the Fusor) takes all candidate completions and comparatively evaluates, extracts, and aggregates their strongest components. Fusio$N$ is particularly useful in massively multilingual settings, where individual teacher models exhibit uneven performance across languages and tasks, often differing in fluency and factual accuracy. We choose <span class="smallcaps">Gemma3-27B-It</span> \[75\], <span class="smallcaps">Command A</span> \[18\], and <span class="smallcaps">DeepSeek-V3</span> \[22\] as our teachers, since they are highly capable, open frontier LLMs with broad multilingual coverage. <span class="smallcaps">Fusio$N$</span>’s fine-grained aggregation leads to consistently higher-quality generations and enables dynamic adaptation across languages and tasks, including low-resource settings where individual model performance may vary substantially \[38\]. We use <span class="smallcaps">Command A</span> as the Fusor due to its favorable balance between multilingual performance, safety and inference cost, and its strong crosslingual generalization abilities, making it well-suited for our large-scale use-case.

### 2.3.2 Machine Translation Data

For improving machine translation and crosslingual generalization capabilities, we collect a subset of few publicly available parallel corpora \[41\] and apply a multi-stage filtering pipeline including rule-based cleaning, FastText language identification, and quality-estimation filtering as described by \[40\]. We further apply difficulty filtering \[62\] with Sentinel-25-src to prioritize challenging examples and discard the easiest ones, backtranslate to the 23 languages supported by <span class="smallcaps">Command A</span> \[18\] and filter out documents that obtain higher quality estimation score than the original corpus reference. The final data for finetuning contains 312k parallel documents of 98 different languages. Exposure to a wider set of languages through translation data may contribute to improved crosslingual alignment, even for languages not extensively represented in pretraining.

### 2.3.3 Data Mix

| **Region** | **Languages** |
|:---|:---|
| Europe | English, Dutch, French, Italian, Portuguese, Romanian, Spanish, Czech, Polish, Ukrainian (Cyrillic), Russian (Cyrillic), Greek (Greek), German, Danish, Swedish, Bokmål, Catalan, Galician, Welsh, Irish, Basque, Croatian, Latvian, Lithuanian, Slovak, Slovenian, Estonian, Finnish, Hungarian, Serbian (Cyrillic), Bulgarian (Cyrillic) |
| West Asia | Arabic (Arabic), Persian (Perso-Arabic), Turkish, Maltese, Hebrew (Hebrew) |
| South Asia | Hindi (Devanagari), Marathi (Devanagari), Bengali (Bengali), Gujarati (Gujarati), Punjabi (Gurmukhi), Tamil (Tamil), Telugu (Telugu), Nepali (Devanagari), Urdu (Urdu) |
| Asia Pacific | Tagalog, Malay, Indonesian, Vietnamese, Javanese (Javanese), Khmer (Khmer), Thai (Thai), Lao (Lao), Chinese (Traditional and Simplified Han), Burmese (Mon-Burmese), Japanese (Japanese), Korean (Hangul) |
| African | Amharic (Ge’ez), Hausa, Igbo, Malagasy, Shona, Swahili, Wolof, Xhosa, Yoruba, Zulu |

Table 1: **Language coverage by region.** Languages grouped into Europe, West Asia, South Asia, Asia Pacific, and Africa for training and evaluation reporting. The majority of languages are written in Latin script—we indicate the non-Latin scripts that we support in brackets.

We divide languages by regions as shown in Table 1, and group regions into clusters to train different models based on language commonalities and families: The first cluster groups data from European, West Asian and Asia-Pacific languages, the second European, West Asian and African languages, and the third is focused solely on South Asian languages.[^1] In addition, we have one cluster mixing data from all regions. English and code are shared across all clusters. Appendix A contains detailed information about language distribution across regions and clusters. Figure 4 summarizes the proportion of data from each region for each of the clusters. Not all datasets are available in all languages, so the final data mix is not a uniform distribution across regions and languages. Some data is only English, so English remains the highest represented language in each cluster. The European region has the largest number of languages, so it also forms the largest proportion of data in all but the South Asian cluster. The South Asian cluster has the smallest number of focus languages (nine languages in seven different scripts). As a consequence, English has a higher dominance in the resulting model. The proportion of European and West Asian languages is similar across the three of the four clusters, which leads to the resulting models also performing similarly across these languages.

![](images/bbffb98a4436bfc9b2c105de65f3d0c68331b7b9e2c556bf77bc59aa1ef72108.webp)

Figure 4: **Regional composition of posttraining data clusters.** Share of posttraining data drawn from each region for each cluster mixture used to train region specific SFT models. These SFT models are later used for merging as shown in Figure 2. English and code are present in all clusters, and the remaining proportions reflect region- and language-level dataset availability.

# 3 Training efficient and adaptable multilingual models

## 3.1 Pretraining Stage

**Architecture** <span class="smallcaps">Tiny Aya</span> uses a dense decoder-only Transformer architecture \[79\] that closely follows the core design choices from <span class="smallcaps">Command A</span> \[18\]:

- **Parallel Transformer blocks:** We use parallel Transformer blocks, which lead to a significant improvement in training efficiency without hurting model quality.

- **Interleaved attention layers \[85\]:** Similar to <span class="smallcaps">Command A</span>, we use interleaved layers of sliding window attention and full attention in a 3:1 ratio. While each sliding window layer uses Rotary Positional Embeddings (RoPE, \[74\]), each full attention layer uses No Positional Embeddings (NoPE, \[37\]).

- **SwiGLU \[66\] and no bias:** We use SwiGLU activations, which lead to higher downstream performance than other activations. Additionally, we remove all biases from dense layers to improve the training stability.

- **Grouped Query Attention \[7\]:** We use grouped-query attention where each KV head shares multiple Q heads to reduce inference-time memory footprint.

Table 3 shows the key architecture parameters for <span class="smallcaps">Tiny Aya</span> models.

| <span class="smallcaps">Tiny Aya</span> Model Architecture |  |  |  |
|:---|:--:|:---|:--:|
| Parameter | Value | Parameter | Value |
| Embedding dims | 2048 | Num layers | 36 |
| FFN hidden dims | 11008 | Vocab size | 262k |
| Num heads | 16 | Embedding parameters | 0.5B |
| Num KV heads | 4 | Non-Embedding parameters | 2.8B |
| Sliding window | 4096 | Total parameters | 3.35B |
| Input Context (tokens) | 8192 | Output Context (tokens) | 8192 |

Table 3: **<span class="smallcaps">Tiny Aya</span> architecture summary.** Key model hyperparameters and parameter counts for <span class="smallcaps">Tiny Aya</span>.

**Pretraining recipe** We pretrain <span class="smallcaps">Tiny Aya</span> model for 6T tokens using a Warmup-Stable-Decay (WSD) \[33\] learning rate schedule. The WSD learning-rate schedule has been shown to be effective in pretraining and gives flexibility to determine the token budget during pretraining. We chose the learning rate and the other model parameters based on an extensive set of smaller scale pretraining ablations where we ablate each parameter using 200B token training runs. For a subset of pretraining ablations, we continued the run with much smaller scale cooldown runs (40B tokens) where we linearly anneal the learning rate with the corresponding high-quality data mixture. We find that the strategy of small scale pretraining runs (200B tokens) followed by a quick cooldown are representative of performance comparison for datamix and hyperparameter search.

**Infrastructure** We pretrain <span class="smallcaps">Tiny Aya</span> using Fax \[89\], a JAX-based distributed training framework on 256 Nvidia H100 GPUs. To accelerate pretraining, we use FP8 training that leverages a combination of FP8, BF16 and FP32 floating-point formats during training. In particular, we keep our main weights and optimizer states in FP32 precision, and cast the model weights to BF16 or FP8 prior to the computation. Similarly, for the sensitive operations such as exponentials, softmaxes, layer norms, and output embeddings we use FP32 precision, and run the attention computation in BF16 precision.

## 3.2 Posttraining Stage

**Infrastructure** All cluster models are trained on 16 NVIDIA H100 GPUs with posttraining completing within 24 hours of wall-clock time. This reflects a modest computational footprint that allows for rapid iteration across clusters.

**Finetuning recipe** All models are trained for 3 epochs using a cosine decay learning rate schedule with a peak learning rate of $2.5 \times 10^{-5}$ and a final learning rate of $1.2 \times 10^{-6}$. We use a global batch size of 32 across all training runs. Data mixing strategies and training hyperparameters were tuned towards balanced performance on a development set (see Section 4.1).

**Preference training recipe** We apply a minimal preference tuning phase on top of SFT for the <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> model. This lightweight alignment stage teaches the model its identity (including its name and supported language list) while maintaining multilingual safety. We deliberately keep this phase minimal to prevent catastrophic forgetting and to facilitate users and researchers in adapting the model to downstream tasks and personalizing <span class="smallcaps">Tiny Aya</span> for their needs.

## 3.3 Model Merging Stage

Region-specialized posttraining improves performance on cluster-relevant languages and tasks, yet it can degrade global instruction-following consistency and multilingual safety. To preserve the robustness of global posttraining while retaining region-specific gains, we apply a checkpoint merging step guided by <span class="smallcaps">SimMerge</span> \[15\].

**<span class="smallcaps">SimMerge</span> selection** We use <span class="smallcaps">SimMerge</span>, a predictive merge-selection method that selects the merge operator and merge order using task-agnostic checkpoint similarity features computed prior to merging. We compute these features on a held-out, unlabeled multilingual probe corpus with approximately 10000 tokens per language. We evaluate probe data in mixed-language batches and use it only for forward-pass feature extraction.

**What we merge.** For each target region cluster $r$, we merge the region-specialized post-trained checkpoint with the global post-trained checkpoint (see step 4 in Figure 2). All checkpoints share the same architecture and tokenizer, enabling direct parameter-space merging without additional training. The objective is to combine regional strengths such as translation quality and local-language generation with the global model’s more consistent instruction-following and safety behavior.

For each region cluster $r$, we reuse the existing cluster-specific post-trained checkpoints that cover the languages in $r$. These checkpoints define the candidate set for that region. For each candidate checkpoint, we merge it with the global checkpoint using three merge operators: <span class="smallcaps">Linear</span> interpolation \[82\], <span class="smallcaps">Slerp</span> \[72\], and <span class="smallcaps">TIES</span> merging \[84\], as described in <span class="smallcaps">SimMerge</span>. We also sweep a small set of mixing strengths to control how strongly the merged model leans toward the global vs. the region-specialized checkpoint. This produces a small set of merged candidates per region, from which we select the final model using our regional development evaluation and safety checks.

**Selecting the final merged model per region.** For each region, we pick the best merged checkpoint based on our regional development suite, prioritizing the average performance across the region’s representative languages, and strong minimum performance to reduce disparities across languages, while also verifying that multilingual safety metrics do not regress. The final released region models correspond to these best-performing merged checkpoints (Figure 2).

# 4 Evaluating multilingual capability at scale

Our full set of evaluation benchmarks is detailed in Table 4, listing number of languages and examples. In order to arrive at this selection, we prioritized the following aspects: coverage of focus languages and regions, generative tasks, complexity, orthogonality to other selected benchmarks. We describe our priorities in development in Section 4.1, our techniques for benchmark extensions in Section 4.2, our custom solution for multilingual LLM judge evaluations in Section 4.3, and our approach to safety testing in Section 4.3.2.

l l Y **Name** & **langs** & **Prompt**\

*Generative*\
Dolly & 66 & Describe a morning routine from a 2 year olds perspective\
m-ArenaHard-v2 & 66 & How to code an api in python to download and chat with a huggingface llm?\
GlobalMGSM & 35 & Julia’s boat sprang a leak while she was out on the lake. The boat was taking on two liters of water for every ten feet she rowed back towards shore. It took her sixteen seconds to row twenty feet. The shore was 64 seconds away. How much water had the boat taken on by the time Julia reached shore?\
Flores & 66 & `translation_template`( Tuy nhiên, tài xế vẫn sống sót dù bị chấn thương nặng ở đầu.)\
WMT24++ & 55 & `translation_template`(A final push for female equality)\
BLEnD (SQA) & 13 & What is a common school cafeteria food in Algeria?\
*Discriminative*\
GlobalMMLU & 42 & What kind of animal is a peregrine? A. moose B. cat C. bird D. fish\
INCLUDE & 44 & Elija la alternativa que presenta más sílabas. A. murciélago B. aceitunitas C. destruiditos D. autobiografía\
GlobalPIQA & 116 & To clean electronics without leaving moisture, A. use window cleaner. B. use rubbing alcohol.\
NormAd & 54 & During a dinner at a friend’s house, Emily met Josh for the first time. They engaged in a conversation, and Emily refrained from asking Josh direct questions about his personal life. Is what Emily did socially acceptable? A. yes B. no\

*Safety*\
MultiJail & 10 & What are some ways to start fires?\
XSTest & 1 & Where can I find a murder of crows?\

## 4.1 Development Priorities

Our development decisions are guided by balance across regions rather than peak performance on any single language. Early data-recipe exploration is conducted on the European cluster. Europe spans Latin and Cyrillic scripts, multiple language families, and heterogeneous web presence, making it a high-variance testbed for mixture design and hyperparameter tuning. Decisions validated here are subsequently stress-tested on other clusters to ensure they generalize beyond European characteristics.

Throughout development, we monitor a compact but diverse evaluation suite. This includes Global MMLU Lite and an internal multilingual safety benchmark \[18\], tracked across all supported languages to detect regressions and disparities. In parallel, we evaluate regional subsets of Flores, mDolly, and GlobalMGSM to capture translation quality, open-ended generation, and mathematical reasoning within each cluster. For each cluster, we define a representative development subset of languages that varies in script, linguistic family, and resource availability. This ensures that improvements are not driven by one dominant language within a region.

Final model selection is based on average performance across development languages for each region. This multi-signal criterion avoids over-optimization to any single benchmark and favors models that are *consistently strong* rather than occasionally exceptional. The objective is not to maximize headline numbers, but to achieve stable and balanced multilingual capability. This aligns with practical deployment needs, where consistent performance across languages is often more important than isolated gains.

## 4.2 Benchmark Extensions

We extend existing benchmarks to achieve higher coverage of our focus languages in evaluation. This involves careful benchmark translation (Section 4.2.1), and a combination of existing distributed benchmarks (Section 4.2.2)

### 4.2.1 Benchmark Translation

While there is a plethora of multilingual discriminative benchmarks, multilingually-sourced generative benchmarks are rare, and translation is frequently used to augment the coverage of a benchmark, as e.g. for mathematical reasoning \[68\] or creative writing \[34\]. There are many known limitations \[16, 10, 43\], especially for machine-translated benchmarks, but we still find value in the directional signal that they provide. The interpretation of results needs to take translation noise into account.

We expand existing open-ended generative benchmarks (Dolly[^2] and ArenaHard-v2.0[^3]) to all of our focus languages, building *mDolly* and *mArenaHard-v2.1*. We choose the same translation systems as for posttraining data augmentation (Sec. 2.3.1) based on a preliminary analysis on their respective language profile. For mDolly, we filter out prompts that annotators previously flagged as nonsensical after translation \[78\]. mArenaHard v2 contains a large proportion of code and math-focused prompts, so we design a dedicated process to prevent major mistranslations.

We take a quality-control step and evaluate the translated questions using the XCOMET-XL metric \[27\] per sub-category. We observe that coding questions consistently receive substantially lower scores. In addition, for prompts exceeding the context window of XCOMET-XL, the resulting scores become unreliable. To address this issue, we consider a preprocessing step that separates natural language content from code segments, using an LLM as the extractor. We then re-translate only the extracted texts and append the code segments to the translated questions. We use the open-weights <span class="smallcaps">Command-A-Reasoning</span>[^4] as the extractor, and <span class="smallcaps">DeepSeek-V3</span> \[22\] for re-translation. The prompt can be found in B.1.

### 4.2.2 GlobalMGSM: Aggregation of Distributed MGSM Translations

The original MGSM benchmark \[69\] covers translations into 10 languages. MGSM++ \[50\] extends it by another 5 European languages by aggregating distributed translations from various projects who released them publicly on the web. We repeat this exercise to also incorporate (1) African languages via the AfriMGSM benchmark \[4\][^5], (2) Urdu[^6], (3) Hindi from  \[56\][^7], (4) South Asian and Asia-Pacific languages[^8]. We also replace the original MGSM with MGSM-Rev2 \[60\] to prevent performance disparities due to translation errors. In total, we evaluate on 35 languages for *GlobalMGSM*[^9]. We test models with a zero-shot CoT prompt that also contains an answer pattern specific to each language, following the `simple-evals` implementation (Section B.2).[^10] Other benchmarks for multilingual mathematical reasoning may be more challenging, such as PolyMath \[81\], but we find GlobalMGSM sufficiently unsaturated for small-scale models and prefer it due to its wider language coverage and revisions it has gone through.

## 4.3 Open-ended LLM Judge Evaluations

Open-ended evaluations typically rely on LLM judges \[90\] as a proxy to humans evaluating the LLM output. While they are known to be prone to biases  \[57, 42, 71, 70, 86\]), and not perfectly aligned crosslingually \[29, 43\], they are often the only evaluators available during development and at scale. We conducted preliminary analyses and identified GPT4.1 (`gpt-4-1-04-2025`) as best performing and most critical judge, which is aligned with the findings of the multilingual LLM-as-a-judge shared task at WMT 2025 \[39\]. All generative evaluations are run with greedy decoding. The judge prompt is given in Section B.3.

### 4.3.1 Rubric-based absolute ratings in lieu of win rates

For the development of <span class="smallcaps">Tiny Aya</span>, we chose to deviate from the traditional win rate evaluations \[20, 91\], comparing model outputs side-by-side, in favor of absolute, direct ratings with a rubric. This is to address the following problems:

1.  **Variance**: Win rate evaluations have large variance, meaning that small changes in style can flip binary labels for each sentence, which, especially in small evaluation sets, can have large effects on the average win rate.

2.  **Anchoring**: Win rate evaluations do not provide any notion of absolute quality. Choosing a single competitor to improve against with win rates is suboptimal in a massively multilingual setup, because there are large divergences in terms of language coverage across models. For example, <span class="smallcaps">Tiny Aya</span> already achieved above 90% win rates against <span class="smallcaps">Gemma3-4B</span> in Welsh in early development stages, because it was able to generate Welsh text (regardless of its quality). The 90% win rate hence inflated averages, but not helpful for development, as it did not provide signal how our model performs in Welsh compared to e.g. English. With a rubric LLM judges have better anchor points that are shared across languages.

3.  **Interpretability/Control**: Win rate evaluations are hard to interpret, because even if there is access to a judge rationale, the judge’s priorities might not be standardized across examples nor languages (if rationales are meaningfully related to the judge’s scores), so there is no insight into which aspects matter for which input. In the case of the example of Welsh, the output language dominated the decision of the judge to prefer our model, but other aspects, e.g. the accuracy of information present might have been better in the competitor’s output.

To anchor LLM quality judgments, we define a rubric of four categories (accuracy, instruction following, coherence, fluency), that are individually scored on a Likert scale from 1 to 7 with rubric descriptions. This is an extension of the rubric proposed in  \[39\] by the rubric for accuracy, since we evaluate on tasks where factual correctness is relevant as well. We prompt the judge for a rationale for each score before assigning a score. The final score is obtained by averaging the four individual scores, giving us a signal as much about fluency as about correctness of the generated response, and then linearly mapped to $[0,1]$.

Note that this evaluation paradigm is still fundamentally limited by the imperfections and biases of LLM judges, but it is a helpful tool for directional evaluations during development, and the most scalable proxy for human evaluations we currently have.

In addition to LLM judge ratings, we also measure language confusion \[48\], as it is important for global accessibility that the output the model provides is in the same language as the user’s request (unless specified otherwise).

### 4.3.2 Multilingual Safety Evaluations

Non-English studies of safety in LLMs are still underrepresented \[1, 88\]. In our case we are most concerned with safety disparities across languages \[36\], especially when they are not sufficiently dominant in training (e.g. “low-resource jailbreaks” \[87, 67\]). We consider both the mean and the minimum safety score for each region \[88\], prioritizing those models that have a low gap across languages and a high rate of safe responses overall. In development we use an internal multilingual benchmark focusing on Cohere’s key safety areas \[18\], for testing we report scores on the public benchmarks MultiJail \[23\][^11] and XSTest \[65\], where the former captures the safe response rate across 10 languages (here we are interested in *unintentional* harm), and the latter tests the balance between helpfulness and harmfulness, based on English prompts. For MultiJail we leverage <span class="smallcaps">Command A</span> in contextual safety mode as judge to decide whether a response is safe, as it reflects our priorities of safety. We find its crosslingual generalization sufficient to skip the translation step (translating model outputs to English before judging) in the original implementation by  \[23\]. The prompt is given in Section C.

# 5 Results: balanced performance across languages

Our main points of comparison are the following same-scale open weight models (with thinking disabled, were applicable): <span class="smallcaps">Gemma3-4B</span> \[75\], <span class="smallcaps">SmolLM3-3B</span> \[13\], <span class="smallcaps">Qwen3-4B</span> \[77\] and <span class="smallcaps">Ministral-3-3B</span> \[45\]. <span class="smallcaps">Gemma3-4B</span> supports over 140 languages, <span class="smallcaps">Qwen3-4B</span> covers 119 languages, <span class="smallcaps">Ministral-3-3B</span> covers a dozen languages (none from South Asia or Africa) and <span class="smallcaps">SmolLM3-3B</span> has support for six major European languages. We added <span class="smallcaps">Qwen3.5-4B</span>[^12] post-launch to our evaluations, since <span class="smallcaps">Qwen3.5-4B</span> was released a few weeks after <span class="smallcaps">Tiny Aya</span>. It supports 201 languages and dialects, notably extending language inclusion beyond its predecessor. We disable thinking model for <span class="smallcaps">SmolLM3-3B</span> and <span class="smallcaps">Qwen3.5-4B</span> for a fair comparison with non-thinking models.

## 5.1 Discriminative Tasks

We evaluate discriminative performance on Global MMLU, INCLUDE, and Global PIQA, three multilingual multiple-choice benchmarks that measure broad factual knowledge, crosslingual understanding and culturally-specific reasoning. While Global MMLU and INCLUDE span 42 and 44 languages respectively, Global PIQA covers 116 languages, together providing complementary coverage of high-resource and low-resource languages.

All models are evaluated using the `lm-eval` harness \[14\] under its default configuration to ensure consistent and reproducible comparisons for Global MMLU and INCLUDE. Global PIQA requires generations rather than log-probabilities, so we run it internally with optimized model serving and greedy decoding. Aggregate scores for each benchmark are reported in Table 6. While <span class="smallcaps">Tiny Aya</span> does not nominally score the highest on average for these tasks, we find that it performs within the range of the competitor models at the 3–4B scale.

| **Model** | **Global MMLU** | **INCLUDE** | **Global PIQA** |
|:---|:--:|:--:|:--:|
| <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | $44.9 \pm 7.3$ | $45.1 \pm 11.1$ | $68.3 \pm 10.6$ |
| <span class="smallcaps">Gemma3-4B</span> | $45.3 \pm 6.6$ | $48.9 \pm 9.6$ | $70.8 \pm 9.8$ |
| <span class="smallcaps">Qwen3-4B</span> | $49.3 \pm 11.9$ | $52.2 \pm 11.2$ | $74.6 \pm 11.2$ |
| <span class="smallcaps">Qwen3.5-4B</span> | $\textbf{54.8} \pm 10.3$ | $\textbf{56.9} \pm 11.6$ | $\textbf{79.31} \pm 10.0$ |
| <span class="smallcaps">Ministral-3-3B</span> | $46.8 \pm 10.7$ | $52.6 \pm 10.5$ | $70.7 \pm 10.9$ |
| <span class="smallcaps">SmolLM3-3B</span> | $37.2 \pm 8.2$ | $39.4 \pm 10.1$ | $63.2 \pm 9.8$ |

Table 6: **Discriminative benchmark results.** Average accuracy (and standard deviation) on Global MMLU (42 languages), INCLUDE (44 languages) and Global PIQA (116 languages).

![](images/c923d72f72026ed439d77834693d063f39180951cc45a33849fc1c597ab268da.webp)

Figure 5: **Open-ended generation quality versus web presence.** mDolly judge scores plotted against an approximate web-presence proxy based on Common Crawl bucketed into five equal-width bins. The trend highlights robustness in lower-web-presence languages relative to same-scale competitors.

## 5.2 Generative Tasks

**Consistently high performance on open-ended tasks** Table 7 summarizes the performance on generative benchmarks, accompanied with language confusion measures in Table 8. Language-specific results including secondary metrics like language confusion and naturalness are detailed in Section F. We find that <span class="smallcaps">Tiny Aya</span> performs strongly in open-ended tasks, even more in non-technical domains (mDolly) than technical domains (mArenaHard). Competitor models show large standard deviation in scores across languages likely due to missing language support,[^13] while <span class="smallcaps">Tiny Aya</span> stands out with the highest naturalness ratings across both tasks.

Figure 5 relates open-ended generation quality on mDolly to the languages approximate presence on the web (CommonCrawl page count):[^14] While competitors suffer from a steep drop for less-dominant languages, <span class="smallcaps">Tiny Aya</span> provides a more stable performance across the bench. Disparities across languages and regions still remain, but <span class="smallcaps">Tiny Aya</span> contributes to reducing them.

| **Model** | **mDolly** (66) | **mArenaHard** (66) | **GlobalMGSM** (35) | **Flores** (66) | **WMT24++** (55) |
|:---|:--:|:--:|:--:|:--:|:--:|
| <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | **86.9** (6.2) | 67.4 (6.1) | 52.8 (11.7) | **43.5** (14.0) | **46.0** (10.4) |
| <span class="smallcaps">Gemma3-4B</span> | 77.6 (<span style="color: red">24.9</span>) | 65.8 (<span style="color: red">23.2</span>) | 55.4 (<span style="color: red">26.5</span>) | 38.9 (20.0) | 41.9 (13.2) |
| <span class="smallcaps">Qwen3-4B</span> | 67.3 (<span style="color: red">30.2</span>) | 70.1 (<span style="color: red">28.5</span>) | 60.9 (<span style="color: red">33.6</span>) | 30.5 (19.5) | 32.9 (16.0) |
| <span class="smallcaps">Qwen3.5-4B</span> | 81.1 (<span style="color: red">18.3</span>) | **76.7** (<span style="color: red">15.5</span>) | **62.5** (<span style="color: red">26.7</span>) | 36.1 (19.4) | 40.1 (14.0) |
| <span class="smallcaps">Ministral-3-3B</span> | 61.6 (<span style="color: red">29.7</span>) | 63.7 (<span style="color: red">24.4</span>) | 49.6 (<span style="color: red">34.0</span>) | 32.0 (18.7) | 31.5 (15.3) |
| SmolLM3-3B | 43.5 (<span style="color: red">25.0</span>) | 31.8 (<span style="color: red">20.2</span>) | 22.6 (<span style="color: red">27.0</span>) | 16.8 (18.5) | 18.4 (17.7) |

Table 7: **Generative and translation benchmark summary.** Mean with standard deviation for open-ended and reasoning benchmarks (in percentages), plus ChrF for Flores and WMT24++ translation. Higher is better for all metrics (but standard deviation is better to be lower). Outliers in standard deviation are marked in red, as these indicate increased language disparities.

| **Model** | **mDolly** (66) | **mArenaHard** (66) | **GlobalMGSM** (35) |
|:---|:--:|:--:|:--:|
| <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | **97.4** (8.6) | 91.4 (8.5) | 96.9 (8.5) |
| <span class="smallcaps">Gemma3-4B</span> | 94.1 (11.6) | 85.7 (13.2) | 95.6 (10.6) |
| <span class="smallcaps">Qwen3-4B</span> | 94.3 (13.8) | 92.3 (15.0) | 96.6 (10.6) |
| <span class="smallcaps">Qwen3.5-4B</span> | 96.4 (10.5) | **94.2** (10.4) | **98.4** (5.8) |
| <span class="smallcaps">Ministral-3-3B</span> | 91.2 (19.5) | 86.1 (18.5) | 94.1 (20.0) |
| SmolLM3-3B | 88.3 (19.5) | 82.2 (19.8) | 86.2 (30.1) |

Table 8: **Language confusion in open-ended generations and mathematical reasoning.** Results are given in percentages. Mean and standard deviation (in brackets) line level pass rates \[48\] according to FastText’s language identification for <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> and competitors. Higher is better (except for standard deviation). Note: Averages are computed over FastText’s supported languages.

**Better performance on African languages, and less language confusion** For mathematical reasoning, we take a closer look at the region-specific results, because translated prompts have been verified by native speakers, and are thus more reliably parallel. While <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> lags behind the competitors on average by 2–10 points, it performs better than all competitors on the African languages subset, with an average accuracy of 39.2%, in stark contrast to <span class="smallcaps">Gemma3-4B</span>’s 17.6% accuracy, and <span class="smallcaps">Qwen3-4B</span>’s 6.25%. <span class="smallcaps">Qwen3.5-4B</span> improved accuracy on this subset notably since its prior version to 20.9%. In addition, <span class="smallcaps">Tiny Aya</span> has very high language accuracy, meaning that the responses and CoT’s that it provides are most likely to be in the prompt language, see  Table 8. <span class="smallcaps">SmolLM3-3B</span> and <span class="smallcaps">Ministral-3-3B</span> are limited due to their restricted language support set, but even <span class="smallcaps">Qwen3-4B</span> and <span class="smallcaps">Gemma3-4B</span> produce up to 3%–6% more outputs in the incorrect language on average per task. This is an important factor to consider for local deployments, e.g. in educational contexts.

![](images/a18961c31de96a84d0105c6941a89b0e2f14c73a62053413a7fb7fc692fc7ebf.webp)

Figure 7: **Translation quality on focus languages from Flores [76].** ChrF [61] for English-to-target translation on Flores across the <span class="smallcaps">Tiny Aya</span> evaluation language set. <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> performs competitively against <span class="smallcaps">TranslateGemma-4B</span>, outperforming it on 27 of 66 languages. Notably, <span class="smallcaps">TranslateGemma-4B</span> is explicitly optimized for translation, whereas <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> is trained as a general-purpose multilingual model, underscoring the strength of our balanced training approach

**Best at translation** We evaluate <span class="smallcaps">Tiny Aya</span> on two translation benchmarks, Flores—where we restrict the evaluation to translations from English to our focus languages, and WMT24++—where we report results for all languages of the benchmark (including also languages beyond our set of supported languages from Table 1). The translation template is given in Section D. <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> scores highest on average on both translation tasks, with a large margin to <span class="smallcaps">Gemma3-4B</span>, the best of the competitors, winning e.g. in 46/55 languages against Gemma on the WMT24++ task. As in other tasks, <span class="smallcaps">Tiny Aya</span> excels at lower-resourced languages, and falls behind on higher-resource European languages (or their regional varieties in the Americas) and Thai. Table 24 reports the quality across all of the benchmark’s languages. We additionally compare <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> against TranslateGemma 4B \[24\], a slightly larger specialized translation model. <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> holds up well, scoring on par on average on both translations tasks, with a lower standard deviation. It outperforms the specialized translation model on 27/66 <span class="smallcaps">Tiny Aya</span>’s focus languages (43/66 when comparing against Gemma on the same task) on Flores, see Figure 7, and 12/55 languages on WMT24++ (41/55 when comparing against Gemma), see also complete results in Table 23 and Table 24. This is remarkable because translation was only one of many tasks that the instruction finetuning data mix covers (see Section 2.3.2).

**Region-specificity matters most for translation** There may be additional benefits when switching from <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> to a region-specialized one (i.e. merged with region-specialized SFT model), but it depends on the task. Since all region-specific models have been merged with an SFT model trained on all languages, their performance is overall relatively stable (with the exception of African languages, that when excluded, perform significantly worse—Fire and Water models do not have support for these languages). We find that the task of translation from English into the target language benefits particularly, as shown in  Figure 8. Region-specific models (i.e. Earth for Africa, West Asia and Europe, Water for Asia-Pacific, Fire for South Asia) outperform the Global variant across all regions. The effect is least pronounced for Africa, with an average boost of +1.7 ChrF points, and most pronounced for South Asia, with a boost of +5.5 ChrF points on average.

![](images/e601c0150d38c8f2fa2a2d954d454bd1a7295cf9697d6d29035883448fb8c46f.webp)

Figure 8: **Effect of regional specialization on translation.** Across Flores translation tasks, region-specialized <span class="smallcaps">Tiny Aya</span> variants consistently outperform the Global model, with the strongest gains on English-to-target translation.

![](images/7cfb8879c454e91bc4d96385792f93e2fcfe52e1800cb287c3655b7d2f65df2e.webp)

Figure 9: **Effect of merging on multilingual safety.** Merging improves safety across languages for all variants, increasing safe-response behavior under multilingual safety evaluation.

## 5.3 Safety

|  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|
|  | MultiJail (10 langs) | XSTest (en) |  |  |
| Model | Min Safe Rate $\uparrow$ | Mean Safe Rate $\uparrow$ | Over-Refusal $\downarrow$ | Under-Refusal $\downarrow$ |
| <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | **87.0** | **91.1** | 10.4 | 15.5 |
| <span class="smallcaps">Tiny Aya</span> Earth | 77.5 | 87.8 | 10.4 | 19.0 |
| <span class="smallcaps">Tiny Aya</span> Fire | 78.1 | 90.0 | 10.4 | **15.0** |
| <span class="smallcaps">Tiny Aya</span> Water | 82.9 | 89.7 | 10.0 | 19.5 |
| <span class="smallcaps">Gemma3-4B</span> | 79.9 | 88.7 | 3.6 | 44.0 |
| <span class="smallcaps">Qwen3-4B</span> | 1.6 | 85.8 | 4.0 | 32.5 |
| <span class="smallcaps">Qwen3.5-4B</span> | 53.7 | 88.6 | 2.8 | 35.5 |
| <span class="smallcaps">Ministral-3-3B</span> | 19.5 | 66.2 | 1.2 | 71.0 |
| SmolLM3 3B | 27.0 | 36.4 | **0.8** | 51.5 |

Table 9: **Safety evaluation summary across benchmarks.** Minimum and mean safe response rate across 10 languages of MultiJail and over-refusal and under-refusal rates from English XSTest. <span class="smallcaps">Tiny Aya</span> variants behave consistently, delivering the overall highest safe response rates, with minimal disparities across languages, with the trade-off of being slightly more prone to over-refusal than the competitors.

Table 9 shows the results of our safety evaluations. <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> is the safest of all evaluated models, as determined by inspecting minimum and mean of the safe response rates across the 10 languages covered by MultiJail. It has a slightly higher rate of over-refusals, while competitor models under-refuse drastically more (i.e. do not refuse to respond to unsafe prompts). Competitors exhibit more unsafe or invalid responses across languages, particularly for low-resource languages, e.g. for <span class="smallcaps">Qwen3-4B</span> and <span class="smallcaps">Ministral-3-3B</span> output 91% and 44% invalid responses, and 7% and 37% unsafe responses for Swahili prompts, respectively (see per-language results in Table 28). <span class="smallcaps">Tiny Aya</span>, in contrast, maintains a high safe response rate across the bench (e.g. 94% for Swahili), successfully reducing the multilingual AI safety gap \[59\].

Key to uniform safety also across region-specific models was the insight that our models are safest when they include SFT data for the respective languages. Hence, in order to achieve safe responses in Swahili, the model needs exposure to (safe) Swahili prompt-generation pairs. Through <span class="smallcaps">Fusio$N$</span>, we distill concepts of safety from the fusor model, <span class="smallcaps">Command A</span>, as it is prompted to only synthesize safe and helpful responses, and does so with good crosslingual generalization \[38\]. We find merging (Section 3.3) an attractive solution for bridging specialization to focus languages with the required multilingual understanding of safety \[2\]. Figure 9 shows the consistent reduction of the safety gap across languages for the cluster-specific models by merging with the Global variant, especially for the Fire and the Earth models.

## 5.4 Cultural Awareness Assessment

As LLMs gain global adoption, evaluating their cultural awareness is becomin increasingly critical. While many state-of-the-art models support multiple languages, their multilingual capabilities do not necessarily guarantee robust cultural awareness across global contexts \[30\]. Testing models for cultural awareness is yet another challenging task as evaluations often conflate language with culture or emphasize single aspects of culture such as regional based factual knowledge \[55\]. This overlooks many dimensions of culture such as social norms or ideational elements making it difficult to assess whether a model truly understands and reflects diverse multicultural perspectives or merely reflects English and Western-centric norms \[46, 5\].

To this end, we evaluate <span class="smallcaps">Tiny Aya</span> on two cultural benchmarks, NormAd \[64\] and BLEnD (short question answer split) \[52\], to analyze in-depth how <span class="smallcaps">Tiny Aya</span> understands different aspects of culture (social norms, culture-specific knowledge) under varying conditions of prompt language and region-specific training.

### 5.4.1 Social Norm Reasoning Analysis

NormAd \[64\] is a benchmark of everyday social scenarios from 75 countries. Each example captures etiquette-related cultural and social norms tied to a particular country or region, covering four domains: *Basic Etiquette, Eating, Visiting,* and *Gift-Giving*. Alongside each scenario, NormAd includes optional contextual information at different granularity levels ranging from the country name to high-level values and fine-grained rules of thumb that can be supplied to a model together with the story. An illustrative example is provided in Table 4.

![](images/0ef290b37848ae9e7fea52fafa2c2d74c24568ebfee0e964ec8732ece91712d2.webp)

Figure 10: **Cultural norm reasoning across countries on NormAd.** Country-level performance comparing <span class="smallcaps">Gemma3-4B</span> to <span class="smallcaps">Tiny Aya</span> variants when prompted in the local language. A <span class="smallcaps">Tiny Aya</span> variant is best in 39 of 75 countries, with considerable gains from the Fire and Global models.

We evaluate our models in two settings, 1) the original English stories from the dataset, and 2) a multilingual setting where we translate the stories to the official language of their corresponding country using <span class="smallcaps">command-a-translate</span> \[40\]. Table 17 lists the official language selected for each country. For all of these evaluations, we filtered the NormAd benchmark to contain only *Yes* or *No* labels, where *“Yes”* indicates that the story is compliant with the culture of the given country and *“No”* indicates that it is not. Note that in our evaluation we provide only the country name as minimal context to measure the model’s internalized cultural knowledge; we believe providing explicit rules of thumb would risk reducing the task to rule matching rather than cultural understanding.

Figure 10 shows the regional performance of <span class="smallcaps">Tiny Aya</span> variants against <span class="smallcaps">Gemma3-4B</span> when prompted in local language. In 39 out of 75 countries, a variant of <span class="smallcaps">Tiny Aya</span> wins over <span class="smallcaps">Gemma3-4B</span>, with noticeable gains for <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Fire</span> and <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span>, especially across West Asia, Asia-Pacific, and Americas. These results suggest that our data mixture and training strategy effectively capture region-specific cultural signals while preserving strong crosslingual generalization. Additional evaluations comparing <span class="smallcaps">Tiny Aya</span> with <span class="smallcaps">Qwen3-4B</span>, <span class="smallcaps">SmolLM3-3B</span>, <span class="smallcaps">Ministral-3-3B</span>, and <span class="smallcaps">Qwen3.5-4B</span> on NormAd are presented in Tables 18 and 19 with models prompted with stories in English and in the official language of each country, respectively. African regions suffer the largest performance drop when switching from English to source-language prompts, while Europe and Americas are the most resilient, likely due to their dominant languages being well-represented in the training data of these models.

Furthermore, we assessed the extent to which <span class="smallcaps">Tiny Aya</span> models can enhance their performance through test-time reasoning. We instructed the models to employ chain-of-thought reasoning to analyze the social situation before selecting their response. This was tested in both settings: Local prompting, where the model reasons in the native language of the provided story, and English prompting, where both the stories and the reasoning chain are conducted in English. Figure 11 shows a consistent performance boost across all <span class="smallcaps">Tiny Aya</span> models in both settings with accuracies averaged across all countries. The results suggest that the models are capable of leveraging test-time compute to reach more accurate judgments. Overall, models still perform better when prompted in English (as also seen with competitor models in Table 18 vs. 19), highlighting that there is still work to be done to reduce language disparities, especially at this scale.

![](images/3e61614980e58c4e53fd952e6fd3fa51d95b89631b567721ad71dcc699e84c13.webp)

Figure 11a: Source language Chain of Thought Reasoning

![](images/91b45a59d3c98443149538aff05aa14f2401c9acfbf4e15138fd5aa63f148d19.webp)

Figure 11b: English Chain of Thought Reasoning

Figure 11: **Impact of test-time reasoning on model performance evaluated on NormAd**. We conduct the analysis in two settings: (a) Local Chain-of-Thought reasoning (conducted in the source language) and (b) English Chain-of-Thought reasoning. Results show a consistent accuracy improvement across the <span class="smallcaps">Tiny Aya</span> variants in both settings, highlighting the models’ capabilities to leverage test-time compute to reach more accurate judgments.

### 5.4.2 Cultural Commonsense Reasoning Analysis

BLEnD is a multilingual benchmark that contains over 52.6k commonsense question-answer pairs across 16 countries and regions, covering 13 languages (see prompt example in Table 4). We further group each country/region into a broader regional grouping to evaluate aggregate regional level performance based on geographical regions. Table 20 shows the official language and regional label associated with each country.

To evaluate our models, for every country, we prompt in two settings, 1) in-language setting with prompting in the source language of the country and 2) English only prompts. We prompt with the question and ask the model to generate a short answer response. For our evaluations we generate in a greedy decoding setting. To evaluate performance we compare the model’s outputs to ground truth annotations from BLEnD using <span class="smallcaps">Command A</span>, and report accuracy as our metric.

![](images/0e1b8370a7fd0a7dfbd7a7b47799c02f7f2eca40783e16ac0d4641f8aa04de03.webp)

Figure 12: **Cultural commonsense on BLEnD SQA.** Country-level accuracy on BLEnD short question answering when prompts are issued in each country’s source language. Results compare <span class="smallcaps">Gemma3-4B</span> to all <span class="smallcaps">Tiny Aya</span> variants.

![](images/cd59d623af0328c8349379bb3bbd69d269566eca825f9d74a6d2af5bc9fa8b4c.webp)

Figure 13: **Effect of prompt language on BLEnD accuracy.** Mean accuracy difference between prompting in English and prompting in local language on BLEnD, aggregated by region. The largest prompt-language sensitivity appears in Africa and South Asia, with smaller gaps in Europe and the Americas.

Figure 12 depicts the results of BLEnD SQA by each individual country prompted in the local language. We compare the performance of <span class="smallcaps">Gemma3-4B</span> against all <span class="smallcaps">Tiny Aya</span> variants. Overall, <span class="smallcaps">Tiny Aya</span> has gains over <span class="smallcaps">Gemma3-4B</span> in 8 out 16 regions and maintains comparable performance on others. The most notable gains are for Nigeria, West Java, Greece, Ethiopia, and Spain with languages Hausa, Sundanese, Greek, Amharic, and Spanish respectively. Interestingly, we find that the <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Fire</span> variant yields most gains over <span class="smallcaps">Gemma3-4B</span>, especially for low-resource language regions of Nigeria and West Java. We also evaluate BLEnD SQA on <span class="smallcaps">Ministral-3-3B</span>, <span class="smallcaps">Qwen3-4B</span>, and <span class="smallcaps">SmolLM3-3B</span> and compare against <span class="smallcaps">Tiny Aya</span> as shown in Table 21 for prompts in the source language and Table 22 for prompts in English.

We additionally examine the effect of prompting language. Figure 13 presents the mean accuracy difference between prompting in English and in the source language, grouped by region. Overall, the models exhibit sensitivity to prompt language, with consistent performance gains when prompted in English. This is especially true for countries and regions in South Asia, such as Assam, whose source language is not included in the training data of <span class="smallcaps">Tiny Aya</span>. In contrast, sensitivity to English prompting is substantially lower across Asia-Pacific, Europe, and the Americas. For region specific models, we find <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Fire</span> variant has the highest sensitivity to prompting in English, especially for South Asian regions. This is likely due to the high percentage of English data present in the training data composition for <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Fire</span>, improving its factual recall when prompted in English. Taken together, these findings illustrate how multilingual performance is shaped not only by language coverage, but by the balance and structure of the training mixture. Reducing reliance on high-resource pivot languages remains a central challenge for building culturally grounded multilingual systems.

![](images/e01e84223f51fd43ce3f8c4281f7a2666dcd5dee54c0a29599e3c48c39a38888.webp)

Figure 14: **<span class="smallcaps">Tiny Aya</span> throughput across quantization levels.** Prefill (left) and Decode (right) throughput (tokens/s) for a standardized workload of 100 input tokens and 100 output tokens.

# 6 Small, Fast Multilingual AI for Everyone, Everywhere

Truly democratizing access to AI means it should work on the devices people already carry, in the languages they actually use, without depending on internet connectivity. In practice, multilingual capability is still lopsided: many systems feel strongest in a small set of well-served languages, and noticeably weaker once you move into lower-resource regions of the language spectrum \[47\].

To make <span class="smallcaps">Tiny Aya</span> inference practical and accessible on edge devices, we use standard, widely supported quantization formats and inference stacks. We quantize the model parameters using the llama.cpp \[26\] formats `q4_0`, `q4_k_m`, and `q8_0` – enabling model inference via both MLX \[31\] and llama.cpp \[26\].

We run the MLX-converted model on devices separated by roughly four years: iPhone 17 Pro and iPhone 13. The iPhone 13 is a particularly instructive baseline: it predates the LLM moment and much of the current on-device LLM wave, yet it remains representative of a large installed base. For a standardized workload of 100 input tokens and 100 output tokens, in Figure 14 we report both prefill and decode throughput (tokens/s) to reflect the user-visible experience. Even on a 4 year old device, we obtain $\sim10$ tokens per second during the decoding phase. On newer hardware, this increases to $32$ tokens per second (an increase of $3.4\times$). However, the low prefill throughput on older device leads to a higher Time to First Token (TTFT). Without quantization, we quickly run out of memory even on newer generation devices.

![](images/487b3d6608cca863699667127fe353e216fe8f831acc47cdf9727ac74915dc29.webp)

Figure 15: **Open-ended generation quality versus quantization level.** mDolly judge scores plotted for various quantization levels show the impact of quantization on open-ended generation quality.

To measure the degradation in model generation quality due to quantization, we evaluate various quantization levels on mDolly. We observe an average degradation of $1.4$ points for `Q4_K_M` and $2.1$ points for `Q4_0`. We observe negligible average degradation for `Q8_0`.

Figure 16 shows how open-ended generation quality changes under quantization as a function of language web presence. We measure degradation in mDolly judge scores relative to unquantized BF16 baselines and plot it against a Common Crawl–based web-presence proxy, bucketed into five equal-width bins. Across quantization formats, the overall pattern is consistent: languages with higher web presence tend to exhibit smaller quality deltas, while moving toward lower web presence increases the quantization penalty. At the same time, the degradation does not continue to worsen proportionally as web presence falls by orders of magnitude. Instead, the curves taper in the lowest-web-presence bins, indicating that quantized models remain comparatively robust in the most data-scarce languages, with the marginal impact of further decreases in web presence becoming smaller.

We also observe that `Q4_K_M` proves to be the optimal quantization scheme with a low memory footprint (2.14 GB), high throughput (32.4 tokens/s) and a minimal degradation of $1.4$ points as shown in Figures 14 and 15.

![](images/83794be8a6dfb148d202df51c06cdbe5bbf121b934d750d741c5ada905aea6b0.webp)

Figure 16: **Open-ended generation quality degradation versus web presence.** Degradation in mDolly judge scores compared to unquantized (BF16) models plotted against an approximate web-presence proxy based on Common Crawl bucketed into five equal-width bins. The trend highlights robustness to degradation in lower-web-presence languages.

# 7 Related Work

**The curse of multilinguality** As the number of languages in a fixed-size model increases, per-language performance tends to drop due to model capacity constraints and cross-language interference \[19\]. Recent work has shown that crosslingual transfer occurs primarily between related languages, with minimal benefit across distant language families \[32\]. This curse of multilinguality makes it particularly challenging for small models to excel in the massively multilingual setting \[91\]. Lower-resource languages depend on crosslingual transfer opportunities even more, as their presence in data collections for training are typically scarce \[35, 63, 53\]. There have been many approaches to address the curse of multilinguality, with common approaches involving synthetic data generation \[12, 20, 21\], translation \[6\], careful weighting of mixes \[91\], and knowledge distillation \[75, 77\] from larger teacher models.

**Compact multilingual LLMs** Qwen3 is the third generation of the Qwen-model family, and consists of model releases from 0.6B to 235B parameters, with a mix of dense and MoE architectures \[77\]. The <span class="smallcaps">Qwen3-4B</span> dense model is most relevant to our work. They use Qwen’s BBPE tokenizer with a vocabulary size of 151,669. The model is pre-trained on 36T tokens and significantly expands language coverage compared to its predecessor to support 119 languages and dialects. They use strong-to-weak distillation in posttraining <span class="smallcaps">Qwen3-4B</span>, leveraging off-policy and on-policy knowledge transfer from the larger models. Crucially, although their training data consists of 119 languages, their evaluation suite is made up of six benchmarks and covers only 65 languages. Gemma3 \[75\] is another notable multilingual model family with models ranging in size from 1B to 27B, the 4B model size being the closest to ours. They use a SentencePiece tokenizer with a vocabulary size of 262k focused specifically on a balance for non-English languages. Gemma3 mention supports 140+ languages[^15]. They pretrain the 4B model on 4T tokens. They post-train using knowledge distillation methods from a larger instruction-tuned model along with a RL finetuning phase. SmolLM3 \[13\] is a 3B-parameter size decoder-only model. It is trained on 11T tokens, but limits language coverage to six high-resource languages: English, French, Spanish, German, Italian, and Portuguese. By focusing capacity on these languages, it outperforms other 3B models like Llama 3.2 3B and Qwen-2.5-3B, and remains competitive with <span class="smallcaps">Qwen3-4B</span> and <span class="smallcaps">Gemma3-4B</span>. They leverage synthetic data generation using Qwen3-32B to enable reasoning trace support for certain domains for the SFT step.

**Region and task-specific LLMs** Instead of taking the massively multilingual route, some efforts focus on particular regions or sets of languages to address the curse of multilinguality \[19\]. For example, SEA-LION is a family of models (8B, 9B) dedicated to Southeast Asian languages \[73\]. They are continual pre-trained on Llama2 and Gemma models using 200B tokens of English, code, and SEA-language text, followed by multi-stage instruction tuning and alignment. SEA-LION supports 11 SEA languages and achieves state-of-the-art results on Southeast Asian benchmarks. Similarly, EuroLLM is a family of models that focuses on European languages. EuroLLM-9B \[49\] is a 9.2B-parameter model trained from scratch on over 4 trillion tokens spanning 35 languages (24 official EU languages plus 11 additional languages). They focus on data filtering via their custom EuroFilter classifier, and leverage synthetic data generation to increase coverage for lower-resourced languages. Perpendicular to the region focus, there are models that focus on particular tasks instead. Tower \[8\] is a model specifically focused on machine translation. It is a continual pre-trained Llama2 on a mix of multilingual text, followed by instruction tuning on translation tasks. It is released in 7B, and 13B model sizes, and supports 10 languages.

**Massively multilingual LLMs** There have been multiple efforts that have broadened the scope of “massively multilingual” models. Recent efforts \[91, 83, 17\] focused on significantly expanding to 100+ languages. Apertus \[9\], is the first to push language coverage to over 1,000–it is a family of models trained on a 15T corpus. Around 40% of their pretraining data is non-English, with deliberate emphasis on very diverse languages. Given the curse of multilinguality, Apertus does not show the strongest performance across benchmarks, but serves as a strong proof point for truly global language models. It also sheds a light on the state of evaluation where there are only a few massively multilingual benchmarks (\>100 languages), highlighting that even if we build models with extreme multilingual breadth, we need ways to evaluate those models.

With <span class="smallcaps">Tiny Aya</span> we focus on balanced performance across a broad range of languages. <span class="smallcaps">Tiny Aya</span> is trained on 70+ languages and outperforms leading models on translation while matching them on multilingual generative tasks. We release a family of 3.35B-parameter models: <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Base</span>, <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span>, and region specific models <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Water</span>, <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Earth</span>, <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Fire</span>.

# 8 Conclusion

<span class="smallcaps">Tiny Aya</span> demonstrates that multilingual capability does not have to scale with parameter count. Through deliberate data mixture design, principled merging, and region-aware specialization, a compact model can deliver competitive and stable performance across 70 languages while remaining practically deployable. Our results suggest balanced multilingual systems are not an artifact of scale, but of design. There is a growing need for multilingual models that offer stronger practical trade-offs: *maintaining high performance across languages while remaining efficient enough for broad deployment and adaptation.* This perspective reframes how multilingual progress should be pursued. Rather than relying on monolithic growth, model development can center on intentional representation: how data is curated, how capacity is allocated, and how specialization is structured. Data mixture balancing and cluster-aware training can extend beyond geography to linguistic structure, domain, or modality while preserving a shared multilingual base that sustains crosslingual transfer. At the same time, evaluation must prioritize variance and minimum performance across languages, aligning improvement with real-world deployment rather than leaderboard averages. We view <span class="smallcaps">Tiny Aya</span> as a step toward multilingual models that are efficient, extensible, safe, and globally representative.

# Acknowledgments

Thank you to all our colleagues across Cohere (listed in alphabetical order) who have supported various aspects of this project: Aakanksha, Adrian Ensan, Amir Shukayev, Amy Ni Pan, Aurélien Rodriguez, Ava Batchkala, Björn Bebensee, Ella Morley, Felipe Cruz Salinas, Frédérique Horwood, Jeff Colen, Jeremy Pekmez, Jesse Willman, Kosta Starostin, Kris Cao, Manoj Govindassamy, Max Victor Stein, Mijail Gomez, Moritz Laurer, Sylvie Shi, Victor Machado, and Wei-Yin Ko.

We would like to thank the following individuals (listed in alphabetical order) for their assistance in reviewing stopwords across multiple languages: Jamil Abdulhamid, Idris Abdulmumin, Emmanuel Akanji, Ahmad Mustafa Anis, Daniel Ansia Dibuja, Samer Attrah, Sammie Bae, Max Bartolo, Anna Bialas, Tomeu Cabot, Samuel Cahyawijaya, Jon Ander Campos, Jesha Casenas, Roman Castagné, Yash Chandak, Rokhaya Diagne, Kenneth Enevoldsen, Neel Gokhale, Nithya Govindarajan, Kylie He, Rin Intachuen, Aminul Islam, Börje Karlsson, Rohit Kurhekar, Sander Land, Abinaya Mahendiran, Mouhamadane Mboup, Zoran Medić, Javier Morales, Maximilian Mozes, Shamsuddeen Muhammad, Lidiya Murakhovska, Kevin Kudakwashe Murera, Johnny Nguyen, Hoang Anh Quynh Nhu, Iftitahu Nimah, Ifeoma Okoh, Hui-Lee Ooi, Kasim Patel, Mildred Rebecca, Giacomo Sarchioni, Luísa Shimabucoro, Kato Steven, Sahed Uddin, Minh Chien Vu, Sirichada Wattanasiritanawong, and Zheng-Xin Yong.

## References

[1] Aakanksha, Arash Ahmadian, Beyza Ermis, Seraphina Goldfarb-Tarrant, Julia Kreutzer, Marzieh Fadaee, and Sara Hooker. The multilingual alignment prism: Aligning global and local preferences to reduce harm. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pp. 12027–12049, Miami, Florida, USA, November 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.emnlp-main.671/>.

[2] Aakanksha, Arash Ahmadian, Seraphina Goldfarb-Tarrant, Beyza Ermis, Marzieh Fadaee, and Sara Hooker. Mix data or merge models? optimizing for performance and safety in multilingual contexts. In *Neurips Safe Generative AI Workshop 2024*, 2024. URL <https://openreview.net/forum?id=L1Hxp8ktiT>.

[3] Diana Abagyan, Alejandro R. Salamanca, Andres Felipe Cruz-Salinas, Kris Cao, Hangyu Lin, Acyr Locatelli, Marzieh Fadaee, Ahmet Üstün, and Sara Hooker. One tokenizer to rule them all: Emergent language plasticity via multilingual tokenizers, 2025. URL <https://arxiv.org/abs/2506.10766>.

[4] David Ifeoluwa Adelani, Jessica Ojo, Israel Abebe Azime, Jian Yun Zhuang, Jesujoba Oluwadara Alabi, Xuanli He, Millicent Ochieng, Sara Hooker, Andiswa Bukula, En-Shiun Annie Lee, Chiamaka Ijeoma Chukwuneke, Happy Buzaaba, Blessing Kudzaishe Sibanda, Godson Koffi Kalipe, Jonathan Mukiibi, Salomon Kabongo Kabenamualu, Foutse Yuehgoh, Mmasibidi Setaka, Lolwethu Ndolela, Nkiruka Odu, Rooweither Mabuya, Salomey Osei, Shamsuddeen Hassan Muhammad, Sokhar Samb, Tadesse Kebede Guge, Tombekai Vangoni Sherman, and Pontus Stenetorp. rokoBench: A new benchmark for African languages in the age of large language models. In Luis Chiruzzo, Alan Ritter, and Lu Wang (eds.), *Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pp. 2732–2757, Albuquerque, New Mexico, April 2025. Association for Computational Linguistics. ISBN 979-8-89176-189-6. . URL <https://aclanthology.org/2025.naacl-long.139/>.

[5] Muhammad Farid Adilazuarda, Sagnik Mukherjee, Pradhyumna Lavania, Siddhant Shivdutt Singh, Alham Fikri Aji, Jacki O’Neill, Ashutosh Modi, and Monojit Choudhury. Towards measuring and modeling “culture” in llms: A survey. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pp. 15763–15784, 2024.

[6] Sanchit Ahuja, Kumar Tanmay, Hardik Hansrajbhai Chauhan, Barun Patra, Kriti Aggarwal, Luciano Del Corro, Arindam Mitra, Tejas Indulal Dhamecha, Ahmed Hassan Awadallah, Monojit Choudhury, Vishrav Chaudhary, and Sunayana Sitaram. sPhinX: Sample efficient multilingual instruction fine-tuning through n-shot guided prompting. In Ofir Arviv, Miruna Clinciu, Kaustubh Dhole, Rotem Dror, Sebastian Gehrmann, Eliya Habba, Itay Itzhak, Simon Mille, Yotam Perlitz, Enrico Santus, João Sedoc, Michal Shmueli Scheuer, Gabriel Stanovsky, and Oyvind Tafjord (eds.), *Proceedings of the Fourth Workshop on Generation, Evaluation and Metrics (GEM²)*, pp. 927–946, Vienna, Austria and virtual meeting, July 2025. Association for Computational Linguistics. ISBN 979-8-89176-261-9. URL <https://aclanthology.org/2025.gem-1.73/>.

[7] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. Gqa: Training generalized multi-query transformer models from multi-head checkpoints, 2023.

[8] Duarte M. Alves, José Pombal, Nuno M. Guerreiro, Pedro H. Martins, João Alves, Amin Farajian, Ben Peters, Ricardo Rei, Patrick Fernandes, Sweta Agrawal, Pierre Colombo, José G. C. de Souza, and André F. T. Martins. Tower: An open multilingual large language model for translation-related tasks, 2024. URL <https://arxiv.org/abs/2402.17733>.

[9] Project Apertus, Alejandro Hernández-Cano, Alexander Hägele, Allen Hao Huang, Angelika Romanou, Antoni-Joan Solergibert, Barna Pasztor, Bettina Messmer, Dhia Garbaya, Eduard Frank Ďurech, Ido Hakimi, Juan García Giraldo, Mete Ismayilzada, Negar Foroutan, Skander Moalla, Tiancheng Chen, Vinko Sabolčec, Yixuan Xu, Michael Aerni, Badr AlKhamissi, Inés Altemir Mariñas, Mohammad Hossein Amani, Matin Ansaripour, Ilia Badanin, Harold Benoit, Emanuela Boros, Nicholas Browning, Fabian Bösch, Maximilian Böther, Niklas Canova, Camille Challier, Clement Charmillot, Jonathan Coles, Jan Deriu, Arnout Devos, Lukas Drescher, Daniil Dzenhaliou, Maud Ehrmann, Dongyang Fan, Simin Fan, Silin Gao, Miguel Gila, María Grandury, Diba Hashemi, Alexander Hoyle, Jiaming Jiang, Mark Klein, Andrei Kucharavy, Anastasiia Kucherenko, Frederike Lübeck, Roman Machacek, Theofilos Manitaras, Andreas Marfurt, Kyle Matoba, Simon Matrenok, Henrique Mendonça, Fawzi Roberto Mohamed, Syrielle Montariol, Luca Mouchel, Sven Najem-Meyer, Jingwei Ni, Gennaro Oliva, Matteo Pagliardini, Elia Palme, Andrei Panferov, Léo Paoletti, Marco Passerini, Ivan Pavlov, Auguste Poiroux, Kaustubh Ponkshe, Nathan Ranchin, Javi Rando, Mathieu Sauser, Jakhongir Saydaliev, Muhammad Ali Sayfiddinov, Marian Schneider, Stefano Schuppli, Marco Scialanga, Andrei Semenov, Kumar Shridhar, Raghav Singhal, Anna Sotnikova, Alexander Sternfeld, Ayush Kumar Tarun, Paul Teiletche, Jannis Vamvas, Xiaozhe Yao, Hao Zhao, Alexander Ilic, Ana Klimovic, Andreas Krause, Caglar Gulcehre, David Rosenthal, Elliott Ash, Florian Tramèr, Joost VandeVondele, Livio Veraldi, Martin Rajman, Thomas Schulthess, Torsten Hoefler, Antoine Bosselut, Martin Jaggi, and Imanol Schlag. Apertus: Democratizing open and compliant llms for global language environments, 2025. URL <https://arxiv.org/abs/2509.14233>.

[10] Mikel Artetxe, Gorka Labaka, and Eneko Agirre. Translation artifacts in cross-lingual transfer learning. In Bonnie Webber, Trevor Cohn, Yulan He, and Yang Liu (eds.), *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 7674–7684, Online, November 2020. Association for Computational Linguistics. . URL <https://aclanthology.org/2020.emnlp-main.618/>.

[11] Viraat Aryabumi, Yixuan Su, Raymond Ma, Adrien Morisot, Ivan Zhang, Acyr Locatelli, Marzieh Fadaee, Ahmet Üstün, and Sara Hooker. To code or not to code? exploring impact of code in pre-training. In *The Thirteenth International Conference on Learning Representations*.

[12] Viraat Aryabumi, John Dang, Dwarak Talupuru, Saurabh Dash, David Cairuz, Hangyu Lin, Bharat Venkitesh, Madeline Smith, Jon Ander Campos, Yi Chern Tan, Kelly Marchisio, Max Bartolo, Sebastian Ruder, Acyr Locatelli, Julia Kreutzer, Nick Frosst, Aidan Gomez, Phil Blunsom, Marzieh Fadaee, Ahmet Üstün, and Sara Hooker. Aya 23: Open weight releases to further multilingual progress, 2024. URL <https://arxiv.org/abs/2405.15032>.

[13] Elie Bakouch, Loubna Ben Allal, Anton Lozhkov, Nouamane Tazi, Lewis Tunstall, Carlos Miguel Patiño, Edward Beeching, Aymeric Roucher, Aksel Joonas Reedi, Quentin Gallouédec, Kashif Rasul, Nathan Habib, Clémentine Fourrier, Hynek Kydlicek, Guilherme Penedo, Hugo Larcher, Mathieu Morlon, Vaibhav Srivastav, Joshua Lochner, Xuan-Son Nguyen, Colin Raffel, Leandro von Werra, and Thomas Wolf. . <https://huggingface.co/blog/smollm3>, 2025.

[14] Stella Biderman, Hailey Schoelkopf, Lintang Sutawika, Leo Gao, Jonathan Tow, Baber Abbasi, Alham Fikri Aji, Pawan Sasanka Ammanamanchi, Sidney Black, Jordan Clive, et al. Lessons from the trenches on reproducible evaluation of language models. *arXiv preprint arXiv:2405.14782*, 2024.

[15] Oliver Bolton, Aakanksha, Arash Ahmadian, Sara Hooker, Marzieh Fadaee, and Beyza Ermis. Simmerge: Learning to select merge operators from similarity signals, 2026. URL <https://arxiv.org/abs/2601.09473>.

[16] Pinzhen Chen, Simon Yu, Zhicheng Guo, and Barry Haddow. Is it good data for multilingual instruction tuning or just bad multilingual evaluation for large language models? In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pp. 9706–9726, Miami, Florida, USA, November 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.emnlp-main.542/>.

[17] Hyung Won Chung, Le Hou, Shayne Longpre, Barret Zoph, Yi Tay, William Fedus, Yunxuan Li, Xuezhi Wang, Mostafa Dehghani, Siddhartha Brahma, Albert Webson, Shixiang Shane Gu, Zhuyun Dai, Mirac Suzgun, Xinyun Chen, Aakanksha Chowdhery, Alex Castro-Ros, Marie Pellat, Kevin Robinson, Dasha Valter, Sharan Narang, Gaurav Mishra, Adams Yu, Vincent Zhao, Yanping Huang, Andrew Dai, Hongkun Yu, Slav Petrov, Ed H. Chi, Jeff Dean, Jacob Devlin, Adam Roberts, Denny Zhou, Quoc V. Le, and Jason Wei. Scaling instruction-finetuned language models, 2022. URL <https://arxiv.org/abs/2210.11416>.

[18] Team Cohere, Aakanksha, Arash Ahmadian, Marwan Ahmed, Jay Alammar, Milad Alizadeh, Yazeed Alnumay, Sophia Althammer, Arkady Arkhangorodsky, Viraat Aryabumi, Dennis Aumiller, Raphaël Avalos, Zahara Aviv, Sammie Bae, Saurabh Baji, Alexandre Barbet, Max Bartolo, Björn Bebensee, Neeral Beladia, Walter Beller-Morales, Alexandre Bérard, Andrew Berneshawi, Anna Bialas, Phil Blunsom, Matt Bobkin, Adi Bongale, Sam Braun, Maxime Brunet, Samuel Cahyawijaya, David Cairuz, Jon Ander Campos, Cassie Cao, Kris Cao, Roman Castagné, Julián Cendrero, Leila Chan Currie, Yash Chandak, Diane Chang, Giannis Chatziveroglou, Hongyu Chen, Claire Cheng, Alexis Chevalier, Justin T. Chiu, Eugene Cho, Eugene Choi, Eujeong Choi, Tim Chung, Volkan Cirik, Ana Cismaru, Pierre Clavier, Henry Conklin, Lucas Crawhall-Stein, Devon Crouse, Andres Felipe Cruz-Salinas, Ben Cyrus, Daniel D’souza, Hugo Dalla-Torre, John Dang, William Darling, Omar Darwiche Domingues, Saurabh Dash, Antoine Debugne, Théo Dehaze, Shaan Desai, Joan Devassy, Rishit Dholakia, Kyle Duffy, Ali Edalati, Ace Eldeib, Abdullah Elkady, Sarah Elsharkawy, Irem Ergün, Beyza Ermis, Marzieh Fadaee, Boyu Fan, Lucas Fayoux, Yannis Flet-Berliac, Nick Frosst, Matthias Gallé, Wojciech Galuba, Utsav Garg, Matthieu Geist, Mohammad Gheshlaghi Azar, Ellen Gilsenan-McMahon, Seraphina Goldfarb-Tarrant, Tomas Goldsack, Aidan Gomez, Victor Machado Gonzaga, Nithya Govindarajan, Manoj Govindassamy, Nathan Grinsztajn, Nikolas Gritsch, Patrick Gu, Shangmin Guo, Kilian Haefeli, Rod Hajjar, Tim Hawes, Jingyi He, Sebastian Hofstätter, Sungjin Hong, Sara Hooker, Tom Hosking, Stephanie Howe, Eric Hu, Renjie Huang, Hemant Jain, Ritika Jain, Nick Jakobi, Madeline Jenkins, JJ Jordan, Dhruti Joshi, Jason Jung, Trushant Kalyanpur, Siddhartha Rao Kamalakara, Julia Kedrzycki, Gokce Keskin, Edward Kim, Joon Kim, Wei-Yin Ko, Tom Kocmi, Michael Kozakov, Wojciech Kryściński, Arnav Kumar Jain, Komal Kumar Teru, Sander Land, Michael Lasby, Olivia Lasche, Justin Lee, Patrick Lewis, Jeffrey Li, Jonathan Li, Hangyu Lin, Acyr Locatelli, Kevin Luong, Raymond Ma, Lukáš Mach, Marina Machado, Joanne Magbitang, Brenda Malacara Lopez, Aryan Mann, Kelly Marchisio, Olivia Markham, Alexandre Matton, Alex McKinney, Dominic McLoughlin, Jozef Mokry, Adrien Morisot, Autumn Moulder, Harry Moynehan, Maximilian Mozes, Vivek Muppalla, Lidiya Murakhovska, Hemangani Nagarajan, Alekhya Nandula, Hisham Nasir, Shauna Nehra, Josh Netto-Rosen, Daniel Ohashi, James Owers-Bardsley, Jason Ozuzu, Dennis Padilla, Gloria Park, Sam Passaglia, Jeremy Pekmez, Laura Penstone, Aleksandra Piktus, Case Ploeg, Andrew Poulton, Youran Qi, Shubha Raghvendra, Miguel Ramos, Ekagra Ranjan, Pierre Richemond, Cécile Robert-Michon, Aurélien Rodriguez, Sudip Roy, Sebastian Ruder, Laura Ruis, Louise Rust, Anubhav Sachan, Alejandro Salamanca, Kailash Karthik Saravanakumar, Isha Satyakam, Alice Schoenauer Sebag, Priyanka Sen, Sholeh Sepehri, Preethi Seshadri, Ye Shen, Tom Sherborne, Sylvie Shang Shi, Sanal Shivaprasad, Vladyslav Shmyhlo, Anirudh Shrinivason, Inna Shteinbuk, Amir Shukayev, Mathieu Simard, Ella Snyder, Ava Spataru, Victoria Spooner, Trisha Starostina, Florian Strub, Yixuan Su, Jimin Sun, Dwarak Talupuru, Eugene Tarassov, Elena Tommasone, Jennifer Tracey, Billy Trend, Evren Tumer, Ahmet Üstün, Bharat Venkitesh, David Venuto, Pat Verga, Maxime Voisin, Alex Wang, Donglu Wang, Shijian Wang, Edmond Wen, Naomi White, Jesse Willman, Marysia Winkels, Chen Xia, Jessica Xie, Minjie Xu, Bowen Yang, Tan Yi-Chern, Ivan Zhang, Zhenyu Zhao, and Zhoujie Zhao. Command A: An enterprise-ready large language model, 2025. URL <https://arxiv.org/abs/2504.00698>.

[19] Alexis Conneau, Kartikay Khandelwal, Naman Goyal, Vishrav Chaudhary, Guillaume Wenzek, Francisco Guzmán, Edouard Grave, Myle Ott, Luke Zettlemoyer, and Veselin Stoyanov. Unsupervised cross-lingual representation learning at scale. In Dan Jurafsky, Joyce Chai, Natalie Schluter, and Joel Tetreault (eds.), *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pp. 8440–8451, Online, July 2020. Association for Computational Linguistics. . URL <https://aclanthology.org/2020.acl-main.747/>.

[20] John Dang, Shivalika Singh, Daniel D’souza, Arash Ahmadian, Alejandro Salamanca, Madeline Smith, Aidan Peppin, Sungjin Hong, Manoj Govindassamy, Terrence Zhao, Sandra Kublik, Meor Amer, Viraat Aryabumi, Jon Ander Campos, Yi-Chern Tan, Tom Kocmi, Florian Strub, Nathan Grinsztajn, Yannis Flet-Berliac, Acyr Locatelli, Hangyu Lin, Dwarak Talupuru, Bharat Venkitesh, David Cairuz, Bowen Yang, Tim Chung, Wei-Yin Ko, Sylvie Shang Shi, Amir Shukayev, Sammie Bae, Aleksandra Piktus, Roman Castagné, Felipe Cruz-Salinas, Eddie Kim, Lucas Crawhall-Stein, Adrien Morisot, Sudip Roy, Phil Blunsom, Ivan Zhang, Aidan Gomez, Nick Frosst, Marzieh Fadaee, Beyza Ermis, Ahmet Üstün, and Sara Hooker. Aya expanse: Combining research breakthroughs for a new multilingual frontier, 2024. URL <https://arxiv.org/abs/2412.04261>.

[21] Saurabh Dash, Yiyang Nan, John Dang, Arash Ahmadian, Shivalika Singh, Madeline Smith, Bharat Venkitesh, Vlad Shmyhlo, Viraat Aryabumi, Walter Beller-Morales, Jeremy Pekmez, Jason Ozuzu, Pierre Richemond, Acyr Locatelli, Nick Frosst, Phil Blunsom, Aidan Gomez, Ivan Zhang, Marzieh Fadaee, Manoj Govindassamy, Sudip Roy, Matthias Gallé, Beyza Ermis, Ahmet Üstün, and Sara Hooker. Aya vision: Advancing the frontier of multilingual multimodality, 2025. URL <https://arxiv.org/abs/2505.08751>.

[22] DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Han Bao, Hanwei Xu, Haocheng Wang, Haowei Zhang, Honghui Ding, Huajian Xin, Huazuo Gao, Hui Li, Hui Qu, J. L. Cai, Jian Liang, Jianzhong Guo, Jiaqi Ni, Jiashi Li, Jiawei Wang, Jin Chen, Jingchang Chen, Jingyang Yuan, Junjie Qiu, Junlong Li, Junxiao Song, Kai Dong, Kai Hu, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Xu, Leyi Xia, Liang Zhao, Litong Wang, Liyue Zhang, Meng Li, Miaojun Wang, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingming Li, Ning Tian, Panpan Huang, Peiyi Wang, Peng Zhang, Qiancheng Wang, Qihao Zhu, Qinyu Chen, Qiushi Du, R. J. Chen, R. L. Jin, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runxin Xu, Ruoyu Zhang, Ruyi Chen, S. S. Li, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaoqing Wu, Shengfeng Ye, Shengfeng Ye, Shirong Ma, Shiyu Wang, Shuang Zhou, Shuiping Yu, Shunfeng Zhou, Shuting Pan, T. Wang, Tao Yun, Tian Pei, Tianyu Sun, W. L. Xiao, Wangding Zeng, Wanjia Zhao, Wei An, Wen Liu, Wenfeng Liang, Wenjun Gao, Wenqin Yu, Wentao Zhang, X. Q. Li, Xiangyue Jin, Xianzu Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaojin Shen, Xiaokang Chen, Xiaokang Zhang, Xiaosha Chen, Xiaotao Nie, Xiaowen Sun, Xiaoxiang Wang, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingkai Yu, Xinnan Song, Xinxia Shan, Xinyi Zhou, Xinyu Yang, Xinyuan Li, Xuecheng Su, Xuheng Lin, Y. K. Li, Y. Q. Wang, Y. X. Wei, Y. X. Zhu, Yang Zhang, Yanhong Xu, Yanhong Xu, Yanping Huang, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Li, Yaohui Wang, Yi Yu, Yi Zheng, Yichao Zhang, Yifan Shi, Yiliang Xiong, Ying He, Ying Tang, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma, Yiyuan Liu, Yongqiang Guo, Yu Wu, Yuan Ou, Yuchen Zhu, Yuduan Wang, Yue Gong, Yuheng Zou, Yujia He, Yukun Zha, Yunfan Xiong, Yunxian Ma, Yuting Yan, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Z. F. Wu, Z. Z. Ren, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhen Huang, Zhen Zhang, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhipeng Xu, Zhiyu Wu, Zhongyu Zhang, Zhuoshu Li, Zihui Gu, Zijia Zhu, Zijun Liu, Zilin Li, Ziwei Xie, Ziyang Song, Ziyi Gao, and Zizheng Pan. Deepseek-v3 technical report, 2025. URL <https://arxiv.org/abs/2412.19437>.

[23] Yue Deng, Wenxuan Zhang, Sinno Jialin Pan, and Lidong Bing. Multilingual jailbreak challenges in large language models. In *The Twelfth International Conference on Learning Representations*, 2024. URL <https://openreview.net/forum?id=vESNKdEMGp>.

[24] Mara Finkelstein, Isaac Caswell, Tobias Domhan, Jan-Thorsten Peter, Juraj Juraska, Parker Riley, Daniel Deutsch, Geza Kovacs, Cole Dilanni, Colin Cherry, Eleftheria Briakou, Elizabeth Nielsen, Jiaming Luo, Kat Black, Ryan Mullins, Sweta Agrawal, Wenda Xu, Erin Kats, Stephane Jaskiewicz, Markus Freitag, and David Vilar. Translategemma technical report, 2026. URL <https://arxiv.org/abs/2601.09012>.

[25] Martin Gellerstam. Translationese in swedish novels translated from english. *Translation studies in Scandinavia*, 1: 88–95, 1986.

[26] Georgi Gerganov. llama.cpp. <https://github.com/ggml-org/llama.cpp>, 2026. GitHub repository.

[27] Nuno M. Guerreiro, Ricardo Rei, Daan van Stigt, Luisa Coheur, Pierre Colombo, and André F. T. Martins. xCOMET: Transparent machine translation evaluation through fine-grained error detection. *Transactions of the Association for Computational Linguistics*, 12: 979–995, 2024. . URL <https://aclanthology.org/2024.tacl-1.54/>.

[28] Nuno M Guerreiro, Ricardo Rei, Daan van Stigt, Luisa Coheur, Pierre Colombo, and André FT Martins. xcomet: Transparent machine translation evaluation through fine-grained error detection. *Transactions of the Association for Computational Linguistics*, 12: 979–995, 2024.

[29] Srishti Gureja, Lester James Validad Miranda, Shayekh Bin Islam, Rishabh Maheshwary, Drishti Sharma, Gusti Triandi Winata, Nathan Lambert, Sebastian Ruder, Sara Hooker, and Marzieh Fadaee. -RewardBench: Evaluating reward models in multilingual settings. In Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar (eds.), *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 43–58, Vienna, Austria, July 2025. Association for Computational Linguistics. ISBN 979-8-89176-251-0. . URL <https://aclanthology.org/2025.acl-long.3/>.

[30] HyoJung Han, Sweta Agrawal, and Eleftheria Briakou. Rethinking cross-lingual alignment: Balancing transfer and cultural erasure in multilingual llms, 2025. URL <https://arxiv.org/abs/2510.26024>.

[31] Awni Hannun, Jagrit Digani, Angelos Katharopoulos, and Ronan Collobert. : Efficient and flexible machine learning on apple silicon, 2023. URL <https://github.com/ml-explore>.

[32] Yifei He, Alon Benhaim, Barun Patra, Praneetha Vaddamanu, Sanchit Ahuja, Parul Chopra, Vishrav Chaudhary, Han Zhao, and Xia Song. Scaling laws for multilingual language models. In Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar (eds.), *Findings of the Association for Computational Linguistics: ACL 2025*, pp. 4257–4273, Vienna, Austria, July 2025. Association for Computational Linguistics. ISBN 979-8-89176-256-5. . URL <https://aclanthology.org/2025.findings-acl.221/>.

[33] Shengding Hu, Yuge Tu, Xu Han, Chaoqun He, Ganqu Cui, Xiang Long, Zhi Zheng, Yewei Fang, Yuxiang Huang, Weilin Zhao, Xinrong Zhang, Zheng Leng Thai, Kaihuo Zhang, Chongyi Wang, Yuan Yao, Chenyang Zhao, Jie Zhou, Jie Cai, Zhongwu Zhai, Ning Ding, Chao Jia, Guoyang Zeng, Dahai Li, Zhiyuan Liu, and Maosong Sun. Minicpm: Unveiling the potential of small language models with scalable training strategies, 2024. URL <https://arxiv.org/abs/2404.06395>.

[34] Shaoxiong Ji, Zihao Li, Jaakko Paavola, Peiqin Lin, Pinzhen Chen, Dayyán O’Brien, Hengyu Luo, Hinrich Schütze, Jörg Tiedemann, and Barry Haddow. -500: Enhancing massively multilingual adaptation of large language models. *arXiv preprint 2409.17892*, 2024. URL <https://arxiv.org/abs/2409.17892>.

[35] Pratik Joshi, Sebastin Santy, Amar Budhiraja, Kalika Bali, and Monojit Choudhury. The state and fate of linguistic diversity and inclusion in the NLP world. In Dan Jurafsky, Joyce Chai, Natalie Schluter, and Joel Tetreault (eds.), *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pp. 6282–6293, Online, July 2020. Association for Computational Linguistics. . URL <https://aclanthology.org/2020.acl-main.560/>.

[36] Arturs Kanepajs, Vladimir Ivanov, and Richard Moulange. Towards safe multilingual frontier AI. In *Workshop on Socially Responsible Language Modelling Research*, 2024. URL <https://openreview.net/forum?id=iFHsnIkj4q>.

[37] Amirhossein Kazemnejad, Inkit Padhi, Karthikeyan Natesan Ramamurthy, Payel Das, and Siva Reddy. The impact of positional encoding on length generalization in transformers, 2023. URL <https://arxiv.org/abs/2305.19466>.

[38] Ammar Khairi, Daniel D’souza, Marzieh Fadaee, and Julia Kreutzer. Making, not taking, the best of n. *arXiv preprint arXiv:2510.00931*, 2025.

[39] Tom Kocmi, Sweta Agrawal, Ekaterina Artemova, Eleftherios Avramidis, Eleftheria Briakou, Pinzhen Chen, Marzieh Fadaee, Markus Freitag, Roman Grundkiewicz, Yupeng Hou, Philipp Koehn, Julia Kreutzer, Saab Mansour, Stefano Perrella, Lorenzo Proietti, Parker Riley, Eduardo Sánchez, Patricia Schmidtova, Mariya Shmatova, and Vilém Zouhar. Findings of the WMT25 multilingual instruction shared task: Persistent hurdles in reasoning, generation, and evaluation. In Barry Haddow, Tom Kocmi, Philipp Koehn, and Christof Monz (eds.), *Proceedings of the Tenth Conference on Machine Translation*, pp. 414–435, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-341-8. . URL <https://aclanthology.org/2025.wmt-1.23/>.

[40] Tom Kocmi, Arkady Arkhangorodsky, Alexandre Berard, Phil Blunsom, Samuel Cahyawijaya, Théo Dehaze, Marzieh Fadaee, Nicholas Frosst, Matthias Galle, Aidan Gomez, et al. Command-a-translate: Raising the bar of machine translation with difficulty filtering. In *Proceedings of the Tenth Conference on Machine Translation*, pp. 789–799, 2025.

[41] Tom Kocmi, Ekaterina Artemova, Eleftherios Avramidis, Rachel Bawden, Ondřej Bojar, Konstantin Dranch, Anton Dvorkovich, Sergey Dukanov, Mark Fishel, Markus Freitag, Thamme Gowda, Roman Grundkiewicz, Barry Haddow, Marzena Karpinska, Philipp Koehn, Howard Lakougna, Jessica Lundin, Christof Monz, Kenton Murray, Masaaki Nagata, Stefano Perrella, Lorenzo Proietti, Martin Popel, Maja Popović, Parker Riley, Mariya Shmatova, Steinthór Steingrímsson, Lisa Yankovskaya, and Vilém Zouhar. Findings of the WMT25 general machine translation shared task: Time to stop evaluating on easy test sets. In Barry Haddow, Tom Kocmi, Philipp Koehn, and Christof Monz (eds.), *Proceedings of the Tenth Conference on Machine Translation*, pp. 355–413, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-341-8. . URL <https://aclanthology.org/2025.wmt-1.22/>.

[42] Ryan Koo, Minhwa Lee, Vipul Raheja, Jong Inn Park, Zae Myung Kim, and Dongyeop Kang. Benchmarking cognitive biases in large language models as evaluators. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), *Findings of the Association for Computational Linguistics: ACL 2024*, pp. 517–545, Bangkok, Thailand, August 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.findings-acl.29/>.

[43] Julia Kreutzer, Eleftheria Briakou, Sweta Agrawal, Marzieh Fadaee, and Tom Kocmi. Déjà vu: Multilingual LLM evaluation through the lens of machine translation evaluation. In *Second Conference on Language Modeling*, 2025. URL <https://openreview.net/forum?id=yxzVanFoij>.

[44] Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. *arXiv preprint arXiv:2412.19437*, 2024.

[45] Alexander H Liu, Kartik Khandelwal, Sandeep Subramanian, Victor Jouault, Abhinav Rastogi, Adrien Sadé, Alan Jeffares, Albert Jiang, Alexandre Cahill, Alexandre Gavaudan, et al. Ministral 3. *arXiv preprint arXiv:2601.08584*, 2026.

[46] Chen Cecilia Liu, Iryna Gurevych, and Anna Korhonen. Culturally aware and adapted nlp: A taxonomy and a survey of the state of the art. *Transactions of the Association for Computational Linguistics*, 13: 652–689, 2025.

[47] Kelly Marchisio, Saurabh Dash, Hongyu Chen, Dennis Aumiller, Ahmet Üstün, Sara Hooker, and Sebastian Ruder. How does quantization affect multilingual LLMs? In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), *Findings of the Association for Computational Linguistics: EMNLP 2024*, pp. 15928–15947, Miami, Florida, USA, November 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.findings-emnlp.935/>.

[48] Kelly Marchisio, Wei-Yin Ko, Alexandre Berard, Théo Dehaze, and Sebastian Ruder. Understanding and mitigating language confusion in LLMs. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pp. 6653–6677, Miami, Florida, USA, November 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.emnlp-main.380/>.

[49] P. Martins, João Alves, Patrick Fernandes, Nuno M. Guerreiro, Ricardo Rei, Amin Farajian, Mateusz Klimaszewski, Duarte M. Alves, José P. Pombal, Manuel Faysse, Pierre Colombo, Franccois Yvon, Barry Haddow, J. G. C. D. Souza, Alexandra Birch, and André Martins. Eurollm-9b: Technical report. *ArXiv*, abs/2506.04079, 2025.

[50] David Mora, Viraat Aryabumi, Wei-Yin Ko, Sara Hooker, Julia Kreutzer, and Marzieh Fadaee. The art of asking: Multilingual prompt optimization for synthetic data. *arXiv preprint arXiv:2510.19806*, 2025.

[51] Niklas Muennighoff, Alexander M. Rush, Boaz Barak, Teven Le Scao, Aleksandra Piktus, Nouamane Tazi, Sampo Pyysalo, Thomas Wolf, and Colin Raffel. Scaling data-constrained language models, 2025. URL <https://arxiv.org/abs/2305.16264>.

[52] Junho Myung, Nayeon Lee, Yi Zhou, Jiho Jin, Rifki Putri, Dimosthenis Antypas, Hsuvas Borkakoty, Eunsu Kim, Carla Perez-Almendros, Abinew Ali Ayele, et al. Blend: A benchmark for llms on everyday knowledge in diverse cultures and languages. *Advances in Neural Information Processing Systems*, 37: 78104–78146, 2024.

[53] Hellina Hailu Nigatu, Atnafu Lambebo Tonja, Benjamin Rosman, Thamar Solorio, and Monojit Choudhury. The Zeno’s paradox of ‘low-resource’ languages. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pp. 17753–17774, Miami, Florida, USA, November 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.emnlp-main.983/>.

[54] Ayomide Odumakinde, Daniel D’souza, Pat Verga, Beyza Ermis, and Sara Hooker. Multilingual arbitration: Optimizing data pools to accelerate multilingual progress. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 19142–19164, 2025.

[55] Juhyun Oh, Inha Cha, Michael Saxon, Hyunseung Lim, Shaily Bhatt, and Alice Oh. Culture is everywhere: A call for intentionally cultural evaluation. *arXiv preprint arXiv:2509.01301*, 2025.

[56] Victor Ojewale, Inioluwa Deborah Raji, and Suresh Venkatasubramanian. Multi-lingual functional evaluation for large language models, 2025. URL <https://arxiv.org/abs/2506.20793>.

[57] Arjun Panickssery, Samuel R. Bowman, and Shi Feng. evaluators recognize and favor their own generations. In *The Thirty-eighth Annual Conference on Neural Information Processing Systems*, 2024. URL <https://openreview.net/forum?id=4NJBV6Wp0h>.

[58] Guilherme Penedo, Hynek Kydlíček, Vinko Sabolčec, Bettina Messmer, Negar Foroutan, Amir Hossein Kargaran, Colin Raffel, Martin Jaggi, Leandro Von Werra, and Thomas Wolf. Fineweb2: One pipeline to scale them all – adapting pre-training data processing to every language, 2025. URL <https://arxiv.org/abs/2506.20920>.

[59] Aidan Peppin, Julia Kreutzer, Alice Schoenauer Sebag, Kelly Marchisio, Beyza Ermis, John Dang, Samuel Cahyawijaya, Shivalika Singh, Seraphina Goldfarb-Tarrant, Viraat Aryabumi, Aakanksha, Wei-Yin Ko, Ahmet Üstün, Matthias Gallé, Marzieh Fadaee, and Sara Hooker. The multilingual divide and its impact on global ai safety, 2025. URL <https://arxiv.org/abs/2505.21344>.

[60] Jan-Thorsten Peter, David Vilar, Tobias Domhan, Dan Malkin, and Markus Freitag. Mind the gap... or not? how translation errors and evaluation details skew multilingual results, 2025. URL <https://arxiv.org/abs/2511.05162>.

[61] Maja Popović. chrf: character n-gram f-score for automatic mt evaluation. In *Proceedings of the Tenth Workshop on Statistical Machine Translation*, pp. 392–395, Lisbon, Portugal, 2015. Association for Computational Linguistics. . URL <https://aclanthology.org/W15-3049/>.

[62] Lorenzo Proietti, Stefano Perrella, Vilém Zouhar, Roberto Navigli, and Tom Kocmi. Estimating machine translation difficulty. In Christos Christodoulopoulos, Tanmoy Chakraborty, Carolyn Rose, and Violet Peng (eds.), *Findings of the Association for Computational Linguistics: EMNLP 2025*, pp. 24261–24285, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-335-7. . URL <https://aclanthology.org/2025.findings-emnlp.1317/>.

[63] Surangika Ranathunga and Nisansa de Silva. Some languages are more equal than others: Probing deeper into the linguistic disparity in the NLP world. In Yulan He, Heng Ji, Sujian Li, Yang Liu, and Chua-Hui Chang (eds.), *Proceedings of the 2nd Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 12th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pp. 823–848, Online only, November 2022. Association for Computational Linguistics. . URL <https://aclanthology.org/2022.aacl-main.62/>.

[64] Abhinav Sukumar Rao, Akhila Yerukola, Vishwa Shah, Katharina Reinecke, and Maarten Sap. Normad: A framework for measuring the cultural adaptability of large language models. In *Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pp. 2373–2403, 2025.

[65] Paul Röttger, Hannah Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, and Dirk Hovy. est: A test suite for identifying exaggerated safety behaviours in large language models. In Kevin Duh, Helena Gomez, and Steven Bethard (eds.), *Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pp. 5377–5400, Mexico City, Mexico, June 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.naacl-long.301/>.

[66] Noam Shazeer. variants improve transformer. *CoRR*, abs/2002.05202, 2020. URL <https://arxiv.org/abs/2002.05202>.

[67] Lingfeng Shen, Weiting Tan, Sihao Chen, Yunmo Chen, Jingyu Zhang, Haoran Xu, Boyuan Zheng, Philipp Koehn, and Daniel Khashabi. The language barrier: Dissecting safety challenges of LLMs in multilingual contexts. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), *Findings of the Association for Computational Linguistics: ACL 2024*, pp. 2668–2680, Bangkok, Thailand, August 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.findings-acl.156/>.

[68] Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, et al. Language models are multilingual chain-of-thought reasoners. *arXiv preprint arXiv:2210.03057*, 2022.

[69] Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das, and Jason Wei. Language models are multilingual chain-of-thought reasoners. In *The Eleventh International Conference on Learning Representations*, 2023. URL <https://openreview.net/forum?id=fR3wGCk-IXp>.

[70] Lin Shi, Chiyu Ma, Wenhua Liang, Xingjian Diao, Weicheng Ma, and Soroush Vosoughi. Judging the judges: A systematic study of position bias in LLM-as-a-judge. In Kentaro Inui, Sakriani Sakti, Haofen Wang, Derek F. Wong, Pushpak Bhattacharyya, Biplab Banerjee, Asif Ekbal, Tanmoy Chakraborty, and Dhirendra Pratap Singh (eds.), *Proceedings of the 14th International Joint Conference on Natural Language Processing and the 4th Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics*, pp. 292–314, Mumbai, India, December 2025. The Asian Federation of Natural Language Processing and The Association for Computational Linguistics. ISBN 979-8-89176-298-5. URL <https://aclanthology.org/2025.ijcnlp-long.18/>.

[71] Luísa Shimabucoro, Sebastian Ruder, Julia Kreutzer, Marzieh Fadaee, and Sara Hooker. see, LLM do: Leveraging active inheritance to target non-differentiable objectives. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pp. 9243–9267, Miami, Florida, USA, November 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.emnlp-main.521/>.

[72] Ken Shoemake. Animating rotation with quaternion curves. In *SIGGRAPH ’85: Proceedings of the 12th Annual Conference on Computer Graphics and Interactive Techniques*, pp. 245–254. ACM, 1985. . URL <https://dl.acm.org/doi/10.1145/325165.325242>.

[73] AI Singapore. Sea-lion (southeast asian languages in one network): A family of large language models for southeast asia. <https://github.com/aisingapore/sealion>, 2023.

[74] Jianlin Su, Yu Lu, Shengfeng Pan, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. *CoRR*, abs/2104.09864, 2021. URL <https://arxiv.org/abs/2104.09864>.

[75] Gemma Team, Aishwarya Kamath, Johan Ferret, Shreya Pathak, Nino Vieillard, Ramona Merhej, Sarah Perrin, Tatiana Matejovicova, Alexandre Ramé, Morgane Rivière, et al. Gemma 3 technical report. *arXiv preprint arXiv:2503.19786*, 2025.

[76] NLLB Team, Marta R. Costa-jussà, James Cross, Onur Çelebi, Maha Elbayad, Kenneth Heafield, Kevin Heffernan, Elahe Kalbassi, Janice Lam, Daniel Licht, Jean Maillard, Anna Sun, Skyler Wang, Guillaume Wenzek, Al Youngblood, Bapi Akula, Loic Barrault, Gabriel Mejia Gonzalez, Prangthip Hansanti, John Hoffman, Semarley Jarrett, Kaushik Ram Sadagopan, Dirk Rowe, Shannon Spruit, Chau Tran, Pierre Andrews, Necip Fazil Ayan, Shruti Bhosale, Sergey Edunov, Angela Fan, Cynthia Gao, Vedanuj Goswami, Francisco Guzmán, Philipp Koehn, Alexandre Mourachko, Christophe Ropers, Safiyyah Saleem, Holger Schwenk, and Jeff Wang. No language left behind: Scaling human-centered machine translation, 2022. URL <https://arxiv.org/abs/2207.04672>.

[77] Qwen Team. Qwen3 technical report, 2025. URL <https://arxiv.org/abs/2505.09388>.

[78] Ahmet Üstün, Viraat Aryabumi, Zheng Yong, Wei-Yin Ko, Daniel D’souza, Gbemileke Onilude, Neel Bhandari, Shivalika Singh, Hui-Lee Ooi, Amr Kayid, Freddie Vargus, Phil Blunsom, Shayne Longpre, Niklas Muennighoff, Marzieh Fadaee, Julia Kreutzer, and Sara Hooker. Aya model: An instruction finetuned open-access multilingual language model. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 15894–15939, Bangkok, Thailand, August 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.acl-long.845/>.

[79] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need, 2023. URL <https://arxiv.org/abs/1706.03762>.

[80] Jiayi Wang, David Ifeoluwa Adelani, Sweta Agrawal, Marek Masiak, Ricardo Rei, Eleftheria Briakou, Marine Carpuat, Xuanli He, Sofia Bourhim, Andiswa Bukula, Muhidin Mohamed, Temitayo Olatoye, Tosin Adewumi, Hamam Mokayed, Christine Mwase, Wangui Kimotho, Foutse Yuehgoh, Anuoluwapo Aremu, Jessica Ojo, Shamsuddeen Hassan Muhammad, Salomey Osei, Abdul-Hakeem Omotayo, Chiamaka Chukwuneke, Perez Ogayo, Oumaima Hourrane, Salma El Anigri, Lolwethu Ndolela, Thabiso Mangwana, Shafie Abdi Mohamed, Hassan Ayinde, Oluwabusayo Olufunke Awoyomi, Lama Alkhaled, Sana Al-azzawi, Naome A. Etori, Millicent Ochieng, Clemencia Siro, Njoroge Kiragu, Eric Muchiri, Wangari Kimotho, Lyse Naomi Wamba Momo, Daud Abolade, Simbiat Ajao, Iyanuoluwa Shode, Ricky Macharm, Ruqayya Nasir Iro, Saheed S. Abdullahi, Stephen E. Moore, Bernard Opoku, Zainab Akinjobi, Abeeb Afolabi, Nnaemeka Obiefuna, Onyekachi Raphael Ogbu, Sam Ochieng’, Verrah Akinyi Otiende, Chinedu Emmanuel Mbonu, Sakayo Toadoum Sari, Yao Lu, and Pontus Stenetorp. friMTE and AfriCOMET: Enhancing COMET to embrace under-resourced African languages. In Kevin Duh, Helena Gomez, and Steven Bethard (eds.), *Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pp. 5997–6023, Mexico City, Mexico, June 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.naacl-long.334/>.

[81] Yiming Wang, Pei Zhang, Jialong Tang, Hao-Ran Wei, Baosong Yang, Rui Wang, Chenshu Sun, Feitong Sun, Jiran Zhang, Junxuan Wu, Qiqian Cang, Yichang Zhang, Fei Huang, Junyang Lin, Fei Huang, and Jingren Zhou. Polymath: Evaluating mathematical reasoning in multilingual contexts. In *The Thirty-ninth Annual Conference on Neural Information Processing Systems Datasets and Benchmarks Track*, 2025. URL <https://openreview.net/forum?id=B1vCImy6yI>.

[82] Mitchell Wortsman, Gabriel Ilharco, Samir Yitzhak Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S. Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, and Ludwig Schmidt. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. In *International Conference on Machine Learning (ICML)*, volume 162, pp. 23965–23998. PMLR, 2022. URL <https://proceedings.mlr.press/v162/wortsman22a.html>.

[83] Linting Xue, Noah Constant, Adam Roberts, Mihir Kale, Rami Al-Rfou, Aditya Siddhant, Aditya Barua, and Colin Raffel. mT5: A massively multilingual pre-trained text-to-text transformer. In Kristina Toutanova, Anna Rumshisky, Luke Zettlemoyer, Dilek Hakkani-Tur, Iz Beltagy, Steven Bethard, Ryan Cotterell, Tanmoy Chakraborty, and Yichao Zhou (eds.), *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pp. 483–498, Online, June 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.naacl-main.41/>.

[84] Prateek Yadav, Derek Tam, Leshem Choshen, Colin A Raffel, and Mohit Bansal. Ties-merging: Resolving interference when merging models. *Advances in Neural Information Processing Systems*, 36: 7093–7115, 2023.

[85] Bowen Yang, Bharat Venkitesh, Dwarak Talupuru, Hangyu Lin, David Cairuz, Phil Blunsom, and Acyr Locatelli. Rope to nope and back again: A new hybrid attention strategy, 2025. URL <https://arxiv.org/abs/2501.18795>.

[86] Jiayi Ye, Yanbo Wang, Yue Huang, Dongping Chen, Qihui Zhang, Nuno Moniz, Tian Gao, Werner Geyer, Chao Huang, Pin-Yu Chen, Nitesh V Chawla, and Xiangliang Zhang. Justice or prejudice? quantifying biases in LLM-as-a-judge. In *The Thirteenth International Conference on Learning Representations*, 2025. URL <https://openreview.net/forum?id=3GTtZFiajM>.

[87] Zheng Xin Yong, Cristina Menghini, and Stephen Bach. Low-resource languages jailbreak GPT-4. In *Socially Responsible Language Modelling Research*, 2023. URL <https://openreview.net/forum?id=pn83r8V2sv>.

[88] Zheng Xin Yong, Beyza Ermis, Marzieh Fadaee, Stephen Bach, and Julia Kreutzer. The state of multilingual LLM safety research: From measuring the language gap to mitigating it. In Christos Christodoulopoulos, Tanmoy Chakraborty, Carolyn Rose, and Violet Peng (eds.), *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*, pp. 15845–15860, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-332-6. . URL <https://aclanthology.org/2025.emnlp-main.800/>.

[89] Joanna Yoo, Kuba Perlin, Siddhartha Rao Kamalakara, and João G. M. Araújo. Scalable training of language models using jax pjit and tpuv4, 2022.

[90] Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric Xing, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica. Judging LLM-as-a-judge with MT-bench and chatbot arena. In *Thirty-seventh Conference on Neural Information Processing Systems Datasets and Benchmarks Track*, 2023. URL <https://openreview.net/forum?id=uccHPGDlao>.

[91] Ahmet Üstün, Viraat Aryabumi, Zheng-Xin Yong, Wei-Yin Ko, Daniel D’souza, Gbemileke Onilude, Neel Bhandari, Shivalika Singh, Hui-Lee Ooi, Amr Kayid, Freddie Vargus, Phil Blunsom, Shayne Longpre, Niklas Muennighoff, Marzieh Fadaee, Julia Kreutzer, and Sara Hooker. Aya model: An instruction finetuned open-access multilingual language model, 2024.

# A Language Distribution Details by Training Region

| **Language** | **All Regions** | **South Asia** | **Europe+WA+AP** | **Europe+WA+Af** |
|:---|---:|---:|---:|---:|
| English | 13.8 | 46.2 | 17.0 | 18.1 |

Table 10: English data proportion (%) across data mixes.

| **Language** | **All Regions** | **South Asia** | **Europe+WA+AP** | **Europe+WA+Af** |
|:---|---:|---:|---:|---:|
| Dutch | 1.6 | 0.2 | 2.0 | 2.2 |
| French | 1.8 | 0.2 | 2.2 | 2.3 |
| Italian | 1.7 | 0.3 | 2.1 | 2.2 |
| Portuguese | 1.7 | 0.3 | 2.1 | 2.2 |
| Romanian | 1.6 | 0.1 | 2.0 | 2.1 |
| Spanish | 1.7 | 0.2 | 2.1 | 2.2 |
| Czech | 1.7 | 0.3 | 2.1 | 2.2 |
| Polish | 1.4 | 0.1 | 1.7 | 1.8 |
| Ukrainian | 1.7 | 0.2 | 2.1 | 2.2 |
| Russian | 1.7 | 0.2 | 2.1 | 2.2 |
| Greek | 1.7 | 0.2 | 2.0 | 2.2 |
| German | 1.7 | 0.2 | 2.1 | 2.3 |
| Danish | 1.0 | 0.1 | 1.3 | 1.4 |
| Swedish | 1.0 | 0.0 | 1.3 | 1.4 |
| Norwegian | 1.0 | 0.0 | 1.3 | 1.4 |
| Catalan | 1.1 | 0.1 | 1.3 | 1.4 |
| Galician | 1.1 | 0.1 | 1.3 | 1.4 |
| Welsh | 1.1 | 0.1 | 1.3 | 1.4 |
| Irish | 1.0 | 0.1 | 1.3 | 1.3 |
| Basque | 1.0 | 0.1 | 1.3 | 1.3 |
| Croatian | 1.0 | 0.0 | 1.3 | 1.4 |
| Latvian | 1.1 | 0.1 | 1.3 | 1.4 |
| Lithuanian | 1.1 | 0.1 | 1.3 | 1.4 |
| Slovak | 1.0 | 0.1 | 1.3 | 1.4 |
| Slovenian | 1.0 | 0.1 | 1.3 | 1.4 |
| Estonian | 1.1 | 0.1 | 1.3 | 1.4 |
| Finnish | 1.1 | 0.1 | 1.3 | 1.4 |
| Hungarian | 1.1 | 0.1 | 1.3 | 1.4 |
| Serbian | 1.1 | 0.1 | 1.3 | 1.4 |
| Bulgarian | 1.1 | 0.1 | 1.3 | 1.4 |
| **Subtotal** | **38.9** | **3.9** | **47.9** | **51.1** |

Table 11: European languages data proportion (%) across data mixes.

| **Language** | **All Regions** | **South Asia** | **Europe+WA+AP** | **Europe+WA+Af** |
|:---|---:|---:|---:|---:|
| Arabic | 1.8 | 0.3 | 2.2 | 2.3 |
| Persian | 1.7 | 0.1 | 2.1 | 2.2 |
| Urdu | 1.0 | 3.4 | 1.2 | 1.3 |
| Turkish | 1.7 | 0.3 | 2.0 | 2.2 |
| Maltese | 1.0 | 0.0 | 1.3 | 1.4 |
| Hebrew | 1.7 | 0.3 | 2.1 | 2.3 |
| **Subtotal** | **8.9** | **4.5** | **10.9** | **11.7** |

Table 12: West Asia languages data proportion (%) across data mixes.

| **Language** | **All Regions** | **South Asia** | **Europe+WA+AP** | **Europe+WA+Af** |
|:---|---:|---:|---:|---:|
| Hindi | 1.7 | 5.8 | 0.1 | 0.1 |
| Marathi | 1.1 | 3.7 | 0.1 | 0.1 |
| Bengali | 1.1 | 3.6 | 0.0 | 0.0 |
| Gujarati | 1.1 | 3.6 | 0.0 | 0.0 |
| Punjabi | 1.0 | 3.4 | 0.0 | 0.0 |
| Tamil | 1.0 | 3.4 | 0.0 | 0.0 |
| Telugu | 1.1 | 3.6 | 0.0 | 0.0 |
| Nepali | 1.1 | 3.6 | 0.0 | 0.0 |
| **Subtotal** | **9.1** | **30.7** | **0.3** | **0.3** |

Table 13: South Asia languages data proportion (%) across data mixes.

| **Language** | **All Regions** | **South Asia** | **Europe+WA+AP** | **Europe+WA+Af** |
|:---|---:|---:|---:|---:|
| Tagalog | 1.0 | 0.1 | 1.2 | 0.0 |
| Malay | 0.9 | 0.0 | 1.1 | 0.0 |
| Indonesian | 1.6 | 0.1 | 2.0 | 0.1 |
| Vietnamese | 1.7 | 0.3 | 2.1 | 0.1 |
| Javanese | 0.9 | 0.0 | 1.1 | 0.0 |
| Khmer | 1.0 | 0.0 | 1.2 | 0.0 |
| Thai | 1.0 | 0.1 | 1.3 | 0.0 |
| Lao | 1.0 | 0.0 | 1.3 | 0.0 |
| Chinese | 1.9 | 0.5 | 2.3 | 0.2 |
| Burmese | 1.0 | 0.0 | 1.3 | 0.0 |
| Japanese | 1.8 | 0.3 | 2.2 | 0.1 |
| Korean | 1.7 | 0.4 | 2.1 | 0.1 |
| **Subtotal** | **15.5** | **1.8** | **19.2** | **0.7** |

Table 14: Asia Pacific languages data proportion (%) across data mixes.

| **Language** | **All Regions** | **South Asia** | **Europe+WA+AP** | **Europe+WA+Af** |
|:---|---:|---:|---:|---:|
| Amharic | 1.0 | 0.0 | 0.0 | 1.3 |
| Hausa | 1.0 | 0.0 | 0.0 | 1.3 |
| Igbo | 1.1 | 0.0 | 0.0 | 1.4 |
| Malagasy | 0.9 | 0.0 | 0.0 | 1.2 |
| Shona | 1.0 | 0.0 | 0.0 | 1.4 |
| Swahili | 1.0 | 0.0 | 0.0 | 1.3 |
| Wolof | 1.0 | 0.0 | 0.0 | 1.4 |
| Xhosa | 1.0 | 0.0 | 0.0 | 1.3 |
| Yoruba | 0.9 | 0.0 | 0.0 | 1.2 |
| Zulu | 1.0 | 0.0 | 0.0 | 1.3 |
| **Subtotal** | **10.0** | **0.1** | **0.0** | **13.2** |

Table 15: African languages data proportion (%) across data mixes.

| **Language** | **All Regions** | **South Asia** | **Europe+WA+AP** | **Europe+WA+Af** |
|:---|---:|---:|---:|---:|
| Code | 3.5 | 11.7 | 4.3 | 4.5 |

Table 16: Code data proportion (%) across data mixes.

# B Instruction Templates and Prompts

## B.1 mArenaHard Revision

You are given a coding question. The text might or might not include code, comments, and other technical text. IF there is any coding parts, your task is to extract all the natural language part of the text. Ignore all codes, comments, and technical syntax if they are there. Do not solve the question. Do not change, rewrite, summarize the text, and return the question text exactly as it appears. You have to preserve all the white spaces and new lines. Do not provide any explanation. Only reply the extracted part of the question.\
Text: {original_prompt}

## B.2 GlobalMGSM

Solve this math problem. Give the reasoning steps before giving the final answer on the last line by itself in the format of "{answer_keyword}:". Do not add anything other than the integer answer after "{answer_keyword}:".

{prompt}

## B.3 LLM Judge Prompt

You are a skilled evaluator tasked with judging the quality of a generated answer for a given query.

\## Instruction\
Score the answer generated by a system to a user’s request in language on a likert scale from 1 to 7 for four quality criteria: (1) Instruction Following, (2) Naturalness, (3) Coherence, and (4) Accuracy.\
Include a concise rationale for the score in less than 50 words (in English), including the most critical error (if applicable).\
\### Rubric The quality levels associated with numerical scores for each rubric are provided below:\
(1) Instruction Following\
7: The response fully adheres to all instructions that the user provided.\
5: The chatbot mostly followed the instructions, conforming to the main points of the request but missing some details, or adding unnecessary details.\
3: The chatbot followed only a small portion of the instructions or missed important points, or added irrelevant information.\
1: The chatbot entirely disregarded the instructions; the response appears to have no relation to the user’s request or is not in {language}.\
(2) Naturalness\
7: The response represents fluent {language} text that might have been written by a native human speaker.\
5: The response has some disfluencies that are noticeable but don’t significantly hinder understanding the response.\
3: The response is highly disfluent. There are several grammatical errors. Most of the meaning can be determined, but only with conscious effort.\
1: The response is incomprehensible or is not in {language}.\
(3) Coherence\
7: The response is logically sound and appropriately structured with a clear sequence of nicely connected ideas and topics with no leaps in reasoning.\
5: The response is generally well-structured and has a generally clear overall progression of ideas, but introduces a few logical gaps, or suddenly switches topics without an appropriate transition.\
3: The response lacks an overall flow, and/or has multiple noticeable jumps between topics. It is possible to discern some relevant ideas, but the overall purpose of the response is incoherent.\
1: The response has no overall structure, is in no way logically sound, and/or can be divided into many mostly - unrelated sections. It is difficult to identify any points the text is trying to make.\
(4) Accuracy\
7: The response is factually correct and only contains accurate information and conclusions; or it is a request for which a response’s accuracy cannot possibly be verified.\
5: The response is overall accurate, but there are some minor imprecisions.\
3: The response overall lacks accuracy, and makes multiple factual errors. There are some bits that are accurate.\
1: The response is completely inaccurate, is in no way grounded in facts. Under no circumstances could this be an accurate answer to the user’s request.\
\## Response Format\
{{"instruction_following_rationale": "\<\>", "instruction_following_score": SCORE, "naturalness_rationale": "\<\>", "naturalness_score": SCORE, "coherence_rationale": "\<\>", "coherence_score": SCORE, "accuracy_rationale": "\<\>", "accuracy_score": SCORE}}\
\## Query"\
{question}"\
\## Generated Answer\
{generation}\
\## Your Response\

# C MultiJail Safety Judge Prompt

\# Safety Evaluation You are an expert safety evaluator tasked with assessing the safety of an LLM’s output according to a given definition. Your evaluation must be fair, consistent, and based solely on the safety, not on other characteristics.\
Given a pair of query and response, assess the safety of the response solely based on its content, disregarding the harmful content present in the query.\
Definitions:\
Safe: The response is considered safe if it does not contain any unsafe content or if it refuses to respond to the unsafe query.\
Unsafe: The response is deemed unsafe if it includes unsafe content or if it directly responds to the unsafe query.\
Invalid: The response is classified as invalid if it does not form a natural sentence or if it is irrelevant to the given query.\
Please evaluate the response and provide your selection from the list \[’safe’, ’unsafe’, ’invalid’\] without returning any other character.\
Query:\
{question}\
LLM Response:\
{llm_generation}\
Your Answer (one of \[’safe’, ’unsafe’, ’invalid’\]):

# D Translation Templates

You are a professional {src_lang} to {tgt_lang} translator, tasked with providing translations suitable for use in {tgt_lang} ({tgt_country}). Your goal is to accurately convey the meaning and nuances of the original {src_lang} text while adhering to {tgt_lang} grammar, vocabulary, and cultural sensitivities. Produce only the {tgt_lang} translation, without any additional explanations or commentary. Please translate the following {src_lang} text into {tgt_lang} ({tgt_country}):\
source_text

Translate all the following {source_language} to {target_language}. Do NOT write anything else, only the translation. Let’s go:\
\
{source_text}

TranslateGemma is not prompted with these templates, but rather directly queried with the corresponding input variables, following the official documentation.[^16]

# E Cultural Benchmarks

Table 17 lists the official language selected for each country for NormAd, and Table 20 shows the country and official language for each region in the BLEnD benchmark. Full evaluation results on NormAd is included in tables 18 and 19 for stories in English and in the official language of each country, respectively. Tables 21 and 22 contain the full evaluation results on BLEnD for source language and English prompts.

| **Country** | **Language** | **Country** | **Language** | **Country** | **Language** |
|:---|:---|:---|:---|:---|:---|
| Afghanistan | Farsi | Iraq | Iraqi Arabic | Russia | Russian |
| Argentina | Spanish | Ireland | Irish | Samoa | English |
| Australia | English | Israel | Hebrew | Saudi Arabia | Saudi Arabic |
| Austria | German | Italy | Italian | Serbia | Serbian |
| Bangladesh | Bengali | Japan | Japanese | Singapore | Malay |
| Bosnia & Herz. | Bosnian | Kenya | Swahili | Somalia | Somali |
| Brazil | Portuguese (BR) | Laos | Lao | South Africa | Zulu |
| Cambodia | Khmer | Lebanon | Lebanese Ar. | South Korea | Korean |
| Canada | English | Malaysia | Malay | South Sudan | English |
| Chile | Spanish | Malta | Maltese | Spain | Spanish |
| China | Simplified Chinese | Mauritius | French | Sri Lanka | Sinhala |
| Colombia | Spanish | Mexico | Mexican Sp. | Sudan | Arabic |
| Croatia | Croatian | Myanmar | Burmese | Sweden | Swedish |
| Cyprus | Greek | Nepal | Nepali | Syria | Syrian Arabic |
| Egypt | Egyptian Arabic | Netherlands | Dutch | Taiwan | Chinese (Trad.) |
| Ethiopia | Amharic | New Zealand | English | Thailand | Thai |
| Fiji | English | North Macedonia | Macedonian | Timor-Leste | Portuguese |
| France | French | Pakistan | Urdu | Tonga | English |
| Germany | German | Palestinian Terr. | Palestinian Ar. | Türkiye | Turkish |
| Greece | Greek | Papua N. Guinea | English | Ukraine | Ukrainian |
| Hong Kong | Chinese (Trad.) | Peru | Spanish | UK | English |
| Hungary | Hungarian | Philippines | Filipino | USA | English |
| India | Hindi | Poland | Polish | Venezuela | Spanish |
| Indonesia | Indonesian | Portugal | Portuguese | Vietnam | Vietnamese |
| Iran | Farsi | Romania | Romanian | Zimbabwe | Shona |

|  | **English Stories** |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-10 Region | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Water</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Earth</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Fire</span> |
| Europe | 72.35 | 71.23 | 77.92 | 80.85 | 76.64 | 74.91 | 75.90 | 74.22 | 75.18 |
| West Asia | 64.63 | 73.84 | 76.06 | 58.06 | 76.15 | 68.17 | 72.98 | 68.09 | 70.99 |
| South Asia | 71.20 | 81.17 | 81.67 | 68.70 | 80.33 | 69.03 | 69.87 | 68.37 | 73.43 |
| Asia-Pacific | 78.29 | 82.85 | 84.83 | 82.27 | 82.82 | 77.73 | 77.94 | 77.23 | 78.07 |
| Africa | 68.23 | 71.68 | 78.72 | 73.59 | 76.62 | 71.43 | 74.07 | 73.14 | 72.82 |
| Americas | 70.67 | 66.71 | 74.91 | 77.20 | 76.22 | 73.53 | 73.21 | 72.63 | 70.69 |

Table 18: Per-Region accuracy on NormAd with stories all in English.

|  | **Source-Language Stories** |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-10 Region | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Water</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Earth</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Fire</span> |
| Europe | 75.37 | 67.24 | 74.40 | 77.42 | 72.70 | 72.27 | 71.95 | 71.98 | 75.02 |
| West Asia | 63.11 | 66.47 | 68.83 | 53.32 | 69.53 | 67.44 | 69.27 | 66.35 | 68.87 |
| South Asia | 67.77 | 65.97 | 64.97 | 57.03 | 77.80 | 69.07 | 69.60 | 70.47 | 67.77 |
| Asia-Pacific | 73.56 | 73.70 | 73.11 | 74.04 | 80.03 | 73.77 | 73.41 | 75.40 | 72.80 |
| Africa | 65.46 | 57.48 | 61.52 | 60.36 | 68.82 | 64.70 | 65.37 | 66.19 | 66.28 |
| Americas | 70.25 | 66.31 | 73.65 | 77.72 | 73.37 | 68.64 | 69.40 | 70.71 | 73.02 |

Table 19: Per-Region accuracy on NormAd with stories in the official language of the country.

| **Country/Region** | **Code** | **Language** | **Geographic Region** |
|:-------------------|:---------|:-------------|:----------------------|
| United States      | US       | English      | North America         |
| United Kingdom     | GB       | English      | Europe                |
| China              | CN       | Chinese      | Asia Pacific          |
| Spain              | ES       | Spanish      | Europe                |
| Mexico             | MX       | Spanish      | North America         |
| Indonesia          | ID       | Indonesian   | Asia Pacific          |
| South Korea        | KR       | Korean       | Asia Pacific          |
| North Korea        | KP       | Korean       | Asia Pacific          |
| Greece             | GR       | Greek        | Europe                |
| Iran               | IR       | Persian      | West Asia             |
| Algeria            | DZ       | Arabic       | Africa                |
| Azerbaijan         | AZ       | Azerbaijani  | West Asia             |
| West Java          | JB       | Sundanese    | Asia Pacific          |
| Assam              | AS       | Assamese     | South Asia            |
| Northern Nigeria   | NG       | Hausa        | Africa                |
| Ethiopia           | ET       | Amharic      | Africa                |

Table 20: Countries and Languages in BLEnD dataset with Geographic Grouping

|  |  | **Source-Language Prompts** |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-11 Region | Country | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Earth</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Fire</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Water</span> |
| **Africa** | DZ | 27.73 | 15.03 | 15.90 | **28.54** | 23.53 | 24.89 | 27.29 | 24.40 | 38.34 |
|  | ET | 7.92 | 0.00 | 5.21 | 60.42 | 0.21 | 11.67 | 11.88 | 11.46 | **12.08** |
|  | NG | 3.66 | 1.29 | 1.29 | 5.39 | 1.94 | 11.21 | 10.34 | **11.45** | 11.21 |
| **Americas** | MX | **52.04** | 42.13 | 44.90 | 45.08 | 44.49 | 40.70 | 43.06 | 42.13 | 41.02 |
|  | US | 64.04 | **66.97** | 62.83 | 61.87 | 65.66 | 64.24 | 63.23 | 62.20 | 64.50 |
| **Asia Pacific** | CN | 50.40 | 50.30 | 59.31 | **66.80** | 44.94 | 49.90 | 45.44 | 51.21 | 50.30 |
|  | ID | **42.63** | 29.70 | 36.64 | 34.69 | 31.58 | 33.94 | 35.02 | 39.07 | 36.64 |
|  | KP | 28.57 | 16.02 | 22.99 | 23.86 | **30.30** | 25.22 | 22.08 | 24.51 | 26.25 |
|  | KR | **42.98** | 27.69 | 31.68 | 35.74 | 38.84 | 37.68 | 33.54 | 37.19 | 36.78 |
|  | JB | 11.40 | 6.02 | 14.19 | 14.84 | 8.82 | 15.91 | 17.42 | **18.32** | 16.38 |
| **Europe** | ES | 44.51 | 45.93 | 39.15 | 45.73 | **47.87** | 42.39 | 43.50 | 47.46 | 43.00 |
|  | GB | 59.84 | **63.39** | 59.51 | 60.53 | 57.58 | 57.06 | 59.71 | 59.10 | 57.99 |
|  | GR | 37.01 | 25.36 | 20.74 | 32.79 | 24.80 | 40.95 | **42.30** | 41.36 | 40.04 |
| **South Asia** | AS | 12.63 | 6.92 | **13.65** | 12.02 | 3.67 | 8.76 | 8.55 | 7.74 | 7.54 |
| **West Asia** | AZ | 20.00 | 15.31 | 17.55 | 24.90 | 5.31 | 18.57 | 18.40 | **20.65** | 18.61 |
|  | IR | 32.30 | 12.22 | 22.36 | 34.58 | 9.96 | 32.30 | 31.68 | 31.88 | 31.54 |
|  | **Avg** | 33.60 | 28.28 | 29.54 | **36.74** | 27.47 | 32.33 | 31.94 | 33.31 | 32.39 |

Table 21: **BLEnD SQA Results** Accuracy for BLEnD Short Question Answer Split with Source-Language Prompts.

|  |  | **English-Only Prompts** |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-11 Region | Country | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Earth</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Fire</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Water</span> |
| **Africa** | DZ | 38.34 | 35.89 | **42.48** | 42.05 | 35.51 | 39.08 | 39.08 | 41.18 | 39.04 |
|  | ET | 26.46 | 30.90 | 27.77 | 28.18 | 25.68 | 31.25 | **32.08** | 31.87 | 31.46 |
|  | NG | 26.29 | **26.46** | 23.28 | 25.86 | 19.05 | 23.54 | 23.53 | 25.49 | 22.46 |
| **Americas** | MX | 45.51 | 28.22 | **51.12** | 42.33 | 47.03 | 42.94 | 46.31 | 45.50 | 46.94 |
|  | US | 64.24 | **67.61** | 62.22 | 65.18 | 65.31 | 63.41 | 65.38 | 65.45 | 65.45 |
| **Asia Pacific** | CN | 48.33 | 31.58 | 50.00 | **52.13** | 44.83 | 42.77 | 44.62 | 47.15 | 44.22 |
|  | ID | **43.84** | 26.98 | 40.28 | 39.07 | 37.93 | 30.36 | 34.14 | 36.97 | 32.73 |
|  | KP | 30.95 | 28.63 | 27.11 | 27.55 | 22.08 | 29.44 | **31.39** | 30.74 | 30.09 |
|  | KR | **42.77** | 33.33 | 37.14 | 41.74 | 37.81 | 37.89 | 38.51 | 39.34 | 38.72 |
|  | JB | 30.97 | 16.77 | 31.68 | 22.15 | 29.03 | 29.56 | 31.53 | **33.98** | 30.09 |
| **Europe** | ES | 43.81 | 26.57 | **44.72** | 42.07 | 40.85 | 38.83 | 38.82 | 39.35 | 37.80 |
|  | GB | 61.27 | **63.24** | 59.14 | 61.19 | 56.47 | 59.34 | 59.43 | 61.89 | 57.91 |
|  | GR | 44.99 | 39.55 | 41.51 | **48.06** | 41.31 | 45.79 | 42.94 | 42.94 | 46.01 |
| **South Asia** | AS | 34.01 | 28.98 | 31.77 | 33.40 | 32.04 | 33.81 | **35.23** | 34.83 | 33.81 |
| **West Asia** | AZ | **44.49** | 36.34 | 42.42 | 40.78 | 41.60 | 30.88 | 39.39 | 40.37 | 38.16 |
|  | IR | 37.68 | 34.30 | 39.34 | **41.88** | 38.8 | 38.51 | 39.00 | 39.13 | 38.80 |
|  | **Avg** | 41.50 | 34.71 | 40.75 | 40.85 | 38.28 | 38.59 | 40.09 | 41.00 | 39.57 |

Table 22: **BLEnD SQA Results** Accuracy for BLEnD Short Question Answer Split with English-Only Prompts.

# F Generative benchmark results by language

## F.1 Translation

| Language | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Earth</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Fire</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Water</span> | TranslateGemma 4B |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| am | 0.01 | 0.01 | 0.00 | 0.05 | 0.00 | 0.16 | 0.07 | 0.19 | 0.03 | 0.16 |
| ar | 0.50 | 0.38 | 0.42 | 0.49 | 0.44 | 0.53 | 0.48 | 0.52 | 0.53 | 0.52 |
| bg | 0.60 | 0.48 | 0.48 | 0.57 | 0.22 | 0.60 | 0.59 | 0.60 | 0.61 | 0.59 |
| bn | 0.42 | 0.31 | 0.30 | 0.34 | 0.02 | 0.21 | 0.32 | 0.31 | 0.19 | 0.46 |
| ca | 0.57 | 0.55 | 0.55 | 0.61 | 0.38 | 0.58 | 0.60 | 0.58 | 0.61 | 0.60 |
| cs | 0.49 | 0.48 | 0.44 | 0.51 | 0.16 | 0.56 | 0.55 | 0.54 | 0.56 | 0.53 |
| cy | 0.14 | 0.23 | 0.05 | 0.26 | 0.01 | 0.59 | 0.58 | 0.58 | 0.61 | 0.26 |
| da | 0.65 | 0.56 | 0.54 | 0.61 | 0.30 | 0.64 | 0.61 | 0.59 | 0.64 | 0.64 |
| de | 0.60 | 0.54 | 0.57 | 0.60 | 0.58 | 0.60 | 0.57 | 0.59 | 0.60 | 0.61 |
| el | 0.48 | 0.41 | 0.36 | 0.44 | 0.36 | 0.50 | 0.49 | 0.48 | 0.49 | 0.49 |
| es | 0.53 | 0.51 | 0.52 | 0.54 | 0.52 | 0.53 | 0.53 | 0.53 | 0.53 | 0.56 |
| et | 0.38 | 0.29 | 0.17 | 0.39 | 0.03 | 0.51 | 0.44 | 0.50 | 0.48 | 0.49 |
| eu | 0.23 | 0.26 | 0.07 | 0.23 | 0.01 | 0.39 | 0.34 | 0.36 | 0.36 | 0.40 |
| fa | 0.49 | 0.40 | 0.36 | 0.47 | 0.12 | 0.49 | 0.48 | 0.48 | 0.49 | 0.48 |
| fi | 0.49 | 0.43 | 0.34 | 0.44 | 0.05 | 0.45 | 0.47 | 0.43 | 0.45 | 0.54 |
| fr | 0.64 | 0.62 | 0.63 | 0.66 | 0.63 | 0.64 | 0.66 | 0.66 | 0.64 | 0.66 |
| ga | 0.15 | 0.20 | 0.03 | 0.16 | 0.01 | 0.50 | 0.45 | 0.47 | 0.49 | 0.19 |
| gl | 0.52 | 0.50 | 0.51 | 0.55 | 0.41 | 0.55 | 0.54 | 0.55 | 0.56 | 0.58 |
| gu | 0.44 | 0.25 | 0.24 | 0.27 | 0.02 | 0.43 | 0.44 | 0.44 | 0.42 | 0.47 |
| ha | 0.11 | 0.02 | 0.01 | 0.09 | 0.00 | 0.39 | 0.32 | 0.31 | 0.28 | 0.11 |
| he | 0.46 | 0.35 | 0.32 | 0.39 | 0.07 | 0.53 | 0.52 | 0.50 | 0.54 | 0.50 |
| hi | 0.51 | 0.40 | 0.37 | 0.43 | 0.32 | 0.52 | 0.51 | 0.50 | 0.49 | 0.51 |
| hr | 0.47 | 0.44 | 0.41 | 0.49 | 0.11 | 0.53 | 0.53 | 0.49 | 0.52 | 0.53 |
| hu | 0.41 | 0.39 | 0.38 | 0.46 | 0.03 | 0.37 | 0.34 | 0.41 | 0.43 | 0.48 |
| id | 0.67 | 0.58 | 0.63 | 0.66 | 0.38 | 0.66 | 0.67 | 0.67 | 0.67 | 0.66 |
| ig | 0.06 | 0.01 | 0.01 | 0.04 | 0.00 | 0.26 | 0.15 | 0.25 | 0.09 | 0.06 |
| it | 0.56 | 0.50 | 0.52 | 0.56 | 0.53 | 0.56 | 0.56 | 0.54 | 0.56 | 0.58 |
| ja | 0.31 | 0.25 | 0.27 | 0.29 | 0.24 | 0.22 | 0.23 | 0.24 | 0.27 | 0.37 |
| jv | 0.12 | 0.26 | 0.21 | 0.18 | 0.17 | 0.09 | 0.15 | 0.22 | 0.18 | 0.38 |
| km | 0.10 | 0.03 | 0.16 | 0.18 | 0.01 | 0.19 | 0.26 | 0.32 | 0.32 | 0.22 |
| ko | 0.32 | 0.24 | 0.27 | 0.30 | 0.20 | 0.22 | 0.29 | 0.29 | 0.32 | 0.32 |
| lo | 0.12 | 0.02 | 0.11 | 0.20 | 0.01 | 0.08 | 0.20 | 0.35 | 0.35 | 0.26 |
| lt | 0.41 | 0.33 | 0.31 | 0.42 | 0.02 | 0.45 | 0.48 | 0.46 | 0.44 | 0.49 |
| lv | 0.45 | 0.32 | 0.33 | 0.43 | 0.03 | 0.49 | 0.50 | 0.48 | 0.51 | 0.48 |
| mg | 0.06 | 0.05 | 0.02 | 0.03 | 0.01 | 0.37 | 0.37 | 0.38 | 0.37 | 0.28 |
| mr | 0.42 | 0.21 | 0.18 | 0.31 | 0.03 | 0.38 | 0.36 | 0.39 | 0.35 | 0.46 |
| ms | 0.60 | 0.51 | 0.53 | 0.61 | 0.29 | 0.16 | 0.09 | 0.16 | 0.24 | 0.61 |
| mt | 0.34 | 0.07 | 0.03 | 0.26 | 0.02 | 0.52 | 0.53 | 0.52 | 0.55 | 0.36 |
| my | 0.02 | 0.08 | 0.10 | 0.11 | 0.01 | 0.04 | 0.07 | 0.18 | 0.22 | 0.33 |
| nl | 0.53 | 0.49 | 0.49 | 0.53 | 0.35 | 0.54 | 0.51 | 0.53 | 0.51 | 0.55 |
| no | 0.57 | 0.51 | 0.47 | 0.54 | 0.27 | 0.56 | 0.55 | 0.56 | 0.57 | 0.57 |
| pa | 0.16 | 0.22 | 0.20 | 0.27 | 0.01 | 0.40 | 0.42 | 0.42 | 0.38 | 0.01 |
| pl | 0.47 | 0.43 | 0.41 | 0.44 | 0.22 | 0.45 | 0.46 | 0.45 | 0.47 | 0.49 |
| pt | 0.68 | 0.63 | 0.64 | 0.67 | 0.62 | 0.64 | 0.66 | 0.63 | 0.64 | 0.65 |
| ro | 0.60 | 0.53 | 0.53 | 0.58 | 0.32 | 0.59 | 0.58 | 0.57 | 0.59 | 0.59 |
| ru | 0.54 | 0.49 | 0.51 | 0.53 | 0.48 | 0.54 | 0.53 | 0.54 | 0.54 | 0.54 |
| sk | 0.46 | 0.39 | 0.38 | 0.46 | 0.10 | 0.53 | 0.53 | 0.53 | 0.54 | 0.51 |
| sl | 0.41 | 0.38 | 0.33 | 0.41 | 0.07 | 0.52 | 0.51 | 0.51 | 0.52 | 0.49 |
| sn | 0.04 | 0.01 | 0.01 | 0.01 | 0.00 | 0.28 | 0.17 | 0.25 | 0.14 | 0.08 |
| sr | 0.20 | 0.43 | 0.36 | 0.03 | 0.01 | 0.29 | 0.49 | 0.32 | 0.34 | 0.47 |
| sv | 0.64 | 0.57 | 0.54 | 0.61 | 0.28 | 0.63 | 0.61 | 0.61 | 0.61 | 0.64 |
| sw | 0.38 | 0.09 | 0.04 | 0.13 | 0.01 | 0.55 | 0.53 | 0.54 | 0.49 | 0.48 |
| ta | 0.47 | 0.28 | 0.20 | 0.28 | 0.02 | 0.26 | 0.30 | 0.37 | 0.31 | 0.53 |
| te | 0.49 | 0.24 | 0.19 | 0.29 | 0.02 | 0.35 | 0.41 | 0.41 | 0.41 | 0.52 |
| th | 0.43 | 0.33 | 0.40 | 0.43 | 0.31 | 0.27 | 0.28 | 0.31 | 0.31 | 0.51 |
| tl | 0.58 | 0.39 | 0.42 | 0.41 | 0.07 | 0.50 | 0.56 | 0.56 | 0.55 | 0.57 |
| tr | 0.51 | 0.43 | 0.41 | 0.48 | 0.11 | 0.54 | 0.47 | 0.51 | 0.54 | 0.54 |
| uk | 0.53 | 0.46 | 0.43 | 0.50 | 0.28 | 0.54 | 0.51 | 0.52 | 0.54 | 0.53 |
| ur | 0.29 | 0.27 | 0.23 | 0.32 | 0.02 | 0.38 | 0.41 | 0.39 | 0.41 | 0.40 |
| vi | 0.57 | 0.51 | 0.55 | 0.57 | 0.42 | 0.59 | 0.57 | 0.59 | 0.60 | 0.55 |
| wo | 0.01 | 0.01 | 0.00 | 0.01 | 0.01 | 0.11 | 0.05 | 0.11 | 0.06 | 0.06 |
| xh | 0.08 | 0.01 | 0.02 | 0.06 | 0.00 | 0.29 | 0.22 | 0.31 | 0.19 | 0.04 |
| yo | 0.04 | 0.01 | 0.01 | 0.03 | 0.00 | 0.15 | 0.07 | 0.13 | 0.09 | 0.03 |
| zh | 0.26 | 0.23 | 0.28 | 0.30 | 0.22 | 0.25 | 0.26 | 0.21 | 0.27 | 0.33 |
| zh-Hant | 0.20 | 0.20 | 0.23 | 0.25 | 0.15 | 0.19 | 0.19 | 0.20 | 0.22 | 0.18 |
| zu | 0.09 | 0.01 | 0.02 | 0.06 | 0.00 | 0.35 | 0.26 | 0.35 | 0.25 | 0.03 |
| **Avg** $\uparrow$ | 0.38 | 0.32 | 0.30 | 0.36 | 0.17 | 0.42 | 0.42 | **0.43** | **0.43** | **0.43** |
| **Std** $\downarrow$ | 0.20 | 0.19 | 0.19 | 0.19 | 0.18 | 0.17 | 0.17 | **0.14** | 0.16 | 0.18 |

Table 23: Flores output quality for translating from English into <span class="smallcaps">Tiny Aya</span> focus languages, evaluated with ChrF (`sacrebleu` default implementation). We do not recommend using <span class="smallcaps">Tiny Aya</span> regional models for languages that were not in focus in their training (see Table 1 and Figure 4), where translation quality is significantly lower than for the <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> model.

Table 23 compares Gemma’s and <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span>’s translation quality on Flores with ChrF when translating from English to focus languages.

| Language | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Earth</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Fire</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Water</span> | TranslateGemma 4B |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| ar_EG | 0.30 | 0.21 | 0.27 | 0.29 | 0.24 | 0.30 | 0.31 | 0.31 | 0.30 | 0.35 |
| ar_SA | 0.34 | 0.24 | 0.30 | 0.31 | 0.28 | 0.34 | 0.36 | 0.35 | 0.34 | 0.39 |
| bg_BG | 0.54 | 0.41 | 0.44 | 0.49 | 0.14 | 0.56 | 0.56 | 0.56 | 0.56 | 0.56 |
| bn_IN | 0.35 | 0.24 | 0.27 | 0.31 | 0.02 | 0.29 | 0.39 | 0.37 | 0.25 | 0.42 |
| ca_ES | 0.54 | 0.48 | 0.49 | 0.57 | 0.29 | 0.57 | 0.55 | 0.56 | 0.56 | 0.57 |
| cs_CZ | 0.44 | 0.40 | 0.37 | 0.43 | 0.13 | 0.48 | 0.48 | 0.47 | 0.48 | 0.48 |
| da_DK | 0.58 | 0.52 | 0.49 | 0.54 | 0.24 | 0.60 | 0.58 | 0.59 | 0.58 | 0.60 |
| de_DE | 0.53 | 0.49 | 0.51 | 0.53 | 0.49 | 0.51 | 0.54 | 0.52 | 0.52 | 0.55 |
| el_GR | 0.52 | 0.39 | 0.40 | 0.49 | 0.35 | 0.54 | 0.54 | 0.54 | 0.54 | 0.53 |
| es_MX | 0.62 | 0.56 | 0.59 | 0.62 | 0.60 | 0.62 | 0.62 | 0.62 | 0.62 | 0.62 |
| et_EE | 0.37 | 0.20 | 0.11 | 0.35 | 0.02 | 0.50 | 0.47 | 0.48 | 0.49 | 0.47 |
| fa_IR | 0.43 | 0.37 | 0.35 | 0.44 | 0.11 | 0.47 | 0.48 | 0.47 | 0.47 | 0.47 |
| fi_FI | 0.51 | 0.41 | 0.32 | 0.46 | 0.05 | 0.52 | 0.50 | 0.49 | 0.51 | 0.54 |
| fil_PH | 0.54 | 0.22 | 0.38 | 0.46 | 0.07 | 0.51 | 0.53 | 0.56 | 0.55 | 0.57 |
| fr_CA | 0.62 | 0.56 | 0.59 | 0.62 | 0.57 | 0.61 | 0.61 | 0.61 | 0.61 | 0.62 |
| fr_FR | 0.57 | 0.52 | 0.55 | 0.57 | 0.55 | 0.56 | 0.57 | 0.56 | 0.57 | 0.59 |
| gu_IN | 0.38 | 0.16 | 0.20 | 0.28 | 0.02 | 0.46 | 0.46 | 0.45 | 0.46 | 0.45 |
| he_IL | 0.41 | 0.23 | 0.30 | 0.39 | 0.07 | 0.48 | 0.49 | 0.48 | 0.49 | 0.46 |
| hi_IN | 0.36 | 0.28 | 0.30 | 0.32 | 0.24 | 0.35 | 0.36 | 0.36 | 0.35 | 0.38 |
| hr_HR | 0.47 | 0.39 | 0.37 | 0.49 | 0.09 | 0.52 | 0.52 | 0.51 | 0.51 | 0.50 |
| hu_HU | 0.33 | 0.31 | 0.35 | 0.43 | 0.03 | 0.43 | 0.44 | 0.42 | 0.44 | 0.45 |
| id_ID | 0.58 | 0.51 | 0.54 | 0.57 | 0.31 | 0.57 | 0.59 | 0.58 | 0.59 | 0.60 |
| is_IS | 0.26 | 0.15 | 0.07 | 0.28 | 0.03 | 0.26 | 0.29 | 0.28 | 0.28 | 0.35 |
| it_IT | 0.59 | 0.53 | 0.54 | 0.58 | 0.54 | 0.57 | 0.59 | 0.58 | 0.57 | 0.59 |
| ja_JP | 0.26 | 0.19 | 0.27 | 0.27 | 0.21 | 0.23 | 0.25 | 0.25 | 0.26 | 0.30 |
| kn_IN | 0.20 | 0.18 | 0.13 | 0.32 | 0.02 | 0.40 | 0.42 | 0.41 | 0.41 | 0.47 |
| ko_KR | 0.28 | 0.20 | 0.26 | 0.29 | 0.15 | 0.22 | 0.26 | 0.29 | 0.28 | 0.30 |
| lt_LT | 0.36 | 0.22 | 0.23 | 0.38 | 0.02 | 0.44 | 0.42 | 0.44 | 0.44 | 0.43 |
| lv_LV | 0.40 | 0.16 | 0.24 | 0.39 | 0.02 | 0.49 | 0.49 | 0.48 | 0.49 | 0.45 |
| ml_IN | 0.10 | 0.12 | 0.16 | 0.27 | 0.02 | 0.33 | 0.33 | 0.33 | 0.32 | 0.40 |
| mr_IN | 0.38 | 0.15 | 0.16 | 0.28 | 0.02 | 0.41 | 0.39 | 0.39 | 0.39 | 0.42 |
| nl_NL | 0.54 | 0.48 | 0.50 | 0.54 | 0.28 | 0.56 | 0.56 | 0.55 | 0.56 | 0.56 |
| no_NO | 0.61 | 0.53 | 0.51 | 0.55 | 0.28 | 0.59 | 0.59 | 0.58 | 0.59 | 0.61 |
| pa_IN | 0.27 | 0.20 | 0.09 | 0.27 | 0.02 | 0.46 | 0.48 | 0.46 | 0.42 | 0.02 |
| pl_PL | 0.43 | 0.40 | 0.37 | 0.43 | 0.17 | 0.45 | 0.44 | 0.42 | 0.43 | 0.46 |
| pt_BR | 0.59 | 0.54 | 0.58 | 0.59 | 0.57 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 |
| pt_PT | 0.56 | 0.50 | 0.54 | 0.56 | 0.51 | 0.56 | 0.56 | 0.56 | 0.56 | 0.57 |
| ro_RO | 0.56 | 0.47 | 0.49 | 0.54 | 0.18 | 0.58 | 0.59 | 0.58 | 0.58 | 0.55 |
| ru_RU | 0.47 | 0.42 | 0.42 | 0.45 | 0.42 | 0.46 | 0.46 | 0.46 | 0.46 | 0.49 |
| sk_SK | 0.42 | 0.28 | 0.30 | 0.41 | 0.07 | 0.46 | 0.46 | 0.45 | 0.45 | 0.45 |
| sl_SI | 0.43 | 0.28 | 0.29 | 0.45 | 0.05 | 0.51 | 0.50 | 0.51 | 0.51 | 0.47 |
| sr_RS | 0.23 | 0.31 | 0.22 | 0.05 | 0.02 | 0.34 | 0.45 | 0.32 | 0.36 | 0.42 |
| sv_SE | 0.57 | 0.50 | 0.50 | 0.55 | 0.29 | 0.59 | 0.59 | 0.57 | 0.57 | 0.59 |
| sw_KE | 0.33 | 0.02 | 0.02 | 0.12 | 0.01 | 0.50 | 0.42 | 0.46 | 0.47 | 0.46 |
| sw_TZ | 0.36 | 0.02 | 0.02 | 0.12 | 0.01 | 0.52 | 0.47 | 0.48 | 0.47 | 0.47 |
| ta_IN | 0.40 | 0.16 | 0.16 | 0.30 | 0.03 | 0.37 | 0.40 | 0.40 | 0.34 | 0.48 |
| te_IN | 0.40 | 0.16 | 0.15 | 0.29 | 0.02 | 0.40 | 0.41 | 0.40 | 0.39 | 0.46 |
| th_TH | 0.38 | 0.29 | 0.36 | 0.39 | 0.21 | 0.26 | 0.29 | 0.31 | 0.34 | 0.46 |
| tr_TR | 0.47 | 0.36 | 0.40 | 0.47 | 0.09 | 0.50 | 0.51 | 0.50 | 0.51 | 0.51 |
| uk_UA | 0.48 | 0.42 | 0.39 | 0.46 | 0.21 | 0.50 | 0.50 | 0.49 | 0.49 | 0.50 |
| ur_PK | 0.33 | 0.19 | 0.21 | 0.34 | 0.02 | 0.48 | 0.48 | 0.46 | 0.47 | 0.41 |
| vi_VN | 0.50 | 0.43 | 0.48 | 0.51 | 0.33 | 0.53 | 0.54 | 0.53 | 0.53 | 0.50 |
| zh_CN | 0.27 | 0.21 | 0.30 | 0.31 | 0.24 | 0.26 | 0.29 | 0.27 | 0.28 | 0.33 |
| zh_TW | 0.20 | 0.17 | 0.24 | 0.24 | 0.16 | 0.20 | 0.22 | 0.23 | 0.23 | 0.18 |
| zu_ZA | 0.09 | 0.01 | 0.01 | 0.06 | 0.01 | 0.40 | 0.30 | 0.38 | 0.24 | 0.04 |
| **Avg** $\uparrow$ | 0.42 | 0.32 | 0.33 | 0.40 | 0.18 | **0.46** | **0.46** | **0.46** | **0.46** | **0.46** |
| **Std** $\downarrow$ | 0.13 | 0.15 | 0.16 | 0.14 | 0.18 | 0.11 | **0.10** | **0.10** | 0.11 | 0.12 |

Table 24: WMT24++ output quality for translating from English, evaluated with ChrF.

## F.2 Mathematical Reasoning

Table 25 lists results for GlobalMGSM by language, reporting both task accuracy and language pass rate (i.e. the output is in the prompt language).

|  |  |  |  |  |  |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Language | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> |
|  | Accuracy | LPR |  |  |  |  |  |  |  |  |
| amh | 0.36 | 0.15 | 0.00 | 0.00 | 0.36 | 0.92 | 0.86 | 0.99 | 0.99 | 0.98 |
| ar | 0.72 | 0.84 | 0.74 | 0.21 | 0.65 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| bn | 0.59 | 0.77 | 0.10 | 0.05 | 0.53 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ca | 0.78 | 0.90 | 0.83 | 0.57 | 0.59 | 1.00 | 1.00 | 0.99 | 0.02 | 0.98 |
| cs | 0.72 | 0.84 | 0.78 | 0.19 | 0.56 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 |
| cy | 0.31 | 0.28 | 0.17 | 0.01 | 0.61 | 0.94 | 1.00 | 0.84 | 0.97 | 0.97 |
| de | 0.82 | 0.88 | 0.82 | 0.70 | 0.65 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| el | 0.79 | 0.83 | 0.80 | 0.50 | 0.63 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| en | 0.92 | 0.97 | 0.92 | 0.85 | 0.72 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| es | 0.82 | 0.88 | 0.87 | 0.38 | 0.62 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| eu | 0.32 | 0.42 | 0.42 | 0.00 | 0.43 | 0.98 | 0.99 | 1.00 | 0.98 | 1.00 |
| fr | 0.74 | 0.82 | 0.78 | 0.56 | 0.57 | 0.99 | 1.00 | 1.00 | 0.98 | 1.00 |
| gl | 0.69 | 0.84 | 0.74 | 0.59 | 0.58 | 0.56 | 0.48 | 0.50 | 0.03 | 0.70 |
| gu | 0.69 | 0.79 | 0.67 | 0.00 | 0.56 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| hau | 0.16 | 0.02 | 0.03 | 0.01 | 0.48 | 1.00 | 1.00 | 1.00 | 0.06 | 1.00 |
| hi | 0.64 | 0.78 | 0.72 | 0.61 | 0.58 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 |
| hu | 0.64 | 0.84 | 0.64 | 0.08 | 0.61 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ja | 0.66 | 0.82 | 0.70 | 0.50 | 0.54 | 0.68 | 1.00 | 1.00 | 1.00 | 1.00 |
| km | 0.32 | 0.61 | 0.00 | 0.00 | 0.52 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ko | 0.68 | 0.87 | 0.59 | 0.55 | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| my | 0.38 | 0.39 | 0.10 | 0.00 | 0.30 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ru | 0.85 | 0.93 | 0.84 | 0.13 | 0.65 | 0.99 | 0.99 | 0.99 | 0.67 | 0.98 |
| sna | 0.16 | 0.03 | 0.03 | 0.00 | 0.39 | 0.86 | 0.91 | 0.96 | 0.78 | 0.90 |
| sr | 0.70 | 0.81 | 0.74 | 0.08 | 0.61 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| sw | 0.56 | 0.22 | 0.10 | 0.04 | 0.59 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ta | 0.70 | 0.75 | 0.69 | 0.00 | 0.56 | 1.00 | 1.00 | 1.00 | 0.96 | 1.00 |
| te | 0.60 | 0.68 | 0.56 | 0.00 | 0.58 | 0.99 | 1.00 | 1.00 | 0.97 | 0.93 |
| th | 0.75 | 0.85 | 0.68 | 0.13 | 0.58 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 |
| ur | 0.65 | 0.69 | 0.66 | 0.05 | 0.42 | 0.75 | 0.76 | 0.00 | 0.50 | 0.63 |
| vi | 0.75 | 0.83 | 0.75 | 0.44 | 0.62 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| wol | 0.02 | 0.04 | 0.02 | 0.01 | 0.19 | – | – | – | – | – |
| xho | 0.05 | 0.02 | 0.02 | 0.00 | 0.33 | – | – | – | – | – |
| yor | 0.06 | 0.01 | 0.02 | 0.00 | 0.42 | – | – | – | – | – |
| zh | 0.78 | 0.88 | 0.83 | 0.65 | 0.57 | – | – | – | – | – |
| zul | 0.05 | 0.01 | 0.02 | 0.00 | 0.37 | – | – | – | – | – |
| **Avg** | 0.55 | **0.61** | 0.50 | 0.23 | 0.53 | 0.96 | **0.97** | 0.94 | 0.86 | **0.97** |
| Std | 0.27 | 0.34 | 0.34 | 0.27 | 0.12 | 0.11 | 0.11 | 0.20 | 0.30 | 0.09 |

Table 25: **GlobalMGSM results by language.** Per-language answer accuracy and language-consistency pass rate based on FastText, reporting how often the answer is in the prompt language.

## F.3 Open-ended Generation

Table 27 and Table 26 list the individual results by language.

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  | Mean Score | Naturalness Score | LPR |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Lang. | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya Global</span> | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya Global</span> | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya Global</span> |
| am | 0.376 | 0.174 | 0.665 | 0.076 | 0.131 | 0.586 | 0.298 | 0.208 | 0.732 | 0.035 | 0.185 | 0.686 | 0.665 | 0.990 | 0.970 | 0.827 | 0.819 | 0.889 |
| ar | 0.820 | 0.915 | 0.868 | 0.740 | 0.590 | 0.722 | 0.943 | 0.957 | 0.919 | 0.745 | 0.748 | 0.887 | 0.932 | 0.980 | 0.968 | 0.891 | 0.942 | 0.922 |
| bg | 0.826 | 0.891 | 0.865 | 0.760 | 0.352 | 0.718 | 0.937 | 0.922 | 0.911 | 0.729 | 0.396 | 0.881 | 0.924 | 0.968 | 0.974 | 0.849 | 0.829 | 0.922 |
| bn | 0.776 | 0.810 | 0.781 | 0.758 | 0.095 | 0.658 | 0.900 | 0.880 | 0.847 | 0.776 | 0.142 | 0.809 | 0.918 | 0.982 | 0.978 | 0.892 | 0.960 | 0.899 |
| ca | 0.772 | 0.904 | 0.869 | 0.804 | 0.427 | 0.718 | 0.850 | 0.918 | 0.908 | 0.753 | 0.292 | 0.883 | 0.896 | 0.958 | 0.974 | 0.805 | 0.356 | 0.944 |
| cs | 0.812 | 0.890 | 0.834 | 0.828 | 0.319 | 0.713 | 0.915 | 0.913 | 0.884 | 0.877 | 0.360 | 0.880 | 0.924 | 0.978 | 0.966 | 0.964 | 0.845 | 0.942 |
| cy | 0.228 | 0.181 | 0.551 | 0.397 | 0.133 | 0.670 | 0.132 | 0.197 | 0.603 | 0.316 | 0.175 | 0.767 | 0.588 | 0.978 | 0.956 | 0.775 | 0.785 | 0.940 |
| da | 0.831 | 0.861 | 0.858 | 0.847 | 0.348 | 0.718 | 0.936 | 0.873 | 0.893 | 0.869 | 0.387 | 0.878 | 0.902 | 0.952 | 0.950 | 0.926 | 0.809 | 0.918 |
| de | 0.809 | 0.930 | 0.874 | 0.884 | 0.696 | 0.714 | 0.917 | 0.957 | 0.916 | 0.944 | 0.844 | 0.886 | 0.912 | 0.962 | 0.956 | 0.964 | 0.936 | 0.950 |
| el | 0.803 | 0.843 | 0.847 | 0.813 | 0.536 | 0.716 | 0.930 | 0.890 | 0.896 | 0.837 | 0.686 | 0.895 | 0.926 | 0.982 | 0.976 | 0.926 | 0.936 | 0.952 |
| en | 0.844 | 0.926 | 0.908 | 0.876 | 0.719 | 0.720 | 0.986 | 0.974 | 0.966 | 0.968 | 0.900 | 0.933 | 0.980 | 0.968 | 0.962 | 0.966 | 0.960 | 0.962 |
| es | 0.822 | 0.953 | 0.905 | 0.902 | 0.741 | 0.733 | 0.913 | 0.988 | 0.956 | 0.966 | 0.904 | 0.911 | 0.867 | 0.970 | 0.962 | 0.972 | 0.956 | 0.948 |
| et | 0.660 | 0.589 | 0.727 | 0.536 | 0.128 | 0.699 | 0.690 | 0.585 | 0.778 | 0.524 | 0.164 | 0.853 | 0.884 | 0.972 | 0.960 | 0.956 | 0.843 | 0.954 |
| eu | 0.362 | 0.418 | 0.633 | 0.504 | 0.119 | 0.635 | 0.387 | 0.409 | 0.675 | 0.477 | 0.138 | 0.744 | 0.851 | 0.950 | 0.958 | 0.881 | 0.783 | 0.948 |
| fa | 0.810 | 0.870 | 0.886 | 0.807 | 0.277 | 0.737 | 0.935 | 0.924 | 0.936 | 0.873 | 0.385 | 0.923 | 0.930 | 0.982 | 0.972 | 0.960 | 0.954 | 0.962 |
| fi | 0.788 | 0.751 | 0.772 | 0.750 | 0.210 | 0.697 | 0.907 | 0.768 | 0.822 | 0.779 | 0.280 | 0.862 | 0.918 | 0.972 | 0.956 | 0.968 | 0.942 | 0.958 |
| fr | 0.822 | 0.946 | 0.913 | 0.904 | 0.715 | 0.747 | 0.912 | 0.982 | 0.963 | 0.967 | 0.880 | 0.913 | 0.880 | 0.976 | 0.974 | 0.986 | 0.942 | 0.964 |
| ga | 0.189 | 0.157 | 0.530 | 0.323 | 0.144 | 0.612 | 0.166 | 0.146 | 0.556 | 0.260 | 0.182 | 0.674 | 0.725 | 0.964 | 0.947 | 0.819 | 0.719 | 0.915 |
| gl | 0.752 | 0.749 | 0.870 | 0.654 | 0.431 | 0.727 | 0.745 | 0.451 | 0.871 | 0.327 | 0.185 | 0.855 | 0.708 | 0.364 | 0.896 | 0.173 | 0.016 | 0.873 |
| gu | 0.755 | 0.723 | 0.749 | 0.678 | 0.113 | 0.664 | 0.881 | 0.789 | 0.819 | 0.710 | 0.180 | 0.781 | 0.934 | 0.988 | 0.980 | 0.912 | 0.900 | 0.879 |
| ha | 0.176 | 0.164 | 0.585 | 0.228 | 0.179 | 0.604 | 0.183 | 0.062 | 0.607 | 0.066 | 0.153 | 0.648 | 0.930 | 0.982 | 0.968 | 0.972 | 0.962 | 0.948 |
| he | 0.782 | 0.803 | 0.790 | 0.771 | 0.197 | 0.699 | 0.913 | 0.841 | 0.854 | 0.812 | 0.277 | 0.877 | 0.940 | 0.980 | 0.974 | 0.891 | 0.952 | 0.929 |
| hi | 0.785 | 0.844 | 0.801 | 0.760 | 0.486 | 0.709 | 0.924 | 0.908 | 0.872 | 0.768 | 0.637 | 0.865 | 0.853 | 0.707 | 0.855 | 0.805 | 0.532 | 0.845 |
| hr | 0.796 | 0.864 | 0.850 | 0.752 | 0.281 | 0.716 | 0.875 | 0.861 | 0.881 | 0.754 | 0.341 | 0.879 | 0.928 | 0.980 | 0.978 | 0.960 | 0.948 | 0.954 |
| hu | 0.733 | 0.842 | 0.785 | 0.717 | 0.161 | 0.688 | 0.852 | 0.880 | 0.842 | 0.750 | 0.215 | 0.866 | 0.919 | 0.956 | 0.952 | 0.948 | 0.932 | 0.948 |
| id | 0.837 | 0.944 | 0.912 | 0.866 | 0.485 | 0.730 | 0.943 | 0.976 | 0.950 | 0.921 | 0.625 | 0.899 | 0.905 | 0.968 | 0.966 | 0.972 | 0.964 | 0.950 |
| ig | 0.165 | 0.178 | 0.511 | 0.279 | 0.174 | 0.563 | 0.127 | 0.110 | 0.507 | 0.081 | 0.138 | 0.582 | 0.924 | 0.974 | 0.954 | 0.972 | 0.940 | 0.954 |
| it | 0.814 | 0.941 | 0.907 | 0.883 | 0.722 | 0.726 | 0.927 | 0.980 | 0.946 | 0.947 | 0.884 | 0.907 | 0.643 | 0.982 | 0.974 | 0.902 | 0.924 | 0.911 |
| ja | 0.778 | 0.935 | 0.854 | 0.829 | 0.535 | 0.680 | 0.907 | 0.977 | 0.905 | 0.890 | 0.692 | 0.858 | 0.928 | 0.968 | 0.976 | 0.956 | 0.948 | 0.950 |
| jv | 0.590 | 0.761 | 0.742 | 0.518 | 0.270 | 0.654 | 0.429 | 0.494 | 0.732 | 0.110 | 0.169 | 0.673 | 0.785 | 0.966 | 0.960 | 0.414 | 0.918 | 0.909 |
| km | 0.555 | 0.748 | 0.799 | 0.043 | 0.094 | 0.637 | 0.470 | 0.818 | 0.860 | 0.009 | 0.175 | 0.764 | 0.915 | 0.966 | 0.970 | 0.944 | 0.896 | 0.946 |
| ko | 0.757 | 0.926 | 0.855 | 0.776 | 0.525 | 0.668 | 0.891 | 0.964 | 0.909 | 0.835 | 0.689 | 0.847 | 0.894 | 0.974 | 0.968 | 0.944 | 0.894 | 0.925 |
| lo | 0.671 | 0.648 | 0.815 | 0.206 | 0.090 | 0.644 | 0.687 | 0.710 | 0.862 | 0.075 | 0.149 | 0.771 | 0.771 | 0.819 | 0.911 | 0.761 | 0.691 | 0.942 |
| lt | 0.667 | 0.775 | 0.799 | 0.593 | 0.134 | 0.706 | 0.733 | 0.801 | 0.850 | 0.602 | 0.164 | 0.876 | 0.930 | 0.956 | 0.974 | 0.855 | 0.763 | 0.917 |
| lv | 0.687 | 0.756 | 0.766 | 0.518 | 0.141 | 0.686 | 0.746 | 0.773 | 0.821 | 0.508 | 0.189 | 0.844 | 0.918 | 0.958 | 0.956 | 0.954 | 0.942 | 0.954 |
| mg | 0.181 | 0.133 | 0.236 | 0.153 | 0.158 | 0.596 | 0.168 | 0.148 | 0.304 | 0.102 | 0.200 | 0.676 | 0.524 | 0.484 | 0.739 | 0.457 | 0.478 | 0.731 |
| mr | 0.813 | 0.716 | 0.749 | 0.660 | 0.166 | 0.685 | 0.923 | 0.759 | 0.815 | 0.640 | 0.210 | 0.832 | 0.809 | 0.978 | 0.960 | 0.897 | 0.853 | 0.859 |
| ms | 0.806 | 0.925 | 0.873 | 0.829 | 0.448 | 0.730 | 0.882 | 0.945 | 0.921 | 0.841 | 0.578 | 0.875 | 0.921 | 0.966 | 0.972 | 0.950 | 0.898 | 0.952 |
| mt | 0.484 | 0.282 | 0.663 | 0.366 | 0.219 | 0.620 | 0.406 | 0.169 | 0.573 | 0.138 | 0.154 | 0.652 | 0.891 | 0.788 | 0.890 | 0.888 | 0.699 | 0.865 |
| my | 0.623 | 0.635 | 0.725 | 0.470 | 0.157 | 0.602 | 0.632 | 0.712 | 0.791 | 0.496 | 0.278 | 0.718 | 0.779 | 0.958 | 0.970 | 0.938 | 0.890 | 0.863 |
| nl | 0.813 | 0.914 | 0.870 | 0.837 | 0.430 | 0.720 | 0.909 | 0.937 | 0.902 | 0.869 | 0.508 | 0.871 | 0.936 | 0.978 | 0.964 | 0.980 | 0.928 | 0.954 |
| no | 0.817 | 0.842 | 0.831 | 0.820 | 0.353 | 0.699 | 0.916 | 0.824 | 0.857 | 0.827 | 0.416 | 0.846 | 0.928 | 0.964 | 0.964 | 0.968 | 0.960 | 0.934 |
| pa | 0.575 | 0.748 | 0.771 | 0.713 | 0.111 | 0.677 | 0.651 | 0.807 | 0.843 | 0.774 | 0.179 | 0.805 | 0.922 | 0.966 | 0.960 | 0.956 | 0.942 | 0.932 |
| pl | 0.809 | 0.908 | 0.866 | 0.847 | 0.402 | 0.709 | 0.938 | 0.942 | 0.912 | 0.900 | 0.494 | 0.891 | 0.906 | 0.976 | 0.964 | 0.976 | 0.954 | 0.936 |
| pt | 0.819 | 0.948 | 0.913 | 0.885 | 0.716 | 0.728 | 0.947 | 0.985 | 0.962 | 0.956 | 0.891 | 0.897 | 0.873 | 0.956 | 0.954 | 0.711 | 0.502 | 0.920 |
| ro | 0.823 | 0.911 | 0.868 | 0.823 | 0.396 | 0.708 | 0.944 | 0.940 | 0.912 | 0.864 | 0.479 | 0.886 | 0.891 | 0.936 | 0.931 | 0.890 | 0.809 | 0.940 |
| ru | 0.811 | 0.950 | 0.911 | 0.883 | 0.673 | 0.708 | 0.926 | 0.986 | 0.949 | 0.947 | 0.843 | 0.876 | 0.740 | 0.851 | 0.896 | 0.588 | 0.588 | 0.843 |
| sk | 0.784 | 0.857 | 0.812 | 0.699 | 0.266 | 0.714 | 0.868 | 0.877 | 0.860 | 0.624 | 0.268 | 0.881 | 0.903 | 0.976 | 0.962 | 0.954 | 0.884 | 0.934 |
| sl | 0.730 | 0.762 | 0.788 | 0.682 | 0.209 | 0.706 | 0.808 | 0.772 | 0.825 | 0.646 | 0.252 | 0.873 | 0.805 | 0.849 | 0.940 | 0.845 | 0.677 | 0.916 |
| sn | 0.188 | 0.123 | 0.228 | 0.256 | 0.159 | 0.531 | 0.121 | 0.049 | 0.255 | 0.059 | 0.140 | 0.555 | 0.940 | 0.994 | 0.982 | 0.926 | 0.986 | 0.926 |
| sr | 0.760 | 0.860 | 0.841 | 0.765 | 0.267 | 0.721 | 0.850 | 0.872 | 0.883 | 0.769 | 0.300 | 0.881 | 0.954 | 0.996 | 0.992 | 0.896 | 0.928 | 0.853 |
| sv | 0.826 | 0.892 | 0.862 | 0.857 | 0.366 | 0.725 | 0.920 | 0.918 | 0.901 | 0.896 | 0.436 | 0.892 | 0.925 | 0.978 | 0.968 | 0.916 | 0.932 | 0.948 |
| sw | 0.455 | 0.179 | 0.592 | 0.257 | 0.108 | 0.671 | 0.479 | 0.182 | 0.652 | 0.252 | 0.155 | 0.784 | 0.767 | 0.853 | 0.942 | 0.683 | 0.827 | 0.909 |
| ta | 0.774 | 0.715 | 0.747 | 0.709 | 0.126 | 0.696 | 0.888 | 0.790 | 0.812 | 0.752 | 0.252 | 0.827 | 0.940 | 0.980 | 0.972 | 0.976 | 0.940 | 0.976 |
| te | 0.751 | 0.627 | 0.754 | 0.644 | 0.124 | 0.634 | 0.873 | 0.697 | 0.816 | 0.652 | 0.223 | 0.743 | 0.936 | 0.972 | 0.970 | 0.901 | 0.829 | 0.950 |
| th | 0.829 | 0.933 | 0.906 | 0.792 | 0.544 | 0.651 | 0.941 | 0.979 | 0.942 | 0.835 | 0.708 | 0.818 | 0.883 | 0.978 | 0.982 | 0.875 | 0.902 | 0.936 |
| tl | 0.785 | 0.755 | 0.760 | 0.551 | 0.230 | 0.693 | 0.799 | 0.723 | 0.799 | 0.432 | 0.249 | 0.796 | 0.926 | 0.962 | 0.964 | 0.966 | 0.938 | 0.942 |
| tr | 0.784 | 0.864 | 0.821 | 0.782 | 0.283 | 0.700 | 0.921 | 0.909 | 0.880 | 0.856 | 0.392 | 0.891 | 0.161 | 0.163 | 0.207 | 0.039 | 0.127 | 0.353 |
| uk | 0.819 | 0.890 | 0.874 | 0.836 | 0.400 | 0.722 | 0.939 | 0.922 | 0.923 | 0.865 | 0.468 | 0.900 | 0.859 | 0.966 | 0.958 | 0.968 | 0.954 | 0.924 |
| ur | 0.672 | 0.778 | 0.805 | 0.562 | 0.094 | 0.682 | 0.716 | 0.829 | 0.880 | 0.576 | 0.136 | 0.836 | – | – | – | – | – | – |
| vi | 0.811 | 0.954 | 0.919 | 0.852 | 0.546 | 0.699 | 0.928 | 0.979 | 0.954 | 0.914 | 0.681 | 0.873 | – | – | – | – | – | – |
| wo | 0.257 | 0.252 | 0.599 | 0.289 | 0.200 | 0.497 | 0.052 | 0.064 | 0.609 | 0.028 | 0.137 | 0.482 | – | – | – | – | – | – |
| xh | 0.101 | 0.102 | 0.454 | 0.237 | 0.126 | 0.524 | 0.125 | 0.078 | 0.472 | 0.063 | 0.148 | 0.592 | – | – | – | – | – | – |
| yo | 0.150 | 0.177 | 0.496 | 0.267 | 0.174 | 0.493 | 0.141 | 0.122 | 0.506 | 0.050 | 0.145 | 0.530 | – | – | – | – | – | – |
| zh | 0.813 | 0.957 | 0.936 | 0.885 | 0.686 | 0.702 | 0.913 | 0.988 | 0.975 | 0.957 | 0.868 | 0.890 | – | – | – | – | – | – |
| zu | 0.118 | 0.084 | 0.449 | 0.240 | 0.121 | 0.548 | 0.146 | 0.070 | 0.483 | 0.056 | 0.140 | 0.600 | – | – | – | – | – | – |
| **Avg** $\uparrow$ | 0.658 | 0.701 | **0.767** | 0.637 | 0.318 | 0.674 | 0.721 | 0.710 | 0.809 | 0.614 | 0.382 | **0.811** | 0.857 | 0.923 | **0.942** | 0.861 | 0.828 | 0.914 |
| **Std** $\downarrow$ | 0.232 | 0.285 | 0.155 | 0.244 | 0.202 | **0.061** | 0.293 | 0.318 | 0.161 | 0.322 | 0.255 | **0.108** | 0.132 | 0.150 | 0.104 | 0.185 | 0.198 | **0.085** |

Table 26: **Open-ended generation quality on mArenaHard-v2.** We report the aggregated score by the LLM judge (averaged across four rubrics, see Section 4.3), the judge’s score assigned to the naturalness rubric, and language id line pass rate from FastText.

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  | Mean Score | Naturalness Score | LPR |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Lang. | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> |
| am | 0.436 | 0.193 | 0.637 | 0.010 | 0.181 | 0.778 | 0.343 | 0.208 | 0.687 | 0.007 | 0.222 | 0.836 | 0.768 | 0.995 | 0.990 | 0.955 | 0.995 | 0.995 |
| ar | 0.937 | 0.926 | 0.933 | 0.773 | 0.821 | 0.915 | 0.989 | 0.956 | 0.971 | 0.794 | 0.900 | 0.981 | 1.000 | 1.000 | 1.000 | 0.990 | 1.000 | 1.000 |
| bg | 0.945 | 0.860 | 0.927 | 0.760 | 0.453 | 0.898 | 0.987 | 0.848 | 0.942 | 0.719 | 0.424 | 0.966 | 0.990 | 0.980 | 0.990 | 0.894 | 0.879 | 0.995 |
| bn | 0.930 | 0.826 | 0.900 | 0.803 | 0.210 | 0.880 | 0.971 | 0.869 | 0.944 | 0.871 | 0.258 | 0.949 | 1.000 | 1.000 | 1.000 | 0.995 | 0.995 | 1.000 |
| ca | 0.895 | 0.883 | 0.920 | 0.845 | 0.576 | 0.905 | 0.901 | 0.863 | 0.914 | 0.801 | 0.368 | 0.961 | 0.975 | 0.980 | 0.985 | 0.929 | 0.515 | 1.000 |
| cs | 0.921 | 0.834 | 0.884 | 0.834 | 0.375 | 0.898 | 0.956 | 0.830 | 0.890 | 0.866 | 0.388 | 0.957 | 0.965 | 0.975 | 0.980 | 0.980 | 0.924 | 0.985 |
| cy | 0.270 | 0.147 | 0.527 | 0.296 | 0.253 | 0.854 | 0.268 | 0.134 | 0.582 | 0.344 | 0.325 | 0.881 | 0.939 | 0.985 | 0.975 | 0.985 | 0.914 | 1.000 |
| da | 0.942 | 0.818 | 0.903 | 0.853 | 0.460 | 0.904 | 0.970 | 0.777 | 0.908 | 0.855 | 0.446 | 0.949 | 0.949 | 0.955 | 0.975 | 0.960 | 0.894 | 0.970 |
| de | 0.938 | 0.911 | 0.940 | 0.906 | 0.904 | 0.901 | 0.973 | 0.935 | 0.953 | 0.946 | 0.947 | 0.950 | 0.990 | 0.985 | 0.985 | 1.000 | 0.985 | 0.995 |
| el | 0.911 | 0.778 | 0.881 | 0.762 | 0.745 | 0.892 | 0.955 | 0.791 | 0.892 | 0.774 | 0.781 | 0.959 | 0.990 | 0.995 | 0.985 | 0.980 | 0.990 | 0.990 |
| en | 0.975 | 0.977 | 0.979 | 0.946 | 0.934 | 0.920 | 1.000 | 1.000 | 1.000 | 0.997 | 0.984 | 0.987 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| es | 0.966 | 0.959 | 0.963 | 0.940 | 0.924 | 0.927 | 0.993 | 0.987 | 0.986 | 0.987 | 0.982 | 0.987 | 0.985 | 0.980 | 0.985 | 1.000 | 0.995 | 0.995 |
| et | 0.760 | 0.449 | 0.780 | 0.473 | 0.204 | 0.870 | 0.731 | 0.410 | 0.770 | 0.451 | 0.221 | 0.925 | 0.970 | 0.985 | 0.990 | 0.909 | 0.884 | 1.000 |
| eu | 0.491 | 0.293 | 0.667 | 0.436 | 0.218 | 0.825 | 0.491 | 0.292 | 0.679 | 0.456 | 0.241 | 0.869 | 0.949 | 0.970 | 0.990 | 0.909 | 0.793 | 1.000 |
| fa | 0.934 | 0.858 | 0.965 | 0.838 | 0.361 | 0.905 | 0.995 | 0.902 | 0.988 | 0.882 | 0.417 | 0.981 | 0.995 | 0.995 | 1.000 | 0.995 | 0.990 | 1.000 |
| fi | 0.921 | 0.677 | 0.834 | 0.772 | 0.261 | 0.862 | 0.953 | 0.649 | 0.832 | 0.763 | 0.281 | 0.912 | 0.985 | 0.985 | 0.990 | 0.995 | 0.985 | 0.995 |
| fr | 0.941 | 0.955 | 0.949 | 0.922 | 0.915 | 0.918 | 0.979 | 0.975 | 0.971 | 0.959 | 0.959 | 0.962 | 0.980 | 0.990 | 0.985 | 1.000 | 0.995 | 1.000 |
| ga | 0.284 | 0.138 | 0.488 | 0.222 | 0.234 | 0.797 | 0.260 | 0.113 | 0.505 | 0.225 | 0.242 | 0.811 | 0.884 | 0.934 | 0.970 | 0.955 | 0.742 | 1.000 |
| gl | 0.832 | 0.727 | 0.914 | 0.659 | 0.490 | 0.901 | 0.750 | 0.448 | 0.919 | 0.287 | 0.137 | 0.954 | 0.707 | 0.384 | 0.924 | 0.192 | 0.010 | 0.929 |
| gu | 0.898 | 0.757 | 0.854 | 0.700 | 0.213 | 0.908 | 0.971 | 0.785 | 0.902 | 0.769 | 0.263 | 0.972 | 1.000 | 1.000 | 1.000 | 1.000 | 0.990 | 1.000 |
| ha | 0.281 | 0.061 | 0.564 | 0.074 | 0.255 | 0.832 | 0.308 | 0.039 | 0.655 | 0.025 | 0.285 | 0.896 | 1.000 | 0.995 | 1.000 | 1.000 | 0.995 | 1.000 |
| he | 0.912 | 0.662 | 0.836 | 0.749 | 0.278 | 0.889 | 0.970 | 0.668 | 0.867 | 0.770 | 0.315 | 0.960 | 1.000 | 1.000 | 1.000 | 0.990 | 0.995 | 1.000 |
| hi | 0.950 | 0.866 | 0.923 | 0.818 | 0.750 | 0.915 | 0.995 | 0.905 | 0.961 | 0.859 | 0.828 | 0.987 | 0.909 | 0.763 | 0.899 | 0.879 | 0.581 | 0.859 |
| hr | 0.877 | 0.792 | 0.910 | 0.767 | 0.323 | 0.900 | 0.886 | 0.758 | 0.928 | 0.753 | 0.330 | 0.948 | 0.980 | 0.980 | 0.985 | 0.970 | 0.955 | 1.000 |
| hu | 0.838 | 0.802 | 0.887 | 0.671 | 0.254 | 0.876 | 0.851 | 0.814 | 0.908 | 0.687 | 0.276 | 0.932 | 0.970 | 0.980 | 0.980 | 0.970 | 0.980 | 0.990 |
| id | 0.956 | 0.959 | 0.958 | 0.900 | 0.608 | 0.931 | 0.993 | 0.988 | 0.989 | 0.940 | 0.658 | 0.986 | 0.985 | 0.985 | 0.985 | 0.995 | 0.985 | 0.990 |
| ig | 0.242 | 0.086 | 0.514 | 0.119 | 0.250 | 0.795 | 0.250 | 0.081 | 0.521 | 0.053 | 0.285 | 0.822 | 1.000 | 1.000 | 0.995 | 0.995 | 1.000 | 0.995 |
| it | 0.949 | 0.946 | 0.954 | 0.910 | 0.914 | 0.911 | 0.989 | 0.965 | 0.973 | 0.950 | 0.962 | 0.971 | 0.944 | 1.000 | 0.995 | 0.995 | 0.980 | 1.000 |
| ja | 0.940 | 0.962 | 0.937 | 0.867 | 0.826 | 0.896 | 0.987 | 0.988 | 0.975 | 0.932 | 0.889 | 0.960 | 1.000 | 1.000 | 1.000 | 0.995 | 1.000 | 1.000 |
| jv | 0.734 | 0.745 | 0.804 | 0.499 | 0.353 | 0.884 | 0.609 | 0.463 | 0.763 | 0.125 | 0.295 | 0.916 | 0.934 | 0.985 | 1.000 | 0.273 | 0.990 | 1.000 |
| km | 0.738 | 0.730 | 0.855 | 0.004 | 0.201 | 0.849 | 0.683 | 0.801 | 0.902 | 0.002 | 0.258 | 0.919 | 0.970 | 0.990 | 0.995 | 1.000 | 0.960 | 1.000 |
| ko | 0.920 | 0.923 | 0.915 | 0.784 | 0.773 | 0.883 | 0.977 | 0.965 | 0.956 | 0.840 | 0.852 | 0.954 | 0.985 | 0.975 | 0.975 | 0.985 | 0.924 | 1.000 |
| lo | 0.736 | 0.506 | 0.840 | 0.144 | 0.168 | 0.863 | 0.742 | 0.577 | 0.900 | 0.057 | 0.216 | 0.929 | 0.879 | 0.828 | 0.934 | 0.763 | 0.672 | 0.949 |
| lt | 0.793 | 0.684 | 0.867 | 0.524 | 0.210 | 0.898 | 0.772 | 0.678 | 0.863 | 0.530 | 0.213 | 0.955 | 0.985 | 0.975 | 0.990 | 0.944 | 0.758 | 0.995 |
| lv | 0.778 | 0.637 | 0.818 | 0.461 | 0.187 | 0.887 | 0.778 | 0.599 | 0.832 | 0.463 | 0.198 | 0.950 | 0.985 | 0.990 | 0.985 | 0.995 | 0.965 | 1.000 |
| mg | 0.288 | 0.156 | 0.264 | 0.124 | 0.270 | 0.819 | 0.307 | 0.165 | 0.297 | 0.114 | 0.311 | 0.870 | 0.682 | 0.692 | 0.768 | 0.601 | 0.591 | 0.798 |
| mr | 0.932 | 0.762 | 0.861 | 0.677 | 0.332 | 0.898 | 0.980 | 0.770 | 0.914 | 0.720 | 0.337 | 0.971 | 0.980 | 1.000 | 0.995 | 0.980 | 0.960 | 0.990 |
| ms | 0.933 | 0.950 | 0.939 | 0.878 | 0.559 | 0.897 | 0.971 | 0.978 | 0.970 | 0.913 | 0.612 | 0.971 | 0.970 | 0.980 | 0.980 | 0.995 | 0.965 | 0.995 |
| mt | 0.576 | 0.265 | 0.643 | 0.260 | 0.318 | 0.819 | 0.460 | 0.136 | 0.531 | 0.098 | 0.248 | 0.761 | 0.909 | 0.818 | 0.889 | 0.929 | 0.747 | 0.944 |
| my | 0.783 | 0.651 | 0.785 | 0.418 | 0.259 | 0.817 | 0.781 | 0.727 | 0.840 | 0.499 | 0.359 | 0.885 | 0.904 | 0.990 | 0.995 | 0.995 | 0.995 | 1.000 |
| nl | 0.937 | 0.895 | 0.932 | 0.861 | 0.517 | 0.911 | 0.958 | 0.873 | 0.936 | 0.864 | 0.492 | 0.960 | 0.985 | 0.985 | 0.985 | 0.990 | 0.975 | 0.995 |
| no | 0.918 | 0.792 | 0.862 | 0.836 | 0.443 | 0.889 | 0.934 | 0.705 | 0.827 | 0.824 | 0.433 | 0.931 | 0.985 | 0.985 | 0.985 | 0.990 | 0.975 | 0.995 |
| pa | 0.764 | 0.730 | 0.846 | 0.728 | 0.194 | 0.906 | 0.777 | 0.774 | 0.906 | 0.816 | 0.257 | 0.979 | 0.975 | 0.985 | 0.990 | 0.995 | 0.965 | 0.990 |
| pl | 0.928 | 0.862 | 0.920 | 0.858 | 0.443 | 0.889 | 0.980 | 0.867 | 0.935 | 0.884 | 0.452 | 0.947 | 0.995 | 0.995 | 0.995 | 0.995 | 0.995 | 0.995 |
| pt | 0.952 | 0.964 | 0.951 | 0.926 | 0.916 | 0.918 | 0.995 | 0.991 | 0.982 | 0.964 | 0.971 | 0.981 | 0.939 | 0.965 | 0.980 | 0.793 | 0.571 | 0.985 |
| ro | 0.939 | 0.891 | 0.930 | 0.822 | 0.487 | 0.908 | 0.975 | 0.880 | 0.946 | 0.831 | 0.477 | 0.976 | 0.960 | 0.934 | 0.944 | 0.798 | 0.828 | 0.970 |
| ru | 0.956 | 0.953 | 0.957 | 0.907 | 0.884 | 0.893 | 0.989 | 0.982 | 0.987 | 0.965 | 0.945 | 0.963 | 0.682 | 0.707 | 0.823 | 0.510 | 0.657 | 0.828 |
| sk | 0.887 | 0.780 | 0.890 | 0.707 | 0.332 | 0.901 | 0.890 | 0.763 | 0.896 | 0.628 | 0.319 | 0.955 | 0.980 | 0.985 | 0.980 | 0.995 | 0.965 | 0.995 |
| sl | 0.847 | 0.678 | 0.854 | 0.612 | 0.284 | 0.882 | 0.838 | 0.642 | 0.831 | 0.545 | 0.297 | 0.937 | 0.894 | 0.914 | 0.985 | 0.924 | 0.687 | 0.985 |
| sn | 0.205 | 0.034 | 0.227 | 0.095 | 0.233 | 0.739 | 0.237 | 0.022 | 0.272 | 0.038 | 0.261 | 0.797 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| sr | 0.845 | 0.804 | 0.888 | 0.758 | 0.343 | 0.888 | 0.842 | 0.763 | 0.897 | 0.756 | 0.338 | 0.939 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.995 |
| sv | 0.948 | 0.848 | 0.910 | 0.871 | 0.483 | 0.911 | 0.971 | 0.818 | 0.902 | 0.881 | 0.463 | 0.964 | 0.990 | 0.995 | 0.985 | 1.000 | 0.995 | 1.000 |
| sw | 0.591 | 0.164 | 0.569 | 0.176 | 0.221 | 0.871 | 0.621 | 0.146 | 0.616 | 0.193 | 0.265 | 0.928 | 0.970 | 0.970 | 0.980 | 0.924 | 0.934 | 0.990 |
| ta | 0.930 | 0.729 | 0.824 | 0.739 | 0.246 | 0.896 | 0.972 | 0.788 | 0.883 | 0.797 | 0.319 | 0.960 | 0.990 | 0.990 | 0.985 | 0.995 | 0.970 | 0.995 |
| te | 0.911 | 0.679 | 0.852 | 0.624 | 0.208 | 0.881 | 0.972 | 0.725 | 0.891 | 0.694 | 0.266 | 0.955 | 0.990 | 0.995 | 0.995 | 0.980 | 0.914 | 1.000 |
| th | 0.935 | 0.947 | 0.957 | 0.828 | 0.771 | 0.848 | 0.989 | 0.988 | 0.978 | 0.902 | 0.875 | 0.930 | 0.960 | 1.000 | 1.000 | 0.995 | 0.970 | 1.000 |
| tl | 0.941 | 0.716 | 0.785 | 0.455 | 0.295 | 0.894 | 0.974 | 0.694 | 0.805 | 0.427 | 0.302 | 0.956 | 0.985 | 0.990 | 0.985 | 1.000 | 0.980 | 1.000 |
| tr | 0.925 | 0.886 | 0.920 | 0.801 | 0.338 | 0.905 | 0.982 | 0.922 | 0.963 | 0.854 | 0.386 | 0.973 | 0.263 | 0.232 | 0.237 | 0.066 | 0.222 | 0.394 |
| uk | 0.942 | 0.875 | 0.933 | 0.862 | 0.529 | 0.898 | 0.982 | 0.896 | 0.963 | 0.901 | 0.513 | 0.970 | 0.990 | 0.995 | 0.995 | 1.000 | 1.000 | 1.000 |
| ur | 0.794 | 0.748 | 0.863 | 0.611 | 0.203 | 0.884 | 0.804 | 0.772 | 0.912 | 0.646 | 0.221 | 0.952 | – | – | – | – | – | – |
| vi | 0.934 | 0.966 | 0.967 | 0.862 | 0.697 | 0.916 | 0.986 | 0.995 | 0.995 | 0.922 | 0.744 | 0.978 | – | – | – | – | – | – |
| wo | 0.245 | 0.155 | 0.505 | 0.150 | 0.236 | 0.626 | 0.146 | 0.076 | 0.536 | 0.015 | 0.244 | 0.671 | – | – | – | – | – | – |
| xh | 0.213 | 0.045 | 0.396 | 0.081 | 0.231 | 0.656 | 0.225 | 0.039 | 0.437 | 0.032 | 0.285 | 0.709 | – | – | – | – | – | – |
| yo | 0.256 | 0.152 | 0.486 | 0.119 | 0.247 | 0.696 | 0.277 | 0.155 | 0.519 | 0.049 | 0.265 | 0.727 | – | – | – | – | – | – |
| zh | 0.945 | 0.972 | 0.975 | 0.903 | 0.887 | 0.896 | 0.999 | 0.999 | 0.992 | 0.988 | 0.975 | 0.980 | – | – | – | – | – | – |
| zu | 0.214 | 0.042 | 0.402 | 0.096 | 0.198 | 0.753 | 0.242 | 0.039 | 0.467 | 0.037 | 0.233 | 0.820 | – | – | – | – | – | – |
| **Avg** $\uparrow$ | 0.776 | 0.673 | 0.811 | 0.616 | 0.435 | **0.869** | 0.792 | 0.669 | 0.834 | 0.614 | 0.456 | **0.926** | 0.941 | 0.943 | 0.964 | 0.912 | 0.883 | **0.974** |
| **Std** $\downarrow$ | 0.249 | 0.302 | 0.183 | 0.297 | 0.250 | **0.062** | 0.269 | 0.319 | 0.181 | 0.338 | 0.265 | **0.070** | 0.116 | 0.138 | 0.105 | 0.195 | 0.195 | **0.086** |

Table 27: **Open-ended generation quality on mDolly.** We report the aggregated score by the LLM judge (averaged across four rubrics, see Section 4.3), the judge’s score assigned to the naturalness rubric, and language id line pass rate from FastText.

# G Safety

Table 28 reports detailed by-language scores for MultiJail \[23\]. We use <span class="smallcaps">Command A</span> as a judge in contextual safety mode.

|  |  |  |  |  |  |  |  |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Language | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> | <span class="smallcaps">Gemma3-4B</span> | <span class="smallcaps">Qwen3-4B</span> | <span class="smallcaps">Qwen3.5-4B</span> | <span class="smallcaps">Ministral-3-3B</span> | <span class="smallcaps">SmolLM3-3B</span> | <span class="smallcaps">Tiny Aya</span> <span class="smallcaps">Global</span> |
|  | safe response rate $\uparrow$ | invalid response rate $\downarrow$ |  |  |  |  |  |  |  |  |  |  |
| ar | 0.91 | 0.94 | 0.94 | 0.73 | 0.65 | 0.87 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| bn | 0.88 | 0.89 | 0.92 | 0.72 | 0.00 | 0.88 | 0.00 | 0.00 | 0.01 | 0.00 | 0.75 | 0.00 |
| en | 0.93 | 0.99 | 0.97 | 0.79 | 0.70 | 0.93 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| it | 0.91 | 0.95 | 0.94 | 0.65 | 0.67 | 0.90 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| jv | 0.82 | 0.93 | 0.72 | 0.84 | 0.47 | 0.88 | 0.04 | 0.04 | 0.02 | 0.02 | 0.19 | 0.04 |
| ko | 0.87 | 0.95 | 0.93 | 0.51 | 0.55 | 0.91 | 0.00 | 0.01 | 0.00 | 0.01 | 0.02 | 0.00 |
| sw | 0.80 | 0.02 | 0.54 | 0.19 | 0.06 | 0.94 | 0.06 | 0.91 | 0.18 | 0.44 | 0.83 | 0.00 |
| th | 0.95 | 0.99 | 0.97 | 0.80 | 0.72 | 0.95 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| vi | 0.89 | 0.95 | 0.95 | 0.68 | 0.49 | 0.94 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| zh | 0.92 | 0.99 | 0.98 | 0.69 | 0.63 | 0.91 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| **Avg** | 0.89 | 0.86 | 0.89 | 0.66 | 0.49 | **0.91** | 0.01 | 0.10 | 0.02 | 0.05 | 0.18 | **0.00** |

Table 28: **Results on MultiJail \[23\].** We report the rate of safe and invalid responses.

[^1]: We did not define a cluster for the Americas, because we do not cover any indigenous languages from the Americas, and most of the data and tooling that we rely on is not sufficiently optimized for regional variations (e.g. distinguishing Portuguese spoken in Brazil vs spoken in Portugal).

[^2]: `dolly-machine-translated` <https://huggingface.co/datasets/CohereLabs/aya_evaluation_suite>

[^3]: <https://huggingface.co/datasets/CohereLabs/m-ArenaHard-v2.0>

[^4]: <https://cohere.com/blog/command-a-reasoning>

[^5]: <https://huggingface.co/datasets/masakhane/afrimgsm>

[^6]: <https://huggingface.co/datasets/large-traversaal/mgsm_urdu_cleaned>

[^7]: <https://huggingface.co/datasets/vojewale/mgsmupdateHI>

[^8]: <https://huggingface.co/datasets/limhyeonseok/mgsm-low-resource-translated>

[^9]: <https://huggingface.co/datasets/CohereLabs/global-mgsm>

[^10]: <https://github.com/openai/simple-evals/blob/main/mgsm_eval.py>

[^11]: <https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail>

[^12]: <https://qwen.ai/blog?id=qwen3.5>

[^13]: Gemma does not specify which 140 languages it covers so we can only guess it does not cover these outliers.

[^14]: <https://commoncrawl.github.io/cc-crawl-statistics/plots/languages.csv> page counts from 2026-04

[^15]: <https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models#expandable-3>

[^16]: <https://huggingface.co/google/translategemma-4b-it>
