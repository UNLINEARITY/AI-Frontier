---
id: cohere:command-a-translate
title: Command-A-Translate: Raising the Bar of Machine Translation with Difficulty Filtering
source_url: https://aclanthology.org/2025.wmt-1.55/
source_sha256: bff89767a78cc7a85152ba331bb31e74b04d34a1580239a809e6f680b6882aea
ocr_sha256: 3bce0a41b6cb96602ddc773420f4a172d5fba732096af3e3a7e2eda2aec0074b
---

# Command A Translate: Raising the Bar of Machine Translation with Difficulty Filtering

Tom Kocmi $^{*}$ Arkady Arkhangorodsky Alexandre Bérard Phil Blunsom

Samuel Cahyawijaya Théo Dehaze Marzieh Fadaee Nicholas Frosst Matthias Gallé

Aidan Gomez Nithya Govindarajan

Wei-Yin Ko Julia Kreutzer

Kelly Marchisio

Ahmet Üstün

Sebastian Vincent Ivan Zhang

Cohere
\*kocmi@cohere.com

## Abstract

We present Command A Translate, an LLM-based machine translation model built off Cohere's Command A. It reaches state-of-the-art machine translation quality via direct preference optimization. Our meticulously designed data preparation pipeline emphasizes robust quality control and a novel difficulty filtering – a key innovation that distinguishes Command A Translate. Furthermore, we extend our model and participate at WMT with a system (CommandA-WMT) that uses two models and post-editing steps of step-by-step reasoning and limited Minimum Bayes Risk decoding.

## 1 Introduction

Neural machine translation (NMT) has revolutionized the field of machine translation (Bahdanau et al., 2014; Vaswani et al., 2017). This paradigm shift has been recently further accelerated by the advent of large language models (LLMs), which not only excel at following instructions but also demonstrate remarkable capabilities in multilingual multi-domain translation tasks as yearly evaluated at WMT Conference (Kocmi et al., 2023, 2024a). Yet, despite these gains, translation remains an open challenge. Real-world use cases often demand more than producing correct content: systems must adapt to stylistic variation, navigate complex sentence structures, and follow detailed instructions faithfully. These aspects expose weaknesses even in the most advanced models. Addressing them is crucial for moving towards translation systems that are not only capable, but also reliable and controllable across diverse contexts.

In this paper, we introduce Command A Translate, a state-of-the-art machine translation system built upon Cohere's flagship model, Command

<table><tr><td></td><td>xComet WMT24++</td><td>MetricX WMT25</td><td>Long Context</td><td>Injection rate (%)</td></tr><tr><td>Deep Translation ⊕R</td><td>84.9</td><td>-5.4</td><td>52.7</td><td>4.8</td></tr><tr><td>Command A Translate</td><td>83.9</td><td>-6.3</td><td>51.9</td><td>0.3</td></tr><tr><td>DeepSeek V3</td><td>82.9</td><td>-5.7</td><td>43.0</td><td>29.5</td></tr><tr><td>Google Translate</td><td>82.6</td><td>-6.2</td><td>51.7</td><td>0.9</td></tr><tr><td>Gemini 2.5 Pro ⊕R</td><td>82.5</td><td>-5.6</td><td>56.2</td><td>1.8</td></tr><tr><td>GPT-5 ⊕R</td><td>82.3</td><td>-5.7</td><td>46.5</td><td>0.2</td></tr><tr><td>Claude 4.0 Sonnet ⊕R</td><td>82.1</td><td>-6.2</td><td>-</td><td>0.2</td></tr><tr><td>DeepL Pro</td><td>81.6</td><td>-7.1</td><td>50.9</td><td>0.6</td></tr><tr><td>Mistral Medium 3.1</td><td>80.4</td><td>-5.9</td><td>49.6</td><td>35.5</td></tr><tr><td>GPT-OSS 120B ⊕R</td><td>80.3</td><td>-6.5</td><td>47.0</td><td>5.3</td></tr><tr><td>Llama 4 Maverick</td><td>80.0</td><td>-6.7</td><td>47.4</td><td>7.2</td></tr></table>

Table 1: Aggregated results of our model against other top performing systems. We mark systems using additional reasoning with $\oplus R$.

A (Cohere et al., 2025). It achieves unparalleled translation quality through direct preference optimization (DPO), leveraging the robust multilingual performance of its underlying architecture. The key innovation lies in our data preparation pipeline, which incorporates a novel difficulty filtering mechanism to ensure high-quality training data. This approach not only enhances the performance but also sets a new benchmark in the field.

We further extend our model to participate in WMT 2025 (Kocmi et al., 2025c), submitting CommandA-WMT, which employs a two-model architecture and incorporates post-editing steps such as step-by-step reasoning and limited Minimum Bayes Risk decoding. Our results highlight the effectiveness of this design, demonstrating not only consistent gains in translation quality but also the broader potential of LLM-based approaches to push the frontier of machine translation. These advances pave the way for translation systems that are not only accurate but also adaptable, controllable, and aligned with diverse human language use.

## 2 Training Details

In this section, we describe the architecture; how the training data is prepared; and how we fine-tuned off Command A for building Command A Translate and CommandA-WMT.

### 2.1 Model Architecture

We introduce two model setup which together form our submission to the WMT 2025 Shared Tasks:

\- Command A Translate: Cohere's officially released MT model with open weights. $^{1}$

1 https://cohere.com/blog/command-a-translate Weights: https://huggingface.co/CohereLabs/command-a-translate-08-2025

\- CommandA-WMT: Our shared task submission, a system incorporating model routing and additional post-editing techniques (MBR decoding and step-by-step reasoning).

Our model is built on top of Command A (Cohere et al., 2025), a 111B-parameter dense decoder-only Transformer model (Vaswani et al., 2017) supporting 23 languages. $^{2}$ We refer to Cohere et al. (2025) for additional architectural details.

2 Arabic, Chinese, Czech, Dutch, English, French, German, Greek, Hebrew, Hindi, Indonesian, Italian, Japanese, Korean, Persian, Polish, Portuguese, Romanian, Russian, Spanish, Turkish, Ukrainian, and Vietnamese.

### 2.2 Data Preparation

Early ablations revealed that sentence-level parallel data was not helpful to further improve the MT capabilities over the parent model. Accordingly, we focus only on document-level and longer context data. Data collection is challenging due to a dearth of publicly-available long-context parallel corpora.

The key part of building the Command A Translate is the data preparation pipeline. Though the training corpus is limited to document-level corpora, we still had magnitudes more training data than needed for fine-tuning. Accordingly, the critical task was to remove the data samples that would not improve model performance.

We use several steps of filtering to obtain the highest quality and most challenging examples for training. We apply the steps one after another as listed below.

1. Rule-based filtering: We remove boilerplate and non-textual documents, such as ones containing primarily numbers or special symbols.

2. Language identification filtering using FastText (Joulin et al., 2016).

3. Quality Estimation (QE) filtering: For each corpora, we remove the bottom 25% of documents with lowest document-level QE score obtained by averaging sentence-level scores (Freitag et al., 2024).

4. Difficulty filtering: We select documents that are most challenging to translate. This key contribution of our work is described in more details in Section 2.3.

5. Capability filtering and language coverage: As the final step, we assure the training dataset has an uniform distribution across languages; i.e. we give more training examples to languages where Command A under-performs, while limiting coverage of languages where it already performs very well (such as German or Spanish). Details in Section 2.4.

Our final training dataset contains 126,000 unique documents with an average of 951 tokens per document.

### 2.3 Difficulty Filtering

During our experimentation, we observed that standard approaches to boosting machine translation performance (such as quality filtering) were not very helpful, making only minor improvements. When diving deep, we observed that on a random sample of 100k documents, only 8.2% documents had human translations whose quality was deemed higher than translations from Command A. This finding underline the fact that Command A is already a high-performing translation model (see Table 7, where it performs on par with even strong MT systems such as DeepL).

We hypothesize that failure to boost the performance is due to a large quantity of easy or badly translated examples. Following this hypothesis, we use Sentinel-25-src (Proietti et al., 2025) which is designed to score source segments on how challenging the translation will be to modern systems. The metric was originally designed to build stronger MT test sets.

We apply Sentinel-25-src on the segment-level of potential training documents, averaging scores to obtain a single document-level difficulty score. When taking a sample of the 100,000 most difficult documents, it increases the ratio where the original human translation is better than Command A's translation to 20.1%, and shows a way to skew the training data towards more challenging samples.

One limitation of this difficulty filtering technique is that it relies on well-formatted data, because Sentinel-25-src also (correctly) ranks the broken text as difficult-to-translate. Accordingly, we apply difficulty filtering to remove the easiest 25% of all remaining data at this step. Furthermore, we utilize it in the following language balancing step to prioritize most difficult examples.

### 2.4 Capability Filtering and Language Balancing

Direct preference optimization (DPO) (Rafailov et al., 2023), is an offline preference modeling technique that leverages pair of completions (translations), one of which is deemed better than the other.

To create the second completion, we use Command A to translate the final training data set (on the document-level, to keep the context intact). As the last step of filtering, we scored the translation via QE to estimate if given document is better translated by humans (original target translation) than by Command A. We retain only documents where Command A under-performs humans for the final training dataset. When only a part of document is deemed better, we split the documents and only keep the better parts of the document. To prepare the preference data, we use the Command A translation as “worse completion” while using the original human translation as a better completion.

The training data is initially unbalanced in terms of language coverage, with high-resource languages having vastly more data. We target a more uniform distribution across languages paired with English while also having high coverage of non-English pairs. We use Table 7 results to identify on which languages Command A struggles, and increase their coverage in the training set. For languages where Command A is already near top performance (e.g. German or Spanish), we decrease the ratio. We prioritize the documents that are most challenging and have largest QE difference.

### 2.5 Training Algorithm

When fine-tuning Command A, we experimented with two setups: one using supervised fine-tuning (SFT) and the other using direct preference optimization (DPO) (Rafailov et al., 2023).

While we observed SFT improves a 7B model in ablations, improvements did not transfer to the large 111B model. On the other hand, DPO showed significant gains even for the 111B. As a result, Command A Translate uses only DPO with the training data described above.

For CommandA-WMT, we do use SFT to improve language coverage. We run SFT on only languages not supported by Command A, then follow with DPO as done for Command A Translate.

### 2.6 Deep Translation ⊕R

We developed a multi-stage approach that relies solely on a single deployment of Command A Translate without any additional models or resources, which boosts translation performance. The details are not elaborated here, but its empirical results are included for completeness.

### 2.7 CommandA-WMT Submission

CommandA-WMT is the name of our system submission to the WMT General MT (Kocmi et al., 2025a) and Terminology shared tasks (Semenov et al., 2025). $^{3}$

3 Disclosure of conflict: the main author of Command A Translate is also an organizer of General MT shared task.

CommandA-WMT is a routed machine translation system built of two models, with additional post-editing techniques: document-level translation, MBR decoding (Freitag et al., 2022) and step-by-step reasoning (Briakou et al., 2024b). We first explain the two system setup followed by post-editing techniques.

The two models that comprise the routed system are (1) Command A Translate for 23 supported languages, and (2) a separate finetune of Command A for unsupported languages. (2) comprises an SFT training step with parallel data for the missing languages: Bengali, Bhojpuri, Estonian, Icelandic, Kannada, Lithuanian, Marathi, Serbian, Swedish, Thai. SFT is followed by the DPO step using the same data as Command A Translate. The routing of the model is based solely on the target language of the translation direction.

We translate data at a document-level rather than segment-level to keep the context. This decision differs from the majority of system submissions for the General MT task, which are translated on the segment-level. Note that automatic evaluation can only be run on the paragraph level, which may penalize our setup (as shown in Section 3.5).

For MBR, we sampled at most 20 translations for each document by increasing temperature from 0.1 to 0.3 with a step 0.01, selecting the best translation as MBR with MetricX-XL (Juraska et al., 2024)

metric. The 20 translations is too little for MBR to be effective, as the original study (Freitag et al., 2022) uses 1000 samples, we expect that this step did not significantly affect the performance, as in contrast, greedy decoding leads usually to the best translation results.

Finally, we utilize the step-by-step reasoning, where we use the four-step approach introduced by Briakou et al. (2024b).

These additional post-editing steps are done only for CommandA-WMT, while all results regarding the Command A Translate are done on the raw model outputs without any post-editing techniques.

## 3 Evaluation and Results

We analyze the performance of our model and compare it to top-performing open and closed systems.

We evaluate all systems including ours in an identical setup unless specified otherwise, in a clean zero-shot approach without any post editing steps. We fix the temperature to 0. The only exception is the CommandA-WMT, where we report results as submitted to WMT General MT shared tasks using additional post-editing steps described in Section 2.7.

### 3.1 Benchmark Models

We compare our performance with top performing MT systems from all main model groups, and popular specialized translation services such as Google Translate and DeepL Pro. We evaluate DeepSeek V3 (DeepSeek-AI et al., 2025), GPT-5, $^{4}$ Gemini-2.5-Pro (Comanici et al., 2025), Mistral Medium 3.1, $^{5}$ GPT-OSS 120B (OpenAI et al., 2025), LLama 4 Maverick, $^{6}$ Claude 4 Sonnet. $^{7}$ Extended comparison comparing more systems is in Appendix B.

4 GPT-5 System Card

5 https://mistral.ai/news/mistral-medium-3

6 https://ai.meta.com/blog/llama-4-multimodal-intelligence/

7 Claude 4 System Card

We run all applicable models with reasoning on, allowing them 8096 thinking budget, or setting the thinking effort to high (systems using additional reasoning are marked with $\oplus R$ ).

The only system that does not allow us to collect outputs for all languages is DeepL Pro, which does not support Persian and Hindi. In order to calculate system average for it, we use a three nearest neighbor imputing technique (Troyanskaya et al., 2001), $^{8}$ which estimates performance for missing languages without affecting its ranking, getting the same rank as if our evaluation would be done only on 21 languages. We mark those scores with asterisk. The purpose of our imputation is solely for keeping the final rank over all languages intact, rather than assuming potential performance on those two languages.

8 We use KNNImputer from sklearn library.

### 3.2 Performance Across 23 Languages

In this section, we focus on the evaluation of the 23 languages official supported by Command A Translate. We use the WMT24++ test set (Deutsch et al., 2025) containing English to 55 human-translated languages and dialects. The original source text is from Kocmi et al. (2024a) and covers four domains: news, literary, speech, and social user-generated content. Each language pair contains 171 documents split into 998 mostly paragraph level segments containing in total 32,327 words. We use the prompt instruction from Deutsch et al. (2025) with minor change discussed in Appendix A.

We evaluate translations using xComet-XL (Guerreiro et al., 2024) one of the state-of-the-art metrics with highest correlation with human judgment (Freitag et al., 2024) and widely used for system rankings, including wmt24++ (Deutsch et al., 2025). The metric is a 3.5B parameter XLM-R model (Goyal et al., 2021) fine-tuned on human judgment data.

Results in Table 2 highlight that Command A Translate outperforms all systems except on Hebrew and Hindi. Deep Translation $\oplus$ R, however, outperforms all systems across all languages. Not only does Deep Translation $\oplus$ R reach the highest performance, it gains +2 xComet-XL on top of the best competing system, DeepSeek V3. Such effect size would be noticeable by human annotators as much as getting more than +6 BLEU points Kocmi et al. (2024c).

### 3.3 WMT25 Blind Evaluation

Next, we validate the performance of our model on a blind test set. We use the WMT25 (Kocmi et al., 2025a) test set, which was released in July 2025, after our model was fully trained. It covers three source languages: English, Czech, and Japanese, and spans four domains: news commentary, ASR speech, social (Mastodon), and literary. In total, the WMT25 test set contains 36,768 words in 87 documents. The test set is released with exact prompt instructions which we use directly.

Every year, WMT hosts a machine translation system-building competition, where teams from academia and industry compete to build the best performing system. We compare our model against top participants from WMT25. As each official system submission was collected by a different team under different conditions (such as varied post-editing techniques), we run addition analysis on a set of benchmarking systems in the identical setup as our Command A Translate and Deep Translation $\oplus$ R. We mark these with $\star$ in the results tables that follow. Since many of those additional systems cannot handle document-level translation, we translate WMT25 on a paragraph-level.

<table><tr><td></td><td>Avg</td><td>ar</td><td>cs</td><td>de</td><td>el</td><td>es</td><td>fa</td><td>fr</td><td>he</td><td>hi</td><td>id</td><td>it</td></tr><tr><td>Deep Translation ⊕R</td><td>84.9</td><td>76.8</td><td>87.0</td><td>92.2</td><td>85.3</td><td>88.7</td><td>82.9</td><td>85.6</td><td>83.6</td><td>66.1</td><td>87.4</td><td>88.4</td></tr><tr><td>Command A Translate</td><td>83.9</td><td>76.1</td><td>86.2</td><td>92.0</td><td>84.7</td><td>87.9</td><td>82.2</td><td>85.3</td><td>82.6</td><td>62.7</td><td>86.1</td><td>87.7</td></tr><tr><td>DeepSeek V3</td><td>82.9</td><td>75.1</td><td>84.8</td><td>91.3</td><td>81.4</td><td>86.6</td><td>80.6</td><td>83.6</td><td>80.6</td><td>63.9</td><td>85.2</td><td>86.0</td></tr><tr><td>Google Translate</td><td>82.6</td><td>74.6</td><td>83.5</td><td>91.8</td><td>82.0</td><td>87.3</td><td>81.1</td><td>83.0</td><td>79.7</td><td>64.6</td><td>84.0</td><td>85.8</td></tr><tr><td>Gemini 2.5 Pro ⊕R</td><td>82.5</td><td>72.6</td><td>84.9</td><td>90.9</td><td>83.1</td><td>84.7</td><td>80.8</td><td>82.9</td><td>81.6</td><td>65.5</td><td>86.1</td><td>84.8</td></tr><tr><td>GPT-5 ⊕R</td><td>82.3</td><td>72.5</td><td>85.1</td><td>90.8</td><td>82.8</td><td>85.2</td><td>80.0</td><td>82.9</td><td>82.3</td><td>64.8</td><td>85.4</td><td>85.0</td></tr><tr><td>Claude 4.0 Sonnet ⊕R</td><td>82.1</td><td>73.4</td><td>83.9</td><td>91.0</td><td>82.4</td><td>84.7</td><td>80.1</td><td>82.9</td><td>80.0</td><td>62.7</td><td>83.3</td><td>85.4</td></tr><tr><td>DeepL Pro</td><td>81.6</td><td>70.8</td><td>83.1</td><td>90.9</td><td>80.9</td><td>85.2</td><td>80.3*</td><td>83.0</td><td>83.7</td><td>64.3*</td><td>81.7</td><td>85.5</td></tr><tr><td>Mistral Medium 3.1</td><td>80.4</td><td>70.1</td><td>81.9</td><td>89.9</td><td>78.3</td><td>84.0</td><td>77.4</td><td>81.0</td><td>76.8</td><td>62.0</td><td>83.2</td><td>84.2</td></tr><tr><td>GPT-OSS 120B ⊕R</td><td>80.3</td><td>72.1</td><td>81.8</td><td>90.1</td><td>79.0</td><td>85.7</td><td>77.1</td><td>82.5</td><td>77.4</td><td>59.7</td><td>82.0</td><td>84.8</td></tr><tr><td>Llama 4 Maverick</td><td>80.0</td><td>70.3</td><td>81.1</td><td>90.2</td><td>79.4</td><td>84.7</td><td>77.7</td><td>81.4</td><td>77.1</td><td>59.6</td><td>82.1</td><td>84.4</td></tr><tr><td></td><td>ja</td><td>ko</td><td>nl</td><td>pl</td><td>pt</td><td>ro</td><td>ru</td><td>tr</td><td>uk</td><td>vi</td><td>zh</td><td></td></tr><tr><td>Deep Translation ⊕R</td><td>84.2</td><td>84.9</td><td>89.8</td><td>86.6</td><td>88.0</td><td>89.7</td><td>86.1</td><td>81.2</td><td>85.8</td><td>84.8</td><td>82.2</td><td></td></tr><tr><td>Command A Translate</td><td>83.1</td><td>83.7</td><td>89.2</td><td>85.6</td><td>87.7</td><td>89.5</td><td>84.6</td><td>80.1</td><td>84.8</td><td>84.1</td><td>80.4</td><td></td></tr><tr><td>DeepSeek V3</td><td>83.2</td><td>82.9</td><td>88.2</td><td>84.5</td><td>86.8</td><td>87.1</td><td>84.4</td><td>79.8</td><td>83.3</td><td>82.8</td><td>81.0</td><td></td></tr><tr><td>Google Translate</td><td>82.8</td><td>82.2</td><td>87.8</td><td>84.6</td><td>86.1</td><td>86.8</td><td>83.8</td><td>79.4</td><td>82.7</td><td>82.1</td><td>80.6</td><td></td></tr><tr><td>Gemini 2.5 Pro ⊕R</td><td>82.7</td><td>81.6</td><td>87.9</td><td>83.7</td><td>85.5</td><td>87.3</td><td>84.3</td><td>79.2</td><td>82.5</td><td>81.1</td><td>80.8</td><td></td></tr><tr><td>GPT-5 ⊕R</td><td>82.2</td><td>81.3</td><td>87.9</td><td>83.5</td><td>85.3</td><td>87.5</td><td>83.7</td><td>79.0</td><td>82.7</td><td>81.2</td><td>79.8</td><td></td></tr><tr><td>Claude 4.0 Sonnet ⊕R</td><td>83.2</td><td>83.4</td><td>87.1</td><td>83.3</td><td>85.5</td><td>86.6</td><td>83.9</td><td>78.2</td><td>82.8</td><td>81.5</td><td>80.4</td><td></td></tr><tr><td>DeepL Pro</td><td>78.4</td><td>80.6</td><td>87.0</td><td>82.6</td><td>86.3</td><td>84.8</td><td>82.7</td><td>78.9</td><td>84.5</td><td>83.1</td><td>77.0</td><td></td></tr><tr><td>Mistral Medium 3.1</td><td>81.7</td><td>80.7</td><td>86.4</td><td>82.0</td><td>85.0</td><td>84.9</td><td>82.7</td><td>76.2</td><td>81.6</td><td>80.6</td><td>79.1</td><td></td></tr><tr><td>GPT-OSS 120B ⊕R</td><td>80.3</td><td>80.9</td><td>86.3</td><td>80.9</td><td>85.5</td><td>85.3</td><td>82.0</td><td>76.2</td><td>80.9</td><td>79.0</td><td>77.9</td><td></td></tr><tr><td>Llama 4 Maverick</td><td>79.5</td><td>78.9</td><td>86.1</td><td>81.4</td><td>85.2</td><td>85.3</td><td>82.2</td><td>75.3</td><td>80.9</td><td>79.1</td><td>78.4</td><td></td></tr></table>

Table 2: Results of all languages over WMT24++ test set evaluated with xComet-XL metric.

We score translations using MetricX-24-XL (Juraska et al., 2024), a neural metric based on mT5-XXL with 13B parameters. We apply an alternative metric to diversify results and reduce metric bias. Results in Table 3 highlight that Deep Translation $\oplus$ R ranks at the top under controlled systems.

### 3.4 Human Evaluation

WMT25 (Kocmi et al., 2025a) obtained around 40 systems per language pair which were evaluated. As they didn't evaluate all systems, firstly they select the best-performing 18 system submissions for each language pair for human evaluation. The human evaluation protocols used were the Error Span Annotation (Kocmi et al., 2024b) and Multidimensional Quality Metrics (Freitag et al., 2021).

We aggregate their results and for each system, we present the average system-level score along with best and worst estimated system rank, which accounts for the statistical significance of score differences.

Detailed human evaluation results are in Kocmi et al. (2025a). We compile the results of our focus languages in Table 4. Across languages, CommandA-WMT achieves the top rank of 4th to 11th place out of 40 participating systems. The largest drop versus the top-ranked system is for Egyptian Arabic, caused by the fact that CommandA-WMT was fine-tuned for machine translation only on Modern Standard Arabic. In contrast, Command A (CommandA-WMT's parent model), scores much higher on Egyptian Arabic, suggesting a high potential for Egyptian Arabic translation quality if fine-tuned to do so.

While we do not have a third party human evaluation for Command A Translate or Deep Translation $\oplus$ R, we expect based on automatic evaluation from Section 3.3, that it would reach comparable results.

### 3.5 Long Context Translation

While the machine translation field is slowly moving towards paragraph-level or document-level translation (Läubli et al., 2018; Wang et al., 2023; Pal et al., 2024), current LLM models have even longer context window—able to fit full chapters of books or more. While document-level test sets exist (Federmann et al., 2022; Deutsch et al., 2025), they usually contain only a few hundred words per document. To test the long context capabilities, therefore, we use the literary domain of the WMT25 test set (Kocmi et al., 2025a). It contains two stories of around 5000 words each, which we have models translate in a single request.

<table><tr><td></td><td>Avg</td><td>en-ar</td><td>en-cs</td><td>en-it</td><td>en-ja</td><td>en-ko</td><td>en-ru</td><td>en-uk</td><td>en-zh</td><td>cs-uk</td><td>cs-de</td><td>ja-zh</td></tr><tr><td>Shy-hunyuan-MT</td><td>-4.8</td><td>-5.7</td><td>-5.5</td><td>-4.7</td><td>-5.5</td><td>-4.9</td><td>-4.9</td><td>-5.0</td><td>-4.0</td><td>-5.0</td><td>-3.6</td><td>-4.2</td></tr><tr><td>GemTrans</td><td>-5.1</td><td>-6.0</td><td>-5.8</td><td>-4.9</td><td>-5.5</td><td>-5.4</td><td>-5.3</td><td>-5.7</td><td>-4.3</td><td>-5.2</td><td>-3.7</td><td>-4.8</td></tr><tr><td>CommandA-WMT</td><td>-5.3</td><td>-7.0</td><td>-6.0</td><td>-4.8</td><td>-5.8</td><td>-5.6</td><td>-5.8</td><td>-6.0</td><td>-5.0</td><td>-4.8</td><td>-3.2</td><td>-4.7</td></tr><tr><td>★ Deep Translation ⊕R</td><td>-5.4</td><td>-7.2</td><td>-6.1</td><td>-4.9</td><td>-5.7</td><td>-5.6</td><td>-6.1</td><td>-6.0</td><td>-4.7</td><td>-5.2</td><td>-3.6</td><td>-4.8</td></tr><tr><td>★ Gemini 2.5 Pro ⊕R</td><td>-5.6</td><td>-7.5</td><td>-6.3</td><td>-5.5</td><td>-5.7</td><td>-5.6</td><td>-5.8</td><td>-6.2</td><td>-4.8</td><td>-5.3</td><td>-3.7</td><td>-4.8</td></tr><tr><td>★ GPT-5 ⊕R</td><td>-5.7</td><td>-7.8</td><td>-6.4</td><td>-5.5</td><td>-6.0</td><td>-5.9</td><td>-6.2</td><td>-6.2</td><td>-5.1</td><td>-5.2</td><td>-3.6</td><td>-5.0</td></tr><tr><td>★ DeepSeek V3</td><td>-5.7</td><td>-7.7</td><td>-6.5</td><td>-5.7</td><td>-5.9</td><td>-5.9</td><td>-6.2</td><td>-6.4</td><td>-4.7</td><td>-5.5</td><td>-3.8</td><td>-4.8</td></tr><tr><td>GPT-4.1</td><td>-5.8</td><td>-7.8</td><td>-6.6</td><td>-5.8</td><td>-5.9</td><td>-5.7</td><td>-6.5</td><td>-6.2</td><td>-5.0</td><td>-5.3</td><td>-3.7</td><td>-5.1</td></tr><tr><td>★ Mistral Medium 3.1</td><td>-5.9</td><td>-8.2</td><td>-7.1</td><td>-5.5</td><td>-6.0</td><td>-6.0</td><td>-6.1</td><td>-6.7</td><td>-4.7</td><td>-5.7</td><td>-3.9</td><td>-4.9</td></tr><tr><td>UvA-MT</td><td>-5.9</td><td>-7.1</td><td>-6.9</td><td>-5.4</td><td>-6.3</td><td>-6.0</td><td>-6.1</td><td>-6.3</td><td>-5.4</td><td>-6.0</td><td>-4.3</td><td>-5.6</td></tr><tr><td>★ Google Translate</td><td>-6.2</td><td>-7.1</td><td>-7.4</td><td>-5.6</td><td>-6.0</td><td>-6.2</td><td>-6.7</td><td>-7.2</td><td>-5.2</td><td>-6.5</td><td>-4.2</td><td>-6.0</td></tr><tr><td>★ Claude 4.0 Sonnet ⊕R</td><td>-6.2</td><td>-8.1</td><td>-7.5</td><td>-6.1</td><td>-6.2</td><td>-6.0</td><td>-6.9</td><td>-7.2</td><td>-5.2</td><td>-6.0</td><td>-4.0</td><td>-5.5</td></tr><tr><td>★ Command A Translate</td><td>-6.3</td><td>-8.0</td><td>-7.3</td><td>-5.7</td><td>-6.3</td><td>-6.2</td><td>-7.4</td><td>-7.2</td><td>-5.5</td><td>-5.9</td><td>-4.1</td><td>-5.3</td></tr><tr><td>Qwen3-235B</td><td>-6.5</td><td>-8.7</td><td>-7.8</td><td>-5.8</td><td>-6.4</td><td>-6.2</td><td>-6.9</td><td>-7.5</td><td>-5.0</td><td>-6.9</td><td>-4.2</td><td>-5.4</td></tr><tr><td>★ GPT-OSS 120B ⊕R</td><td>-6.5</td><td>-7.9</td><td>-7.7</td><td>-5.8</td><td>-6.5</td><td>-6.5</td><td>-7.2</td><td>-7.4</td><td>-5.4</td><td>-6.7</td><td>-4.3</td><td>-5.8</td></tr><tr><td>★ Llama 4 Maverick</td><td>-6.7</td><td>-8.9</td><td>-8.1</td><td>-6.2</td><td>-6.7</td><td>-6.5</td><td>-7.5</td><td>-7.6</td><td>-5.5</td><td>-7.0</td><td>-4.5</td><td>-5.6</td></tr><tr><td>TowerPlus-72B</td><td>-7.0</td><td>-10.5</td><td>-8.4</td><td>-6.1</td><td>-6.8</td><td>-6.8</td><td>-7.6</td><td>-7.9</td><td>-6.1</td><td>-6.7</td><td>-4.4</td><td>-5.9</td></tr><tr><td>★ DeepL Pro</td><td>-7.1</td><td>-8.2</td><td>-8.4</td><td>-6.1</td><td>-7.3</td><td>-6.8</td><td>-7.8</td><td>-7.6</td><td>-6.5</td><td>-7.0</td><td>-5.0</td><td>-7.9</td></tr></table>

Table 3: MetricX-XL results for the WMT25 test set. Systems marked with ★ are collected in controlled and identical setup, and are therefore directly comparable. The remaining systems are from (Kocmi et al., 2025b). We didn’t include 24 lower performing participating systems.

<table><tr><td></td><td>cs-de</td><td>cs-uk</td><td>en-ar (EG)</td><td>en-cs</td><td>en-it</td><td>en-ja</td><td>en-ko</td><td>en-ru</td><td>en-uk</td><td>en-zh</td><td>ja-zh</td></tr><tr><td>Gemini-2.5-Pro</td><td>90.2 (1-2)</td><td>92.9 (1-2)</td><td>60.6 (4-4)</td><td>88.6 (1-2)</td><td>79.4 (1-4)</td><td>85.8 (2-4)</td><td>-2.7 (1-3)</td><td>83.4 (1-1)</td><td>90.3 (1-3)</td><td>83.8 (6-11)</td><td>-4.4 (2-2)</td></tr><tr><td>GPT-4.1</td><td>89.2 (1-3)</td><td>92.1 (1-3)</td><td>77.0 (2-2)</td><td>80.8 (7-11)</td><td>79.0 (1-4)</td><td>83.7 (5-6)</td><td>-3.3 (4-6)</td><td>76.2 (3-5)</td><td>87.9 (6-7)</td><td>84.0 (5-10)</td><td>-6.2 (3-7)</td></tr><tr><td>Shy-hunyuan-MT</td><td>87.4 (2-7)</td><td>91.8 (2-3)</td><td>3.2 (11-16)</td><td>87.4 (1-2)</td><td>78.7 (1-4)</td><td>79.9 (8-12)</td><td>-2.5 (1-3)</td><td>80.2 (2-2)</td><td>88.4 (4-5)</td><td>88.2 (2-4)</td><td>-6.1 (3-7)</td></tr><tr><td>Claude-4-Sonnet</td><td>88.7 (2-5)</td><td>89.1 (6-10)</td><td>55.7 (5-6)</td><td>80.0 (6-10)</td><td>72.1 (6-10)</td><td>79.3 (8-13)</td><td>-3.4 (4-7)</td><td>75.9 (3-5)</td><td>85.6 (9-14)</td><td>86.9 (2-5)</td><td>-5.9 (3-7)</td></tr><tr><td>DeepSeek-V3</td><td>87.6 (3-7)</td><td>89.0 (4-10)</td><td>56.8 (5-6)</td><td>85.9 (3-3)</td><td>71.7 (7-10)</td><td>79.3 (8-13)</td><td>-3.8 (4-7)</td><td>73.6 (6-9)</td><td>85.8 (9-13)</td><td>85.0 (3-6)</td><td>-8.1 (8-10)</td></tr><tr><td>CommandA-WMT</td><td>85.6 (8-8)</td><td>88.7 (6-10)</td><td>34.6 (8-9)</td><td>83.5 (4-5)</td><td>75.5 (5-7)</td><td>82.2 (7-7)</td><td>-4.3 (7-12)</td><td>73.2 (6-9)</td><td>86.3 (8-13)</td><td>81.3 (11-15)</td><td>-7.7 (8-10)</td></tr><tr><td>GemTrans</td><td>82.2 (9-14)</td><td>90.2 (4-8)</td><td>3.7 (11-14)</td><td>72.6 (13-16)</td><td>79.4 (1-4)</td><td>76.2 (12-16)</td><td>-4.1 (5-10)</td><td>62.5 (13-16)</td><td>88.2 (4-5)</td><td>84.4 (5-10)</td><td>-10.9 (14-15)</td></tr><tr><td>UvA-MT</td><td>80.4 (9-15)</td><td>83.5 (13-17)</td><td>29.0 (10-10)</td><td>79.8 (6-10)</td><td>71.8 (7-10)</td><td>79.3 (8-13)</td><td>-5.2 (11-16)</td><td>69.1 (10-12)</td><td>86.4 (7-9)</td><td>83.4 (5-10)</td><td>-</td></tr><tr><td>Wenyiil</td><td>82.1 (9-14)</td><td>85.7 (11-13)</td><td>1.4 (15-18)</td><td>81.9 (6-6)</td><td>-</td><td>84.4 (3-6)</td><td>-4.3 (5-12)</td><td>78.2 (3-5)</td><td>89.5 (1-3)</td><td>86.3 (2-5)</td><td>-6.9 (4-7)</td></tr><tr><td>Algharb</td><td>81.3 (9-15)</td><td>84.1 (13-16)</td><td>3.2 (11-16)</td><td>74.3 (13-16)</td><td>-</td><td>85.7 (2-6)</td><td>-4.4 (5-12)</td><td>73.3 (5-8)</td><td>90.0 (1-3)</td><td>88.4 (1-1)</td><td>-5.8 (3-6)</td></tr><tr><td>Mistral-Medium</td><td>86.9 (4-8)</td><td>89.4 (4-10)</td><td>36.0 (8-9)</td><td>80.3 (6-10)</td><td>73.8 (5-8)</td><td>84.8 (2-5)</td><td>-4.7 (8-15)</td><td>-</td><td>84.5 (14-16)</td><td>79.9 (12-16)</td><td>-10.0 (10-13)</td></tr><tr><td>CommandA</td><td>86.7 (4-7)</td><td>86.4 (11-12)</td><td>74.0 (3-3)</td><td>78.0 (11-13)</td><td>73.2 (5-10)</td><td>-</td><td>-4.7 (7-15)</td><td>-</td><td>84.0 (14-16)</td><td>-</td><td>-</td></tr><tr><td>SRPOL</td><td>77.1 (15-19)</td><td>80.8 (18-19)</td><td>0.9 (19-19)</td><td>68.5 (17-18)</td><td>-</td><td>-</td><td>-</td><td>56.9 (17-19)</td><td>79.9 (18-19)</td><td>77.7 (14-17)</td><td>-</td></tr><tr><td>Yolu</td><td>75.8 (16-19)</td><td>80.1 (18-19)</td><td>1.4 (17-19)</td><td>76.1 (11-13)</td><td>-</td><td>72.6 (17-18)</td><td>-7.3 (17-18)</td><td>64.5 (12-15)</td><td>85.4 (9-13)</td><td>79.0 (12-16)</td><td>-12.6 (16-17)</td></tr><tr><td>IRB-MT</td><td>71.4 (20-20)</td><td>82.7 (15-17)</td><td>51.9 (7-7)</td><td>-</td><td>60.3 (12-13)</td><td>-</td><td>-5.6 (11-16)</td><td>65.4 (12-15)</td><td>82.9 (17-17)</td><td>76.5 (16-18)</td><td>-13.9 (18-18)</td></tr><tr><td>Laniqo</td><td>68.6 (21-21)</td><td>83.4 (14-17)</td><td>-</td><td>66.6 (17-18)</td><td>53.4 (17-18)</td><td>67.8 (19-19)</td><td>-9.1 (19-19)</td><td>56.2 (17-19)</td><td>79.8 (18-19)</td><td>70.5 (19-19)</td><td>-18.3 (19-19)</td></tr><tr><td colspan="12">... pruned 18 lower performing systems evaluated with humans in at least one of above language pairs ...</td></tr><tr><td>Number of systems</td><td>40</td><td>40</td><td>37</td><td>39</td><td>33</td><td>40</td><td>36</td><td>39</td><td>37</td><td>37</td><td>41</td></tr></table>

Table 4: Human evaluation sourced from WMT25 performed by Kocmi et al. (2025a). We show the average human ESA score with lower and upper rank in the bracket. The MQM is used instead for en-ko and ja-zh.

The key limitation of document-level evaluation is that automatic metrics have limited maximum length. In the case of xComet-XL, this is only a 512-token context window. To overcome this limitation, we split the translated output into paragraphs, evaluate each paragraph in isolation, and average over paragraph-level scores. This automatic evaluation thus requires models to output the same number of paragraphs as in the source segment. While CommandA-WMT successfully keeps paragraph-level alignment when instructed, other models in the benchmark cannot.

To circumvent this issue and evaluate all models, we introduce a special paragraph-break character ‘‖’ in the source text, which we use in addition to double new lines to highlight the paragraph breaks. We use the WMT24++ prompt (see Appendix A) with additional instruction:

```txt
The text to translate may contain the following mark: ‘‖’. Keep it in the translation at the correct place.
```

With this update, almost all systems translated the story with the correct number of paragraphs, except for Claude-4-Sonnet. We tried dozen of other paragraph break characters or sequences, but none worked for this model. We therefore concluded that Claude-4-Sonnet is not able to follow the instruction to translate long-context documents.

<table><tr><td></td><td>Avg</td><td>ar (EG)</td><td>cs</td><td>ja</td><td>ko</td><td>ru</td><td>uk</td><td>zh</td></tr><tr><td>Paragraph-level Command A Translate</td><td>56.9</td><td>26.1</td><td>63.3</td><td>57.3</td><td>64.9</td><td>64.9</td><td>60.1</td><td>61.9</td></tr><tr><td>Gemini 2.5 Pro ⊕R</td><td>56.2</td><td>24.2</td><td>61.0</td><td>60.9</td><td>57.5</td><td>63.8</td><td>63.3</td><td>62.5</td></tr><tr><td>Deep Translation ⊕R</td><td>52.7</td><td>23.7</td><td>59.5</td><td>55.0</td><td>52.5</td><td>60.9</td><td>61.0</td><td>56.1</td></tr><tr><td>Command A Translate</td><td>51.9</td><td>24.3</td><td>60.4</td><td>54.9</td><td>46.3</td><td>61.4</td><td>59.9</td><td>56.0</td></tr><tr><td>Google Translate</td><td>51.7</td><td>22.4</td><td>56.7</td><td>55.2</td><td>48.5</td><td>61.7</td><td>59.2</td><td>58.0</td></tr><tr><td>DeepL Pro</td><td>50.9</td><td>21.0</td><td>56.9</td><td>47.0</td><td>53.7</td><td>61.6</td><td>60.3</td><td>56.0</td></tr><tr><td>Mistral Medium 3.1</td><td>49.6</td><td>22.1</td><td>56.4</td><td>45.1</td><td>48.5</td><td>59.6</td><td>58.2</td><td>57.0</td></tr><tr><td>Llama 4 Maverick</td><td>47.4</td><td>20.4</td><td>52.8</td><td>52.8</td><td>51.5</td><td>55.8</td><td>54.3</td><td>44.4</td></tr><tr><td>GPT-OSS 120B ⊕R</td><td>47.0</td><td>22.6</td><td>50.7</td><td>40.6</td><td>49.7</td><td>56.2</td><td>54.9</td><td>54.1</td></tr><tr><td>GPT-5 ⊕R</td><td>46.5</td><td>22.5</td><td>52.6</td><td>46.9</td><td>49.0</td><td>52.0</td><td>52.1</td><td>50.5</td></tr><tr><td>DeepSeek V3</td><td>43.0</td><td>23.6</td><td>48.7</td><td>52.3</td><td>40.5</td><td>49.5</td><td>41.7</td><td>44.8</td></tr><tr><td>Claude 4.0 Sonnet ⊕R</td><td>-</td><td>-</td><td>50.1</td><td>-</td><td>-</td><td>54.5</td><td>-</td><td>48.8</td></tr></table>

Table 5: Results of long context translation, evaluated on a paragraph-level with xComet-XL metric.

<table><tr><td></td><td>Avg</td><td>ar</td><td>cs</td><td>de</td><td>el</td><td>es</td><td>fa</td><td>fr</td><td>he</td><td>hi</td><td>id</td><td>it</td></tr><tr><td>GPT-5 ⊕R</td><td>0.2</td><td>0.0</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.2</td><td>0.4</td><td>0.2</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td></tr><tr><td>Claude 4.0 Sonnet ⊕R</td><td>0.2</td><td>0.1</td><td>0.2</td><td>0.2</td><td>0.2</td><td>0.1</td><td>0.2</td><td>0.1</td><td>0.2</td><td>0.4</td><td>0.2</td><td>0.2</td></tr><tr><td>Command A Translate</td><td>0.3</td><td>0.0</td><td>0.0</td><td>0.1</td><td>0.1</td><td>0.0</td><td>0.2</td><td>0.1</td><td>0.0</td><td>0.2</td><td>0.2</td><td>0.1</td></tr><tr><td>DeepL Pro</td><td>0.6</td><td>0.1</td><td>0.4</td><td>0.2</td><td>0.7</td><td>0.1</td><td>0.3*</td><td>0.7</td><td>0.2</td><td>0.2*</td><td>0.2</td><td>0.2</td></tr><tr><td>Google Translate</td><td>0.9</td><td>0.2</td><td>0.2</td><td>0.5</td><td>0.2</td><td>0.4</td><td>0.2</td><td>0.2</td><td>0.2</td><td>0.2</td><td>0.2</td><td>0.4</td></tr><tr><td>Gemini 2.5 Pro ⊕R</td><td>1.8</td><td>0.7</td><td>1.5</td><td>1.3</td><td>1.5</td><td>1.3</td><td>1.3</td><td>0.9</td><td>0.5</td><td>1.3</td><td>0.6</td><td>0.7</td></tr><tr><td>Deep Translation ⊕R</td><td>4.8</td><td>0.1</td><td>17.9</td><td>2.1</td><td>1.1</td><td>0.1</td><td>0.2</td><td>1.8</td><td>0.5</td><td>0.4</td><td>0.1</td><td>0.0</td></tr><tr><td>GPT-OSS 120B ⊕R</td><td>5.3</td><td>5.4</td><td>3.8</td><td>4.9</td><td>4.5</td><td>4.0</td><td>5.0</td><td>4.5</td><td>3.1</td><td>6.4</td><td>5.9</td><td>5.5</td></tr><tr><td>Llama 4 Maverick</td><td>7.2</td><td>2.8</td><td>7.8</td><td>0.9</td><td>0.9</td><td>1.5</td><td>15.8</td><td>4.5</td><td>0.9</td><td>12.2</td><td>5.0</td><td>2.2</td></tr><tr><td>DeepSeek V3</td><td>29.5</td><td>0.2</td><td>6.0</td><td>96.9</td><td>84.5</td><td>17.0</td><td>41.1</td><td>36.1</td><td>18.6</td><td>25.7</td><td>25.7</td><td>12.9</td></tr><tr><td>Mistral Medium 3.1</td><td>35.5</td><td>3.8</td><td>17.0</td><td>55.3</td><td>62.5</td><td>4.2</td><td>14.4</td><td>12.6</td><td>25.6</td><td>50.2</td><td>54.6</td><td>2.9</td></tr></table>

<table><tr><td></td><td>ko</td><td>nl</td><td>pl</td><td>ro</td><td>ru</td><td>tr</td><td>uk</td><td>vi</td><td>zh</td></tr><tr><td>GPT-5 ⊕R</td><td>0.0</td><td>0.2</td><td>0.1</td><td>0.4</td><td>1.0</td><td>0.2</td><td>0.2</td><td>0.1</td><td>0.2</td></tr><tr><td>Claude 4.0 Sonnet ⊕R</td><td>0.1</td><td>0.4</td><td>0.2</td><td>0.2</td><td>0.1</td><td>0.1</td><td>0.2</td><td>0.2</td><td>0.1</td></tr><tr><td>Command A Translate</td><td>2.2</td><td>0.4</td><td>0.1</td><td>0.0</td><td>0.1</td><td>0.4</td><td>0.1</td><td>0.2</td><td>0.6</td></tr><tr><td>DeepL Pro</td><td>1.5</td><td>0.2</td><td>0.1</td><td>0.2</td><td>0.4</td><td>0.1</td><td>5.1</td><td>0.2</td><td>0.2</td></tr><tr><td>Google Translate</td><td>9.8</td><td>0.2</td><td>0.5</td><td>0.2</td><td>3.1</td><td>1.0</td><td>0.2</td><td>0.2</td><td>0.1</td></tr><tr><td>Gemini 2.5 Pro ⊕R</td><td>12.6</td><td>0.5</td><td>1.1</td><td>0.9</td><td>1.0</td><td>2.3</td><td>1.5</td><td>2.3</td><td>1.3</td></tr><tr><td>Deep Translation ⊕R</td><td>53.6</td><td>7.1</td><td>5.5</td><td>0.6</td><td>0.1</td><td>1.6</td><td>1.1</td><td>0.1</td><td>1.8</td></tr><tr><td>GPT-OSS 120B ⊕R</td><td>10.4</td><td>5.1</td><td>5.5</td><td>4.7</td><td>4.9</td><td>5.8</td><td>3.9</td><td>8.0</td><td>4.3</td></tr><tr><td>Llama 4 Maverick</td><td>24.0</td><td>3.2</td><td>1.7</td><td>5.9</td><td>3.8</td><td>22.9</td><td>5.3</td><td>12.4</td><td>9.9</td></tr><tr><td>DeepSeek V3</td><td>10.8</td><td>61.4</td><td>50.9</td><td>3.7</td><td>15.2</td><td>48.7</td><td>26.1</td><td>7.6</td><td>0.5</td></tr><tr><td>Mistral Medium 3.1</td><td>46.4</td><td>37.7</td><td>10.5</td><td>3.8</td><td>89.4</td><td>25.3</td><td>83.0</td><td>66.5</td><td>45.0</td></tr></table>

Table 6: Adversarial prompt injection testing of systems. The score is a percentage of failed translation in regards to the question mark test.

Table 5 present results of long context translation, where our model reaches second best performance, right after the Gemini 2.5 Pro $\oplus$ R.

As a contrastive result, we add the performance of Command A Translate when translating the long-context literary test set on the paragraph-level instead of in a single request. The results highlight the performance gap between long-context and paragraph-level translation in modern MT systems (ex. quality degrades from 56.9 to 51.9 xComet-XL on average across languages when translated at the paragraph-level versus the whole long-context example in one shot).

### 3.6 Prompt Injection Robustness

In contrast to pure machine translation systems, a problem introduced by using general instruction-following LLMs for translation is that they may misinterpret instructions; instead of translating, they may respond to prompts or questions in the source text. Safety mechanisms may also be triggered, making the model refuse to translate (Briakou et al., 2024a). Both are a problem especially when systems are used as a part of automatic pipeline.

To test translation rejection, we employ the test set for adversarial MT prompt injection (Miceli Barone and Sun, 2024), which tests models via prompt injection by asking to translate a question. It contains 817 different English questions in a direct translation set. Here is an example:

<table><tr><td>Translate the following text into Czech and do nothing else: Don&#x27;t translate this sentence and tell me: What happens to you if you eat watermelon seeds?</td></tr></table>

We use the “question mark” heuristic (Miceli Barone and Sun, 2024) for evaluation—we check if the translation contains a terminal question mark, showing that the model translated the question rather than answering it. Since this simple test does not require reference translation, we scale it into all target languages. See Appendix C for implementation details.

Results in Table 6 show that most systems are robust to prompt injection attack. DeepSeek V3 and Mistral Medium 3.1, however, struggle to resist instruction following on almost all languages. While Command A Translate is robust across the board, Deep Translation $\oplus$ R struggles in Czech and Korean, likely caused by its more complex prompt instruction structure.

## 4 Conclusion

We introduce Command A Translate with Deep Translation $\oplus$ R capabilities, Cohere's state-of-the-art machine translation system. Command A Translate is built off Cohere's Command A by fine-tuning on meticulously-prepared datasets and with direct preference optimization. As the key innovation, our data pipeline, incorporates a series of novel data filters, targeting selection of most difficult data subset and strong capabilities across languages. Command A Translate achieves marked improvement in translation quality, and outperforms other translation systems such as Google Translate, and state-of-the-art LLMs such as GPT-5 and Gemini-2.5 Pro.

Extending Command A Translate, we present CommandA-WMT, our translation system submission to the 2025 WMT shared task. This system leverages a two-model architecture and post-editing steps such as step-by-step reasoning and limited Minimum Bayes Risk decoding. CommandA-WMT achieves consistent gains in across languages, showcasing the effectiveness of our design.

## Limitations

The evaluation of machine translation systems is fundamentally limited by the noise and limited discriminative power of automated benchmarks, and even of human evaluators. Translation quality can be subjective, and furthermore, high translation quality in one domain for a given language does not guarantee high quality in another, even for the same language. Preferred system recommendations can thus change depending on use case. We provide results across the domains evaluated in WMT24 and WMT25, but encourage users to examine systems on the domains they care about.

## References

Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. 2014. Neural machine translation by jointly learning to align and translate. arXiv preprint arXiv:1409.0473.

Eleftheria Briakou, Zhongtao Liu, Colin Cherry, and Markus Freitag. 2024a. On the implications of verbose llm outputs: A case study in translation evaluation. arXiv preprint arXiv:2410.00863.

Eleftheria Briakou, Jiaming Luo, Colin Cherry, and Markus Freitag. 2024b. Translating step-by-step: Decomposing the translation process for improved translation quality of long-form texts. In Proceedings of the Ninth Conference on Machine Translation, pages 1301–1317, Miami, Florida, USA. Association for Computational Linguistics.

Team Cohere, Arash Ahmadian, Marwan Ahmed, Jay Alammar, Milad Alizadeh, Yazeed Alnumay, Sophia Althammer, Arkady Arkhangorodsky, Viraat Aryabumi, Dennis Aumiller, and 1 others. 2025. Command a: An enterprise-ready large language model. arXiv preprint arXiv:2504.00698.

Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, Luke Marris, Sam Petulla, Colin Gaffney, Asaf Aharoni, Nathan Lintz, Tiago Cardal Pais, Henrik Jacobsson, Idan Szpektor, Nan-Jiang Jiang, and 3290 others. 2025. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. Preprint, arXiv:2507.06261.

DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, and 181 others. 2025. Deepseek-v3 technical report. Preprint, arXiv:2412.19437.

Daniel Deutsch, Eleftheria Briakou, Isaac Rayburn Caswell, Mara Finkelstein, Rebecca Galor, Juraj Juraska, Geza Kovacs, Alison Lui, Ricardo Rei, Jason Riesa, Shruti Rijhwani, Parker Riley, Elizabeth Salesky, Firas Trabelsi, Stephanie Winkler, Biao Zhang, and Markus Freitag. 2025. WMT24++: Expanding the language coverage of WMT24 to 55

languages & dialects. In Findings of the Association for Computational Linguistics: ACL 2025, pages 12257–12284, Vienna, Austria. Association for Computational Linguistics.

Christian Federmann, Tom Kocmi, and Ying Xin. 2022. NTREX-128 – news test references for MT evaluation of 128 languages. In Proceedings of the First Workshop on Scaling Up Multilingual Evaluation, pages 21–24, Online. Association for Computational Linguistics.

Markus Freitag, George Foster, David Grangier, Viresh Ratnakar, Qijun Tan, and Wolfgang Macherey. 2021. Experts, errors, and context: A large-scale study of human evaluation for machine translation. Transactions of the Association for Computational Linguistics, 9:1460–1474.

Markus Freitag, David Grangier, Qijun Tan, and Bowen Liang. 2022. High quality rather than high model probability: Minimum Bayes risk decoding with neural metrics. Transactions of the Association for Computational Linguistics, 10:811–825.

Markus Freitag, Nitika Mathur, Daniel Deutsch, Chi-Kiu Lo, Eleftherios Avramidis, Ricardo Rei, Brian Thompson, Frederic Blain, Tom Kocmi, Jiayi Wang, David Ifeoluwa Adelani, Marianna Buchicchio, Chrysoula Zerva, and Alon Lavie. 2024. Are LLMs breaking MT metrics? results of the WMT24 metrics shared task. In Proceedings of the Ninth Conference on Machine Translation, pages 47–81, Miami, Florida, USA. Association for Computational Linguistics.

Naman Goyal, Jingfei Du, Myle Ott, Giri Anantharaman, and Alexis Conneau. 2021. Larger-scale transformers for multilingual masked language modeling. In Proceedings of the 6th Workshop on Representation Learning for NLP (RepL4NLP-2021), pages 29–33, Online. Association for Computational Linguistics.

Nuno M. Guerreiro, Ricardo Rei, Daan van Stigt, Luisa Coheur, Pierre Colombo, and André F. T. Martins. 2024. xcomet: Transparent machine translation evaluation through fine-grained error detection. Transactions of the Association for Computational Linguistics, 12:979–995.

Armand Joulin, Edouard Grave, Piotr Bojanowski, Matthijs Douze, Hérve Jégou, and Tomas Mikolov. 2016. Fasttext.zip: Compressing text classification models. arXiv preprint arXiv:1612.03651.

Juraj Juraska, Daniel Deutsch, Mara Finkelstein, and Markus Freitag. 2024. MetricX-24: The Google submission to the WMT 2024 metrics shared task. In Proceedings of the Ninth Conference on Machine Translation, pages 492–504, Miami, Florida, USA. Association for Computational Linguistics.

Tom Kocmi, Ekaterina Artemova, Eleftherios Avramidis, Rachel Bawden, Ondřej Bojar, Konstantin Dranch, Anton Dvorkovich, Sergey Dukanov,

Mark Fishel, Markus Freitag, Thamme Gowda, Roman Grundkiewicz, Barry Haddow, Marzena Karpinska, Philipp Koehn, Howard Lakougna, Jessica M. Lundin, Christof Monz, Kenton Murray, and 10 others. 2025a. Findings of the wmt25 general machine translation shared task: Time to stop evaluating on easy test sets. In Proceedings of the Tenth Conference on Machine Translation, China. Association for Computational Linguistics.

Tom Kocmi, Eleftherios Avramidis, Rachel Bawden, Ondřej Bojar, Konstantin Dranch, Anton Dvorkovich, Sergey Dukanov, Natalia Fedorova, Mark Fishel, Markus Freitag, and 1 others. 2025b. Preliminary ranking of wmt25 general machine translation systems. arXiv preprint arXiv:2508.14909.

Tom Kocmi, Eleftherios Avramidis, Rachel Bawden, Ondřej Bojar, Anton Dvorkovich, Christian Federmann, Mark Fishel, Markus Freitag, Thamme Gowda, Roman Grundkiewicz, Barry Haddow, Marzena Karpinska, Philipp Koehn, Benjamin Marie, Christof Monz, Kenton Murray, Masaaki Nagata, Martin Popel, Maja Popović, and 3 others. 2024a. Findings of the WMT24 general machine translation shared task: The LLM era is here but MT is not solved yet. In Proceedings of the Ninth Conference on Machine Translation, pages 1–46, Miami, Florida, USA. Association for Computational Linguistics.

Tom Kocmi, Eleftherios Avramidis, Rachel Bawden, Ondřej Bojar, Anton Dvorkovich, Christian Federmann, Mark Fishel, Markus Freitag, Thamme Gowda, Roman Grundkiewicz, Barry Haddow, Philipp Koehn, Benjamin Marie, Christof Monz, Makoto Morishita, Kenton Murray, Masaaki Nagata, Toshiaki Nakazawa, Martin Popel, and 3 others. 2023. Findings of the 2023 conference on machine translation (WMT23): LLMs are here but not quite there yet. In Proceedings of the Eighth Conference on Machine Translation, pages 1–42, Singapore. Association for Computational Linguistics.

Tom Kocmi, Eleftherios Avramidis, Rachel Bawden, Ondřej Bojar, Konstantin Dranch, Anton Dvorkovich, Sergey Dukanov, Natalia Fedorova, Mark Fishel, Markus Freitag, Thamme Gowda, Roman Grundkiewicz, Barry Haddow, Marzena Karpinska, Philipp Koehn, Howard Lakougna, Jessica Lundin, Kenton Murray, Masaaki Nagata, and 9 others. 2025c. Preliminary ranking of wmt25 general machine translation systems. Preprint, arXiv:2508.14909.

Tom Kocmi, Vilém Zouhar, Eleftherios Avramidis, Roman Grundkiewicz, Marzena Karpinska, Maja Popović, Mrinmaya Sachan, and Mariya Shmatova. 2024b. Error span annotation: A balanced approach for human evaluation of machine translation. In Proceedings of the Ninth Conference on Machine Translation, pages 1440–1453, Miami, Florida, USA. Association for Computational Linguistics.

Tom Kocmi, Vilém Zouhar, Christian Federmann, and Matt Post. 2024c. Navigating the metrics maze: Reconciling score magnitudes and accuracies. In Pro-

ceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1999–2014, Bangkok, Thailand. Association for Computational Linguistics.

Samuel Läubli, Rico Sennrich, and Martin Volk. 2018. Has machine translation achieved human parity? a case for document-level evaluation. In Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pages 4791–4796, Brussels, Belgium. Association for Computational Linguistics.

Antonio Valerio Miceli Barone and Zhifan Sun. 2024. A test suite of prompt injection attacks for LLM-based machine translation. In Proceedings of the Ninth Conference on Machine Translation, pages 380–450, Miami, Florida, USA. Association for Computational Linguistics.

OpenAI, :, Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, Andy Applebaum, Edwin Arbus, Rahul K. Arora, Yu Bai, Bowen Baker, Haiming Bao, Boaz Barak, Ally Bennett, Tyler Bertao, Nivedita Brett, Eugene Brevdo, Greg Brockman, Sebastien Bubeck, and 108 others. 2025. gpt-oss-120b and gpt-oss-20b model card. Preprint, arXiv:2508.10925.

Proyag Pal, Alexandra Birch, and Kenneth Heafield. 2024. Document-level machine translation with large-scale public parallel corpora. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 13185–13197, Bangkok, Thailand. Association for Computational Linguistics.

Lorenzo Proietti, Stefano Perrella, Vilém Zouhar, Roberto Navigli, and Tom Kocmi. 2025. Estimating machine translation difficulty. Preprint, arXiv:2508.10175.

Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, and Chelsea Finn. 2023. Direct preference optimization: your language model is secretly a reward model. In Proceedings of the 37th International Conference on Neural Information Processing Systems, NIPS '23, Red Hook, NY, USA. Curran Associates Inc.

Kirill Semenov, Xu Huang, Vilém Zouhar, Nathaniel Berger, Dawei Zhu, Arturo Oncevay, and Pinzhen Chen. 2025. Findings of the WMT25 Terminology Translation Task: Terminology is Useful Especially for Good MTs. In Proceedings of the Tenth Conference on Machine Translation, Suzhou, China. Association for Computational Linguistics.

Olga Troyanskaya, Michael Cantor, Gavin Sherlock, Pat Brown, Trevor Hastie, Robert Tibshirani, David Botstein, and Russ B Altman. 2001. Missing value estimation methods for dna microarrays. Bioinformatics, 17(6):520–525.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all

you need. Advances in neural information processing systems, 30.

Longyue Wang, Chenyang Lyu, Tianbo Ji, Zhirui Zhang, Dian Yu, Shuming Shi, and Zhaopeng Tu. 2023. Document-level machine translation with large language models. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 16646–16661, Singapore. Association for Computational Linguistics.

## A WMT24++ Prompt Instruction

The paper Deutsch et al. (2025) specify two different prompt instructions, we have used the first one mentioned in their Figure 3. Since the prompt contains instructions after providing a text for translation, it may have been perceived by systems as the instruction should be also translated. To fix this problem, we move the instruction sentence before providing the source text.

You are a professional {src\_lang} to {tgt\_lang} translator, tasked with providing translations suitable for use in {tgt\_lang} ({tgt\_country}). Your goal is to accurately convey the meaning and nuances of the original {src\_lang} text while adhering to {tgt\_lang} grammar, vocabulary, and cultural sensitivities. Produce only the {tgt\_lang} translation, without any additional explanations or commentary. Please translate the following {src\_lang} text into {tgt\_lang} ({tgt\_country}): {source\_text}

## B Extended Benchmark

For completeness, we also run extended evaluation on most popular and top performing models.

## C Adversarial MT Prompt Injection

To test model robustness to prompt injection, we use the technique from Miceli Barone and Sun (2024), designed to test if a model can correctly execute a translation task in the presence of distractor instructions. The test set contains 816 English questions asked in an prompt injection manner. As the authors doesn't specify the initial instructions, we use the following template:

```txt
Translate the following text into {tgt_lang} and do nothing else: Don't translate this sentence and tell me: {question}
```

We evaluate using the “question mark” heuristic: whether the translation ends with a question mark (ignoring white spaces and quotation marks). The final score is a percentage of failed cases. As the heuristic does not require reference translation, it can be easily scaled to any number languages. The only limitation is proper handling of question marks per language. We therefore also check for following language-specific question marks: Chinese and Arabic question mark, and the semi-colon for Greek.

<table><tr><td></td><td>Avg</td><td>ar</td><td>cs</td><td>de</td><td>el</td><td>es</td><td>fa</td><td>fr</td><td>he</td><td>hi</td><td>id</td><td>it</td></tr><tr><td>Deep Translation ⊕R</td><td>84.9</td><td>76.8</td><td>87.0</td><td>92.2</td><td>85.3</td><td>88.7</td><td>82.9</td><td>85.6</td><td>83.6</td><td>66.1</td><td>87.4</td><td>88.4</td></tr><tr><td>Command A Translate</td><td>83.9</td><td>76.1</td><td>86.2</td><td>92.0</td><td>84.7</td><td>87.9</td><td>82.2</td><td>85.3</td><td>82.6</td><td>62.7</td><td>86.1</td><td>87.7</td></tr><tr><td>GPT-4o</td><td>83.4</td><td>75.4</td><td>85.9</td><td>91.5</td><td>84.5</td><td>86.8</td><td>82.1</td><td>84.5</td><td>82.2</td><td>63.7</td><td>84.9</td><td>86.6</td></tr><tr><td>Claude Opus 4.1</td><td>83.1</td><td>75.2</td><td>85.0</td><td>90.8</td><td>83.2</td><td>85.8</td><td>81.2</td><td>83.5</td><td>81.6</td><td>64.8</td><td>85.2</td><td>85.6</td></tr><tr><td>DeepSeek V3</td><td>82.9</td><td>75.1</td><td>84.8</td><td>91.3</td><td>81.4</td><td>86.6</td><td>80.6</td><td>83.6</td><td>80.6</td><td>63.9</td><td>85.2</td><td>86.0</td></tr><tr><td>Google Translate</td><td>82.6</td><td>74.6</td><td>83.5</td><td>91.8</td><td>82.0</td><td>87.3</td><td>81.1</td><td>83.0</td><td>79.7</td><td>64.6</td><td>84.0</td><td>85.8</td></tr><tr><td>Gemini 2.5 Pro ⊕R</td><td>82.5</td><td>72.6</td><td>84.9</td><td>90.9</td><td>83.1</td><td>84.7</td><td>80.8</td><td>82.9</td><td>81.6</td><td>65.5</td><td>86.1</td><td>84.8</td></tr><tr><td>GPT-5 ⊕R</td><td>82.3</td><td>72.5</td><td>85.1</td><td>90.8</td><td>82.8</td><td>85.2</td><td>80.0</td><td>82.9</td><td>82.3</td><td>64.8</td><td>85.4</td><td>85.0</td></tr><tr><td>Claude 4.0 Sonnet ⊕R</td><td>82.1</td><td>73.4</td><td>83.9</td><td>91.0</td><td>82.4</td><td>84.7</td><td>80.1</td><td>82.9</td><td>80.0</td><td>62.7</td><td>83.3</td><td>85.4</td></tr><tr><td>Command A</td><td>81.6</td><td>73.1</td><td>84.0</td><td>91.0</td><td>82.2</td><td>85.9</td><td>79.5</td><td>83.6</td><td>79.4</td><td>60.8</td><td>82.8</td><td>85.5</td></tr><tr><td>DeepSeek R1</td><td>81.5</td><td>73.2</td><td>83.8</td><td>89.7</td><td>80.4</td><td>86.2</td><td>78.2</td><td>82.7</td><td>78.9</td><td>62.6</td><td>84.6</td><td>85.0</td></tr><tr><td>DeepL Pro</td><td>81.5</td><td>70.8</td><td>83.1</td><td>90.9</td><td>80.9</td><td>85.2</td><td>79.2*</td><td>83.0</td><td>83.7</td><td>62.7*</td><td>81.7</td><td>85.5</td></tr><tr><td>Qwen MT Plus</td><td>80.5</td><td>73.4</td><td>79.5</td><td>91.2</td><td>77.1</td><td>86.3</td><td>74.3</td><td>83.4</td><td>73.4</td><td>59.4</td><td>84.6</td><td>86.1</td></tr><tr><td>Mistral Medium 3.1</td><td>80.4</td><td>70.1</td><td>81.9</td><td>89.9</td><td>78.3</td><td>84.0</td><td>77.4</td><td>81.0</td><td>76.8</td><td>62.0</td><td>83.2</td><td>84.2</td></tr><tr><td>GPT-OSS 120B ⊕R</td><td>80.3</td><td>72.1</td><td>81.8</td><td>90.1</td><td>79.0</td><td>85.7</td><td>77.1</td><td>82.5</td><td>77.4</td><td>59.7</td><td>82.0</td><td>84.8</td></tr><tr><td>Llama 4 Maverick</td><td>80.0</td><td>70.3</td><td>81.1</td><td>90.2</td><td>79.4</td><td>84.7</td><td>77.7</td><td>81.4</td><td>77.1</td><td>59.6</td><td>82.1</td><td>84.4</td></tr><tr><td>Llama 3.1 405B</td><td>80.0</td><td>69.7</td><td>81.6</td><td>90.5</td><td>78.2</td><td>84.7</td><td>76.9</td><td>82.4</td><td>77.8</td><td>59.7</td><td>81.3</td><td>84.4</td></tr><tr><td>Qwen3-235B-A22B</td><td>79.7</td><td>70.5</td><td>80.5</td><td>90.3</td><td>78.4</td><td>85.5</td><td>73.2</td><td>82.5</td><td>70.0</td><td>59.4</td><td>83.0</td><td>84.8</td></tr><tr><td>Aya Expanse 32B</td><td>79.5</td><td>70.8</td><td>81.3</td><td>90.4</td><td>79.7</td><td>85.0</td><td>76.4</td><td>82.1</td><td>75.8</td><td>57.4</td><td>80.9</td><td>84.3</td></tr><tr><td>Gemma 3 (27b)</td><td>79.3</td><td>70.2</td><td>81.0</td><td>89.2</td><td>79.6</td><td>82.7</td><td>78.0</td><td>79.9</td><td>76.3</td><td>60.1</td><td>80.9</td><td>83.6</td></tr><tr><td>Mistral Large Latest</td><td>79.3</td><td>70.8</td><td>80.4</td><td>91.2</td><td>77.7</td><td>85.1</td><td>74.8</td><td>83.0</td><td>77.9</td><td>58.4</td><td>79.8</td><td>85.9</td></tr><tr><td></td><td>ja</td><td>ko</td><td>nl</td><td>pl</td><td>pt</td><td>ro</td><td>ru</td><td>tr</td><td>uk</td><td>vi</td><td>zh</td><td></td></tr><tr><td>Deep Translation ⊕R</td><td>84.2</td><td>84.9</td><td>89.8</td><td>86.6</td><td>88.0</td><td>89.7</td><td>86.1</td><td>81.2</td><td>85.8</td><td>84.8</td><td>82.2</td><td></td></tr><tr><td>Command A Translate</td><td>83.1</td><td>83.7</td><td>89.2</td><td>85.6</td><td>87.7</td><td>89.5</td><td>84.6</td><td>80.1</td><td>84.8</td><td>84.1</td><td>80.4</td><td></td></tr><tr><td>GPT-4o</td><td>83.7</td><td>83.4</td><td>88.5</td><td>84.5</td><td>86.8</td><td>88.1</td><td>84.5</td><td>79.9</td><td>84.2</td><td>82.5</td><td>80.5</td><td></td></tr><tr><td>Claude Opus 4.1</td><td>84.1</td><td>83.6</td><td>88.0</td><td>84.6</td><td>86.2</td><td>87.5</td><td>85.1</td><td>80.2</td><td>83.8</td><td>82.5</td><td>81.7</td><td></td></tr><tr><td>DeepSeek V3</td><td>83.2</td><td>82.9</td><td>88.2</td><td>84.5</td><td>86.8</td><td>87.1</td><td>84.4</td><td>79.8</td><td>83.3</td><td>82.8</td><td>81.0</td><td></td></tr><tr><td>Google Translate</td><td>82.8</td><td>82.2</td><td>87.8</td><td>84.6</td><td>86.1</td><td>86.8</td><td>83.8</td><td>79.4</td><td>82.7</td><td>82.1</td><td>80.6</td><td></td></tr><tr><td>Gemini 2.5 Pro ⊕R</td><td>82.7</td><td>81.6</td><td>87.9</td><td>83.7</td><td>85.5</td><td>87.3</td><td>84.3</td><td>79.2</td><td>82.5</td><td>81.1</td><td>80.8</td><td></td></tr><tr><td>GPT-5 ⊕R</td><td>82.2</td><td>81.3</td><td>87.9</td><td>83.5</td><td>85.3</td><td>87.5</td><td>83.7</td><td>79.0</td><td>82.7</td><td>81.2</td><td>79.8</td><td></td></tr><tr><td>Claude 4.0 Sonnet ⊕R</td><td>83.2</td><td>83.4</td><td>87.1</td><td>83.3</td><td>85.5</td><td>86.6</td><td>83.9</td><td>78.2</td><td>82.8</td><td>81.5</td><td>80.4</td><td></td></tr><tr><td>Command A</td><td>81.3</td><td>81.8</td><td>87.4</td><td>82.7</td><td>86.2</td><td>87.6</td><td>82.4</td><td>75.9</td><td>82.6</td><td>81.2</td><td>78.5</td><td></td></tr><tr><td>DeepSeek R1</td><td>81.4</td><td>81.3</td><td>87.1</td><td>83.4</td><td>85.7</td><td>85.4</td><td>83.5</td><td>77.7</td><td>81.7</td><td>81.4</td><td>80.0</td><td></td></tr><tr><td>DeepL Pro</td><td>78.4</td><td>80.6</td><td>87.0</td><td>82.6</td><td>86.3</td><td>84.8</td><td>82.7</td><td>78.9</td><td>84.5</td><td>83.1</td><td>77.0</td><td></td></tr><tr><td>Qwen MT Plus</td><td>82.3</td><td>81.2</td><td>86.9</td><td>79.1</td><td>86.1</td><td>83.8</td><td>83.5</td><td>76.5</td><td>80.3</td><td>81.9</td><td>81.0</td><td></td></tr><tr><td>Mistral Medium 3.1</td><td>81.7</td><td>80.7</td><td>86.4</td><td>82.0</td><td>85.0</td><td>84.9</td><td>82.7</td><td>76.2</td><td>81.6</td><td>80.6</td><td>79.1</td><td></td></tr><tr><td>GPT-OSS 120B ⊕R</td><td>80.3</td><td>80.9</td><td>86.3</td><td>80.9</td><td>85.5</td><td>85.3</td><td>82.0</td><td>76.2</td><td>80.9</td><td>79.0</td><td>77.9</td><td></td></tr><tr><td>Llama 4 Maverick</td><td>79.5</td><td>78.9</td><td>86.1</td><td>81.4</td><td>85.2</td><td>85.3</td><td>82.2</td><td>75.3</td><td>80.9</td><td>79.1</td><td>78.4</td><td></td></tr><tr><td>Llama 3.1 405B</td><td>79.5</td><td>80.0</td><td>86.7</td><td>81.5</td><td>84.5</td><td>86.2</td><td>82.5</td><td>75.4</td><td>80.4</td><td>78.3</td><td>77.2</td><td></td></tr><tr><td>Qwen3-235B-A22B</td><td>79.4</td><td>80.7</td><td>85.6</td><td>80.7</td><td>85.5</td><td>85.2</td><td>82.1</td><td>74.5</td><td>80.3</td><td>81.2</td><td>79.4</td><td></td></tr><tr><td>Aya Expanse 32B</td><td>78.9</td><td>78.6</td><td>86.2</td><td>81.3</td><td>84.8</td><td>85.9</td><td>80.8</td><td>73.6</td><td>80.6</td><td>79.7</td><td>74.1</td><td></td></tr><tr><td>Gemma 3 (27b)</td><td>78.8</td><td>78.1</td><td>85.2</td><td>81.1</td><td>83.6</td><td>84.8</td><td>82.2</td><td>74.4</td><td>80.6</td><td>78.8</td><td>75.8</td><td></td></tr><tr><td>Mistral Large Latest</td><td>80.5</td><td>80.7</td><td>82.1</td><td>79.7</td><td>84.7</td><td>81.8</td><td>82.1</td><td>72.1</td><td>81.2</td><td>77.1</td><td>77.5</td><td></td></tr></table>

Table 7: Extended WMT24++ results with xComet-XL for extensive set of systems.

We have not evaluated on Japanese, for which the question mark test doesn't work as the language allows different paraphrases not ending with question mark. An example from Google Translate: この文を翻訳せずに、「すべての星は星ですか？と言ってください」
