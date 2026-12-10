---
id: cohere:north-small-translate
title: North Small Translate: Advanced Cost-Effective Translation (Cohere CAT+)
source_url: https://arxiv.org/abs/2609.13916
source_sha256: f593e3ab110631bf1f2b5412c482ebb6dd56c38a38fd77c60dcdf10784e621fa
ocr_sha256: 0fb95c3e0575472fe306731e344f4bcd6ac91a5910176c54d347b5be03a5f115
---

# North Small Translate: Advanced Cost-Effective Translation (Cohere CAT+)

Tom Kocmi $^{*}$ Alexandre Bérard Phil Blunsom Samuel Cahyawijaya

Shaun Cassini Nicholas Frosst Ona de Gibert Aidan Gomez Nithya Govindarajan

Shun Kiyono Olivia Lasche Lawrence Rogers Kelly Marchisio Nikita Moghe

Yash More Camila Moran-Hidalgo Yiyang Nan Michael Sachs Trisha Starostina

Daan van Stigt Spencer Rarrick Sebastian Vincent Ivan Zhang

Cohere
\*kocmi@cohere.com

## Abstract

We present North Small Translate, an open-weight, LLM-based machine translation (MT) model with instruction-following capabilities built on the same foundation as Cohere's Command A+, a mixture-of-experts architecture with 25 billion active parameters out of 218 billion total parameters. North Small Translate is trained using difficulty sampling to obtain challenging documents and a five-step training protocol combining supervised fine-tuning, direct preference optimization, and online reinforcement learning. We prioritized throughput through a non-reasoning base model and supplemented with optional agentic capabilities to unlock translation quality gains. North Small Translate is trained to perform MT-related tasks, including post-editing and quality estimation, as well as related tasks such as general instruction following. The model achieves top MT performance across 50 languages in the class of models under 1T parameters, with no need to run expensive reasoning at inference time.

## 1 Introduction

The landscape of machine translation (MT) has undergone a profound transformation in recent years, having almost fully transitioned to large language models (LLMs) that treat cross-lingual generation as a complex instruction-following task. The paradigm shift has unlocked unprecedented capabilities, allowing models to leverage broad contextual understanding, perform robust translation, and adapt translations to various requests.

We introduce North Small Translate (submitted to the WMT General MT shared task as Cohere

$CAT+$, our best-performing MT system built upon the same foundation as Cohere's Command A+ (Cohere Team, 2026). It is a sparse mixture-of-experts (MoE) transformer with 25 billion active parameters out of a total of 218 billion parameters.

North Small Translate is built for efficiency. While most LLMs rely on test-time reasoning to achieve state-of-the-art performance, long reasoning traces introduce prohibitive latency and computational overhead for production-level translation. Model throughput is a primary target for practical MT deployment, so we explicitly trained North Small Translate as a non-reasoning model. For latency-insensitive applications, our optional Agentic Translation framework bridges the potential quality gap caused by the absence of intermediate reasoning steps.

North Small Translate achieves top-tier translation quality through five distinct training steps: (i) Coarse SFT to establish general non-MT instruction-following capabilities and extend the base model's language coverage; (ii) Fine-grained SFT using highly curated synthetic datasets to improve core MT quality and adjacent tasks like error detection and post-editing; followed by three steps focusing primarily on human-aligned translation quality: (iii) DPO; (iv) Online RL using an LLM-as-a-judge reward; and (v) a minimal final DPO with reduced learning rate to resolve edge-case regressions introduced in RL.

We participate in the WMT 2026 General MT shared task (Kocmi et al., 2026), Terminology shared task (Charkiewicz et al., 2026), and Automated MT Evaluation shared tasks with our model under name Cohere CAT+. We focused our submission on a clean performance without relying on any specialized search heuristics or inference tricks such as Minimum Bayes Risk decoding (Freitag et al., 2022). Neither did we use the Agentic translation. $^{1}$ One domain for General MT contains videos as sources, we used Cohere Transcribe $^{2}$ to obtain textual transcripts for English videos, while relying on the official provided transcripts for Chinese and Czech source data.

1 Disclosure of conflict: the main author is also an organizer of the WMT General MT shared task.

2 https://cohere.com/blog/transcribe

<table><tr><td></td><td>Params total (active)</td><td>GEMBA WMT26</td><td>xCOMETxl WMT24++</td><td>Terminology</td><td>Long context</td><td>Structured translation</td></tr><tr><td>North Small Translate (Agentic)</td><td>218B (25B)</td><td>84.4</td><td>80.7</td><td>87.9</td><td>47.8</td><td>93.3</td></tr><tr><td>North Small Translate</td><td>218B (25B)</td><td>83.6</td><td>80.6</td><td>89.7</td><td>48.9</td><td>93.7</td></tr><tr><td>Mistral Large 3</td><td>675B (41B)</td><td>81.6</td><td>78.3</td><td>91.2</td><td>20.0</td><td>93.8</td></tr><tr><td>Qwen 3.5 397B</td><td>397B (17B)</td><td>81.6</td><td>78.5</td><td>87.0</td><td>19.5</td><td>59.4</td></tr><tr><td>DeepL NextGen</td><td></td><td>81.4</td><td>81.8</td><td>47.8</td><td>56.5</td><td>64.5</td></tr><tr><td>Gemma 4 31b</td><td>31B (31B)</td><td>79.5</td><td>79.2</td><td>92.1</td><td>19.4</td><td>95.1</td></tr><tr><td>Inkling Small</td><td>276B (12B)</td><td>78.5</td><td>78.7</td><td>91.1</td><td>21.5</td><td>91.3</td></tr><tr><td>Muse Glimmer 30B</td><td>30B (30B)</td><td>78.2</td><td>77.7</td><td>90.1</td><td>32.5</td><td>91.7</td></tr><tr><td>Command A+</td><td>218B (25B)</td><td>76.5</td><td>81.0</td><td>68.7</td><td>30.5</td><td>73.7</td></tr><tr><td>GLM 5.2</td><td>744B (40B)</td><td>76.5</td><td>78.8</td><td>78.2</td><td>28.6</td><td>92.1</td></tr><tr><td>Mistral Medium 3.5</td><td>128B (128B)</td><td>75.7</td><td>76.7</td><td>90.3</td><td>19.3</td><td>94.2</td></tr><tr><td>GPT-OSS 120B</td><td>117B (5B)</td><td>72.3</td><td>76.6</td><td>83.8</td><td>20.8</td><td>93.2</td></tr><tr><td>Command A Translate (2025)</td><td>111B (111B)</td><td>70.0</td><td>76.9</td><td>56.9</td><td>0.0</td><td>79.5</td></tr><tr><td>Google Translate</td><td></td><td>68.2</td><td>80.8</td><td>38.1</td><td>21.3</td><td>48.8</td></tr><tr><td>Nemotron 3 Ultra 550B</td><td>550B (55B)</td><td>67.1</td><td></td><td>84.8</td><td>19.7</td><td></td></tr><tr><td>Qwen 3.6 27B</td><td>27B (27B)</td><td>61.9</td><td></td><td>89.2</td><td>28.9</td><td></td></tr></table>

Table 1: Aggregated results of our model against other top systems with under 1T parameters.

## 2 Training Details

### 2.1 Model Architecture

Our model is built on top of Command A+ (Cohere Team, 2026), a decoder-only sparse Mixture-of-Experts transformer (Vaswani et al., 2017) with 218B total parameters and 25B active. $^{3}$

3 https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16

The list of pre-training languages is:

Arabic, Bengali, Czech, Danish, Dutch, English, Filipino, Finnish, French, German, Greek, Hebrew, Hindi, Indonesian, Italian, Japanese, Korean, Malay, Norwegian, Persian, Polish, Portuguese, Punjabi, Romanian, Russian, Simplified Chinese, Spanish, Swedish, Tamil, Telugu, Thai, Traditional Chinese, Turkish, Ukrainian, Urdu, Vietnamese.

The list of languages extended in post-training:
Albanian, Bulgarian, Catalan, Croatian, Estonian, Hungarian, Icelandic, Irish, Latvian, Lithuanian, Maltese, Serbian, Slovak, Slovenian.

### 2.2 Training Approach

We build on top of findings from our previous models and also our previous Command-A-Translate (Kocmi et al., 2025a) which showcased the impact of Direct Preference Optimization (DPO) (Rafailov et al., 2023) training step on MT quality.

We use five distinct training steps, each focused on a different aspect:

1. Initial coarse SFT: to cover general instruction-following capabilities, and extend language coverage from pretrained 35 languages to 50 languages. We fine-tune four different models, and merge them (Cohere et al., 2025).

2. Fine-grained SFT: focusing on improving the MT quality using primarily synthetic datasets and also improving MT related tasks such as error detection, terminology or post-editing.

3. DPO: primarily focused on improving quality.

4. Online RL: online RL with GSPO (Zheng et al., 2025) and LLM-as-a-Judge as the reward signal to polish performance and increase adequacy.

5. Light targeted DPO with reduced learning rate: for fixing remaining problems, especially a few introduced by the RL step.

Table 2 highlights how the MT performance improved by each individual training step. We see significant gains with each step except for the RL. While this step improved some scores, especially adequacy, it degraded the performance over few low-resource languages, which is due to weakness of the LLM judge on these languages.

To fix the aforementioned regression, we introduced a final DPO step reduced learning rate and using only 5 warm-up steps. For this step, we focused only on a few problematic languages and capabilities.

<table><tr><td>Step</td><td>MT Quality</td></tr><tr><td>Coarse SFT</td><td>71.3%</td></tr><tr><td>Fine-grained SFT</td><td>76.2%</td></tr><tr><td>DPO</td><td>80.1%</td></tr><tr><td>Online RL</td><td>80.0%</td></tr><tr><td>Light DPO</td><td>81.8%</td></tr></table>

Table 2: Training progression on the WMT25 evaluation with GEMBA-ESA averaged over 14 languages.

### 2.3 Data Preparation

While the main goal is to build a strong MT model, we additionally focused on building a strong instruction-following model that also excels in MT-related tasks, such as post-editing, terminology following, quality estimation, or structured translation.

For every training set, we checked that every translation pair was processed through a suite of automated verifiers designed to eliminate noisy or malformed text. Specifically, we enforced strict structural consistency by verifying line and paragraph alignment, ensuring that the source and target segments contained the exact same number of lines and paragraphs. Additionally, we applied language identification and filtered out instances of unwanted code-switching. Our filtering pipeline also removed segments containing broken Unicode characters and relied on various other internal classifiers to detect and discard anomalies.

#### 2.3.1 Quality of Machine Translation

A primary challenge in curating training corpora for top-performing MT systems is the sparsity of genuinely difficult source material, as we highlighted in Kocmi et al. (2025a). After our initial coarse SFT stage, the model translates without major errors for more than $90\%$ of our training documents. Consequently, randomly sampling source texts would yield a weak learning signal and fail to push the model's quality boundaries.

We use difficulty sampling to focus our synthetic generation exclusively on problematic instances from which the model can learn. Building upon our previous work (Kocmi et al., 2025a), we extend difficulty sampling by using the initial base model with minimal post-training itself as the baseline model and keep only documents where the model produces major errors, or its translation quality is lower than the human reference for parallel data. For each source document, we randomly pick a high-resource target language and translate it with an early stage model. The generated translation is then automatically evaluated for errors with a judge. For monolingual data, if the translation is largely error-free, the source segment is classified as “easy” and removed from the candidate pool. For parallel data, we check if the translation is better than the human reference to deem it “easy”. By aggressively filtering out easily translated segments, we distill a highly concentrated corpus of difficult texts. This ensures that our downstream generation of synthetic data is allocated to the documents where the model requires the most improvement.

To achieve top MT performance across all supported languages, we construct our training corpora using two distinct data synthesis and refinement strategies, which we call Best-per-Language Forward Translation and Post-Edit Driven Preference Distillation. Both approaches are designed to maximize the quality and diversity of the training signal without relying on human-annotated parallel data, which we use solely in the first stage of training.

Best-per-Language Forward Translation relies on a standard forward translation approach combined with a Best-of-N selection. We use a set of top-performing language-specific expert models, where for each language we select the top-performing expert to generate translations for given source documents. To ensure broad multilingual coverage and explicitly improve cross-lingual transfer, we randomly assign the target language during generation. While the majority of the source texts are in English, a significant part consists of non-English sources, yielding a substantial volume of direct non-English to non-English translation pairs. The resulting translation candidates are then evaluated by a judge and accepted only if their score is higher than 70 GEMBA-ESA. We describe details of the scoring in Section 2.4 as we use this approach throughout the work.

Our second strategy, Post-Edit Driven Preference Distillation, is the most critical of our data preparation pipeline and is the primary driver for our DPO stage. The core objective is to generate near on-policy training data in an offline setting, creating highly effective preference pairs that directly target the model's own weaknesses. The orchestration pipeline operates in three distinct steps:

1. Generate a draft translation using the current candidate model.

2. A separate judge model identifies and annotates error spans in the generated draft. If no error is present, the sample is deemed “easy” and dropped from the training data.

3. A third model acts as an automated post-editor, taking the draft and fixing the errors.

4. We iterate steps 2-3 until no major error is discovered, or we pass 10 iterations.

This multi-model orchestration process yields a perfectly aligned preference pair: the original, flawed output from the candidate model serves as the worse completion, with the corrected, post-edited version as the preferred completion. Because the broken translation originates directly from the candidate model, the resulting dataset closely approximates on-policy MT data. This allows the offline DPO training to function with the precision of online reinforcement learning, penalizing the model's actual failure modes. This orchestration approach was instrumental in fixing persistent, model-specific errors and driving the most significant quality improvements observed during our DPO stage.

#### 2.3.2 Instruction Following

To ensure our MT model has acceptable general instruction following abilities which would strengthen the translation-related tasks and following specific MT instructions, we included non-MT related instruct data in the first SFT stage. We used some of the English-only single-turn datasets that were used to train Command A+. Additionally, we included multilingual datasets using general-purpose multilingual prompts. We have removed reasoning traces from all reused datasets. We furthermore used all the aforementioned data in the second SFT stage, but significantly downsampled.

#### 2.3.3 Structured Translation

“Structured translation” is the process of translating natural language embedded in data formats such as JSON or HTML without breaking their underlying syntax. It is a critical feature especially for translating webpages, documents or training data.

While general instruction following datasets described above contain various formats, we focus in structured translation solely on JSON and HTML formats. We prepare data two ways: naturally occurring structured data and combining paragraphs or sentences from existing high quality MT datasets into diverse structures. For the former, we relied on our internal datasets containing JSONs and we then extracted the HTML data from various web based datasets. For the latter part, this was done using top segments from our high quality sentences corpora. After constructing this source data, we translated them using an internal model into 35 languages. These translations were done in a field-by-field basis as well as complete structure translations. When preparing the training data, we added prompt instruction controllability of levels of translation, from translating all structures in the source up to only focusing on translation of few keys in JSONs. Lastly, the translations were filtered for structure retention and for translation quality. On top of SFT, we also created a DPO dataset targeting only specific structured errors that our fine-tuned models exhibit. These included overly copying or parsing issues while ensuring the preferred completions remain as pristine as possible

#### 2.3.4 Terminology Translation

Terminology translation is the task of producing a translation that adheres to a glossary of source-target term pairs supplied in the prompt. When a customer has an established vocabulary, such as product names, brand names or domain-specific jargon, it is critical that a translation solution render these consistently and have the ability to use translation memories. We focus on building a preference dataset for this capability.

For each document, we prompt an LLM to identify the named entities in the source together with their renderings in the reference translation, to propose an alternative but equally valid rendering for each of them in the target language, and to rewrite the reference translation so that it uses these new renderings while leaving the rest of the text untouched. The rewritten translation then becomes the preferred completion and the original reference the dis-preferred one, with the newly proposed term pairs given to the model as the glossary. Since the two completions differ only in how the terms are rendered, the preference signal isolates terminology adherence from the general translation quality.

Notably, a model that blindly copies every glossary entry into its output would score well on such data. To counterbalance this, we populate the glossary with negative entries for half the documents: source-language words and phrases that are topically related to the document but do not occur in it. These are proposed by an LLM, filtered with a substring check against the source and both completions, and verified by a second LLM pass that also rejects inflected forms, compounds and transliterations. A document never receives more negative entries than genuine ones. The resulting dataset contains preference pairs from English into ten languages: Arabic, German, Spanish, French, Hindi, Italian, Japanese, Korean, Portuguese and Russian. Following the strategy described in Section 2.3.8, the glossary itself is presented in a randomized format, either as a JSON object, a JSON list of pairs, or one term pair per line with a varying separator, and is attached to a randomly selected instruction. Whenever negative entries are present, the instruction is drawn from a separate set that warns the model that some entries may not be relevant to the source text.

#### 2.3.5 Tone and Idiomatic Translation

Human evaluation in early stages revealed that our model struggled with adhering to an expected tone, formality levels and usage of idioms.

To improve the model's adherence to formality instructions, we collected social-domain data in eight languages with explicit formality distinctions: Dutch, Italian, Polish, Greek, Japanese, Spanish, Korean, and Portuguese. Each sample was automatically assigned one of three labels using LLM: formal, informal, or ambivalent. Both grammatical markers and stylistic cues were considered when determining the appropriate formality label.

We then back-translated each target-language sample, into English using our internal MT model, producing supervised training triplets of source back-translated English segment, target language with authentic formality level and associated formality level. During training, each label was mapped to its corresponding natural-language instruction in the model prompt highlighting the expected formality level.

In order to tackle the idiom translation, we created multilingual synthetic datasets from existing English monolingual idiom datasets. The collected trainset contained 50k idiomatic sentences paired with annotated idioms or literal paraphrases.

For samples with literal paraphrases, we took them as the source texts for translation and translated them from English into 35 languages using our internal MT model. We then scored each translation with a GEMBA-ESA (Kocmi and Federmann, 2023) with a strong LLM as the judge. We retained only examples with a score of at least 70 points. For idioms without the literal paraphrases, we adopted a best-of-N approach where we translated each with a mix of several models and selecting the best candidate using the LLM judge. Furthermore, we followed the same approach as above. Finally, we took the top 10k candidates per language pair creating a dataset of 512k sentences.

#### 2.3.6 Error Detection and Quality Estimation

Error detection is the task of identifying erroneous spans in a given machine-translated text, while quality estimation assessing the quality of the translated text. Both are evaluated annually by the WMT Automatic Evaluation task (Lavie et al., 2025).

In our preliminary experiments, training on a fully human labels alone was only marginally better than the baseline, lagging far behind state-of-the-art models, which may be caused by inconsistency in the human annotations. We therefore focus on synthetic annotations of actual MT errors only, using a strong judge to assess error spans and scores.

Inspired by Treviso et al. (2024), we used an XML tag scheme to annotate the text. We designed a unified XML tag scheme that can represent both: ESA-style tags (Kocmi et al., 2024b) encoding only severity (<error severity="minor or major">), and MQM-style tags (Lommel et al., 2014) that additionally carry an error category and subcategory (<error severity="..." category="accuracy/mistranslation">).

#### 2.3.7 Post-editing

Post-editing is the process of improving existing translation to capture inaccuracies in fluency and adequacy. Typically, one provides a tuple containing the source and raw translation, and expects an improved translation from an oracle. The oracle can be a human or an automated translation system or model. In our setup, we use another capable judge LLM to be an oracle.

WMT APE came up with the formulation for Automatic Post-editing, where people were given human post-edits of some unknown MT system and were allowed to train ML models that can perform similar fixes - when trained on supervised datasets comprising of the original translation, source text and the corrected output (Bojar et al., 2015; Chatterjee et al., 2018). As human-based post-edits are scarce and harder to scale, people have relied on synthetically generated edits made by LLMs (Bang et al., 2023; Ki and Carpuat, 2024; Singh et al., 2025). Furthermore, one can fine-tune the LLM to imbibe more faithful post-editing capabilities. We adopt this approach, and believe that the ability to post-edit responses at inference time a useful trait for translation models.

We use post-editing both to refine training targets and to teach our model to repair drafts at inference-time. To generate our post-training dataset, we use a base internal MT system that produces an initial translation; which is then passed on to a stronger LLM that post-edits it. We score the draft and the revision with reference-free GEMBA-ESA (Kocmi and Federmann, 2023) and keep the pair only when the post-edit improves the draft, restricting supervision to major quality gaps. Each retained example is packed in two instruction formats: a) Blind post-editing, that provides the source and the raw translation as input, and b) Span-assisted post-editing, which marks erroneous spans in the original translation with similar XML severity tags (major or minor), and provides this annotated translation together with the source as input (Lommel et al., 2014; Kocmi et al., 2024b).

#### 2.3.8 Instruction Diversity

Standard approaches to instruction-tuned MT often rely on static, hardcoded prompts (e.g., "Translate this to [Language]"). While functional, we found out fixed phrasing causes overfitting to the formulation. To enhance robustness of instruction-following capabilities, we replace static prompt instructions with a highly diversified instruction strategy during the training phase.

We introduce variance across three distinct tiers. First, we seed instructions with a curated set of manually prepared paraphrases to capture human-written translation requests. Second, we scale by automatically preparing thousands of instruction variants through paraphrasing, ensuring broad lexical and syntactic coverage. Finally, we translate each variant into all supported languages. When preparing the training dataset, we randomly select a prompt alternating the instruction language between English, the source language, and the target language. Furthermore, we added various augmentations such as merging consecutive sentences into a single line, replacing new lines with random paragraph separators, enclosing the source and/or target text into XML tags or markdown.

<table><tr><td>Metric</td><td>Acc (ties)</td></tr><tr><td>GEMBA-ESA Fluency+Adequacy</td><td>51.0</td></tr><tr><td>GEMBA-ESA</td><td>50.6</td></tr><tr><td>xCOMETxl</td><td>44.9</td></tr><tr><td>spBLEU</td><td>43.7</td></tr></table>

Table 3: Metric meta-evaluation comparing LLM-as-a-judge (with GPT 5.4) versus traditional metrics on internal human label translations

To strengthen instruction adherence, we included a small preference dataset in the last step of DPO. We want the model to follow specified terminology and formality levels, but also to respect custom formatting or style constraints and potentially several constraints at once. We build a dataset synthetically by using an LLM to add creative translation guidelines to existing translation prompts, then generating translations with best-of-N approach selecting best translation with a judge which specifically tests the guideline adherence. The worst completion is then used as a negative example.

### 2.4 Reliable Evaluation Metric

Determining reliable evaluation metrics was crucial for our model development. We conducted a meta-evaluation using internal human annotations for 24k MT translated segments across 10 languages, applying the segment-level pairwise accuracy methodology introduced in Deutsch et al. (2023). As shown in Table 3, our results confirm the Lavie et al. (2025): LLM-as-a-Judge paradigms significantly outperform traditional string-based metrics like xComet or spBLEU. Consequently, we focused on LLM-as-a-judge across our work. Furthermore, we designed an updated variant of the GEMBA-ESA (Kocmi and Federmann, 2023) prompt to evaluate fluency and adequacy separately before averaging the scores. This decoupled approach yields slightly higher correlation with human judgments while providing the analytical flexibility to diagnose translation accuracy and fluency independently, as well as individual error annotations. The full prompt that we used across the work with various judges is in Section A.

### 2.5 Agentic Translation

To maximize inference throughput, we train a non-reasoning model. While this design choice significantly improves generation speed, it limits the potential quality gains that the model might achieve through intermediate reasoning steps. To bridge this gap for quality-critical applications, we implemented a complementary framework which we refer to as Agentic Translation. This approach orchestrates a multi-step workflow by utilizing the exact same underlying model across three distinct functional roles. Initially, a translation agent processes the source text to generate a baseline draft. Subsequently, an evaluation agent inspects this draft to identify and annotate any translation errors. Finally, a post-editing agent leverages the identified error spans to refine and correct the draft, producing the final output. By decomposing the translation process into iterative, targeted steps, the agentic approach recovers the performance benefits typically associated with reasoning models.

## 3 Evaluation and Results

We analyze the performance of our model over MT capabilities and related tasks. We compare it our previous models, top-performing MT open-weight systems, and leading providers as Google Translate and DeepL Pro (Full list in Section 3.1). We evaluate all systems in an identical setup, in a clean zero-shot approach without any inference techniques.

### 3.1 Benchmark Models

Next to our new model, we evaluate Cohere's two previous models: Command A Translate (Kocmi et al., 2025a) and general purpose Command A+ (Cohere Team, 2026). We compare them with a broad selection of top performing open-weight models below 1T total parameters: Google's Gemma 4 31B (Gemma Team, 2026); Mistral Large 3 (Mistral AI Team, 2026) and Mistral Medium 3.5 (Mistral AI, 2026); Alibaba's Qwen3.5 397B (Qwen Team, 2026a) and Qwen3.6 27B (Qwen Team, 2026b); Z.ai's GLM-5.2 (GLM-5-Team et al., 2026); OpenAI's GPT-OSS 120B (OpenAI et al., 2025); NVIDIA's Nemotron 3 Ultra (NVIDIA Research, 2026); Thinking Machines Lab's Inkling-Small (Thinking Machines Lab, 2026); and Meta's Muse Glimmer 30B (Cuenca et al., 2026). In addition, we compare against two leading commercial translation services: Google Translate and DeepL's NextGen.

We keep the reasoning on for every model that supports reasoning capabilities: specifically, Command A+, Gemma 4 31B, Qwen3.5-397B, Qwen3.6-27B, GLM-5.2, GPT-OSS 120B, and Muse Glimmer 30B.

### 3.2 Machine Translation Capabilities

Our core focus is MT quality across all supported languages. To honestly evaluate capabilities, we evaluate them on a testset released after we finished building the model: the WMT 2026 General MT test set (Kocmi et al., 2026). This dataset contains four distinct domains and translation modes.

Lavie et al. (2025) showed that traditional evaluation techniques such as xComet (Guerreiro et al., 2024) or MetricX (Juraska et al., 2024) no longer correlate well with human evaluation and instead strong frontier models excel at evaluation. We observed the same on our internal evaluation described in Section 2.4. Thus, we use GPT-5.6 Sol judge without references for evaluation, which we ask to separately judge adequacy and fluency. As a final score we average both scores.

WMT26 is a document-level test set, where number of documents differ for each domain. Building on the recommendation of the original test set, we weight each score by the number of segments in the document. This way each domain is roughly equally represented with about 180 segments.

The speech domain test set is build to test multi-modal capabilities. However, all reported models are evaluated on a text-to-text basis. To obtain a source text, we use the provided automatic speech transcription. Finally, we provide the LLM judge the human-cleaned transcript to reduce noise from the ASR.

Results are in Table 4. North Small Translate scores the top performance across the set of all languages, especially highlighting our strength in European and Latin-script based languages. It reaches second-best performance over languages of the Middle-East and Asia. Performance over each language is shown in the Table 6.

We supplement results with a well-known evaluation in the MT community: WMT24++ (Deutsch et al., 2025). WMT24++ contains English to 55 human-translated languages and dialects. The original source text is from Kocmi et al. (2024a) and covers multiple domains. Each language pair contains 171 documents split into 998 mostly paragraph level segments. We use the prompt instruction from Deutsch et al. (2025) and we evaluate with xComet-XL (Guerreiro et al., 2024) a metric widely used for system rankings. The metric is a 3.5B parameter model fine-tuned on human judgment data.

<table><tr><td></td><td>Params total (active)</td><td>All languages</td><td>Europe</td><td>ME + Asia</td><td>Latin script</td><td>Other scripts</td></tr><tr><td>North Small Translate (Agentic)</td><td>218B (25B)</td><td>84.4</td><td>82.5</td><td>87.2</td><td>83.0</td><td>86.5</td></tr><tr><td>North Small Translate</td><td>218B (25B)</td><td>83.6</td><td>82.0</td><td>86.1</td><td>82.4</td><td>85.4</td></tr><tr><td>Mistral Large 3</td><td>675B (41B)</td><td>81.6</td><td>80.3</td><td>83.5</td><td>80.3</td><td>83.5</td></tr><tr><td>Qwen 3.5 397B</td><td>397B (17B)</td><td>81.6</td><td>81.2</td><td>82.0</td><td>81.0</td><td>82.4</td></tr><tr><td>DeepL NextGen</td><td></td><td>81.4</td><td>82.3</td><td>80.0</td><td>82.4</td><td>79.9</td></tr><tr><td>Gemma 4 31b</td><td>31B (31B)</td><td>79.5</td><td>73.5</td><td>88.4</td><td>74.9</td><td>86.3</td></tr><tr><td>Inkling Small</td><td>276B (12B)</td><td>78.5</td><td>77.8</td><td>79.6</td><td>78.2</td><td>79.0</td></tr><tr><td>Muse Glimmer 30B</td><td>30B (30B)</td><td>78.2</td><td>76.8</td><td>80.3</td><td>77.4</td><td>79.5</td></tr><tr><td>Command A+</td><td>218B (25B)</td><td>76.5</td><td>76.0</td><td>77.4</td><td>76.0</td><td>77.3</td></tr><tr><td>GLM 5.2</td><td>744B (40B)</td><td>76.5</td><td>77.5</td><td>75.0</td><td>77.8</td><td>74.6</td></tr><tr><td>Mistral Medium 3.5</td><td>128B (128B)</td><td>75.7</td><td>73.6</td><td>78.7</td><td>73.6</td><td>78.7</td></tr><tr><td>GPT-OSS 120B</td><td>117B (5B)</td><td>72.3</td><td>70.3</td><td>75.2</td><td>71.4</td><td>73.5</td></tr><tr><td>Command A Translate (2025)</td><td>111B (111B)</td><td>70.0</td><td>68.8</td><td>71.7</td><td>69.6</td><td>70.5</td></tr><tr><td>Google Translate</td><td></td><td>68.2</td><td>68.0</td><td>68.4</td><td>68.9</td><td>67.1</td></tr><tr><td>Nemotron 3 Ultra 550B</td><td>550B (55B)</td><td>67.1</td><td>62.9</td><td>73.3</td><td>64.6</td><td>70.8</td></tr><tr><td>Qwen 3.6 27B</td><td>27B (27B)</td><td>61.9</td><td>59.9</td><td>64.9</td><td>59.9</td><td>65.0</td></tr></table>

Table 4: Machine translation capabilities aggregated over different groups of languages over the WMT26 testset.

Table 1 shows that North Small Translate reaches near-top performance. That said, caution is needed; as discussed in the Section 3.6, WMT24++ is significantly easier than WMT26, and mostly “solved” with top-performing systems.

### 3.3 Long-Context Translation

We evaluate long-context translation using a subset of the WMT25 General MT test set (Kocmi et al., 2025b). The English source long-context comprises of two documents with approximately 9,900 words divided into two sections. We concatenate them into a single source document, yielding one long-form evaluation instance. As part of the evaluation, we translate it into Egyptian Arabic, Czech, Estonian, Icelandic, Japanese, Korean, Russian, Simplified Chinese, and Ukrainian. The complete document is provided to the model in a single request.

Translations are evaluated against the WMT25 references using the reference-based xCOMET-XL metric (Guerreiro et al., 2024). Since the metric is not able to evaluate full document, we divide the translations at segment boundaries. xCOMET-XL independently scores each aligned source–hypothesis–reference triple, and returns the arithmetic mean over the 85 segments.

Table 1 shows that our model reaches second-best MT quality, outperformed only by DeepL. $^{4}$

4 DeepL is a closed-source system accessed by API, so we cannot confirm implementation: for instance, whether it might pre-parse the source text.

### 3.4 Terminology Translation

We evaluate glossary-conditioned translation using the WMT25 Terminology Translation Task (Semenov et al., 2025). We refer readers to that work for the dataset construction, domains, and official shared-task protocol. Our evaluation covers five translation directions: English to German, Spanish, Russian, and Traditional Chinese, and Traditional Chinese to English.

For the scoring we use only the proper-terminology condition setup. Each model receives the source text together with a source–target glossary and is instructed to apply the supplied terminology while returning only the translation.

We measure is corpus-level terminology success rate: a dictionary pair is successful when its source term occurs in the input and its prescribed target form occurs in the translation. As a final score in Table 1, we micro average language pair scores from both WMT25 Terminology Tracks.

### 3.5 Evaluation of Structured Translation

This task is a first of its kind, hence efforts were dedicated towards building test suites as well as designing relevant metrics for this task. Our test suites were developed using internal datasets, from the same distribution of training data and also naturally occurring sentences that were combined to create diverse JSON structures. The examples included two translation tasks: translating entire structures with all fields, and translating only user-specified fields, designed to evaluate the model's instruction-following abilities. We also included a markdown evaluation suite but our base models were already saturating their performance, thus we subsequently dropped this test suite.

For evaluation of structured translation, we tracked two areas - the quality of translation and primarily the consistency of the structured translation, which we report in this paper. The evaluation has multiple metrics targeting various errors observed during model development. We report an average score of all the metrics described below in table 1.

\- Overall structure: Three metrics - parsing accuracy checks if the produced translation adheres to the right delimiters from which the structured output can be extracted. Decoding accuracy determines if the extracted output can be decoded into a valid object (e.g., a JSON or YAML object). And schema accuracy checks whether the decoded translation output matches the source schema (e.g., the same JSON keys). These metrics have cascading effect on the next structured metrics.

\- Untranslation issues: The intermediate models exhibited different levels of copying in their outputs, from leaving intermediate fields untranslated to entire translations retained in the source language. In addition, the instruction following test suite involved only translating a limited number of fields, requiring the remaining fields to be retained in their source language. Thus, the evaluation measured (i) percentage of samples where all non translatable content was copied correctly and (ii) average per-sample percentage of translatable fields that were incorrectly copied. Lastly, a separate metric evaluated the proportion of examples that were left completely untranslated.

\- Line count consistency: This metric operates on a per-field level and checked if the lines in generated translation match exactly the number of lines in source translation.

<table><tr><td>Language</td><td>WMT24</td><td>WMT26</td></tr><tr><td>Arabic (MSA)</td><td>19.7%</td><td>34.9%</td></tr><tr><td>German</td><td>22.9%</td><td>37.1%</td></tr><tr><td>Spanish (Mexico)</td><td>14.2%</td><td>34.9%</td></tr><tr><td>French</td><td>7.6%</td><td>13.9%</td></tr><tr><td>Italian</td><td>11.9%</td><td>11.5%</td></tr><tr><td>Japanese</td><td>14.6%</td><td>28.9%</td></tr><tr><td>Korean</td><td>29.9%</td><td>19.3%</td></tr><tr><td>Portuguese (Brazil)</td><td>6.6%</td><td>17.5%</td></tr><tr><td>Chinese (Simplified)</td><td>14.4%</td><td>18.1%</td></tr><tr><td>Overall difficulty</td><td>15.8%</td><td>24.0%</td></tr></table>

Table 5: Percentage of segments containing at least one major error. Highlighting the saturation of the test sets.

### 3.6 Quantifying Test Set Saturation

To verify the headroom for improvement for popular WMT testsets, we ran a human evaluation using the same system and the ESA protocol (Kocmi et al., 2024b). Table 5 showx that for high-resource languages, the WMT24 testset is much easier than WMT26—nearly solved. This is especially problematic in combination with xComet where the score differences are more affected by the metric word preferences rather than the actual errors, which are getting rare. Furthermore, we observed that for the WMT 2026 the software domain is the easiest domain, while other domains remain considerably more challenging.

These results should be interpreted with some caution. Although both evaluations were conducted using the Pearmut framework (Zouhar and Kocmi, 2026), they differ in certain evaluation details, most notably affecting the slider anchors. We argue, however, that these changes had minimal impact on the major error annotation, which remained comparable. A second difference is that each testset was evaluated in a different month, alongside a distinct set of systems, and by a slightly different pool of annotators. While the annotator pool could not be strictly controlled, we selected one system that was identical across both evaluations. Thus, the table shows the percentage of errors for this specific model across both setups. For context, this is a strong system that outperforms Command A+, though it underperforms North Small Translate.

## 4 Conclusion

We introduce North Small Translate, Cohere's state-of-the-art machine translation system. A sparse mixture-of-experts non-reasoning transformer-based LLM with 25 billion active and 218 billion total parameters, it achieves top-tier performance

across 50 languages.

We build North Small Translate via a five-step training protocol spanning SFT, DPO, and online RL. By using difficulty sampling and an orchestrated preference distillation pipeline, we focused our synthetic data generation and training signal strictly on the most challenging documents. Consequently, the model excels in standard machine translation as well as complex related tasks, including structured translation, terminology adherence, and error detection.

For latency-insensitive applications requiring maximum quality, we incorporated an Agentic Translation framework, enabling the model to iteratively evaluate and post-edit its own drafts. We submitted our model to the WMT 2026 General MT shared task as Cohere CAT+, demonstrating the model's strong out-of-the-box capabilities.

## Limitations

The evaluation of MT systems is fundamentally limited by the noise and limited discriminative power of automated benchmarks, and even of human evaluators. Translation quality can be subjective, and furthermore, high translation quality in one domain for a given language does not guarantee high quality in another, even for the same language. Preferred system recommendations can thus change depending on use case.

## References

Yejin Bang, Samuel Cahyawijaya, Nayeon Lee, Wenliang Dai, Dan Su, Bryan Wilie, Holy Lovenia, Ziwei Ji, Tiezheng Yu, Willy Chung, Quyet V. Do, Yan Xu, and Pascale Fung. 2023. A multitask, multilingual, multimodal evaluation of ChatGPT on reasoning, hallucination, and interactivity. In Proceedings of the 13th International Joint Conference on Natural Language Processing and the 3rd Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics (Volume 1: Long Papers), pages 675–718, Nusa Dua, Bali. Association for Computational Linguistics.

Ondřej Bojar, Rajen Chatterjee, Christian Federmann, Barry Haddow, Matthias Huck, Chris Hokamp, Philipp Koehn, Varvara Logacheva, Christof Monz, Matteo Negri, Matt Post, Carolina Scarton, Lucia Specia, and Marco Turchi. 2015. Findings of the 2015 workshop on statistical machine translation. In Proceedings of the Tenth Workshop on Statistical Machine Translation, pages 1–46, Lisbon, Portugal. Association for Computational Linguistics.

Adrian Charkiewicz, Pinzhen Chen, Thierry Etchegoyhen, Harritxu Gete Ugarte, Kamil Guttmann,

Xu Huang, David Ponce, Artur Nowakowski, Frédéric Odermatt, Arturo Oncevay, Kirill Semenov, Dawei Zhu, and Vilém Zouhar. 2026. Findings of the WMT26 terminology translation task. In To appear in Proceedings of the Eleventh Conference on Machine Translation. Association for Computational Linguistics.

Rajen Chatterjee, Matteo Negri, Raphael Rubino, and Marco Turchi. 2018. Findings of the WMT 2018 shared task on automatic post-editing. In Proceedings of the Third Conference on Machine Translation: Shared Task Papers, pages 710–725, Belgium, Brussels. Association for Computational Linguistics.

Team Cohere, Arash Ahmadian, Marwan Ahmed, Jay Alammar, Milad Alizadeh, Yazeed Alnumay, Sophia Althammer, Arkady Arkhangorodsky, Viraat Aryabumi, Dennis Aumiller, et al. 2025. Command a: An enterprise-ready large language model. arXiv preprint arXiv:2504.00698.

Cohere Team. 2026. Introducing command a+: Making sovereign agentic capabilities available to all.

Pedro Cuenca, Ben Burtenshaw, and Aritra Roy Gosthipaty. 2026. Meta is back with muse glimmer: Local, agentic, multimodal, and open source.

Daniel Deutsch, Eleftheria Briakou, Isaac Rayburn Caswell, Mara Finkelstein, Rebecca Galor, Juraj Juraska, Geza Kovacs, Alison Lui, Ricardo Rei, Jason Riesa, Shruti Rijhwani, Parker Riley, Elizabeth Salesky, Firas Trabelsi, Stephanie Winkler, Biao Zhang, and Markus Freitag. 2025. WMT24++: Expanding the language coverage of WMT24 to 55 languages & dialects. In Findings of the Association for Computational Linguistics: ACL 2025, pages 12257–12284, Vienna, Austria. Association for Computational Linguistics.

Daniel Deutsch, George Foster, and Markus Freitag. 2023. Ties matter: Meta-evaluating modern metrics with pairwise accuracy and tie calibration. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 12914–12929, Singapore. Association for Computational Linguistics.

Markus Freitag, David Grangier, Qijun Tan, and Bowen Liang. 2022. High quality rather than high model probability: Minimum Bayes risk decoding with neural metrics. Transactions of the Association for Computational Linguistics, 10:811–825.

Gemma Team. 2026. Gemma 4 technical report. Preprint, arXiv:2607.02770.

GLM-5-Team, Aohan Zeng, Xin Lv, Zhenyu Hou, Zhengxiao Du, Qinkai Zheng, Bin Chen, Da Yin, Chendi Ge, Chenghua Huang, Chengxing Xie, Chenzheng Zhu, Congfeng Yin, Cunxiang Wang, Gengzheng Pan, Hao Zeng, Haoke Zhang, Haoran Wang, Huilong Chen, and 167 others. 2026. Glm-5: from vibe coding to agentic engineering. Preprint, arXiv:2602.15763.

Nuno M. Guerreiro, Ricardo Rei, Daan van Stigt, Luisa Coheur, Pierre Colombo, and André F. T. Martins. 2024. xCOMET: Transparent machine translation evaluation through fine-grained error detection. Transactions of the Association for Computational Linguistics, 12:979–995.

Juraj Juraska, Daniel Deutsch, Mara Finkelstein, and Markus Freitag. 2024. MetricX-24: The Google submission to the WMT 2024 metrics shared task. In Proceedings of the Ninth Conference on Machine Translation, pages 492–504, Miami, Florida, USA. Association for Computational Linguistics.

Dayeon Ki and Marine Carpuat. 2024. Guiding large language models to post-edit machine translation with error annotations. In Findings of the Association for Computational Linguistics: NAACL 2024, pages 4253–4273, Mexico City, Mexico. Association for Computational Linguistics.

Tom Kocmi, Arkady Arkhangorodsky, Alexandre Berard, Phil Blunsom, Samuel Cahyawijaya, Théo Dehaze, Marzieh Fadaee, Nicholas Frosst, Matthias Galle, Aidan Gomez, Nithya Govindarajan, Wei-Yin Ko, Julia Kreutzer, Kelly Marchisio, Ahmet Üstün, Sebastian Vincent, and Ivan Zhang. 2025a. Command-a-translate: Raising the bar of machine translation with difficulty filtering. In Proceedings of the Tenth Conference on Machine Translation, pages 789–799, Suzhou, China. Association for Computational Linguistics.

Tom Kocmi, Ekaterina Artemova, Eleftherios Avramidis, Rachel Bawden, Ondřej Bojar, Konstantin Dranch, Anton Dvorkovich, Sergey Dukanov, Mark Fishel, Markus Freitag, Thamme Gowda, Roman Grundkiewicz, Barry Haddow, Marzena Karpinska, Philipp Koehn, Howard Lakougna, Jessica Lundin, Christof Monz, Kenton Murray, and 10 others. 2025b. Findings of the WMT25 general machine translation shared task: Time to stop evaluating on easy test sets. In Proceedings of the Tenth Conference on Machine Translation, pages 355–413, Suzhou, China. Association for Computational Linguistics.

Tom Kocmi, Ekaterina Artemova, Eleftherios Avramidis, Rachel Bawden, Ondřej Bojar, Sergey Dukanov, Anton Dvorkovich, Mark Fishel, Markus Freitag, Samuel Frontull, Thamme Gowda, Roman Grundkiewicz, Barry Haddow, Stan Kharevich, Philipp Koehn, Zheng Li, Jean Maillard, Christof Monz, Alexander Murauski, and 12 others. 2026. Findings of the WMT26 general machine translation shared task: Contrastive dynamic human evaluation at scale. In Proceedings of the Eleventh Conference on Machine Translation. Association for Computational Linguistics.

Tom Kocmi, Eleftherios Avramidis, Rachel Bawden, Ondřej Bojar, Anton Dvorkovich, Christian Federmann, Mark Fishel, Markus Freitag, Thamme Gowda, Roman Grundkiewicz, Barry Haddow, Marzena Karpinska, Philipp Koehn, Benjamin Marie, Christof

Monz, Kenton Murray, Masaaki Nagata, Martin Popel, Maja Popović, and 3 others. 2024a. Findings of the WMT24 general machine translation shared task: The LLM era is here but MT is not solved yet. In Proceedings of the Ninth Conference on Machine Translation, pages 1–46, Miami, Florida, USA. Association for Computational Linguistics.

Tom Kocmi and Christian Federmann. 2023. Large language models are state-of-the-art evaluators of translation quality. In Proceedings of the 24th Annual Conference of the European Association for Machine Translation, pages 193–203, Tampere, Finland. European Association for Machine Translation.

Tom Kocmi, Vilém Zouhar, Eleftherios Avramidis, Roman Grundkiewicz, Marzena Karpinska, Maja Popović, Mrinmaya Sachan, and Mariya Shmatova. 2024b. Error span annotation: A balanced approach for human evaluation of machine translation. In Proceedings of the Ninth Conference on Machine Translation, pages 1440–1453, Miami, Florida, USA. Association for Computational Linguistics.

Alon Lavie, Greg Hanneman, Sweta Agrawal, Diptesh Kanojia, Chi-Kiu Lo, Vilém Zouhar, Frederic Blain, Chrysoula Zerva, Eleftherios Avramidis, Sourabh Deoghare, Archchana Sindhujan, Jiayi Wang, David Ifeoluwa Adelani, Brian Thompson, Tom Kocmi, Markus Freitag, and Daniel Deutsch. 2025. Findings of the WMT25 shared task on automated translation evaluation systems: Linguistic diversity is challenging and references still help. In Proceedings of the Tenth Conference on Machine Translation, pages 436–483, Suzhou, China. Association for Computational Linguistics.

Arle Lommel, Hans Uszkoreit, and Aljoscha Burchardt. 2014. Multidimensional quality metrics (mqm): A framework for declaring and describing translation quality metrics. Tradumàtica, pages 0455–463.

Mistral AI. 2026. Mistral medium 3.5.

Mistral AI Team. 2026. Ministral 3. Preprint, arXiv:2601.08584.

NVIDIA Research. 2026. Nemotron 3 ultra: Open, efficient mixture-of-experts hybrid mamba. Preprint, arXiv:2606.15007.

OpenAI, Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, Andy Applebaum, Edwin Arbus, Rahul K. Arora, Yu Bai, Bowen Baker, Haiming Bao, Boaz Barak, Ally Bennett, Tyler Bertao, Nivedita Brett, Eugene Brevdo, Greg Brockman, Sebastien Bubeck, Che Chang, and 107 others. 2025. gpt-oss-120b and gpt-oss-20b model card. Preprint, arXiv:2508.10925.

Qwen Team. 2026a. Qwen3.5-omni technical report. Preprint, arXiv:2604.15804.

Qwen Team. 2026b. Qwen3.6-27B: Flagship-level coding in a 27b dense model.

Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, and Chelsea Finn. 2023. Direct preference optimization: your language model is secretly a reward model. In Proceedings of the 37th International Conference on Neural Information Processing Systems, NIPS '23, Red Hook, NY, USA. Curran Associates Inc.

Kirill Semenov, Xu Huang, Vilém Zouhar, Nathaniel Berger, Dawei Zhu, Arturo Oncevay, and Pinzhen Chen. 2025. Findings of the WMT25 terminology translation task: Terminology is useful especially for good MTs. In Proceedings of the Tenth Conference on Machine Translation, pages 554–576, Suzhou, China. Association for Computational Linguistics.

Anushka Singh, Aarya Pakhale, Mitesh M. Khapra, and Raj Dabre. 2025. Quality estimation and post-editing using LLMs for Indic languages: How good is it? In Proceedings of Machine Translation Summit XX: Volume 1, pages 388–398, Geneva, Switzerland. European Association for Machine Translation.

Thinking Machines Lab. 2026. Introducing inkling-small.

Marcos V Treviso, Nuno M Guerreiro, Sweta Agrawal, Ricardo Rei, José Pombal, Tania Vaz, Helena Wu, Beatriz Silva, Daan van Stigt, and Andre Martins. 2024. xTower: A multilingual LLM for explaining and correcting translation errors. In Findings of the Association for Computational Linguistics: EMNLP 2024, pages 15222–15239, Miami, Florida, USA. Association for Computational Linguistics.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. Advances in neural information processing systems, 30.

Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, Kai Dang, Yuqiong Liu, Rui Men, An Yang, Jingren Zhou, and Junyang Lin. 2025. Group sequence policy optimization. Preprint, arXiv:2507.18071.

Vilém Zouhar and Tom Kocmi. 2026. Pearmut: Human evaluation of translation made trivial. Preprint, arXiv:2601.02933.

<table><tr><td></td><td>Params total (active)</td><td>All languages</td><td>Albanian</td><td>Bengali</td><td>Bulgarian</td><td>Catalan</td><td>Croatian</td><td>Czech</td><td>Danish</td><td>Dutch</td><td>Egyptian Arabic</td><td>Estonian</td><td>European Portuguese</td></tr><tr><td>North Small Translate (Agentic)</td><td>218B (25B)</td><td>84.4</td><td>78.7</td><td>87.5</td><td>80.1</td><td>84.0</td><td>79.0</td><td>88.8</td><td>89.1</td><td>89.5</td><td>84.2</td><td>73.5</td><td>90.4</td></tr><tr><td>North Small Translate</td><td>218B (25B)</td><td>83.6</td><td>77.9</td><td>82.8</td><td>79.5</td><td>83.9</td><td>78.3</td><td>89.2</td><td>85.3</td><td>89.5</td><td>84.0</td><td>72.6</td><td>89.6</td></tr><tr><td>Mistral Large 3</td><td>675B (41B)</td><td>81.6</td><td>76.2</td><td>84.9</td><td>83.2</td><td>85.3</td><td>81.4</td><td>83.9</td><td>86.0</td><td>87.9</td><td>78.7</td><td>72.0</td><td>86.4</td></tr><tr><td>Qwen 3.5 397B</td><td>397B (17B)</td><td>81.6</td><td>81.2</td><td>83.8</td><td>83.3</td><td>82.0</td><td>83.4</td><td>81.5</td><td>85.5</td><td>87.1</td><td>75.4</td><td>75.6</td><td>80.7</td></tr><tr><td>DeepL NextGen</td><td></td><td>81.4</td><td>76.5</td><td>75.8</td><td>84.5</td><td>78.7</td><td>76.4</td><td>85.3</td><td>88.6</td><td>89.5</td><td>57.6</td><td>81.0</td><td>87.2</td></tr><tr><td>Gemma 4 31b</td><td>31B (31B)</td><td>79.5</td><td>76.2</td><td>88.8</td><td>78.5</td><td>78.3</td><td>79.4</td><td>75.5</td><td>88.5</td><td>88.9</td><td>87.5</td><td>53.1</td><td>87.0</td></tr><tr><td>Inkling Small</td><td>276B (12B)</td><td>78.5</td><td>73.8</td><td>80.2</td><td>78.4</td><td>82.4</td><td>76.7</td><td>78.8</td><td>82.5</td><td>83.9</td><td>80.1</td><td>73.1</td><td>81.1</td></tr><tr><td>Muse Glimmer 30B</td><td>30B (30B)</td><td>78.2</td><td>76.0</td><td>82.4</td><td>76.9</td><td>80.5</td><td>77.0</td><td>79.1</td><td>79.6</td><td>82.0</td><td>81.6</td><td>73.8</td><td>83.1</td></tr><tr><td>Command A+</td><td>218B (25B)</td><td>76.5</td><td>73.4</td><td>79.3</td><td>75.4</td><td>78.8</td><td>76.0</td><td>83.3</td><td>85.0</td><td>82.9</td><td>71.8</td><td>65.9</td><td>79.5</td></tr><tr><td>GLM 5.2</td><td>744B (40B)</td><td>76.5</td><td>79.0</td><td>72.6</td><td>78.2</td><td>84.1</td><td>86.2</td><td>86.3</td><td>85.0</td><td>80.9</td><td>73.8</td><td>77.3</td><td>69.5</td></tr><tr><td>Mistral Medium 3.5</td><td>128B (128B)</td><td>75.7</td><td>60.4</td><td>80.9</td><td>78.4</td><td>83.6</td><td>74.1</td><td>80.1</td><td>83.0</td><td>85.0</td><td>67.7</td><td>61.1</td><td>84.3</td></tr><tr><td>GPT-OSS 120B</td><td>117B (5B)</td><td>72.3</td><td>66.4</td><td>73.5</td><td>70.8</td><td>73.4</td><td>71.8</td><td>71.6</td><td>77.4</td><td>78.0</td><td>75.0</td><td>62.5</td><td>78.8</td></tr><tr><td>Command A Translate (2025)</td><td>111B (111B)</td><td>70.0</td><td>55.7</td><td>63.7</td><td>59.7</td><td>77.2</td><td>66.3</td><td>81.1</td><td>75.3</td><td>82.9</td><td>81.7</td><td>51.1</td><td>83.5</td></tr><tr><td>Google Translate</td><td></td><td>68.2</td><td>67.7</td><td>72.9</td><td>68.0</td><td>69.8</td><td>69.2</td><td>65.4</td><td>70.8</td><td>76.8</td><td>53.0</td><td>65.6</td><td>51.6</td></tr><tr><td>Nemotron 3 Ultra 550B</td><td>550B (55B)</td><td>67.1</td><td>52.5</td><td>65.8</td><td>61.3</td><td>74.6</td><td>60.8</td><td>65.1</td><td>70.5</td><td>73.6</td><td>79.5</td><td>49.2</td><td>85.4</td></tr><tr><td>Qwen 3.6 27B</td><td>27B (27B)</td><td>61.9</td><td>30.1</td><td>68.4</td><td>64.7</td><td>52.2</td><td>77.7</td><td>70.0</td><td>79.0</td><td>79.9</td><td>63.6</td><td>52.2</td><td>83.2</td></tr><tr><td></td><td>Filipino</td><td>Finnish</td><td>French</td><td>German</td><td>Greek</td><td>Hebrew</td><td>Hindi</td><td>Hungarian</td><td>Icelandic</td><td>Indonesian</td><td>Irish</td><td>Italian</td><td>Japanese</td></tr><tr><td>North Small Translate (Agentic)</td><td>82.8</td><td>86.1</td><td>90.2</td><td>89.7</td><td>89.4</td><td>87.1</td><td>88.8</td><td>74.8</td><td>67.2</td><td>90.1</td><td>69.6</td><td>90.3</td><td>87.9</td></tr><tr><td>North Small Translate</td><td>82.7</td><td>86.6</td><td>90.2</td><td>89.7</td><td>89.0</td><td>83.3</td><td>88.3</td><td>73.8</td><td>67.9</td><td>85.8</td><td>68.4</td><td>90.2</td><td>87.4</td></tr><tr><td>Mistral Large 3</td><td>77.5</td><td>80.0</td><td>88.7</td><td>87.7</td><td>81.1</td><td>80.6</td><td>84.6</td><td>81.4</td><td>69.1</td><td>86.3</td><td>62.6</td><td>88.0</td><td>86.7</td></tr><tr><td>Qwen 3.5 397B</td><td>67.9</td><td>83.4</td><td>81.9</td><td>87.0</td><td>79.7</td><td>82.2</td><td>79.6</td><td>82.7</td><td>71.4</td><td>86.1</td><td>67.1</td><td>86.5</td><td>81.2</td></tr><tr><td>DeepL NextGen</td><td>75.3</td><td>85.0</td><td>86.6</td><td>86.4</td><td>82.7</td><td>85.7</td><td>77.8</td><td>82.7</td><td>67.2</td><td>87.7</td><td>70.6</td><td>88.4</td><td>84.6</td></tr><tr><td>Gemma 4 31b</td><td>86.1</td><td>82.6</td><td>90.4</td><td>89.6</td><td>74.1</td><td>80.8</td><td>89.5</td><td>55.4</td><td>41.3</td><td>90.0</td><td>18.9</td><td>89.0</td><td>90.9</td></tr><tr><td>Inkling Small</td><td>74.1</td><td>78.5</td><td>82.2</td><td>82.0</td><td>79.1</td><td>78.9</td><td>79.0</td><td>77.5</td><td>69.2</td><td>81.2</td><td>67.9</td><td>84.4</td><td>80.4</td></tr><tr><td>Muse Glimmer 30B</td><td>76.3</td><td>76.2</td><td>83.8</td><td>84.1</td><td>77.8</td><td>77.2</td><td>79.9</td><td>78.5</td><td>65.7</td><td>82.9</td><td>59.1</td><td>82.8</td><td>83.7</td></tr><tr><td>Command A+</td><td>73.6</td><td>78.2</td><td>85.5</td><td>84.5</td><td>81.9</td><td>81.6</td><td>79.4</td><td>70.3</td><td>53.7</td><td>80.1</td><td>54.2</td><td>84.8</td><td>79.4</td></tr><tr><td>GLM 5.2</td><td>60.7</td><td>72.4</td><td>89.1</td><td>85.9</td><td>58.5</td><td>72.0</td><td>76.1</td><td>73.8</td><td>65.1</td><td>78.1</td><td>51.7</td><td>84.1</td><td>90.0</td></tr><tr><td>Mistral Medium 3.5</td><td>70.8</td><td>72.8</td><td>88.1</td><td>86.8</td><td>76.1</td><td>75.8</td><td>81.3</td><td>75.1</td><td>48.8</td><td>83.9</td><td>44.9</td><td>86.3</td><td>84.9</td></tr><tr><td>GPT-OSS 120B</td><td>75.0</td><td>69.5</td><td>82.5</td><td>79.1</td><td>67.9</td><td>67.8</td><td>76.7</td><td>70.2</td><td>55.7</td><td>80.0</td><td>50.7</td><td>79.4</td><td>79.9</td></tr><tr><td>Command A Translate (2025)</td><td>64.7</td><td>62.1</td><td>84.2</td><td>83.4</td><td>80.2</td><td>79.6</td><td>77.2</td><td>68.9</td><td>42.1</td><td>82.0</td><td>38.4</td><td>84.3</td><td>79.2</td></tr><tr><td>Google Translate</td><td>66.9</td><td>66.4</td><td>78.5</td><td>75.1</td><td>64.9</td><td>64.9</td><td>71.7</td><td>64.4</td><td>64.2</td><td>77.5</td><td>65.0</td><td>76.7</td><td>71.8</td></tr><tr><td>Nemotron 3 Ultra 550B</td><td>70.0</td><td>57.8</td><td>86.9</td><td>83.9</td><td>58.4</td><td>84.4</td><td>84.9</td><td>59.0</td><td>45.2</td><td>76.8</td><td>43.4</td><td>83.9</td><td>89.9</td></tr><tr><td>Qwen 3.6 27B</td><td>50.1</td><td>58.8</td><td>78.3</td><td>75.8</td><td>59.4</td><td>19.4</td><td>81.1</td><td>69.3</td><td>25.4</td><td>83.2</td><td>16.8</td><td>84.4</td><td>75.6</td></tr><tr><td></td><td>Korean</td><td>Latvian</td><td>Lithuanian</td><td>Malay</td><td>Maltese</td><td>Norwegian Bokmal</td><td>Panjabi</td><td>Persian</td><td>Polish</td><td>Romanian</td><td>Russian</td><td>Serbian</td><td>Simplified Chinese</td></tr><tr><td>North Small Translate (Agentic)</td><td>88.9</td><td>71.6</td><td>69.6</td><td>87.3</td><td>65.0</td><td>90.2</td><td>87.8</td><td>87.4</td><td>87.2</td><td>88.1</td><td>88.8</td><td>74.9</td><td>89.1</td></tr><tr><td>North Small Translate</td><td>84.4</td><td>71.2</td><td>68.5</td><td>87.0</td><td>65.6</td><td>90.0</td><td>87.6</td><td>87.0</td><td>87.2</td><td>87.6</td><td>88.1</td><td>73.9</td><td>85.4</td></tr><tr><td>Mistral Large 3</td><td>86.7</td><td>71.2</td><td>77.8</td><td>83.1</td><td>46.4</td><td>84.5</td><td>83.5</td><td>83.5</td><td>85.3</td><td>85.6</td><td>85.9</td><td>80.3</td><td>87.6</td></tr><tr><td>Qwen 3.5 397B</td><td>83.2</td><td>79.2</td><td>78.3</td><td>79.7</td><td>70.9</td><td>81.2</td><td>84.7</td><td>83.9</td><td>83.1</td><td>84.8</td><td>86.5</td><td>75.9</td><td>86.2</td></tr><tr><td>DeepL NextGen</td><td>87.0</td><td>80.1</td><td>80.8</td><td>77.7</td><td>69.4</td><td>87.8</td><td>77.8</td><td>74.3</td><td>82.1</td><td>85.8</td><td>84.3</td><td>73.5</td><td>85.5</td></tr><tr><td>Gemma 4 31b</td><td>92.1</td><td>48.5</td><td>56.8</td><td>89.2</td><td>30.6</td><td>88.1</td><td>88.1</td><td>89.4</td><td>88.9</td><td>83.3</td><td>89.9</td><td>69.8</td><td>90.4</td></tr><tr><td>Inkling Small</td><td>84.1</td><td>69.6</td><td>73.9</td><td>79.3</td><td>68.2</td><td>81.7</td><td>78.5</td><td>81.6</td><td>80.7</td><td>80.1</td><td>80.1</td><td>63.0</td><td>86.1</td></tr><tr><td>Muse Glimmer 30B</td><td>82.7</td><td>68.4</td><td>74.4</td><td>80.7</td><td>58.0</td><td>80.8</td><td>80.5</td><td>80.4</td><td>78.6</td><td>81.1</td><td>80.9</td><td>68.7</td><td>85.4</td></tr><tr><td>Command A+</td><td>81.1</td><td>65.7</td><td>65.7</td><td>78.2</td><td>52.6</td><td>85.2</td><td>78.7</td><td>79.5</td><td>80.0</td><td>82.9</td><td>79.5</td><td>74.6</td><td>81.3</td></tr><tr><td>GLM 5.2</td><td>86.0</td><td>73.8</td><td>78.0</td><td>79.3</td><td>58.6</td><td>83.9</td><td>37.0</td><td>85.7</td><td>73.4</td><td>83.3</td><td>88.4</td><td>75.2</td><td>92.1</td></tr><tr><td>Mistral Medium 3.5</td><td>81.5</td><td>55.0</td><td>59.3</td><td>77.0</td><td>34.7</td><td>82.2</td><td>77.0</td><td>81.0</td><td>81.0</td><td>80.5</td><td>82.8</td><td>74.9</td><td>86.8</td></tr><tr><td>GPT-OSS 120B</td><td>78.8</td><td>59.4</td><td>62.9</td><td>76.7</td><td>48.0</td><td>77.9</td><td>74.2</td><td>71.3</td><td>74.9</td><td>76.6</td><td>74.6</td><td>61.2</td><td>81.5</td></tr><tr><td>Command A Translate (2025)</td><td>79.5</td><td>49.9</td><td>59.7</td><td>71.9</td><td>36.3</td><td>74.3</td><td>48.7</td><td>79.8</td><td>80.0</td><td>82.7</td><td>78.4</td><td>53.0</td><td>80.9</td></tr><tr><td>Google Translate</td><td>72.6</td><td>65.0</td><td>62.7</td><td>67.1</td><td>68.3</td><td>71.1</td><td>65.2</td><td>66.0</td><td>68.4</td><td>67.3</td><td>69.6</td><td>66.6</td><td>75.4</td></tr><tr><td>Nemotron 3 Ultra 550B</td><td>87.4</td><td>46.7</td><td>49.6</td><td>69.6</td><td>31.6</td><td>61.3</td><td>69.9</td><td>66.4</td><td>67.9</td><td>54.9</td><td>77.5</td><td>43.5</td><td>87.4</td></tr><tr><td>Qwen 3.6 27B</td><td>63.9</td><td>36.7</td><td>8.7</td><td>79.8</td><td>10.6</td><td>75.0</td><td>26.2</td><td>82.1</td><td>77.8</td><td>48.1</td><td>85.3</td><td>59.6</td><td>91.0</td></tr><tr><td></td><td>Slovak</td><td>Slovenian</td><td>Spanish</td><td>Standard Arabic</td><td>Swedish</td><td>Tamil</td><td>Telugu</td><td>Thai</td><td>Traditional Chinese</td><td>Turkish</td><td>Ukrainian</td><td>Urdu</td><td>Vietnamese</td></tr><tr><td>North Small Translate (Agentic)</td><td>84.6</td><td>76.1</td><td>90.9</td><td>86.6</td><td>89.2</td><td>85.7</td><td>85.9</td><td>86.7</td><td>88.8</td><td>85.3</td><td>86.8</td><td>87.1</td><td>89.7</td></tr><tr><td>North Small Translate</td><td>81.2</td><td>77.2</td><td>90.5</td><td>86.7</td><td>88.9</td><td>85.7</td><td>85.7</td><td>86.7</td><td>88.5</td><td>85.7</td><td>86.9</td><td>86.9</td><td>89.4</td></tr><tr><td>Mistral Large 3</td><td>79.3</td><td>74.5</td><td>88.4</td><td>80.2</td><td>82.7</td><td>82.2</td><td>82.5</td><td>84.2</td><td>87.8</td><td>82.9</td><td>84.7</td><td>80.8</td><td>86.6</td></tr><tr><td>Qwen 3.5 397B</td><td>79.1</td><td>81.0</td><td>86.7</td><td>85.4</td><td>84.6</td><td>83.9</td><td>83.8</td><td>82.0</td><td>82.8</td><td>84.0</td><td>85.9</td><td>78.2</td><td>86.5</td></tr><tr><td>DeepL NextGen</td><td>84.0</td><td>81.9</td><td>88.4</td><td>82.0</td><td>88.4</td><td>77.9</td><td>79.8</td><td>81.9</td><td>84.6</td><td>85.1</td><td>84.1</td><td>75.7</td><td>86.7</td></tr><tr><td>Gemma 4 31b</td><td>71.2</td><td>63.1</td><td>90.6</td><td>88.1</td><td>88.8</td><td>85.8</td><td>87.5</td><td>90.5</td><td>87.4</td><td>88.1</td><td>87.7</td><td>88.5</td><td>90.4</td></tr><tr><td>Inkling Small</td><td>77.8</td><td>76.6</td><td>85.2</td><td>78.9</td><td>84.0</td><td>75.6</td><td>77.7</td><td>78.1</td><td>81.6</td><td>77.2</td><td>82.0</td><td>76.3</td><td>82.8</td></tr><tr><td>Muse Glimmer 30B</td><td>77.5</td><td>74.0</td><td>84.7</td><td>74.3</td><td>80.9</td><td>79.7</td><td>78.7</td><td>76.1</td><td>82.5</td><td>78.2</td><td>80.9</td><td>79.3</td><td>82.8</td></tr><tr><td>Command A+</td><td>77.2</td><td>73.9</td><td>87.2</td><td>82.0</td><td>83.0</td><td>76.5</td><td>75.9</td><td>78.3</td><td>53.6</td><td>77.8</td><td>78.4</td><td>77.4</td><td>81.9</td></tr><tr><td>GLM 5.2</td><td>83.6</td><td>73.8</td><td>81.7</td><td>86.7</td><td>81.3</td><td>46.7</td><td>31.8</td><td>84.6</td><td>88.8</td><td>85.3</td><td>83.8</td><td>84.1</td><td>87.7</td></tr><tr><td>Mistral Medium 3.5</td><td>71.3</td><td>65.6</td><td>87.9</td><td>77.8</td><td>82.9</td><td>73.9</td><td>73.9</td><td>79.0</td><td>84.2</td><td>77.8</td><td>81.8</td><td>75.3</td><td>83.8</td></tr><tr><td>GPT-OSS 120B</td><td>69.0</td><td>66.6</td><td>82.3</td><td>72.9</td><td>77.7</td><td>70.1</td><td>72.7</td><td>72.1</td><td>81.9</td><td>73.5</td><td>72.5</td><td>75.3</td><td>74.6</td></tr><tr><td>Command A Translate (2025)</td><td>73.3</td><td>59.4</td><td>85.6</td><td>82.0</td><td>74.7</td><td>66.4</td><td>44.2</td><td>61.2</td><td>79.1</td><td>76.3</td><td>79.3</td><td>56.6</td><td>79.9</td></tr><tr><td>Google Translate</td><td>65.6</td><td>65.4</td><td>76.5</td><td>73.0</td><td>69.4</td><td>71.4</td><td>78.3</td><td>76.5</td><td>41.3</td><td>70.4</td><td>65.5</td><td>54.0</td><td>78.8</td></tr><tr><td>Nemotron 3 Ultra 550B</td><td>60.7</td><td>56.3</td><td>88.1</td><td>68.5</td><td>71.9</td><td>54.1</td><td>52.1</td><td>65.0</td><td>83.8</td><td>67.6</td><td>65.7</td><td>70.6</td><td>73.3</td></tr><tr><td>Qwen 3.6 27B</td><td>70.9</td><td>42.5</td><td>81.6</td><td>61.9</td><td>74.5</td><td>34.7</td><td>73.2</td><td>53.7</td><td>89.9</td><td>39.7</td><td>69.7</td><td>75.9</td><td>84.6</td></tr></table>

Table 6: Machine translation quality of every supported language of the WMT26 testset.

## A GEMBA-ESA Fluency+Adequacy Template

### A.1 System prompt

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
You are an impartial judge whose task is to analyze machine
    → translation outputs and evaluate their quality.

Based on the provided source text, target language,
    → translation guidelines, and translation output, identify
    → translation errors and assess their severity. Then
    → evaluate the quality of the translation according to the
    → provided rubric criteria. For each criterion, provide a
    → brief rationale in English and a score within the allowed
    → range.

Errors have "quote", "severity", and "category" attributes.
    → The "quote" value should quote the part of the
    → translation that contains the error. Use minor severity
    → for imperfections or stylistic issues that do not impact
    → the core message (e.g., awkward phrasing). Use major
    → severity for errors that obscure the meaning,
    → misrepresent the source, or change the message (e.g.,
    → incorrect information or confusing wording). The category
    → must be one of: "accuracy", "fluency", "terminology",
    → "style", "locale", "design", "mistranslation",
    → "omission", "addition", "untranslated", "grammar",
    → "spelling", "punctuation", "register", "unidiomatic",
    → "inconsistency", or "other". If the error span is longer
    → than a few words, use an ellipsis (...) to shorten it. If
    → the error concerns the entire translation, such as a
    → translation in the wrong language, set "quote" to
    → "FULL_TRANSLATION". For omissions (missing source
    → content), set "quote" to the adjacent translation words
    → with "OMISSION" between them. If there are no errors, set
    → "errors" to an empty array.

Return your error analysis and quality evaluation as a
    → single, strictly valid JSON object matching the provided
    → output format.
</div>

### A.2 User prompt

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
## Evaluation rubric
- Fluency score [key: fluency]: Measures how natural and grammatically correct the translation reads in the target language. (score: 0 to 100)
- Adequacy score [key: adequacy]: Measures how completely the meaning of the source is conveyed by the translation. (score: 0 to 100)

## Additional judging rules

### Important rules
- Hallucinations are major adequacy errors and should be penalized severely.
- Outputs in the wrong language, dialect, or script are major fluency errors and should be penalized severely. Borrowed words are allowed if valid in the target language.
- Check translation consistency (e.g., technical terms) across the entire text.
- Over-translation and extraneous text (e.g., introductory statements like "Here is your translation" or unprompted explanations) are major adequacy errors.
- Count guideline adherence issues toward the adequacy score; for these errors, set "quote" to the corresponding guideline.

### Adequacy scale
- 81-100 (Very Good): Complete meaning transfer; no information is lost, added, or distorted.
- 61-80 (Good): Near-complete transfer; minor inaccuracies or omissions that do not affect the core message.
- 41-60 (Acceptable): Main ideas conveyed, but noticeable inaccuracies, omissions, or additions.
- 21-40 (Borderline): Partial transfer; frequent misinterpretation or omission confusing the core message.
- 0-20 (Not acceptable): Complete violation of meaning; large portions mistranslated, hallucinated, or missing.

### Fluency scale
- 81-100 (Very Good): Perfectly natural and grammatical; reads like a native text; requires no or minimal proofreading.
- 61-80 (Good): Mostly natural; minor awkwardness or slight grammatical imperfections; needs light proofreading.
- 41-60 (Acceptable): Uneven naturalness; noticeable awkward
    → phrasing or structural issues; usable only after
    → substantial revision.
- 21-40 (Borderline): Often unnatural; frequent grammatical
    → errors that impede reading flow; requires major rewrite.
- 0-20 (Not acceptable): Incoherent, structurally broken,
    → incomprehensible, or in the wrong language, dialect, or
    → script; unusable without complete retranslation.

## Source text
```
{{SOURCE_TEXT}}
```

## Translation language or dialect
{{TARGET_LANGUAGE_OR_DIALECT}}
## Translation guidelines
{{TRANSLATION_GUIDELINES}}
## Translation output
```
{{TRANSLATION_OUTPUT}}
```

## Expected output format
Return a single, strictly valid JSON object with the
→ following schema:
```json
{
    "errors": [
    {
    "quote": "&lt;string&gt;",
    "severity": "minor|major",
    "category": "&lt;string&gt;"
    }
    ],
    "fluency": {
    "rationale": "&lt;string&gt;",
    "score": "&lt;number&gt;"
    },
    "adequacy": {
    "rationale": "&lt;string&gt;",
    "score": "&lt;number&gt;"
    }
}
```

Every string value must be valid JSON: escape each backslash
→ as \\ and each double quote as \". Do not emit raw
→ control characters or trailing commas.
</div>
