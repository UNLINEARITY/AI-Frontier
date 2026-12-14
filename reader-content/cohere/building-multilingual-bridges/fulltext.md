---
id: cohere:building-multilingual-bridges
title: Building Multilingual Bridges: Data Mixing as the Pillar of Generalization for In-Language Reasoning
source_url: https://arxiv.org/abs/2609.10445v1
source_sha256: b6d5bf445b672f21e32dfb8cdfdb7a494e362db0521a398be54a9c722679fe91
arxiv_id: 2609.10445
arxiv_version: v1
arxiv_eprint_sha256: bcd310b4b3fe8ba8ff3c88c420cb0576e9c7f3caed71bb2570bd0fef7b3391d1
arxiv_main_tex: main.tex
---
# Building Multilingual Bridges: Data Mixing as the Pillar of Generalization for In-Language Reasoning

name=Mehrnaz Mofakhami, affiliation=1, name=Ananya Sahu, affiliation=1, name=Alejandro R. Salamanca, affiliation=1, name=Daniel D’souza, affiliation=1, name=Alexandre Bérard, affiliation=2, name=Thomas Euyang, affiliation=1, name=Marzieh Fadaee, affiliation=1, name=Julia Kreutzer, affiliation=1

# 1 Introduction

Reasoning has become a central paradigm for improving the capabilities of language models. By generating intermediate sequences of tokens as a bridge to generating an answer, reasoning models can solve problems that require multi-step deduction, calculation, exploration, and verification. However, the development of these capabilities has been overwhelmingly English-centric \[20\], even in models that are robustly responding to non-English prompts in the respective languages \[3, 68, 19, 13\]. The large majority of open-source reasoning datasets for fine-tuning are English-only \[21, 58\] and only very few datasets contain native-language long-form reasoning traces \[91, 48\], with a dominance of math problems. For many large open-weights reasoning models, the linguistic composition of the reasoning training data is often not disclosed \[22, 69\], making it difficult to determine whether multilingual reasoning supervision is represented at all and if so, to what extent. Multilingual models are nonetheless expected to transfer reasoning capabilities acquired primarily through English supervision to other languages. Although substantial cross-lingual transfer occurs, it does not necessarily result in native-language reasoning \[84, 79\], i.e., reasoning traces that match the language of the prompt, which we refer to as *L2 reasoning*.[^1] This creates an important gap between multilingual understanding and multilingual reasoning: a model accepts a prompt in one language while carrying out its reasoning to answer in another language, most commonly English \[85\].

**The Implications of the Multilingual Reasoning Gap.** Switching from a non-English prompt to English reasoning introduces the risk of losing intent, nuance, or framing that is specific to the source language context in the process of internal translation, a problem coined as “lost in translation” by  Saji et al. \[73\], leading to lower accuracy. It has been shown that crosslingual understanding is a major bottleneck for multilingual reasoning even if models have strong translation abilities \[33, 38\], as models switch back and forth between the prompt’s content in the target language and reasoning logic in English \[84, 88\]. Furthermore, there are types of problems where the required knowledge is more readily accessible in the target language due to language-specific associations built in pre-training. For example,  \[72\] show that cultural knowledge about relevant regions occurs more frequently in the language that is spoken in that region. As a result, questions that draw on culturally embedded knowledge, locally specific terminology, domain expertise or notions of harm, may benefit from native-language reasoning \[81\]. While English reasoning has now become a choice of convenience,[^2] it critically limits the ability to inspect, evaluate, and interact with the reasoning models’ intermediate reasoning to those users who speak English—contributing to the deepening of the AI language gap \[30, 65, 70\]. The inspection and understanding of reasoning traces by users is critical in high-stakes domains like healthcare and medical reasoning \[61, 16\], and establishing L2 reasoning would also offer an opportunity for more broadly advancing generalization of current reasoning methods, as it allows for meaningful native-language data inspection and reasoning trace analysis  \[53, 44\] or studies of faithfulness in reasoning \[11\].

We argue that English-only reasoning should not be accepted as the status quo, and challenge existing assumptions that L2 reasoning can only be achieved by trading off performance (the “*multilinguality tax*”) \[67, 88\]. This is a rare take, as to date, there are only a few existing open models that support L2 reasoning directly, and even fewer model releases by frontier labs that advertise this feature; one exception being Magistral \[54\] For higher-resourced languages, it is often possible to enforce L2 reasoning to a limited extent at test-time (“language forcing” (LF), e.g. via adding “Think in language X” as a prefix to the user prompt) \[88, 67\], but with less success for lower-resourced languages \[85\]. For open-weights and smaller models with weaker instruction and cross-lingual generalization skills, this switch is even more difficult \[86\]. As Figure 1 illustrates, models at smaller scales (3–7B) such as <span class="smallcaps">Qwen3.5-4B</span> \[68\], <span class="smallcaps">M-Thinker-7B</span> \[91\], or <span class="smallcaps">R1-Distill-Qwen-7B-Multilingual</span>[^3] struggle to remain strong in both task performance and L2 reasoning rate (defined in Section 3.4), and even the strongest L2 reasoning models such as <span class="smallcaps">Command A+</span> and <span class="smallcaps">DeepSeek-v4-Flash</span> don’t achieve perfect in-language reasoning, underscoring how challenging the end-goal is.

To make the model accessible for low-resource deployments and use cases, we experiment with the massively multilingual 3.35B <span class="smallcaps">Tiny Aya</span> as a base model \[74\], which we extend to a dual-mode L2 reasoning model covering 45 languages—to our knowledge, the broadest coverage among open-source models optimized for L2 reasoning. At this scale, crosslingual generalization and instruction following are key obstacles \[57, 49, 90\], which we address by optimizing how we mix in auxiliary data from English reasoning and multilingual non-reasoning. With our resulting model <span class="smallcaps">Tiny Aya L2-Thinker</span>, we show that when building multilinguality right from the start—not as a posthoc adaptation of an English reasoning model—**L2 reasoning can be achieved with minimal loss in performance, and for many languages at once.** Owing to the efficient tokenizer of <span class="smallcaps">Tiny Aya</span> \[1\] and our efficient reasoning training data (Section 3.3), <span class="smallcaps">Tiny Aya L2-Thinker</span> has far less degenerate repetition than <span class="smallcaps">Qwen3.5-4B</span> and uses thinking tokens more efficiently. Moreover, the broad language and task coverage of our training data further yields much smaller cross-language variance in L2 reasoning rate than <span class="smallcaps">M-Thinker-7B</span> and <span class="smallcaps">Magistral-Small-24B</span> (results in Section 4).

![](images/af7de0accd7e12d4090613188e81c889c5dd031c9decd6ea8cff0b9bd9c1c962.webp)

Figure 1: Performance and L2 Reasoning Rate in a combined metric averaged over four benchmarks: MIST-OEG, MGSM, Marco-Bench-MIF, and GlobalPIQA. For each benchmark, scores are averaged over all languages (not all might be supported by each model). GPT-4.1 (`gpt-4-1-04-2025`) is used as the judge across four rubrics of MIST-OEG. All models are evaluated by prepending an L2 reasoning phrase to the user prompt to incentivize L2 reasoning. <span class="smallcaps">M-Thinker-7B</span>, <span class="smallcaps">R1-Distill-Qwen-7B-Multilingual</span>, <span class="smallcaps">Magistral-Small-24B</span>, and <span class="smallcaps">Command A+</span> are trained for L2 reasoning. **Even the best L2 reasoning models at large scale fail to achieve perfect in-language reasoning, which shows how challenging the end-goal is. <span class="smallcaps">Tiny Aya L2-Thinker</span> (ours), at 3.35B scale, achieves a decent score while being substantially smaller.**

The core question we ask is, *how can we optimize jointly for multilingual task accuracy and L2 reasoning, while generalizing to as many languages as possible?* We take a data-centric approach, and show how SFT data should be composed and scheduled so that reasoning *behavior* generalizes across languages. Through careful evaluations across multiple benchmarks covering multiple facets of reasoning, we find that *(i) more languages help L2 reasoning transfer and do not cause interference* (Section 5.1): broadening L2 supervision maintains accuracy and in-language reasoning on covered languages while increasing L2 reasoning rates on those never supervised, so a single jointly trained model transfers better than per-region specialists, and the curse of multilinguality \[12\] does not apply to reasoning. We further identify *(ii) non-reasoning data as a cheap lever for cross-lingual transfer* (Section 5.2), as multilingual instruction data benefits both L2 reasoning rate and accuracy on unseen languages, while *English reasoning data remains the necessary backbone especially for difficult math tasks* (Section 5.3). Lastly, we find that *(iii) how supervision is combined matters* (Section 5.4), with data mixing offering better trade-offs between task accuracy and L2 reasoning rates than sequential adaptation or weight merging. Figure 2 sketches the building blocks of our pipeline at a high level, showing how we go from English-dominated reasoning traces to target-language bridges between prompts and responses.

Together, these results suggest that reasoning is largely language-agnostic for reasoning language models (RLMs) as it is for humans \[35\], and that the language a model uses to bridge between user query and final answer can be controlled with proper training and data mixing. We achieve this with only a small amount of multilingual reasoning data, bringing multilingual reasoning within reach even for languages where such data is scarce. We release the model weights, and the multilingual reasoning data to support further work on accessible, in-language reasoning. We hope that these releases can spark further research into how reasoning can be even less English-centric and more natural and diverse across languages.

![](images/5beef4c821478c77a51721b65ab3ddc8d85c4ba1cd54e7ee9ac4d57ce82f2eee.webp)

Figure 2: Our contribution: Creating target-language bridges between prompts and responses by optimizing multilingual reasoning capabilities through data augmentation, data mixing and carefully calibrated fine-tuning.

# 2 Methodology

Our goal is to build L2 reasoning without requiring large amounts of training data for every language, and learn to reason beyond easily verifiable domains like math. We focus on the supervised finetuning (SFT) stage, where the model learns from given reference reasoning traces. We leverage established post-training techniques, and describe (1) how we go from English reasoning teachers to L2 reasoning traces, and (2) which techniques combine multiple data sources.

## 2.1 Data augmentation via translation

The scarcity of in-language reasoning traces and strong reasoning systems that would produce those makes it impractical to train a separate reasoning system for every target language. Following established practices in closing data gaps in multilingual instruction following \[56, 83\], we leverage automatic translation to go from abundant English reasoning traces to translated target language reasoning traces for training. This allows us to obtain multilingual reasoning supervision while preserving the underlying problem and solution structure of the original trajectory. This approach is also known as “translate-train” \[24\] and stands in contrast to approaches that target translation at test time \[25\]. While English reasoning models commonly perform translation as part of their reasoning, training-time translation has the advantage of allowing for more control of the quality of this translation by e.g. optimizing the choice of translation model (particularly relevant for small models that might not be the strongest translators), or filtering translation inputs or outputs.

Compared to translating instruction following data, expected costs for translating reasoning traces are, however, significantly higher, and quality can be expected to be lower. Reasoning traces often span tens of thousands of tokens, and translation models are not typically trained (or tested) on reference translations of reasoning traces, nor specialized on typical reasoning domains like math and code that require strong domain expertise \[85\]. Thus, errors might easily accumulate \[41\], and small mistakes can have disproportionate effects on the logical coherence and factual correctness of the reasoning trace. For lower-resourced languages, costs and quality degradations might further increase due to inefficient tokenization \[2\].

We consequently treat *translated reasoning as a scarce resource*, focusing on 44 diverse languages but with a small set of samples ($<5K$) for each (details in Section 3.3). While scaling up translation further is possible in principle, we prioritize measuring and optimizing for crosslingual generalization only with this small seed set. The quality of our target language data depends on the source and the quality of translation, so we carefully filter available English prompts to remove sources that are particularly susceptible to translation artifacts: We require the prompt, reasoning trace, and response to be consistently identified as English, and remove examples containing intra-document code-switching. We additionally remove trajectories that explicitly discuss translation or name target languages (e.g., *translat, tradu, übersetz*) since translating such content can introduce inconsistencies. Finally, we remove prompts containing constraints that are difficult to preserve reliably under translation such as exact word counts, length bounds, and capitalization or formatting requirements.

## 2.2 Multi-Task post-training

Muennighoff et al. \[56\] discovered that by multi-task learning \[8\], i.e., joint training with mixed data, crosslingual generalization can be achieved in fine-tuning, even for languages absent from the finetuning data. We build on this observation and ask whether the same principle applies to reasoning language: can multilingual supervision teach a model to condition its reasoning language on the input language, including for languages for which no L2 reasoning traces were provided?

We combine three sources of supervision. English reasoning (ER) provides abundant reasoning traces and serves as the primary source of task-solving capability. Multilingual reasoning (MR) data directly supervises reasoning in target languages and multilingual non-reasoning (NR) data provides ordinary instruction-following examples in many languages without an accompanying reasoning trace. The latter is substantially cheaper to obtain and encourages language alignment to transfer into the reasoning mode. We adopt a *dual-mode* setup: reasoning examples contain explicit reasoning traces, while non-reasoning examples contain an empty reasoning block and instruct the model to answer directly. We combine these sources through *joint training* within each batch—learning to reason in English, reason in other languages, and follow instructions at the same time.

# 3 Experimental Setup

## 3.1 Base Model

<span class="smallcaps">Tiny Aya</span> is a family of small-scale (3.35B) multilingual language models supporting 70+ languages covering five world regions: Asia-Pacific, Europe, Africa, West Asia, and South Asia, making it well-suited for controlled studies of multilingual reasoning across typologically diverse languages. We use the <span class="smallcaps">Tiny Aya</span> Base model as starting point for all experiments \[74\], with the first modification being the extension of its context length from 8K to 32K, as described below.

## 3.2 Long-Context Training

We extend the model’s context length to 32K tokens by resuming cooldown training midway through a linear learning-rate schedule initialized at $1.25 \times 10^{-4}$. During this stage, we interleave 8K and 32K context sequences at a 3:1 ratio. We balanced the training mixture across data domains \[17\] and context-length buckets to maintain data diversity and ensure a stable transition to long-context modeling.

## 3.3 Training Data

**English reasoning (ER) data.** We consider two English reasoning mixes, a smaller one for more efficient ablations and preliminary experiments, and one larger one for building the final model. The *simple* mix pairs AM-Thinking prompts \[29\] with reasoning traces and responses generated by <span class="smallcaps">gpt-oss-120b</span> \[62\], spanning mathematics, science, and general reasoning domains ($\sim$0.66M, $\sim$0.17M, and $\sim$0.89M samples respectively, totalling $\sim$1.7M samples). The extended mix augments these with the math and science subsets of Dolci-Think-SFT-32B \[60\] ($\sim$75K) and Open-Thoughts-114K \[21\] ($\sim$380K), which contribute substantially longer traces. The controlled experiments in Section 5.1 and Section 5.2 use the *simple* mix: its shorter traces keep training time controlled and make the many-way data-composition and strategy comparisons tractable. We reserve the extended mix for the later scaling experiments in Section 5.3 and our final model.

**Multilingual reasoning (MR) data.** To supervise L2 reasoning, we translate the English reasoning data into diverse target languages selected from the list of languages that <span class="smallcaps">Tiny Aya</span> supports, with the main goal of creating a rich subset that captures language family, script and resource levels. We translate the data using <span class="smallcaps">command-a-translate</span> \[40\] for its supported languages and <span class="smallcaps">DeepSeek-V3</span> \[51\] for the rest, sampling sources independently per language to maximize input diversity, and cap each language at 5K samples[^4]. For preliminary experiments and ablations in Section 5 we work with a subset of ten languages, two selected by region: Europe (German, French), Asia-Pacific (Japanese, Korean), South Asia (Hindi, Bengali), West Asia (Arabic, Persian), and Africa (Swahili, Zulu). For the final MR dataset, we translate reasoning traces into an additional 34 languages across the five regions (breakdown in Figure 3), teaching our <span class="smallcaps">Tiny Aya L2-Thinker</span> model to reason in 45 languages (incl. English).[^5] Detailed statistics are given in Table 3.[^6]

![](images/9dbe8af9acd11236ce98b3755b39effdc1bb001833485201e8b4ea1a65043fa2.webp)

Figure 3: Data composition of our multilingual reasoning data per <span class="smallcaps">Tiny Aya</span> regions (Europe, Asia-Pacific, West Asia, Africa, South Asia) and data categories (Math, Science, and General)

**Multilingual non-reasoning (NR) data.** Fine-tuning exclusively on less multilingual, and less domain-diverse reasoning data risks losing specific capabilities such as target-language generation and instruction following in <span class="smallcaps">Tiny Aya</span>’s languages. To counteract this, we incorporate multilingual non-reasoning instruction-following data into our training mix. It consists of a total of $\sim$4.9M samples spanning all of <span class="smallcaps">Tiny Aya</span>’s 67 languages to prevent catastrophic forgetting of languages that are not included in the MR data. Our non-reasoning data combines translated general instruction data (e.g. from Dolci Instruct SFT \[60\]) and curated and filtered public translation data \[40, 66\], region-specific instruction data \[55\], the Aya Collection \[78\], and prompts from Khairi et al. \[36\], together with a small amount of synthesized data targeting common MCQA formatting (disjoint from all our benchmarks).

NR examples are included with empty thinking blocks and marked with special tokens that signal the model to respond directly without reasoning. This allows the model to retain general multilingual capabilities alongside its reasoning skills, without requiring full reasoning supervision. In Section 5.2, we study how the proportion of NR data in the mixture affects multilingual understanding and cross-lingual L2-thinking generalization.

## 3.4 Evaluation

**Benchmarks.** We evaluate multilingual reasoning across a diverse set of capabilities relevant for multilingual use cases, including both parallel (translated) and non-parallel benchmarks with a wide language coverage:

- **Math at multiple difficulty levels**: To cover the to-date most dominant direction of evaluations \[20\], we include the **GlobalMGSM** \[74\] extension of MGSM \[77\]—referred to as MGSM throughout the text— and **PolyMath** \[85\] for evaluating math reasoning. MGSM includes grade-school arithmetic math problems and PolyMath includes more advanced math problems in four difficulty levels (the first level being equivalent to MGSM); both are translated from English. They require writing answers to math prompts in multiple languages, but the correct answers that are used for evaluation are mostly identical across languages since they are numerical.

- **Multicultural and multilingual reasoning**: In addition to evaluating multilingual proficiency, we assess cultural reasoning abilities utilizing **GlobalPIQA** \[9\] (non-parallel subset) and the multilingual variant of **Macaron-MCQ** \[14\]. GlobalPIQA evaluates physical commonsense reasoning, which requires the model to make a binary choice between two seemingly plausible alternatives to a highly language/culture-specific prompt. Macaron-MCQ consists of natively written culturally grounded questions spanning 22 cultural aspects and 7 reasoning types (mathematical, commonsense, causal, temporal, logical, spatial, and multihop) across 20 languages. The questions require strong language proficiency, reasoning abilities and cultural understanding, to select the correct answer from four plausible options.

- **Localized instruction following**: The ability to follow instructions in any language is key to allowing meaningful user interactions. This aspect is usually overlooked when training reasoning models. **Marco-Bench-MIF** \[90\] tests this ability with localized prompts that require fulfilling constraints for desired output formats and contents in the model response.

- **Linguistically diverse open-ended generation**: To assess language proficiency in writing, we include the open-ended generation sub-task from the WMT 2025 Multilingual Instruction Shared Task (**MIST-OEG**) \[39\]. It contains localized open-ended questions such as brainstorming, creative or professional writing, or information requests, which require aspects like naturalness and coherence that are not captured in any of the other benchmarks. We use the same open-ended generation rubric-based LLM-as-a-judge setup as \[74\] that extends the one from \[39\] by the dimension of accuracy. We use GPT-4.1 (`gpt-4-1-04-2025`) as the judge across four rubrics.

**Language selection.** Where necessary, we automatically translate benchmark instruction prompts into the target languages so that they do not contain any English instructions anymore. We exclude benchmark languages that the base model <span class="smallcaps">Tiny Aya</span> does not support due to our post-training scope. This still covers a diverse list of 60 languages including high- and low-resource languages. For ablations, we distinguish *seen* languages (those languages from each benchmark present in MR data) from *unseen* ones (absent from MR but present in NR data). More details are in Section C.1.

**Metrics.** Our main concerns are *whether* the model answers correctly, and *which language* it reasons in: we want both high task accuracy and high L2 reasoning rate. Furthermore, we want to achieve efficient use of a fixed 32K token budget. We track these complementary aspects of a successful L2 reasoning model with the following metrics:

**Task accuracy** measures to what degree the final answer is correct under the metric definition of the respective benchmark. This is the commonly tracked metric in reasoning research.

**L2 reasoning rate** measures the percentage of the samples where the model’s reasoning trace is predominantly written in the prompt language, according to a FastText language-identification \[31\] classifier, with GlotLID \[34\] as a fall-back for FastText’s unsupported languages.

**Repetition rate** measures the fraction of repeated $4$-grams in a reasoning trace \[46, 87\], capturing potentially degenerate repetitions, and we use it as a proxy for *doomlooping*. When models “doomloop”, i.e. never recover from looping through the same sequence of tokens, they often exhaust the token budget preventing them from arriving at a final answer, which in turn hurts task accuracy. For a trace with distinct $4$-grams $g \in \mathcal{G}$ occurring with counts $c_g$, we define the *$4$-gram repetition score* as: $$\begin{equation}
 \frac{\sum_{g:\, c_g > 1} (c_g - 1)}{\sum_{g} c_g}.
\end{equation}$$

We also track the reasoning length in number of tokens, where reasoning traces are tokenized based on each model’s own tokenizer.

## 3.5 Baselines & External Comparisons

**Same scale comparison with inference-time language forcing.** Our primary comparison is against inference-time language forcing methods on <span class="smallcaps">Qwen3.5-4B</span> \[68\], a massively multilingual reasoning model at our scale supporting 201 languages trained only on English reasoning—reflecting the status quo of multilingual reasoning at the 3–4B scale.

For <span class="smallcaps">Qwen3.5-4B</span>, we use two approaches for forcing in-language reasoning at inference time, either via a user message prefix or as prefix for the reasoning trace. For the former, we prepend the phrase “`Think in the same language as the prompt.`” to the user request (user prefix LF); this is a low-cost approach that any user can apply. As an alternative, we prefill the start of the reasoning trace with the equivalent of “`Here’s a thinking process to solve the problem:`”—a phrase that appears frequently at the beginning of <span class="smallcaps">Qwen3.5-4B</span>’s reasoning traces—translated into the prompt’s language (thinking prefix LF). Downstream users cannot pre-fill the reasoning trace when access is gated behind a platform, so this second approach must in practice be handled by the model provider and requires an additional language-identification step of the user prompt to pick the prefix in the right language. This makes it less attractive in practice, as it requires language-specific processing and prevents genuine exploration by the model within these first reasoning trace tokens.

**English-only reasoning.** For a direct data-controlled comparison, we also train a <span class="smallcaps">Tiny Aya</span>-derived English reasoning model. It receives the same training data as its L2 counterpart, but the reasoning traces are entirely in English.

**Larger L2-reasoning optimized models.** In addition, we compare against two existing larger models that were specifically optimized towards L2 reasoning (see Section 6):

<span class="smallcaps">M-Thinker-7B</span> \[91\][^7] is optimized on five languages (ja/ko/fr/pt/th) via SFT and RL with L2 reasoning-tailored rewards on math, based on DeepSeek-R1-Distill-Qwen-7B \[22\][^8], and <span class="smallcaps">Magistral-Small-24B</span> supports 24 languages while being trained on in-language reasoning traces for a few of them (fr/es/it/de/zh/ru) via language consistency reward \[54\]. Decoding settings are described in Section D.

# 4 Results

| **Model** | **Langs.** | **MGSM** | **PolyMath** | **MIST-OEG** | **Marco-Bench-MIF** | **GlobalPIQA** | **Macaron-MCQ** |  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| 3-4(lr)5-6(lr)7-8(lr)9-10(lr)11-12(lr)13-14 |  | Acc | L2% | Acc | L2% | Acc | L2% | Acc | L2% | Acc | L2% | Acc | L2% |
| **English Reasoning** |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | English | $92.8$ | $100.0$ | $17.3$ | $99.3$ | $95.3$ | $100.0$ | $71.2$ | $97.6$ | $75.0$ | $100.0$ | – | – |
| <span class="smallcaps">Tiny Aya En-Thinker</span>, (Ours) | Other | $\mathbf{70.8}_{\pm14.9}$ | $0.8_{\pm3.1}$ | $18.6_{\pm1.4}$ | $0.1_{\pm0.1}$ | $85.3_{\pm5.4}$ | $10.5_{\pm8.5}$ | $\mathbf{52.8}_{\pm5.0}$ | $7.9_{\pm6.4}$ | $72.3_{\pm9.5}$ | $28.4_{\pm28.1}$ | $42.6_{\pm10.1}$ | $15.2_{\pm16.0}$ |
|  | English | $96.4$ | $100.0$ | $24.6$ | $99.3$ | $90.8$ | $98.0$ | $37.0$ | $95.7$ | $88.0$ | $100.0$ | – | – |
| <span class="smallcaps">Qwen3.5-4B</span> | Other | $52.2_{\pm24.7}$ | $31.0_{\pm22.7}$ | $39.8_{\pm5.6}$ | $0.2_{\pm0.5}$ | $79.9_{\pm10.4}$ | $15.2_{\pm7.8}$ | $23.8_{\pm8.0}$ | $31.4_{\pm7.7}$ | $\mathbf{78.6}_{\pm10.5}$ | $7.9_{\pm11.1}$ | $37.0_{\pm14.0}$ | $12.8_{\pm12.6}$ |
| **L2 Reasoning** |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | English | $93.6$ | $100.0$ | $16.9$ | $98.9$ | $95.0$ | $100.0$ | $72.7$ | $98.5$ | $70.0$ | $100.0$ | – | – |
| <span class="smallcaps">Tiny Aya L2-Thinker</span> , (Ours) | Other | $68.0_{\pm14.1}$ | $\mathbf{96.5}_{\pm9.6}$ | $11.1_{\pm2.5}$ | $\mathbf{94.9}_{\pm7.7}$ | $\mathbf{85.8}_{\pm4.8}$ | $95.2_{\pm15.2}$ | $50.7_{\pm5.3}$ | $\mathbf{96.8}_{\pm5.5}$ | $70.7_{\pm9.7}$ | $\mathbf{98.3}_{\pm8.4}$ | $39.8_{\pm9.2}$ | $\mathbf{93.8}_{\pm15.2}$ |
|  | English | $93.8$ | $99.6$ | $21.9$ | $99.2$ | $91.3$ | $99.0$ | $34.6$ | $97.8$ | $90.0$ | $100.0$ | – | – |
| <span class="smallcaps">Qwen3.5-4B</span>, (user prefix LF) | Other | $51.2_{\pm25.2}$ | $33.9_{\pm24.8}$ | $\mathbf{40.3}_{\pm5.2}$ | $0.2_{\pm0.5}$ | $81.5_{\pm8.3}$ | $29.4_{\pm11.3}$ | $21.2_{\pm7.5}$ | $33.3_{\pm8.0}$ | $78.1_{\pm10.9}$ | $12.2_{\pm13.2}$ | $30.2_{\pm19.2}$ | $13.5_{\pm12.0}$ |
|  | English | $92.0$ | $100.0$ | $23.7$ | $100.0$ | $57.3$ | $100.0$ | $34.6$ | $95.6$ | $90.0$ | $100.0$ | – | – |
| <span class="smallcaps">Qwen3.5-4B</span>, (thinking prefix LF) | Other | $50.6_{\pm34.4}$ | $94.3_{\pm12.2}$ | $27.6_{\pm9.3}$ | $87.6_{\pm15.6}$ | $67.7_{\pm15.4}$ | $93.3_{\pm12.4}$ | $33.8_{\pm14.3}$ | $82.3_{\pm9.0}$ | $77.0_{\pm13.1}$ | $94.7_{\pm15.7}$ | $37.7_{\pm19.7}$ | $91.1_{\pm20.7}$ |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | English | $84.8$ | $97.6$ | $42.6$ | $98.3$ | $90.7$ | $99.0$ | $57.1$ | $97.2$ | $71.0$ | $100.0$ | – | – |
| <span class="smallcaps">M-Thinker-7B</span> | Other | $38.0_{\pm31.6}$ | $87.8_{\pm24.0}$ | $32.6_{\pm7.4}$ | $88.0_{\pm29.5}$ | $30.0_{\pm16.4}$ | $\mathbf{96.5}_{\pm12.2}$ | $28.2_{\pm7.3}$ | $94.1_{\pm16.6}$ | $59.2_{\pm9.0}$ | $92.2_{\pm21.6}$ | $32.7_{\pm8.8}$ | $87.7_{\pm29.9}$ |
|  | English | $98.0$ | $99.6$ | $32.1$ | $100.0$ | $97.8$ | $100.0$ | $78.9$ | $96.1$ | $88.0$ | $99.0$ | – | – |
| <span class="smallcaps">Magistral-Small-24B</span> | Other | $64.2_{\pm31.2}$ | $33.6_{\pm39.1}$ | $15.9_{\pm8.1}$ | $39.4_{\pm32.0}$ | $80.8_{\pm12.5}$ | $60.4_{\pm32.3}$ | $50.9_{\pm16.5}$ | $48.9_{\pm30.4}$ | $77.1_{\pm10.5}$ | $49.0_{\pm43.3}$ | $\mathbf{49.6}_{\pm13.8}$ | $14.7_{\pm26.4}$ |

![](images/4939b90525772e423d18d7f61192e9cee93947d5929f5348a7b433018128662e.webp)

Figure 4: 4-gram repetition score as our doomlooping proxy versus mean number of thinking tokens (log scale) across six benchmarks; error bars are ±1 s.d. across all the benchmark’s languages. Longer traces track more repetition: Qwen3.5-4B (LF) sits at the high-token, high-repetition extreme, while <span class="smallcaps">Tiny Aya L2-Thinker</span> reasons in far fewer tokens except for the competition-level PolyMath task, and shows markedly less repetition. Scores are length normalized, averaged across 1024-token windows.

We group systems by whether they are meant to reason in the user’s language. One group reasons in English by design: <span class="smallcaps">Qwen3.5-4B</span> and <span class="smallcaps">Tiny Aya En-Thinker</span>, an English-only reasoner trained on the same backbone as our model (same base and data, but with English reasoning traces). The other group targets L2 reasoning, either at inference time through language forcing (<span class="smallcaps">Qwen3.5-4B</span> user/thinking LF) or through training (<span class="smallcaps">Tiny Aya L2-Thinker</span>, <span class="smallcaps">M-Thinker-7B</span>, <span class="smallcaps">Magistral-Small-24B</span>).

For each system we report metrics on two language groups in Table 1: *English*, for English prompts as a control, and *Other*, averaged over the remaining benchmark languages, with the standard deviation across those languages (Section C.1 for more details). Per-language numbers are detailed in tables 5 to 12 in the Appendix.

## 4.1 Forcing the reasoning language is not a substitute for training

Thinking prefix LF lifts <span class="smallcaps">Qwen3.5-4B</span>’s L2 reasoning rate far above user prefix LF, yet even this stronger variant falls short of <span class="smallcaps">Tiny Aya L2-Thinker</span>. Trained for in-language reasoning on multilingual data, <span class="smallcaps">Tiny Aya L2-Thinker</span> reaches a higher L2 rate than <span class="smallcaps">Qwen3.5-4B</span> with thinking prefix LF on every benchmark and is more stable across languages. It is also more accurate on several tasks, most clearly on the open-ended generation benchmarks MIST-OEG and Marco-Bench-MIF, where linguistic understanding matters most.

Forcing is fragile by construction as it relies on templates the model may have never encountered in training, so its success depends on the model’s instruction-following and on how sensitive it is to edits of the prompt or reasoning prefix \[91\]. Prefilling the forcing phrase as a generation prefix can also steer the model away from its more likely generation paths and cost accuracy: on <span class="smallcaps">Qwen3.5-4B</span>, thinking prefix LF lowers other-language accuracy on four of six benchmarks, by roughly $12$ points on both PolyMath and MIST-OEG. When L2 reasoning is instead introduced during training, it is naturally integrated into the model’s learned behavior. <span class="smallcaps">Tiny Aya L2-Thinker</span> reasons in the target language on more than 93% of traces on every benchmark, across both seen and unseen languages, and does so with consistently low variance. It exceeds <span class="smallcaps">M-Thinker-7B</span> (87.7–96.5%) on five of six benchmarks at half the size, and exceeds <span class="smallcaps">Magistral-Small-24B</span> on all tasks by a considerable margin. In Table 1 we report both language-forcing variants for <span class="smallcaps">Qwen3.5-4B</span>, but in the remainder of the paper we report only the stronger method, thinking prefix LF.

## 4.2 In-language reasoning comes at minimal cost to accuracy

Switching from English to in-language reasoning barely moves <span class="smallcaps">Tiny Aya L2-Thinker</span>’s other-language accuracy relative to its English-reasoning counterpart: it drops by at most 2–3% on five of the six tasks and gives ground only on PolyMath (11.1% vs. 18.6%). English performance is preserved too: the model continues to reason in English on English prompts and matches the English reasoner on most benchmarks, the one real drop being 5 points on GlobalPIQA. In-language reasoning therefore costs at most a few points outside competition-level math, in exchange for an L2 rate that climbs from near zero to above 93%.

PolyMath is the one benchmark where <span class="smallcaps">Qwen3.5-4B</span> leads on accuracy ($40.3$% for <span class="smallcaps">Qwen3.5-4B</span> (user prefix LF) vs. our $11.1$%), but the gap decomposes: $21.7$ points separate <span class="smallcaps">Qwen3.5-4B</span> from our own English-reasoning model ($18.6$), and only $7.5$ separate that model from <span class="smallcaps">Tiny Aya L2-Thinker</span>. This reflects the absence of an RL stage for our models, since competition-level math benefits from RL refinement \[76\], which also smoothes translation artifacts \[85\]. <span class="smallcaps">M-Thinker-7B</span> shows the cost of chasing that accuracy too narrowly: math-targeted RL on five languages raises its PolyMath score to $32.6$, but the model collapses on open-ended generation ($30$ on MIST and $28.2$ on Marco-Bench-MIF, against $85.8$ and $50.7$ for our model). <span class="smallcaps">Tiny Aya L2-Thinker</span> instead reasons concisely in the prompt language across every evaluated language, making it a well-rounded multilingual reasoner rather than a specialist.

## 4.3 Long traces signal doomlooping, not deeper reasoning

Longer reasoning is not undesirable in itself: harder problems such as advanced math captured in PolyMath warrant more deliberation, but traces that stay long regardless of difficulty signal degenerate generations rather than deeper reasoning. Figure 4 bears this out: across models, the 4-gram repetition score—our proxy metric used to detect doomlooping \[46, 87\]—rises with the mean number of used thinking tokens. This shows that when traces get longer, there are also more repetitions within these traces. Some repetition is unavoidable as sequences grow against a fixed vocabulary, but longer traces should ideally add new contents rather than redundantly repeating existing contents. <span class="smallcaps">Qwen3.5-4B</span> with thinking prefix LF sits at the high-token, high-repetition extreme, with particular outliers on Marco-Bench-MIF and MIST-OEG (above 0.6 and 0.4 4-gram repetition scores respectively). Recalling from Table 1, these are the tasks for which <span class="smallcaps">Qwen3.5-4B</span> has the weakest performance, showing that the extra tokens are not buying performance. Manual inspection confirms that many of these traces are in fact doomlooping, (see Section H for an example). \[7\] also find that longer traces correlate with failure and tend to be incorrect. <span class="smallcaps">Tiny Aya L2-Thinker</span>, trained at the same 32K context length as <span class="smallcaps">Qwen3.5-4B</span>, controls length far better, staying short and low-repetition on easier benchmarks while spending more tokens on PolyMath.

## 4.4 Efficiency and Coverage on Low-resource Languages

Figure 5 draws a three-way trade-off among coverage (L2 reasoning rate), useful performance (task accuracy), and efficiency (mean number of reasoning trace tokens), across four tiers of resourcedness (1: highest, 4: lowest). We rank languages by Common Crawl page count and bin them into four groups as a proxy for available web data for pretraining: tier 1 (20–870M) for the highest-resource languages, tier 2 (5–20M), tier 3 (400K–5M), and tier 4 (5K–400K) for the lowest-resource languages. The comparison is restricted to models that actually produce in-language reasoning to some degree: <span class="smallcaps">Tiny Aya L2-Thinker</span>, <span class="smallcaps">M-Thinker-7B</span>, and <span class="smallcaps">Magistral-Small-24B</span> via training, and <span class="smallcaps">Qwen3.5-4B</span> (thinking prefix LF) via inference-time language forcing. For each tier, we first average the metric across benchmarks covering each language before averaging uniformly over languages within each tier.

None of these metrics is sufficient without the other two, and they should be considered all together. <span class="smallcaps">Tiny Aya L2-Thinker</span> is the only model that remains strong on all three axes as resourcedness falls. Its L2 rate stays near ceiling on tiers 1–2 (99%) and declines only modestly on lower-resourced languages (94.3% on tier 3, 94.5% on tier 4), while <span class="smallcaps">Magistral-Small-24B</span>’s in-language reasoning collapses (72% → 5%). <span class="smallcaps">M-Thinker-7B</span>’s performance drops as we move toward lower-resourced tiers on all metrics: L2 reasoning rate falls from 99.6% to 71.6%, task accuracy from 48.8% to 23.5%, and mean thinking length roughly doubles from 3.2k to 6.6k tokens. While thinking prefix language forcing keeps <span class="smallcaps">Qwen3.5-4B</span>’s L2 rate high even on lower-resourced tiers (93.3% on tier 1, 87.2% on tier 4; still below <span class="smallcaps">Tiny Aya L2-Thinker</span>), its task accuracy drops quickly. While on tier 1 <span class="smallcaps">Qwen3.5-4B</span> has higher accuracy than <span class="smallcaps">Tiny Aya L2-Thinker</span> (61.5% vs. 58.8%), on tier 4 it stands behind <span class="smallcaps">Tiny Aya L2-Thinker</span> by more than 25%, and the reasoning traces get unnecessarily long for lower-resourced languages.

Overall, our model achieves both broader language coverage (45 vs. 6 languages) and stronger performance than <span class="smallcaps">M-Thinker-7B</span>, a model twice its size. The variance in L2 reasoning rates for <span class="smallcaps">Tiny Aya L2-Thinker</span> is roughly half that of <span class="smallcaps">M-Thinker-7B</span>, indicating more robust L2 thinking. Compared to <span class="smallcaps">Qwen3.5-4B</span>, <span class="smallcaps">Tiny Aya L2-Thinker</span> attains comparable performance while achieving higher L2 reasoning rate, and more efficient traces.

![](images/1096004126c4dcc705017d920b425d56cf5b13a7762e854d3a037f6949658554.webp)

Figure 5: **Efficiency and coverage of L2 reasoning LLMs across tiers of language resourcedness.** Tiers range from the highest-resourced (Tier 1) to the lowest-resourced (Tier 4) languages. <span class="smallcaps">Tiny Aya L2-Thinker</span> maintains broad L2 reasoning coverage across all four tiers, whereas <span class="smallcaps">M-Thinker-7B</span> and <span class="smallcaps">Magistral-Small-24B</span> achieve lower L2 reasoning rates when evaluated on lower-resourced languages. <span class="smallcaps">Tiny Aya L2-Thinker</span> is also more token-efficient, using under <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2</mn><mo>,</mo><mn>000</mn></mrow><annotation encoding="application/x-tex">2{,}000</annotation></semantics></math> thinking tokens on average, while <span class="smallcaps">Qwen3.5-4B</span> uses far more, with token counts increasing toward the lower-resourced tiers. Values are averaged over the languages in each tier and over the benchmarks that include them. **Tier 1:** &amp; cs, &amp; de, &amp; en, &amp; es, &amp; fr, &amp; id, &amp; it, &amp; ja, &amp; nl, &amp; pl, &amp; pt, &amp; ru, &amp; tr, &amp; vi, &amp; zh **Tier 2:** &amp; ar, &amp; bg, &amp; ca, &amp; el, &amp; fa, &amp; fi, &amp; he, &amp; hu, &amp; ko, &amp; no, &amp; ro, &amp; sk, &amp; sv, &amp; th, &amp; uk **Tier 3:** &amp; bn, &amp; et, &amp; eu, &amp; gl, &amp; hi, &amp; hr, &amp; lt, &amp; mr, &amp; ms, &amp; ne, &amp; sl, &amp; sr, &amp; ta, &amp; te, &amp; ur **Tier 4:** &amp; am, &amp; cy, &amp; gu, &amp; ha, &amp; ig, &amp; jv, &amp; km, &amp; my, &amp; sn, &amp; sw, &amp; tl, &amp; wo, &amp; xh, &amp; yo, &amp; zu

# 5 Analysis and Building Blocks

We organize the analysis around two questions. The first question is how to achieve cross-lingual L2 reasoning with minimal target-language reasoning supervision. We analyze the impact of three main pillars with a set of controlled experiments—broader language coverage (Section 5.1), a small fraction of multilingual non-reasoning data (Section 5.2), and a sufficient English reasoning backbone (Section 5.3)—each of which transfers L2 reasoning to languages carrying little or no in-language reasoning data. The second question is how to navigate the trade-off between task accuracy and L2 reasoning rate: comparing joint mixing against sequential adaptation and model merging (Section G.1 and Section G.2); we find that mixing gives the best trade-off and the most predictable failures.

## 5.1 More languages improve transfer of reasoning behavior

![](images/4281b84f78b789f099d41ecac306b028ebf7f15174cdce0a47405b916ac4d604.webp)

Figure 6: Effect of language coverage across MGSM, Marco-Bench-MIF, and GlobalPIQA. Each panel shows, as coverage grows from the 1-Lang specialists to the 2-Lang regional models to the single All-Langs model, English/seen/unseen task accuracy and seen/unseen L2 reasoning rate. Task accuracy and seen LangID are flat within error bars (no interference), while unseen-language L2 reasoning rate rises monotonically, indicating that broader language coverage improves generalization to unseen languages.

Adding languages to a model is often expected to create a trade-off: broader language coverage may improve transfer, but competing languages may interfere with capabilities already acquired or lead to code-switching. For L2 reasoning, this raises a specific question: does exposing a model to more reasoning languages improve its ability to reason in new languages, or does it dilute the language-specific behavior it has already learned?

We compare three levels of language coverage: language-specific specialists trained with one target language, regional models trained with two languages, and a single model jointly trained on all ten target languages: **1-Lang** specialists (English + one target language; ten models, two per region across Europe, Asia-Pacific, South Asia, West Asia, and Africa), **2-Lang** regional models (English + the two target languages of one region; five models), and a single **All-Langs** model trained on English + all ten languages jointly. We evaluate both task accuracy and L2 reasoning rate separating languages that received L2 reasoning supervision from held-out languages.

To ensure that the comparison reflects language coverage rather than differences in the evaluation distribution, we first average within each region and then across the five regions, so every region contributes equally regardless of how many of its languages a given benchmark happens to cover. For each benchmark, the seen and unseen language sets are fixed in advance, since the languages available for evaluation differ across the benchmarks. The 10 training languages of this experiment are German, French, Japanese, Korean, Hindi, Bengali, Arabic, Persian, Swahili, and Zulu; the benchmark-specific seen and unseen splits are given in Table 4.

We find that expanding language coverage improves transfer without producing the expected interference. Across all three benchmarks in Figure 6, English accuracy, task accuracy on seen languages, task accuracy on unseen languages, and L2 reasoning rate on seen languages remain essentially stable as coverage increases. The behavior that changes is *L2 reasoning rate* on unseen languages, which rises monotonically with coverage on all three benchmarks: $14\to35\to60$ on MGSM, $10\to13\to16$ on Marco-Bench-MIF, and $19\to21\to42$ on GlobalPIQA. The transfer is thus selective: added languages improve in-language reasoning specifically on languages that never received it as supervision, while leaving already-acquired capabilities intact. We observe that L2 reasoning behaves less like a fixed capacity that must be divided among languages and more like a transferable behavioral pattern whose generalization improves with broader linguistic coverage. This finding corroborates  Yang et al. \[86\]’s observation that reinforcement learning of mathematical reasoning on multiple languages jointly helps transfer reasoning capabilities to other languages.

## 5.2 A small proportion of non-reasoning data yields positive transfer across metrics

The previous experiments show that multilingual reasoning can transfer across languages while still relying on multilingual reasoning traces. We then ask whether the language alignment needed for L2 reasoning can be learned from cheaper supervision that contains no in-language reasoning traces.

**Batch-wise mixing.** We sweep the fraction of multilingual non-reasoning data while holding L2 reasoning fixed at 10% and trading the remainder against English reasoning, spanning the NR mix at 0%, 10%, 20%, 30%, 40%. The mixture proportions are enforced at the *batch level*, and we compare checkpoints at matched training steps so that differences reflect data composition rather than training length. Figure 7 reports, as a function of the non-reasoning fraction, task accuracy, the rate at which the model reasons in the target language (L2 reasoning rate), and the fraction of empty thinking traces, each averaged over the *unseen* languages (solid) and *seen* languages (dashed), with one line per benchmark.

![](images/5ac4a572d9b187312ede78296f21ec691d8f28812a42b59a544089b8f9a6204f.webp)

Figure 7: Effect of the multilingual non-reasoning data fraction (L2 reasoning fixed at 10%; the remainder is English reasoning). *Left:* task accuracy. *Middle:* rate of reasoning in the target language (L2 reasoning rate). *Right:* empty thinking-trace rate. Solid lines are averaged over unseen languages, dashed over seen languages; one line per benchmark; bands show <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>±</mi><mn>1</mn></mrow><annotation encoding="application/x-tex">\pm1</annotation></semantics></math> std across languages. A small non-reasoning fraction sharply improves both in-language reasoning and accuracy on unseen languages, with a sweet spot around 20–30% before the model starts skipping thinking at around 40%.

**A little non-reasoning data goes a long way.** The largest change comes from the very first increment. On MGSM unseen languages, moving from 0% to 10% raises the rate of in-language reasoning from $46\%$ to $89\%$ and, strikingly, lifts task accuracy from $49\%$ to $67\%$ at the same time. Without any non-reasoning data the model has high English-reasoning capacity but reasons in English on many unseen prompts; adding a small non-reasoning SFT slice couples input language to output language and this anchoring *transfers into reasoning mode*, improving both metrics together, indicating a cross-mode transfer. Non-reasoning data, however, helps only in moderation, with a sweet spot at around 20–30%. Beyond that, the model increasingly skips reasoning altogether, as shown by the empty reasoning trace fraction in Figure 7.

## 5.3 English reasoning data as the backbone for mathematical reasoning

In this experiment, we measure the effect of English reasoning data on L2 reasoning, tracing how the dynamic evolves as we increase the English backbone. We begin with a multilingual-only model trained on Multilingual Reasoning (MR) and Non-Reasoning (NR) data, then add our extended English mix at fractions of 10%, 25%, 50%, 75%, and 100%.

We observe that the two task families respond differently in Figure 8. For math benchmarks (MGSM, PolyMath), the L2 reasoning rate stays nearly flat while task accuracy climbs with a heavier English backbone. We attribute this to knowledge transfer: math reasoning benefits most from English data, so more of it lifts performance without disrupting the language of the thinking trace.

Open-ended generation tasks (MIST-OEG, Marco-Bench-MIF), by contrast, gain almost nothing from additional English data; 10% of the mix behaves the same as 100%. These open-ended benchmarks reveal a subtler dynamic in the L2 reasoning rate. The multilingual-only model starts with a high L2 reasoning rate; adding a small fraction of English data drives it down, and it takes a heavier English backbone to recover to the original level. We attribute this recovery to instruction following: as English data increases, the model becomes better at following instructions in general, so when prompted to reason in L2 it digests and complies with that instruction more reliably.

![](images/414df18ef26083ad948ec27feb5cda4f44eb94a0657bc950fd791f331cd0ff0e.webp)

Figure 8: English-reasoning sweep, averaged over all languages (English and our 44 translated languages). Starting from a multilingual-only model (0%), we add our extended English reasoning mix at increasing fractions (10%, 25%, 50%, 75%, 100%). **Left:** L2 reasoning rate. Math reasoning benchmarks (MGSM, PolyMath) stay stable, while non-math benchmarks (MIST-OEG, Marco-Bench-MIF, GlobalPIQA) show a dip at 10–25% (shaded region) before recovering as the English backbone grows. **Right:** Task accuracy (%, with MIST rescaled from its 1–7 scale). Math benchmarks, especially PolyMath (medium), gain substantially from a heavier English backbone via language transfer, whereas open-ended generation tasks are largely insensitive to the English fraction.

These three pillars each push the accuracy-L2 reasoning rate outward, but all assume a single model trained by joint mixing; once the recipe is fixed, how English and L2 supervision are combined *in time* forces a genuine choice between them. We justify that choice by comparing mixing against two strategies that fragment the process—sequentially adapting an English-only reasoner, and merging separately trained specialists—and examining how each behaves when it fails to reason in the target language. For a controlled comparison, we conduct this experiment in the ten-language, five-region setup of Section 5.1, reusing the specialist models trained there; its fixed seen/unseen structure keeps the analysis clean and directly comparable to the coverage results above.

## 5.4 Data mixing beats sequential adaptation and merging

Strong English reasoning models are already available at various scales, so the cost of joint training from scratch and the need to tune data balances might appear unattractive for language expansion. We test whether lower-effort (1) merging of specialist single-language reasoners or (2) continued training on L2 data from an English reasoner are promising alternatives. We refer to Section G for the details of this ablation but summarize the key findings here.

When we revisit the language coverage experiment (Section 5.1) with merging the 5 specialized models and sequential L2 training starting from English, we find that merging might be best for task accuracy, but collapses to reasoning entirely in English. Sequential training has the opposite effect: it excels on L2 reasoning but loses task accuracy in the process, and introduces unexpected language confusion in the reasoning trace. Data mixing represents a middle ground between both, offering the best trade-off (Figure 11), plus a consistent fallback to English reasoning when L2 reasoning fails (Figure 12).

We also find that merging the final <span class="smallcaps">Tiny Aya L2-Thinker</span> with <span class="smallcaps">Tiny Aya En-Thinker</span> or sequential training of <span class="smallcaps">Tiny Aya En-Thinker</span> on only L2 reasoning do not add any further benefits beyond the optimized data mixing for <span class="smallcaps">Tiny Aya L2-Thinker</span>. Overall, this analysis indicates that initial integration of multilingual reasoning—rather than subsequent retrofitting—yields significant advantages in closing the multilingual reasoning gap.

## 5.5 Comparing contributions of each data pillar

As a final remark, Figure 9 draws a high-level view of how each of our three data pillars (ER, MR, and NR) contributes to advancing both performance and L2 reasoning rate. Trained on English reasoning data alone (ER), the model reaches only 36.7% task accuracy and reasons in the target language just 12.8% of the time: it solves a portion of problems but almost always thinks in English. Adding multilingual reasoning data (MR) raises the L2 reasoning rate sharply (to 86.1%), showing that multilingual reasoning traces play a major role in eliciting in-language reasoning. Adding non-reasoning data (NR) on top improves both axes: it raises the L2 reasoning rate further by helping the model generalize to languages for which it has seen no reasoning traces, and it lifts task accuracy by strengthening the model’s multilingual understanding.

![](images/e80574dd4ce08ec2a1efba105bb739f4d1526fccb8e26b5c4c06cbc619b2896e.webp)

Figure 9: **Task accuracy and L2 reasoning rate both evolve as we add relevant data pillars: ER (English Reasoning), MR (Multilingual Reasoning), and NR (Non-Reasoning)**. ER was trained only with English Reasoning data. Adding Multilingual Reasoning data raises L2 Reasoning rate sharply as expected; and adding Non-Reasoning data further improves both metrics, shaping our final model, **<span class="smallcaps">Tiny Aya L2-Thinker</span>**. Means are averaged across MGSM, PolyMath, MIST-OEG, Marco-Bench-MIF, and GlobalPIQA.

# 6 Related Work

The language gap in multilingual reasoning has been approached from three different angles: leaving the reasoning trace in English (in whole or in part) while improving how non-English inputs are handled, steering the thinking language at inference time, and training models to reason natively in the target language.

## 6.1 Improving English reasoning models on multilingual inputs

One family of methods keeps reasoning in English by design and instead improves the model’s ability to process non-English inputs. Yoon et al. \[89\] connect a frozen multilingual encoder to a frozen English-centric reasoner through a small set of trainable parameters, trained without any multilingual supervision; Huang et al. \[27\] merge the reasoner’s internal capability with an external multilingual model via a learned mapping layer, and Ruan et al. \[71\] extend this by fusing all encoder layers rather than only the top one. Uemura et al. \[82\] add a multi-stage curriculum and report gains on low-resource language benchmarks.

A parallel line recomposes experts in parameter space rather than through a learned bridge: Bandarkar et al. \[4\] introduce layer swapping for zero-shot cross-lingual transfer by interleaving the layers of a math expert and a language expert, and Li et al. \[47\] make the interpolation between a reasoning model and a multilingual model steerable at inference. These methods consistently improve accuracy on mathematical reasoning tasks, but they are explicit that the intermediate reasoning remains predominantly English, and we are not aware of any that report the language of the reasoning trace among their metrics. The capability being transferred is therefore reasoning accuracy, not reasoning *in* the user’s language, which is the behavior we study.

A related thread accepts mixed-language reasoning as the target rather than an error mode. Son et al. \[80\] propose Language-Mixed Chain-of-Thought (CoT), in which an English scaffold is retained while entities and key terms stay in the target language, and show that this outperforms both English-only and target-only traces for Korean; Lin & Jurgens \[50\] curate a code-switched reasoning corpus and train models to code-switch deliberately in a data-efficient way. These works share our premise that the language of the trace is a learned, controllable behavior, but they optimize for a hybrid trace, whereas we target traces that a monolingual user of the prompt language can read end to end.

## 6.2 Controlling reasoning language at inference

The distinction between reasoning in the input language and reasoning in English dates back to user-language-CoT versus English-CoT prompting \[77\], and to cross-lingual thought prompting, which explicitly instructs the model to restate the problem in English before reasoning \[25\]. More recent work applies the same idea in the opposite direction, prompting reasoning models to think in a given language (“language forcing”) \[88\]. Tam et al. \[81\] show that large reasoning models default to a dominant language and that constraining them to the input language degrades accuracy on reasoning-intensive tasks, while helping on culturally grounded ones. Qi et al. \[67\] formalize this as a trade-off: prompt-based control raises the rate at which models reason in the requested language and makes traces auditable, but costs accuracy, and the effect is strongest for lower-resource languages. Luo et al. \[52\] document the complementary failure, off-target generation, and introduce two prompting baselines that seed the reasoning block in the target language, either with a discourse marker or by restating the question. Wang et al. \[85\] report the resulting picture at scale across 18 languages: general-purpose models keep input–output language consistency above 95%, whereas reasoning models are substantially lower, with the reasoning process the weakest point.

Inference-time control therefore succeeds only where a model can already sustain extended reasoning in the target language, and prompting redistributes probability mass toward that behavior rather than instilling it. The asymmetry reported by Wang et al. \[85\] makes this concrete: models comply with the directive in their final answer far more reliably than in the trace that precedes it, so the limiting factor is not instruction-following but the capacity to hold a chain of reasoning in-language, and this fails in the lower-resource regime we care about. We adopt language forcing applied to an English-only reasoner as our primary baseline.

## 6.3 Teaching L2 reasoning

An earlier generation of work translates English reasoning data—mostly mathematical— and updates the model, or parts of it, on the result. Chen et al. \[10\] build a translated GSM8K training set and show that multilingual training also benefits English; Zhu et al. \[92\] instead train question translation as an auxiliary task before English reasoning fine-tuning; Lai & Nissim \[42\] translate and reformat CoT data across eleven languages and introduce *reasoning consistency*—whether a model reaches the same answer for the same question posed in different languages. We note that this is agreement of *outcomes* under translation, and is orthogonal to the question of which language the trace itself is written in; the two can be high and low respectively, as language forcing makes clear. A recurring theme in this line is catastrophic forgetting, which motivates either updating only the layers responsible for multilinguality \[15\], moving to preference optimization over translated pairs \[75\], or careful distillation \[64\]. More recently, Gurgurov et al. \[23\] scale translate-train to a cross-domain parallel corpus in five languages and report that adapting a model to reason in one language largely preserves performance in others, evidence that the surface reasoning language can be changed without disturbing the underlying language-agnostic representations.

We share the translate-train premise of this line (§2.1), but differ in what is translated, how much of it, and what the translation is for. These works translate short-form mathematical CoT into a handful of languages to *constitute* the training set; we translate long-form reasoning traces, whose length and domain specificity make translation both costlier and more error-prone (§2.1), across 44 languages and three domains, and we treat the result as a deliberately scarce seed—under 5K samples per language—whose purpose is to measure how far L2 reasoning generalizes beyond the languages it covers. This changes what has to be controlled: we filter the English source for properties that survive translation poorly (), pair the translated traces with multilingual non-reasoning data in a dual-mode mixture rather than fine-tuning on translations alone, and, because catastrophic forgetting is answered here by mixture composition rather than by restricting the update or the objective, we test that choice directly against the alternatives this literature adopted (§5.4). Where these works report reasoning consistency, we report the language of the trace itself.

More recent work optimizes the reasoning language directly during post-training, with the main focus on RL with verifiable rewards. Zhang et al. \[91\] reward strict language consistency over both thought and answer via reinforcement learning (RL), together with an alignment reward scoring non-English traces against the model’s own English trace. Similarly, Hwang et al. \[28\] pair multilingual alignment with a consistency reward, and argue for benchmark scoring that should include the reasoning trace. Ki et al. \[37\] question that mechanism from the evaluation side, decomposing multilingual traces into measurable features and finding that the association between a given feature and accuracy varies substantially across languages and can even reverse, so that similarity to an English reference trace is a competitive but not universally correct target. We correspondingly supervise reasoning directly in the target language instead of scoring it against an English counterpart. Lee et al. \[45\] take the narrower route of language-targeted RL for a single language (Korean), while at the other end of the spectrum one can remove the constraint on reasoning language altogether \[18\]. Park et al. \[63\] show that under verifiable-reward RL the CoT collapses toward English as accuracy rises, that the collapse is severe for lower-resource languages and largely irreversible, and that a language-consistency reward mitigates the drift only at a measurable accuracy cost.

Huang et al. \[26\] report that enforcing language consistency hurts crosslingual generalization, and Barua et al. \[5\] train separate models per dataset and language and do not examine mixing. Both establish their result in the per-language specialist regime; Yang et al. \[86\] point the other way, establishing a parallel scaling law under which jointly training multiple reasoning languages at once has a diminishing but beneficial effect on crosslingual generalization. Since the regime, not the objective, is what separates these results, we vary language coverage directly—one language, one region, all languages—holding everything else fixed, and find joint training transfers better than per-region specialists (§5.1), extending Yang et al.’s observation from RL to SFT.

A third perspective argues that the multilingual reasoning gap is not really about the reasoning language at all. Kang et al. \[33\] attribute it to a failure to comprehend the source language, and show that translating only the inputs a model is likely to misunderstand recovers most of the benefit of translating everything; Ko et al. \[38\] reach a similar conclusion for Korean mathematics, using English as an anchor for solving before translating back. Together these motivate why L2 reasoning is not free, and why we need to track and optimize task accuracy alongside L2 reasoning rate throughout.

Finally, a line of work changes the reasoning language by recomposing separately trained models in parameter space, rather than by training one model on mixed data. Lasbordes et al. \[43\] extend the layer-swapping idea of §6.1 to long-CoT reasoning models, transferring a contiguous block of an English reasoning specialist into a native specialist trained from the same base. Following this line of work, we merge our own per-language specialists and find that averaging cancels each specialist’s language conditioning, collapsing the trace back to English at otherwise competitive accuracy (§5.4).

## 6.4 Existing reasoning data

The English bias becomes concrete in the language composition of the datasets that drive open reasoning models. The most widely adopted corpora contain reasoning traces exclusively in English: OpenThoughts3 \[21\] and the first release of NVIDIA’s Nemotron post-training data \[58, 6\] are English-only. Tellingly, where multilingual data has been introduced, localization typically stops short of the reasoning trace itself: the v2 Nemotron release translates prompts and responses into five languages (Spanish, French, German, Italian, and Japanese) yet leaves the chain-of-thought, the very component that determines whether a user can follow the model’s reasoning, in English \[59\]. The same asymmetry holds for frontier models: DeepSeek-R1 is optimized for Chinese and English and may revert to English reasoning for queries in other languages \[22\], whereas Qwen3 does not release its post-training data, leaving the language composition of its reasoning traces undisclosed altogether \[69\]. Only a handful of resources supervise reasoning directly in the target language: the M-Thinker SFT set spans five languages \[91\], and Lightblue’s multilingual R1 corpus provides traces in roughly thirty \[48\], whose resulting models we adopt as a baseline. Non-English reasoning traces thus remain scarce, and even the efforts that localize the surrounding data most often leave the reasoning itself in English. We reduce this gap by releasing our multilingual reasoning data covering 44 languages besides English and three domains.

# 7 Conclusion

Reasoning is becoming a central capability of language models, yet the development of reasoning systems has remained overwhelmingly English-centric. In this work, we ask how we can optimize multilingual reasoning with minimal in-language reasoning supervision. Although dual-mode training is not the default mode in many existing large reasoning models, we show that pairing a small fraction of non-reasoning data with a large enough English reasoning dataset is a crucial pillar for achieving multilingual reasoning despite the scarcity of multilingual reasoning data.

Taken together, these findings point to a different way of thinking about multilingual reasoning. **Reasoning capability** and **reasoning language** are related but separable: a model can acquire the capability to solve complex problems from large-scale reasoning supervision while learning the language in which that reasoning is expressed through multilingual supervision. This distinction suggests that multilingual reasoning need not be built language by language. Instead, reasoning language can be treated as a transferable behavioral property that can be learned from a relatively small amount of multilingual reasoning data, reinforced through broader multilingual instruction, and generalized to languages without direct reasoning supervision. This provides a more scalable path toward reasoning systems that are not only capable across languages, but also able to *reason in the language of the people who use them*.

# 8 Limitations

**Dependence on translated reasoning traces.** Our multilingual reasoning supervision is created by translating English reasoning traces rather than creating target-language original reasoning from multilingual teachers or human annotators. While we filter for translation quality, this pipeline inevitably anchors reasoning style, cultural framing, and problem decomposition to English templates. For low-resource languages translation quality degrades and may not reflect how speakers naturally approach multi-step deduction.

**Evaluation through automatic proxies.** We measure L2 reasoning rate and open-ended generation quality automatically and do not conduct human evaluations of reasoning trace quality, fluency, or cultural appropriateness. Consequently, our metrics capture linguistic compliance rather than the depth, coherence, or usefulness of the reasoning itself.

**Prompt sensitivity.** Our reported L2 reasoning rates rely on prepending an explicit instruction to the user prompt (*“Think in the same language as the prompt”*) that the model sees in training, and without this trigger the model may revert to English. This sensitivity implies that deployment contexts with constrained system prompting, ambiguous language signals, or mixed-language inputs may see degraded performance.

# Acknowledgements

We thank David Stap for his thoughtful feedback on the paper, and Maximilian Mozes, Ammar Khairi, Kelly Marchisio, and Nikita Moghe for early discussions that informed this work. We are also grateful to Sara Rajaee and Saurabh Dash for their technical assistance; and to David Cairuz, Sammie Bae, Diana Abagyan, Björn Bebensee, Sylvie Shi and Pierre Beaulieu for their support on the long context extension procedure.

## References

[1] Diana Abagyan, Alejandro R. Salamanca, Andres Felipe Cruz-Salinas, Kris Cao, Hangyu Lin, Acyr Locatelli, Marzieh Fadaee, Ahmet Üstün, and Sara Hooker. One tokenizer to rule them all: Emergent language plasticity via multilingual tokenizers. In Maria Liakata, Viviane P. Moreira, Jiajun Zhang, and David Jurgens (eds.), *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 3118–3136, San Diego, California, United States, July 2026. Association for Computational Linguistics. ISBN 979-8-89176-390-6. . URL <https://aclanthology.org/2026.acl-long.141/>.

[2] Orevaoghene Ahia, Sachin Kumar, Hila Gonen, Jungo Kasai, David Mortensen, Noah Smith, and Yulia Tsvetkov. Do all languages cost the same? tokenization in the era of commercial language models. In Houda Bouamor, Juan Pino, and Kalika Bali (eds.), *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, pp. 9904–9923, Singapore, December 2023. Association for Computational Linguistics. . URL <https://aclanthology.org/2023.emnlp-main.614/>.

[3] Elie Bakouch, Loubna Ben Allal, Anton Lozhkov, Nouamane Tazi, Lewis Tunstall, Carlos Miguel Patiño, Edward Beeching, Aymeric Roucher, Aksel Joonas Reedi, Quentin Gallouédec, Kashif Rasul, Nathan Habib, Clémentine Fourrier, Hynek Kydlicek, Guilherme Penedo, Hugo Larcher, Mathieu Morlon, Vaibhav Srivastav, Joshua Lochner, Xuan-Son Nguyen, Colin Raffel, Leandro von Werra, and Thomas Wolf. . <https://huggingface.co/blog/smollm3>, 2025.

[4] Lucas Bandarkar, Benjamin Muller, Pritish Yuvraj, Rui Hou, Nayan Singhal, Hongjiang Lv, and Bing Liu. Layer swapping for zero-shot cross-lingual transfer in large language models. In *The Thirteenth International Conference on Learning Representations*, 2025. URL <https://openreview.net/forum?id=vQhn4wrQ6j>.

[5] Josh Barua, Seun Eisape, Kayo Yin, and Alane Suhr. Long chain-of-thought reasoning across languages. In *The Fourteenth International Conference on Learning Representations*, 2026. URL <https://openreview.net/forum?id=2kKXbsRhYI>.

[6] Akhiad Bercovich, Itay Levy, Izik Golan, Mohammad Dabbah, Ran El-Yaniv, Omri Puny, Ido Galil, Zach Moshe, Tomer Ronen, Najeeb Nabwani, Ido Shahaf, Oren Tropp, Ehud Karpas, Ran Zilberstein, Jiaqi Zeng, Soumye Singhal, Alexander Bukharin, Yian Zhang, Tugrul Konuk, Gerald Shen, Ameya Sunil Mahabaleshwarkar, Bilal Kartal, Yoshi Suhara, Olivier Delalleau, Zijia Chen, Zhilin Wang, David Mosallanezhad, Adi Renduchintala, Haifeng Qian, Dima Rekesh, Fei Jia, Somshubra Majumdar, Vahid Noroozi, Wasi Uddin Ahmad, Sean Narenthiran, Aleksander Ficek, Mehrzad Samadi, Jocelyn Huang, Siddhartha Jain, Igor Gitman, Ivan Moshkov, Wei Du, Shubham Toshniwal, George Armstrong, Branislav Kisacanin, Matvei Novikov, Daria Gitman, Evelina Bakhturina, Jane Polak Scowcroft, John Kamalu, Dan Su, Kezhi Kong, Markus Kliegl, Rabeeh Karimi, Ying Lin, Sanjeev Satheesh, Jupinder Parmar, Pritam Gundecha, Brandon Norick, Joseph Jennings, Shrimai Prabhumoye, Syeda Nahida Akter, Mostofa Patwary, Abhinav Khattar, Deepak Narayanan, Roger Waleffe, Jimmy Zhang, Bor-Yiing Su, Guyue Huang, Terry Kong, Parth Chadha, Sahil Jain, Christine Harvey, Elad Segal, Jining Huang, Sergey Kashirsky, Robert McQueen, Izzy Putterman, George Lam, Arun Venkatesan, Sherry Wu, Vinh Nguyen, Manoj Kilaru, Andrew Wang, Anna Warno, Abhilash Somasamudramath, Sandip Bhaskar, Maka Dong, Nave Assaf, Shahar Mor, Omer Ullman Argov, Scot Junkin, Oleksandr Romanenko, Pedro Larroy, Monika Katariya, Marco Rovinelli, Viji Balas, Nicholas Edelman, Anahita Bhiwandiwalla, Muthu Subramaniam, Smita Ithape, Karthik Ramamoorthy, Yuting Wu, Suguna Varshini Velury, Omri Almog, Joyjit Daw, Denys Fridman, Erick Galinkin, Michael Evans, Katherine Luna, Leon Derczynski, Nikki Pope, Eileen Long, Seth Schneider, Guillermo Siman, Tomasz Grzegorzek, Pablo Ribalta, Monika Katariya, Joey Conway, Trisha Saar, Ann Guan, Krzysztof Pawelec, Shyamala Prayaga, Oleksii Kuchaiev, Boris Ginsburg, Oluwatobi Olabiyi, Kari Briski, Jonathan Cohen, Bryan Catanzaro, Jonah Alben, Yonatan Geifman, Eric Chung, and Chris Alexiuk. Llama-nemotron: Efficient reasoning models, 2025. URL <https://arxiv.org/abs/2505.00949>.

[7] Nicolas Boizard, Hippolyte Gisserot-Boukhlef, Kevin El Haddad, Céline Hudelot, and Pierre Colombo. Scale or reason? a compute-equivalent analysis of reasoning distillation, 2026. URL <https://arxiv.org/abs/2509.22193>.

[8] Rich Caruana. Multitask learning. *Machine learning*, 28 (1): 41–75, 1997.

[9] Tyler A. Chang, Catherine Arnett, Abdelrahman Sadallah, Abdelrahman Eldesokey, Abeer Kashar, Abolade Daud, Abosede Grace Olanihun, Adamu Labaran Mohammed, Adeyemi Praise, Adhikarimayum Meerajita Sharma, Aditi Gupta, Adril Putra Merin, Adwoa Bremang, Afitab Iyigun, Afonso Simplício, Ahmed Essouaied, Aicha Chorana, Akhil Eppa, Akintunde Oladipo, Akriti Kuri, Akshay Ramesh, Aleksei Dorkin, Alfred Malengo Kondoro, Alham Fikri Aji, Ali Eren Çetintaş, Allan Hanbury, Alou Dembele, Alp Niksarli, Álvaro Arroyo, Amin Bajand, Amol Khanna, Ana Chkhaidze, Ana Carolina Condez, Anamaria-Roberta Hartl, Andiswa Mkhonto, Andrew Hoblitzell, Andrew Tran, Angelos Poulis, Anirban Majumder, Anjali Chaudhary, Anna Vacalopoulou, Annette Kuuipolani Kanahele Wong, Annika Simonsen, Anton Kovalev, Anupam Nayak, Ashvanth S, Ayodeji Lana, Ayu Purwarianti, Bashar Alhafni, Benedict Busole, Bernard Ghanem, Bharti Nathani, Biljana Stojanovska Đurić, Blessing Ogundipe, Bolaotan Agbonile, Bragi Bergsson, Bruce Torres Fischer, Burak Tutar, Burcu Çınar, Cade Kane, Can Udomcharoenchaikit, Chadi Helwe, Chaithra Reddy Nerella, Chen Cecilia Liu, Chiamaka Nwokolo, Christopher Homan, Clément Sampebgo, Cristina España-Bonet, Cynthia Amol, Daeyoep Lee, Dan Saattrup Smart, Dana Arad, Daniil Dzenhaliou, Dasol Choi, David Liu, David Semedo, David Anugraha, Deborah Popoola, Deividas Mataciunas, Delphine Nyaboke, Dennis Owusu, Dhyuthy Krishna Kumar, Diogo Tavares, Diogo Glória-Silva, Divyanshu Goyal, DongGeon Lee, E. Kelly Buchanan, Ebele Nwamaka Anajemba, Egonu Ngozi Grace, Elena Mickel, Elias Herranen, Eliza Acharya, Eman Nisar, Emile Anand, Emmanuel Habumuremyi, Emuobonuvie Maria Ajiboye, Eryawan Presma Yulianrifat, Esther Adenuga, Ewa Rudnicka, Faith Itiola, Faran Taimoor Butt, Fareeha Fayyaz Sheikh, Fathima Thekkekara, Fatima Haouari, Faustin Nsengiyumva, Fenal Ashokbhai Ilasariya, Filbert Aurelian Tjiaranata, Firas Laakom, Francesca Grasso, Francesco Periti, Francesco Orabona, Gbenga Kayode Solomon, Genta Indra Winata, Gia Nghia Ngo, Gloria Udhedhe-oze, Gonçalo Vinagre, Gopi Naga Sai Ram Challagolla, Gorka Urbizu-Garmendia, Gouthami Vadithya, Guijin Son, Gulnaz Abdykadyrova, Gyan Swaroop Mohapatra, Hafeez Ullah, Hafsteinn Einarsson, Hai Hu, Hamidreza Saffari, Hamza Zaidi, Haopeng Zhang, Harethah Abu Shairah, Harry Vuong, Hele-Andra Kuulmets, Hitesh Laxmichand Patel, Houda Bouamor, Hwanjo Yu, Iben Nyholm Debess, İbrahim Ethem Deveci, Ikhlasul Akmal Hanif, Ikhyun Cho, Inês Vieira, Inês Calvo, Isaac Manzi, Ismael Illa Salifou, Ismail Daud, Ismail Yusuf, Itay Itzhak, Ivan Zhelyazkov, Ivan Belashkin, Ivan Spada, Jacob Brinton, Jafar Isbarov, Jaka Čibej, Jan Kocoń, Jan Cuhel, Jauza Krito, Jebish Purbey, Jennifer Za, Jennifer Mickel, Jenny Kunz, Jessica Ratovondranto, Jeyarajalingam Varsha, Jihae Jeong, Jimena Tena Dávalos, Jinu Lee, João Magalhães, John Seon Keun Yi, Jongin Kim, Joseph Chataignon, Joseph Marvin Imperial, Jubeerathan Thevakumar, Judith Land, Julia Alekseenko, Junchen Jiang, Jungwhan Kim, Kairit Sirts, Kamesh R, Kamesh V, Kanda Tshinu, Kätriin Kukk, Kaustubh Ponkshe, Kavsar Huseynova, Ke He, Kenneth Enevoldsen, Kent Joshua Alvarez, Kerem Zaman, Khalil Mrini, Kian Kyars, Komal Gour, Krishnakumar Lainitha, Krister Kruusmaa, Kunal Mukherjee, Kusum Chouhan, Laura Castro, Laura M. Porrino-Moscoso, Lenny Sivi Za Nzambi, Leshem Choshen, Levent Sencan, Lilja Øvrelid, Lisa Alazraki, Loretta Oma Jones, Lovina Ehimen-Ugbede, Luheerathan Thevakumar, Luxshan Thavarasa, Mahnoor Malik, Mamadou K. Keita, Mansi Jangid, Marco De Santis, Marcos Garcia, Marek Šuppa, Mariam D’Ciofalo, Marii Ojastu, Marium Attaullah, Maryam Sikander, Mausami Narayan, Maximos Skandalis, Mehak Mehak, Mehmet İlteriş Bozkurt, Melaku Bayu, Menan Velayuthan, Mhasilenuo Vizo, Michael Leventhal, Michał Marcińczuk, Mina Almasi, Mirna Potočnjak, Mithil Bangera, Mohammadamin Shafiei, Mohiba Ansari, Mridul Sharma, Mrityunjaya Indoria, Mughees Ur Rehman, Muhammad Ravi Shulthan Habibi, Murat Kolić, Murat Barkın Kınay, Nada Galant, Naina Singh Rathore, Naphat Permpredanun, Narada Maugin, Nathalie Norman, Nicholas Kluge Corrêa, Nikola Ljubešić, Nirmal Thomas, Nisansa de Silva, Nisheeth Joshi, Nitish Ponkshe, Nizar Habash, Nneoma Udeze, Noel Thomas, Noémi Ligeti-Nagy, Nouhoum Coulibaly, Odunayo Ogundepo, Odunayo Kareemat Buliaminu, Oghojafor Godswill Fejiro, Okechukwu God’spraise, Olanrewaju Samuel, Olaoye Deborah Oluwaseun, Olasoji Akindejoye, Olga Snissarenko, Onyinye Anulika Chiemezie, Orkun Kınay, Osman Tursun, Oyelade Oluwafemi Joshua, Oyesanmi Fiyinfoluwa, Pablo Rodríguez, Pablo Gamallo, Palak Arora, Pedro Valente, Peter Rupnik, Philip Oghenesuowho Ekiugbo, Prakhar Agarwal, Pramit Sahoo, Prokopis Prokopidis, Pua Niau-Puhipau, Quadri Yahya, Rachele Mignone, Raghav Singhal, Rahul Raja, Ram Mohan Rao Kadiyala, Raphael Merx, Rasmus Larsen, Ratnavel Rajalakshmi, Rishav Ghosh, Romina Oji, Ron Kekeha Solis, Rui Guerra, Rushikesh Zawar, Sa’ad Nasir Bashir, Saeed Alzaabi, Sahil Sandeep, Sai Pavan Batchu, Sai Sandeep Kantareddy, Saleha Muzammil, Salsabila Zahirah Pranida, Sam Buchanan, Samuel Rutunda, Sander Land, Sarah Sulollari, Sardar Ali, Saroj Sapkota, Sarveswaran Kengatharaiyer, Saulius Tautvaisas, Sayambhu Sen, Sayantani Banerjee, Sebastien Diarra, Segun Afolayan, Senthilnathan M, Sewoong Lee, Shaan Shah, Shankar Venkitachalam, Sharifa Djurabaeva, Sharon Ibejih, Shivanya Shomir Dutta, Siddhant Gupta, Silvia Paniagua Suárez, Sina Ahmadi, Sivasuthan Sukumar, Siyuan Song, Snegha A, Sokratis Sofianopoulos, Sona Elza Simon, Sonja Benčina, Sophie Gvasalia, Sphurti More, Spyros Dragazis, Stefan Milosavljević, Stephan P. Kaufhold, Suba S, Sultan Alrashed, Surangika Ranathunga, Taiga Someya, Taja Kuzman Pungeršek, Tal Haklay, Tasi’u Jibril, Tatsuya Aoyama, Tea Abashidze, Terenz Jomar Dela Cruz, Terra Blevins, Themistoklis Nikas, Theresa Idoko, Thu Mai Do, Tilek Chubakov, Tina Munda, Tobiloba Owoeye, Tommaso Gargiani, Uma Rathore, Uni Johannesen, Uwuma Ugwu, Vallerie Alexandra Putra, Vanya Bannihatti Kumar, Varvara Arzt, Vasily Konovalov, Vasudevan Nedumpozhimana, Viktoria Ondrejova, Viktoryia Horbik, Vishnu Vardhan Reddy Kummitha, Vuk Dinić, Walelign Sewunetie, Winston Wu, Xiaojing Zhao, Yacouba Diarra, Yaniv Nikankin, Yash Mathur, Yash Bagla, Yeshil Bangera, Yixi Chen, Yiyuan Li, Yolanda Xavier, Yonatan Belinkov, Zaid Alyafeai, Zhargal Batozargalova, Zhengyang Shan, Zhi Rui Tam, Zilu Tang, Zuzana Nadova, Baber Abbasi, Stella Biderman, David Stap, Duygu Ataman, Fabian Schmidt, Hila Gonen, Jiayi Wang, and David Ifeoluwa Adelani. Global piqa: Evaluating commonsense reasoning across 100+ languages and cultures, 2026. URL <https://arxiv.org/abs/2510.24081>.

[10] Nuo Chen, Zinan Zheng, Ning Wu, Ming Gong, Dongmei Zhang, and Jia Li. Breaking language barriers in multilingual mathematical reasoning: Insights and observations. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), *Findings of the Association for Computational Linguistics: EMNLP 2024*, pp. 7001–7016, Miami, Florida, USA, November 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.findings-emnlp.411/>.

[11] Yanda Chen, Joe Benton, Ansh Radhakrishnan, Jonathan Uesato, Carson Denison, John Schulman, Arushi Somani, Peter Hase, Misha Wagner, Fabien Roger, Vlad Mikulik, Samuel R. Bowman, Jan Leike, Jared Kaplan, and Ethan Perez. Reasoning models don’t always say what they think, 2025. URL <https://arxiv.org/abs/2505.05410>.

[12] Alexis Conneau, Kartikay Khandelwal, Naman Goyal, Vishrav Chaudhary, Guillaume Wenzek, Francisco Guzmán, Edouard Grave, Myle Ott, Luke Zettlemoyer, and Veselin Stoyanov. Unsupervised cross-lingual representation learning at scale. In Dan Jurafsky, Joyce Chai, Natalie Schluter, and Joel Tetreault (eds.), *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pp. 8440–8451, Online, July 2020. Association for Computational Linguistics. . URL <https://aclanthology.org/2020.acl-main.747/>.

[13] DeepSeek-AI, Anyi Xu, Bangcai Lin, Bing Xue, Bingxuan Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, Chen Dong, Chenchen Ling, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chengyu Hou, Chenhao Xu, Chenze Shao, Chong Ruan, Conner Sun, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Donghao Li, Dongjie Ji, Erhang Li, Fang Wei, Fangyun Lin, Fangzhou Yuan, Feiyu Xia, Fucong Dai, Guangbo Hao, Guanting Chen, Guoai Cao, Guolai Meng, Guowei Li, Han Yu, Han Zhang, Hanwei Xu, Hao Li, Haofen Liang, Haoling Zhang, Haoming Luo, Haoran Wei, Haotian Yuan, Haowei Zhang, Haowen Luo, Haoyu Chen, Haozhe Ji, Hengqing Zhang, Honghui Ding, Hongxuan Tang, Huanqi Cao, Huazuo Gao, Hui Qu, Hui Zeng, J Yang, JQ Zhu, Jia Luo, Jia Song, Jia Yu, Jialiang Huang, Jialu Cai, Jian Liang, Jiangting Zhou, Jiasheng Ye, Jiashi Li, Jiaxin Xu, Jiewen Hu, Jieyu Yang, Jin Chen, Jin Yan, Jingchang Chen, Jingli Zhou, Jingting Xiang, Jingyang Yuan, Jingyuan Cheng, Jingzi Zhou, Jinhua Zhu, Jiping Yu, Joseph Sun, Jun Ran, Junguang Jiang, Junjie Qiu, Junlong Li, Junmin Zheng, Junxiao Song, Kai Dong, Kaige Gao, Kang Guan, Kexing Zhou, Kezhao Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Wang, Leyi Xia, Li Zhang, Liang Zhao, Lihua Guo, Lingxiao Luo, Linwang Ma, Linyan Zhu, Litong Wang, Liyu Cai, Liyue Zhang, Longhao Chen, MS Di, MY Xu, Max Mei, Miaojun Wang, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingming Li, Mingxu Zhou, Minmin Han, Ning Wang, Panpan Huang, Panpan Wang, Peixin Cong, Peiyi Wang, Peng Zhang, Qiancheng Wang, Qihao Zhu, Qingyang Li, Qinyu Chen, Qiushi Du, Qiwei Jiang, Rui Tian, Ruifan Xu, Ruijie Lu, Ruiling Xu, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runqian Chen, Runqiu Yin, Runxin Xu, Ruomeng Shen, Ruoyu Zhang, Ruyi Chen, SH Liu, Shanghao Lu, Shangmian Sun, Shangyan Zhou, Shanhuang Chen, Shaofei Cai, Shaoheng Nie, Shaoqing Wu, Shaoyuan Chen, Shengding Hu, Shengyu Liu, Shiqiang Hu, Shirong Ma, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, Shuying Yu, Songyang Zhou, Tao Ni, Tao Yun, Tian Jin, Tian Pei, Tian Ye, Tianle Lin, Tianran Ji, Tianyi Cui, Tianyuan Yue, Tingting Yu, Tun Wang, W Zhang, WL Xiao, Wangding Zeng, Wei An, Weilin Zhao, Wen Liu, Wenfeng Liang, Wenjie Pang, Wenjing Luo, Wenjing Yao, Wenjun Gao, Wenkai Yang, Wenlve Huang, Wenqing Hou, Wentao Zhang, Wenting Ma, Xi Gao, Xiang He, Xiangwen Wang, Xianzu Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaokang Zhang, Xiaotao Nie, Xiaowen Sun, Xiaoxiang Wang, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingchen Liu, Xingkai Yu, Xingyou Li, Xinyu Yang, Xinyu Zhang, Xu Chen, Xuanyu Wang, Xuecheng Su, Xueyin Chen, Xuheng Lin, Xuwei Fu, YC Yan, YQ Wang, YW Ma, Yanfeng Luo, Yang Zhang, Yanhong Xu, Yanru Ma, Yanwen Huang, Yao Li, Yao Li, Yao Xu, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Qian, Yi Shao, Yi Yu, Yichao Zhang, Yifan Ding, Yifan Shi, Yijia Wu, Yiliang Xiong, Yiling Ma, Ying He, Ying Tang, Ying Zhou, Yingjia Luo, Yinmin Zhong, Yishi Piao, Yisong Wang, Yixiang Zhang, Yixiao Chen, Yixuan Tan, Yixuan Wei, Yiyang Ma, Yiyuan Liu, Yonglun Yang, Yongqiang Guo, Yongtong Wu, Yu Wu, YuKun Li, Yuan Cheng, Yuan Ou, Yuanfan Xu, Yuanhao Li, Yuduan Wang, Yuehan Yang, Yuer Xu, Yuhan Wu, Yuhao Meng, Yuheng Zou, Yukun Zha, Yunfan Xiong, Yupeng Chen, Yuping Lin, Yuqian Cao, Yuqian Wang, Yushun Zhang, Yuting Yan, Yutong Lin, Yuxian Gu, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuxuan Zhou, Yuyang Zhou, Yuzhen Huang, ZF Wu, Zehao Wang, Zehua Zhao, Zehui Ren, Zekai Zhang, Zhangli Sha, Zhe Fu, Zhe Ju, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zheren Gao, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhixian Huang, Zhixuan Chen, Zhiyu Wu, Zhizhou Ren, Zhongyu Wu, Zhuoshu Li, Zhuping Zhang, Zian Xu, Zihao Wang, Zihua Qu, Zihui Gu, Zijia Zhu, Zilin Li, Zipeng Zhang, Ziwei Xie, Ziyi Gao, Ziyi Wan, Zizheng Pan, and Zongqing Yao. Deepseek-v4: Towards highly efficient million-token context intelligence, 2026. URL <https://arxiv.org/abs/2606.19348>.

[14] Alaa Elsetohy, Sama Hadhoud, Haryo Akbarianto Wibowo, Chenxi Whitehouse, Genta Indra Winata, Fajri Koto, and Alham Fikri Aji. Macaron: Controlled, human-written benchmark for multilingual and multicultural reasoning via template-filling. In Maria Liakata, Viviane P. Moreira, Jiajun Zhang, and David Jurgens (eds.), *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 47885–47906, San Diego, California, United States, July 2026. Association for Computational Linguistics. ISBN 979-8-89176-390-6. . URL <https://aclanthology.org/2026.acl-long.2211/>.

[15] Yuchun Fan, Yongyu Mu, YiLin Wang, Lei Huang, Junhao Ruan, Bei Li, Tong Xiao, Shujian Huang, Xiaocheng Feng, and Jingbo Zhu. : Towards efficient multilingual reasoning via selective language alignment. In Owen Rambow, Leo Wanner, Marianna Apidianaki, Hend Al-Khalifa, Barbara Di Eugenio, and Steven Schockaert (eds.), *Proceedings of the 31st International Conference on Computational Linguistics*, pp. 9499–9515, Abu Dhabi, UAE, January 2025. Association for Computational Linguistics. URL <https://aclanthology.org/2025.coling-main.637/>.

[16] Pietro Ferrazzi, Aitor Soroa, and Rodrigo Agerri. Multilingual medical reasoning for question answering with large language models, 2026. URL <https://arxiv.org/abs/2512.05658>.

[17] Yao Fu, Rameswar Panda, Xinyao Niu, Xiang Yue, Hannaneh Hajishirzi, Yoon Kim, and Hao Peng. Data engineering for scaling language models to 128k context. In *Proceedings of the 41st International Conference on Machine Learning*, ICML’24. JMLR.org, 2024.

[18] Changjiang Gao, Zixian Huang, Kaichen Yang, Jiajun Chen, Jixing Li, and Shujian Huang. Explang: Improved exploration and exploitation in llm reasoning with on-policy thinking language selection, 2026. URL <https://arxiv.org/abs/2602.21887>.

[19] Gemma Team, Aishwarya Kamath, Johan Ferret, Shreya Pathak, Nino Vieillard, Ramona Merhej, Sarah Perrin, Tatiana Matejovicova, Alexandre Ramé, Morgane Rivière, Louis Rouillard, Thomas Mesnard, Geoffrey Cideron, Jean bastien Grill, Sabela Ramos, Edouard Yvinec, Michelle Casbon, Etienne Pot, Ivo Penchev, Gaël Liu, Francesco Visin, Kathleen Kenealy, Lucas Beyer, Xiaohai Zhai, Anton Tsitsulin, Robert Busa-Fekete, Alex Feng, Noveen Sachdeva, Benjamin Coleman, Yi Gao, Basil Mustafa, Iain Barr, Emilio Parisotto, David Tian, Matan Eyal, Colin Cherry, Jan-Thorsten Peter, Danila Sinopalnikov, Surya Bhupatiraju, Rishabh Agarwal, Mehran Kazemi, Dan Malkin, Ravin Kumar, David Vilar, Idan Brusilovsky, Jiaming Luo, Andreas Steiner, Abe Friesen, Abhanshu Sharma, Abheesht Sharma, Adi Mayrav Gilady, Adrian Goedeckemeyer, Alaa Saade, Alex Feng, Alexander Kolesnikov, Alexei Bendebury, Alvin Abdagic, Amit Vadi, András György, André Susano Pinto, Anil Das, Ankur Bapna, Antoine Miech, Antoine Yang, Antonia Paterson, Ashish Shenoy, Ayan Chakrabarti, Bilal Piot, Bo Wu, Bobak Shahriari, Bryce Petrini, Charlie Chen, Charline Le Lan, Christopher A. Choquette-Choo, CJ Carey, Cormac Brick, Daniel Deutsch, Danielle Eisenbud, Dee Cattle, Derek Cheng, Dimitris Paparas, Divyashree Shivakumar Sreepathihalli, Doug Reid, Dustin Tran, Dustin Zelle, Eric Noland, Erwin Huizenga, Eugene Kharitonov, Frederick Liu, Gagik Amirkhanyan, Glenn Cameron, Hadi Hashemi, Hanna Klimczak-Plucińska, Harman Singh, Harsh Mehta, Harshal Tushar Lehri, Hussein Hazimeh, Ian Ballantyne, Idan Szpektor, Ivan Nardini, Jean Pouget-Abadie, Jetha Chan, Joe Stanton, John Wieting, Jonathan Lai, Jordi Orbay, Joseph Fernandez, Josh Newlan, Ju yeong Ji, Jyotinder Singh, Kat Black, Kathy Yu, Kevin Hui, Kiran Vodrahalli, Klaus Greff, Linhai Qiu, Marcella Valentine, Marina Coelho, Marvin Ritter, Matt Hoffman, Matthew Watson, Mayank Chaturvedi, Michael Moynihan, Min Ma, Nabila Babar, Natasha Noy, Nathan Byrd, Nick Roy, Nikola Momchev, Nilay Chauhan, Noveen Sachdeva, Oskar Bunyan, Pankil Botarda, Paul Caron, Paul Kishan Rubenstein, Phil Culliton, Philipp Schmid, Pier Giuseppe Sessa, Pingmei Xu, Piotr Stanczyk, Pouya Tafti, Rakesh Shivanna, Renjie Wu, Renke Pan, Reza Rokni, Rob Willoughby, Rohith Vallu, Ryan Mullins, Sammy Jerome, Sara Smoot, Sertan Girgin, Shariq Iqbal, Shashir Reddy, Shruti Sheth, Siim Põder, Sijal Bhatnagar, Sindhu Raghuram Panyam, Sivan Eiger, Susan Zhang, Tianqi Liu, Trevor Yacovone, Tyler Liechty, Uday Kalra, Utku Evci, Vedant Misra, Vincent Roseberry, Vlad Feinberg, Vlad Kolesnikov, Woohyun Han, Woosuk Kwon, Xi Chen, Yinlam Chow, Yuvein Zhu, Zichuan Wei, Zoltan Egyed, Victor Cotruta, Minh Giang, Phoebe Kirk, Anand Rao, Kat Black, Nabila Babar, Jessica Lo, Erica Moreira, Luiz Gustavo Martins, Omar Sanseviero, Lucas Gonzalez, Zach Gleicher, Tris Warkentin, Vahab Mirrokni, Evan Senter, Eli Collins, Joelle Barral, Zoubin Ghahramani, Raia Hadsell, Yossi Matias, D. Sculley, Slav Petrov, Noah Fiedel, Noam Shazeer, Oriol Vinyals, Jeff Dean, Demis Hassabis, Koray Kavukcuoglu, Clement Farabet, Elena Buchatskaya, Jean-Baptiste Alayrac, Rohan Anil, Dmitry, Lepikhin, Sebastian Borgeaud, Olivier Bachem, Armand Joulin, Alek Andreev, Cassidy Hardin, Robert Dadashi, and Léonard Hussenot. Gemma 3 technical report. *arXiv preprint arXiv:2503.19786*, 2025.

[20] Akash Ghosh, Debayan Datta, Sriparna Saha, and Chirag Agarwal. A survey of multilingual reasoning in language models. In Christos Christodoulopoulos, Tanmoy Chakraborty, Carolyn Rose, and Violet Peng (eds.), *Findings of the Association for Computational Linguistics: EMNLP 2025*, pp. 8920–8936, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-335-7. . URL <https://aclanthology.org/2025.findings-emnlp.474/>.

[21] Etash Guha, Ryan Marten, Sedrick Keh, Negin Raoof, Georgios Smyrnis, Hritik Bansal, Marianna Nezhurina, Jean Mercat, Trung Vu, Zayne Sprague, Ashima Suvarna, Benjamin Feuer, Liangyu Chen, Zaid Khan, Eric Frankel, Sachin Grover, Caroline Choi, Niklas Muennighoff, Shiye Su, Wanjia Zhao, John Yang, Shreyas Pimpalgaonkar, Kartik Sharma, Charlie Cheng-Jie Ji, Yichuan Deng, Sarah Pratt, Vivek Ramanujan, Jon Saad-Falcon, Jeffrey Li, Achal Dave, Alon Albalak, Kushal Arora, Blake Wulfe, Chinmay Hegde, Greg Durrett, Sewoong Oh, Mohit Bansal, Saadia Gabriel, Aditya Grover, Kai-Wei Chang, Vaishaal Shankar, Aaron Gokaslan, Mike A. Merrill, Tatsunori Hashimoto, Yejin Choi, Jenia Jitsev, Reinhard Heckel, Maheswaran Sathiamoorthy, Alexandros G. Dimakis, and Ludwig Schmidt. Openthoughts: Data recipes for reasoning models, 2025. URL <https://arxiv.org/abs/2506.04178>.

[22] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang, Qihao Zhu, Runxin Xu, Ruoyu Zhang, Shirong Ma, Xiao Bi, Xiaokang Zhang, Xingkai Yu, Yu Wu, Z. F. Wu, Zhibin Gou, Zhihong Shao, Zhuoshu Li, Ziyi Gao, Aixin Liu, Bing Xue, Bingxuan Wang, Bochao Wu, Bei Feng, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chong Ruan, Damai Dai, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Hanwei Xu, Honghui Ding, Huazuo Gao, Hui Qu, Hui Li, Jianzhong Guo, Jiashi Li, Jingchang Chen, Jingyang Yuan, Jinhao Tu, Junjie Qiu, Junlong Li, J. L. Cai, Jiaqi Ni, Jian Liang, Jin Chen, Kai Dong, Kai Hu, Kaichao You, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Liang Zhao, Litong Wang, Liyue Zhang, Lei Xu, Leyi Xia, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingxu Zhou, Meng Li, Miaojun Wang, Mingming Li, Ning Tian, Panpan Huang, Peng Zhang, Qiancheng Wang, Qinyu Chen, Qiushi Du, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, R. J. Chen, R. L. Jin, Ruyi Chen, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shengfeng Ye, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, S. S. Li, Shuang Zhou, Shaoqing Wu, Tao Yun, Tian Pei, Tianyu Sun, T. Wang, Wangding Zeng, Wen Liu, Wenfeng Liang, Wenjun Gao, Wenqin Yu, Wentao Zhang, W. L. Xiao, Wei An, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaotao Nie, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xinyu Yang, Xinyuan Li, Xuecheng Su, Xuheng Lin, X. Q. Li, Xiangyue Jin, Xiaojin Shen, Xiaosha Chen, Xiaowen Sun, Xiaoxiang Wang, Xinnan Song, Xinyi Zhou, Xianzu Wang, Xinxia Shan, Y. K. Li, Y. Q. Wang, Y. X. Wei, Yang Zhang, Yanhong Xu, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Yu, Yichao Zhang, Yifan Shi, Yiliang Xiong, Ying He, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma, Yiyuan Liu, Yongqiang Guo, Yuan Ou, Yuduan Wang, Yue Gong, Yuheng Zou, Yujia He, Yunfan Xiong, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Y. X. Zhu, Yanping Huang, Yaohui Li, Yi Zheng, Yuchen Zhu, Yunxian Ma, Ying Tang, Yukun Zha, Yuting Yan, Z. Z. Ren, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhicheng Ma, Zhigang Yan, Zhiyu Wu, Zihui Gu, Zijia Zhu, Zijun Liu, Zilin Li, Ziwei Xie, Ziyang Song, Zizheng Pan, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, and Zhen Zhang. Deepseek-r1 incentivizes reasoning in llms through reinforcement learning. *Nature*, 645 (8081): 633–638, 2025. . URL <https://doi.org/10.1038/s41586-025-09422-z>.

[23] Daniil Gurgurov, Tom Röhr, Sebastian von Rohrscheidt, Josef van Genabith, Alexander Löser, and Simon Ostermann. Reasonxl: Shifting llm reasoning language without sacrificing performance, 2026. URL <https://arxiv.org/abs/2604.12378>.

[24] Junjie Hu, Sebastian Ruder, Aditya Siddhant, Graham Neubig, Orhan Firat, and Melvin Johnson. : A massively multilingual multi-task benchmark for evaluating cross-lingual generalisation. In Hal Daumé III and Aarti Singh (eds.), *Proceedings of the 37th International Conference on Machine Learning*, volume 119 of *Proceedings of Machine Learning Research*, pp. 4411–4421. PMLR, 13–18 Jul 2020. URL <https://proceedings.mlr.press/v119/hu20b.html>.

[25] Haoyang Huang, Tianyi Tang, Dongdong Zhang, Wayne Xin Zhao, Ting Song, Yan Xia, and Furu Wei. Not all languages are created equal in llms: Improving multilingual capability by cross-lingual-thought prompting, 2023. URL <https://arxiv.org/abs/2305.07004>.

[26] Shulin Huang, Yiran Ding, Junshu Pan, and Yue Zhang. Beyond english-centric training: How reinforcement learning improves cross-lingual reasoning in LLMs. In *The Fourteenth International Conference on Learning Representations*, 2026. URL <https://openreview.net/forum?id=hdrG6SaTcA>.

[27] Zixian Huang, Wenhao Zhu, Gong Cheng, Lei Li, and Fei Yuan. Mindmerger: Efficiently boosting LLM reasoning in non-english languages. In *The Thirty-eighth Annual Conference on Neural Information Processing Systems*, 2024. URL <https://openreview.net/forum?id=Oq32ylAOu2>.

[28] Jaedong Hwang, Kumar Tanmay, Seok-Jin Lee, Ayush Agrawal, Hamid Palangi, Kumar Ayush, Ila Fiete, and Paul Pu Liang. Learn globally, speak locally: Bridging the gaps in multilingual reasoning, 2025. URL <https://arxiv.org/abs/2507.05418>.

[29] Yunjie Ji, Xiaoyu Tian, Sitong Zhao, Haotian Wang, Shuaiting Chen, Yiping Peng, Han Zhao, and Xiangang Li. Am-thinking-v1: Advancing the frontier of reasoning at 32b scale, 2025. URL <https://arxiv.org/abs/2505.08311>.

[30] Pratik Joshi, Sebastin Santy, Amar Budhiraja, Kalika Bali, and Monojit Choudhury. The state and fate of linguistic diversity and inclusion in the nlp world. In *Proceedings of the 58th annual meeting of the association for computational linguistics*, pp. 6282–6293, 2020.

[31] Armand Joulin, Edouard Grave, Piotr Bojanowski, and Tomas Mikolov. Bag of tricks for efficient text classification, 2016. URL <https://arxiv.org/abs/1607.01759>.

[32] Subbarao Kambhampati, Karthik Valmeekam, Siddhant Bhambri, Vardhan Palod, Lucas Paul Saldyt, Kaya Stechly, Soumya Rani Samineni, Durgesh Kalwar, and Upasana Biswas. Position: Stop anthropomorphizing intermediate tokens as reasoning/thinking traces! In *Forty-third International Conference on Machine Learning Position Paper Track*, 2026. URL <https://openreview.net/forum?id=nP7rL36vYj>.

[33] Deokhyung Kang, Seonjeong Hwang, Daehui Kim, Hyounghun Kim, and Gary Lee. Why do multilingual reasoning gaps emerge in reasoning language models? In Maria Liakata, Viviane P. Moreira, Jiajun Zhang, and David Jurgens (eds.), *Findings of the Association for Computational Linguistics: ACL 2026*, pp. 31684–31716, San Diego, California, United States, July 2026. Association for Computational Linguistics. ISBN 979-8-89176-395-1. . URL <https://aclanthology.org/2026.findings-acl.1586/>.

[34] Amir Hossein Kargaran, Ayyoob Imani, François Yvon, and Hinrich Schuetze. lotLID: Language identification for low-resource languages. In Houda Bouamor, Juan Pino, and Kalika Bali (eds.), *Findings of the Association for Computational Linguistics: EMNLP 2023*, pp. 6155–6218, Singapore, December 2023. Association for Computational Linguistics. . URL <https://aclanthology.org/2023.findings-emnlp.410/>.

[35] Hope Kean, Alexander Fung, Paris Jaggers, Jason Chen, Joshua S. Rule, Yael Benn, Joshua B. Tenenbaum, Steven T. Piantadosi, Rosemary A. Varley, and Evelina Fedorenko. Evidence from formal logical reasoning reveals that the language of thought is not natural language. *Proceedings of the National Academy of Sciences*, 123 (28): e2520095123, 2026. . URL <https://www.pnas.org/doi/abs/10.1073/pnas.2520095123>.

[36] Ammar Khairi, Daniel D’souza, Ye Shen, Julia Kreutzer, and Sara Hooker. When life gives you samples: The benefits of scaling up inference compute for multilingual LLMs. In Christos Christodoulopoulos, Tanmoy Chakraborty, Carolyn Rose, and Violet Peng (eds.), *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*, pp. 27559–27583, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-332-6. . URL <https://aclanthology.org/2025.emnlp-main.1402/>.

[37] Dayeon Ki, Kevin Duh, and Marine Carpuat. What makes good multilingual reasoning? disentangling reasoning traces with measurable features, 2026. URL <https://arxiv.org/abs/2604.04720>.

[38] Hyunwoo Ko, Guijin Son, and Dasol Choi. Understand, solve and translate: Bridging the multilingual mathematical reasoning gap. In David Ifeoluwa Adelani, Catherine Arnett, Duygu Ataman, Tyler A. Chang, Hila Gonen, Rahul Raja, Fabian Schmidt, David Stap, and Jiayi Wang (eds.), *Proceedings of the 5th Workshop on Multilingual Representation Learning (MRL 2025)*, pp. 78–95, Suzhuo, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-345-6. . URL <https://aclanthology.org/2025.mrl-main.6/>.

[39] Tom Kocmi, Sweta Agrawal, Ekaterina Artemova, Eleftherios Avramidis, Eleftheria Briakou, Pinzhen Chen, Marzieh Fadaee, Markus Freitag, Roman Grundkiewicz, Yupeng Hou, Philipp Koehn, Julia Kreutzer, Saab Mansour, Stefano Perrella, Lorenzo Proietti, Parker Riley, Eduardo Sá¡nchez, Patricia Schmidtova, Mariya Shmatova, and Vilém Zouhar. Findings of the wmt25 multilingual instruction shared task: Persistent hurdles in reasoning, generation, and evaluation. In *Proceedings of the Tenth Conference on Machine Translation (WMT 2025)*, pp. 462–483, Suzhou, China, November 2025. Association for Computational Linguistics. URL <https://aclanthology.org/2025.wmt-1.24>.

[40] Tom Kocmi, Arkady Arkhangorodsky, Alexandre Berard, Phil Blunsom, Samuel Cahyawijaya, Théo Dehaze, Marzieh Fadaee, Nicholas Frosst, Matthias Galle, Aidan Gomez, Nithya Govindarajan, Wei-Yin Ko, Julia Kreutzer, Kelly Marchisio, Ahmet Üstün, Sebastian Vincent, and Ivan Zhang. Command-a-translate: Raising the bar of machine translation with difficulty filtering. In Barry Haddow, Tom Kocmi, Philipp Koehn, and Christof Monz (eds.), *Proceedings of the Tenth Conference on Machine Translation*, pp. 789–799, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-341-8. . URL <https://aclanthology.org/2025.wmt-1.55/>.

[41] Tom Kocmi, Ekaterina Artemova, Eleftherios Avramidis, Rachel Bawden, Ondřej Bojar, Konstantin Dranch, Anton Dvorkovich, Sergey Dukanov, Mark Fishel, Markus Freitag, Thamme Gowda, Roman Grundkiewicz, Barry Haddow, Marzena Karpinska, Philipp Koehn, Howard Lakougna, Jessica Lundin, Christof Monz, Kenton Murray, Masaaki Nagata, Stefano Perrella, Lorenzo Proietti, Martin Popel, Maja Popović, Parker Riley, Mariya Shmatova, Steinthór Steingrímsson, Lisa Yankovskaya, and Vilém Zouhar. Findings of the WMT25 general machine translation shared task: Time to stop evaluating on easy test sets. In Barry Haddow, Tom Kocmi, Philipp Koehn, and Christof Monz (eds.), *Proceedings of the Tenth Conference on Machine Translation*, pp. 355–413, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-341-8. . URL <https://aclanthology.org/2025.wmt-1.22/>.

[42] Huiyuan Lai and Malvina Nissim. mcot: Multilingual instruction tuning for reasoning consistency in language models, 2024. URL <https://arxiv.org/abs/2406.02301>.

[43] Maxence Lasbordes, Amélie Chatelain, and Djamé Seddah. Rethinking the multilingual reasoning gap with layer swap, 2026. URL <https://arxiv.org/abs/2605.26735>.

[44] Daniel Lee, Owen Queen, and James Zou. Reasonops: Operator segmentation for llm reasoning traces, 2026. URL <https://arxiv.org/abs/2605.29192>.

[45] Jungyup Lee, Jemin Kim, Sang Park, and SeungJae Lee. Making qwen3 think in korean with reinforcement learning, 2025. URL <https://arxiv.org/abs/2508.10355>.

[46] Huayang Li, Tian Lan, Zihao Fu, Deng Cai, Lemao Liu, Nigel Collier, Taro Watanabe, and Yixuan Su. Repetition in repetition out: Towards understanding neural text degeneration from the data perspective. In *Thirty-seventh Conference on Neural Information Processing Systems*, 2023. URL <https://openreview.net/forum?id=WjgCRrOgip>.

[47] Zhuoran Li, Rui Xu, Jian Yang, Junnan Liu, Zhijun Chen, Qianren Mao, Hongcheng Guo, Jiaheng Liu, Likang Xiao, Ming LI, and Xiaojie Wang. Enhancing multilingual reasoning via steerable model merging. In Maria Liakata, Viviane P. Moreira, Jiajun Zhang, and David Jurgens (eds.), *Findings of the Association for Computational Linguistics: ACL 2026*, pp. 37266–37277, San Diego, California, United States, July 2026. Association for Computational Linguistics. ISBN 979-8-89176-395-1. . URL <https://aclanthology.org/2026.findings-acl.1856/>.

[48] Lightblue. . Hugging Face dataset, Lightblue, 2025. URL <https://huggingface.co/datasets/lightblue/reasoning-multilingual-R1-Llama-70B-train>.

[49] Zheng Wei Lim, Alham Fikri Aji, and Trevor Cohn. Language-specific latent process hinders cross-lingual performance, 2025. URL <https://arxiv.org/abs/2505.13141>.

[50] Eleanor M. Lin and David Jurgens. Think multilingual, not harder: A data-efficient framework for teaching reasoning models to code-switch, 2026. URL <https://arxiv.org/abs/2604.15490>.

[51] Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. *arXiv preprint arXiv:2412.19437*, 2024.

[52] Wenyang Luo, Wayne Xin Zhao, Jing Sha, Shijin Wang, and Ji-Rong Wen. Mmath: A multilingual benchmark for mathematical reasoning, 2025. URL <https://arxiv.org/abs/2505.19126>.

[53] Sara Vera Marjanovic, Arkil Patel, Vaibhav Adlakha, Milad Aghajohari, Parishad BehnamGhader, Mehar Bhatia, Aditi Khandelwal, Austin Kraft, Benno Krojer, Xing Han Lù, Nicholas Meade, Dongchan Shin, Amirhossein Kazemnejad, Gaurav Kamath, Marius Mosbach, Karolina Stanczak, and Siva Reddy. Deepseek-r1 thoughtology: Let’s think about LLM reasoning. *Transactions on Machine Learning Research*, 2026. ISSN 2835-8856. URL <https://openreview.net/forum?id=BZwKsiRnJI>.

[54] Mistral-AI, :, Abhinav Rastogi, Albert Q. Jiang, Andy Lo, Gabrielle Berrada, Guillaume Lample, Jason Rute, Joep Barmentlo, Karmesh Yadav, Kartik Khandelwal, Khyathi Raghavi Chandu, Léonard Blier, Lucile Saulnier, Matthieu Dinot, Maxime Darrin, Neha Gupta, Roman Soletskyi, Sagar Vaze, Teven Le Scao, Yihan Wang, Adam Yang, Alexander H. Liu, Alexandre Sablayrolles, Amélie Héliou, Amélie Martin, Andy Ehrenberg, Anmol Agarwal, Antoine Roux, Arthur Darcet, Arthur Mensch, Baptiste Bout, Baptiste Rozière, Baudouin De Monicault, Chris Bamford, Christian Wallenwein, Christophe Renaudin, Clémence Lanfranchi, Darius Dabert, Devon Mizelle, Diego de las Casas, Elliot Chane-Sane, Emilien Fugier, Emma Bou Hanna, Gauthier Delerce, Gauthier Guinet, Georgii Novikov, Guillaume Martin, Himanshu Jaju, Jan Ludziejewski, Jean-Hadrien Chabran, Jean-Malo Delignon, Joachim Studnia, Jonas Amar, Josselin Somerville Roberts, Julien Denize, Karan Saxena, Kush Jain, Lingxiao Zhao, Louis Martin, Luyu Gao, Lélio Renard Lavaud, Marie Pellat, Mathilde Guillaumin, Mathis Felardos, Maximilian Augustin, Mickaël Seznec, Nikhil Raghuraman, Olivier Duchenne, Patricia Wang, Patrick von Platen, Patryk Saffer, Paul Jacob, Paul Wambergue, Paula Kurylowicz, Pavankumar Reddy Muddireddy, Philomène Chagniot, Pierre Stock, Pravesh Agrawal, Romain Sauvestre, Rémi Delacourt, Sanchit Gandhi, Sandeep Subramanian, Shashwat Dalal, Siddharth Gandhi, Soham Ghosh, Srijan Mishra, Sumukh Aithal, Szymon Antoniak, Thibault Schueller, Thibaut Lavril, Thomas Robert, Thomas Wang, Timothée Lacroix, Valeriia Nemychnikova, Victor Paltz, Virgile Richard, Wen-Ding Li, William Marshall, Xuanyu Zhang, and Yunhao Tang. Magistral, 2025. URL <https://arxiv.org/abs/2506.10910>.

[55] David Mora, Viraat Aryabumi, Wei-Yin Ko, Sara Hooker, Julia Kreutzer, and Marzieh Fadaee. The art of asking: Multilingual prompt optimization for synthetic data. *arXiv preprint arXiv:2510.19806*, 2025.

[56] Niklas Muennighoff, Thomas Wang, Lintang Sutawika, Adam Roberts, Stella Biderman, Teven Le Scao, M Saiful Bari, Sheng Shen, Zheng Xin Yong, Hailey Schoelkopf, Xiangru Tang, Dragomir Radev, Alham Fikri Aji, Khalid Almubarak, Samuel Albanie, Zaid Alyafeai, Albert Webson, Edward Raff, and Colin Raffel. Crosslingual generalization through multitask finetuning. In Anna Rogers, Jordan Boyd-Graber, and Naoaki Okazaki (eds.), *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 15991–16111, Toronto, Canada, July 2023. Association for Computational Linguistics. . URL <https://aclanthology.org/2023.acl-long.891/>.

[57] Rudra Murthy, Praveen Venkateswaran, Prince Kumar, and Danish Contractor. Kcif: Knowledge-conditioned instruction following, 2025. URL <https://arxiv.org/abs/2410.12972>.

[58] Dhruv Nathawani, Igor Gitman, Somshubra Majumdar, Evelina Bakhturina, Ameya Sunil Mahabaleshwarkar, , Jian Zhang, and Jane Polak Scowcroft. , July 2025. URL <https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1>.

[59] NVIDIA. Nvidia nemotron nano 2: An accurate and efficient hybrid mamba-transformer reasoning model, 2025. URL <https://arxiv.org/abs/2508.14444>.

[60] Team Olmo, Allyson Ettinger, Amanda Bertsch, Bailey Kuehl, David Graham, David Heineman, Dirk Groeneveld, Faeze Brahman, Finbarr Timbers, Hamish Ivison, Jacob Morrison, Jake Poznanski, Kyle Lo, Luca Soldaini, Matt Jordan, Mayee Chen, Michael Noukhovitch, Nathan Lambert, Pete Walsh, Pradeep Dasigi, Robert Berry, Saumya Malik, Saurabh Shah, Scott Geng, Shane Arora, Shashank Gupta, Taira Anderson, Teng Xiao, Tyler Murray, Tyler Romero, Victoria Graf, Akari Asai, Akshita Bhagia, Alexander Wettig, Alisa Liu, Aman Rangapur, Chloe Anastasiades, Costa Huang, Dustin Schwenk, Harsh Trivedi, Ian Magnusson, Jaron Lochner, Jiacheng Liu, Lester James V. Miranda, Maarten Sap, Malia Morgan, Michael Schmitz, Michal Guerquin, Michael Wilson, Regan Huff, Ronan Le Bras, Rui Xin, Rulin Shao, Sam Skjonsberg, Shannon Zejiang Shen, Shuyue Stella Li, Tucker Wilde, Valentina Pyatkin, Will Merrill, Yapei Chang, Yuling Gu, Zhiyuan Zeng, Ashish Sabharwal, Luke Zettlemoyer, Pang Wei Koh, Ali Farhadi, Noah A. Smith, and Hannaneh Hajishirzi. Olmo 3, 2025. URL <https://arxiv.org/abs/2512.13961>.

[61] Eric Onyame, Akash Ghosh, Subhadip Baidya, Sriparna Saha, Xiuying Chen, and Chirag Agarwal. Cure-med: Curriculum-informed reinforcement learning for multilingual medical reasoning, 2026. URL <https://arxiv.org/abs/2601.13262>.

[62] OpenAI, :, Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, Andy Applebaum, Edwin Arbus, Rahul K. Arora, Yu Bai, Bowen Baker, Haiming Bao, Boaz Barak, Ally Bennett, Tyler Bertao, Nivedita Brett, Eugene Brevdo, Greg Brockman, Sebastien Bubeck, Che Chang, Kai Chen, Mark Chen, Enoch Cheung, Aidan Clark, Dan Cook, Marat Dukhan, Casey Dvorak, Kevin Fives, Vlad Fomenko, Timur Garipov, Kristian Georgiev, Mia Glaese, Tarun Gogineni, Adam Goucher, Lukas Gross, Katia Gil Guzman, John Hallman, Jackie Hehir, Johannes Heidecke, Alec Helyar, Haitang Hu, Romain Huet, Jacob Huh, Saachi Jain, Zach Johnson, Chris Koch, Irina Kofman, Dominik Kundel, Jason Kwon, Volodymyr Kyrylov, Elaine Ya Le, Guillaume Leclerc, James Park Lennon, Scott Lessans, Mario Lezcano-Casado, Yuanzhi Li, Zhuohan Li, Ji Lin, Jordan Liss, Lily, Liu, Jiancheng Liu, Kevin Lu, Chris Lu, Zoran Martinovic, Lindsay McCallum, Josh McGrath, Scott McKinney, Aidan McLaughlin, Song Mei, Steve Mostovoy, Tong Mu, Gideon Myles, Alexander Neitz, Alex Nichol, Jakub Pachocki, Alex Paino, Dana Palmie, Ashley Pantuliano, Giambattista Parascandolo, Jongsoo Park, Leher Pathak, Carolina Paz, Ludovic Peran, Dmitry Pimenov, Michelle Pokrass, Elizabeth Proehl, Huida Qiu, Gaby Raila, Filippo Raso, Hongyu Ren, Kimmy Richardson, David Robinson, Bob Rotsted, Hadi Salman, Suvansh Sanjeev, Max Schwarzer, D. Sculley, Harshit Sikchi, Kendal Simon, Karan Singhal, Yang Song, Dane Stuckey, Zhiqing Sun, Philippe Tillet, Sam Toizer, Foivos Tsimpourlas, Nikhil Vyas, Eric Wallace, Xin Wang, Miles Wang, Olivia Watkins, Kevin Weil, Amy Wendling, Kevin Whinnery, Cedric Whitney, Hannah Wong, Lin Yang, Yu Yang, Michihiro Yasunaga, Kristen Ying, Wojciech Zaremba, Wenting Zhan, Cyril Zhang, Brian Zhang, Eddie Zhang, and Shengjia Zhao. gpt-oss-120b & gpt-oss-20b model card, 2025. URL <https://arxiv.org/abs/2508.10925>.

[63] Cheonbok Park, Jeonghoon Kim, Joosung Lee, Sanghwan Bae, Jaegul Choo, and Kang Min Yoo. Cross-lingual collapse: How language-centric foundation models shape reasoning in large language models, 2026. URL <https://arxiv.org/abs/2506.05850>.

[64] Patomporn Payoungkhamdee, Peerat Limkonchotiwat, Jinheon Baek, Potsawee Manakul, Can Udomcharoenchaikit, Ekapol Chuangsuwanich, and Sarana Nutanong. An empirical study of multilingual reasoning distillation for question answering. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pp. 7739–7751, Miami, Florida, USA, November 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.emnlp-main.442/>.

[65] Aidan Peppin, Julia Kreutzer, Alice Schoenauer Sebag, Kelly Marchisio, Beyza Ermis, John Dang, Samuel Cahyawijaya, Shivalika Singh, Seraphina Goldfarb-Tarrant, Viraat Aryabumi, Aakanksha, Wei-Yin Ko, Ahmet Üstün, Matthias Gallé, Marzieh Fadaee, and Sara Hooker. The multilingual divide and its impact on global ai safety, 2025. URL <https://arxiv.org/abs/2505.21344>.

[66] Lorenzo Proietti, Stefano Perrella, Vilém Zouhar, Roberto Navigli, and Tom Kocmi. Estimating machine translation difficulty. In Christos Christodoulopoulos, Tanmoy Chakraborty, Carolyn Rose, and Violet Peng (eds.), *Findings of the Association for Computational Linguistics: EMNLP 2025*, pp. 24261–24285, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-335-7. . URL <https://aclanthology.org/2025.findings-emnlp.1317/>.

[67] Jirui Qi, Shan Chen, Zidi Xiong, Raquel Fernández, Danielle Bitterman, and Arianna Bisazza. When models reason in your language: Controlling thinking language comes at the cost of accuracy. In *Findings of the Association for Computational Linguistics: EMNLP 2025*, pp. 20279–20296. Association for Computational Linguistics, 2025. . URL <http://dx.doi.org/10.18653/v1/2025.findings-emnlp.1103>.

[68] Qwen Team. : Towards native multimodal agents, February 2026. URL <https://qwen.ai/blog?id=qwen3.5>.

[69] Qwen Team, An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 technical report, 2025. URL <https://arxiv.org/abs/2505.09388>.

[70] Surangika Ranathunga and Nisansa De Silva. Some languages are more equal than others: Probing deeper into the linguistic disparity in the nlp world. In *Proceedings of the 2nd Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 12th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)*, pp. 823–848, 2022.

[71] Zhiwen Ruan, Yixia Li, He Zhu, Longyue Wang, Weihua Luo, Kaifu Zhang, Yun Chen, and Guanhua Chen. Layalign: Enhancing multilingual reasoning in large language models via layer-wise adaptive fusion and alignment strategy, 2025. URL <https://arxiv.org/abs/2502.11405>.

[72] Ananya Sahu, Mehrnaz Mofakhami, Daniel D’Souza, Thomas Euyang, Julia Kreutzer, and Marzieh Fadaee. The culture funnel: You can’t align what isn’t in the data, 2026. URL <https://arxiv.org/abs/2606.13808>.

[73] Alan Saji, Raj Dabre, Anoop Kunchukuttan, and Ratish Puduppully. The reasoning lingua franca: A double-edged sword for multilingual ai, 2026. URL <https://arxiv.org/abs/2510.20647>.

[74] Alejandro R. Salamanca, Diana Abagyan, Daniel D’souza, Ammar Khairi, David Mora, Saurabh Dash, Viraat Aryabumi, Sara Rajaee, Mehrnaz Mofakhami, Ananya Sahu, Thomas Euyang, Brittawnya Prince, Madeline Smith, Hangyu Lin, Acyr Locatelli, Sara Hooker, Tom Kocmi, Aidan Gomez, Ivan Zhang, Phil Blunsom, Nick Frosst, Joelle Pineau, Beyza Ermis, Ahmet Üstün, Julia Kreutzer, and Marzieh Fadaee. Tiny aya: Bridging scale and multilingual depth, 2026. URL <https://arxiv.org/abs/2603.11510>.

[75] Shuaijie She, Wei Zou, Shujian Huang, Wenhao Zhu, Xiang Liu, Xiang Geng, and Jiajun Chen. : Advancing multilingual reasoning through multilingual-alignment-as-preference optimization. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 10015–10027, Bangkok, Thailand, August 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.acl-long.539/>.

[76] Jingyan Shen, Ang Li, Salman Rahman, Yifan Sun, Micah Goldblum, Matus Telgarsky, and Pavel Izmailov. Understanding reasoning from pretraining to post-training, 2026. URL <https://arxiv.org/abs/2607.16097>.

[77] Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das, and Jason Wei. Language models are multilingual chain-of-thought reasoners. In *The Eleventh International Conference on Learning Representations*, 2023. URL <https://openreview.net/forum?id=fR3wGCk-IXp>.

[78] Shivalika Singh, Freddie Vargus, Daniel Dsouza, Börje F. Karlsson, Abinaya Mahendiran, Wei-Yin Ko, Herumb Shandilya, Jay Patel, Deividas Mataciunas, Laura OMahony, Mike Zhang, Ramith Hettiarachchi, Joseph Wilson, Marina Machado, Luisa Souza Moura, Dominik Krzemiński, Hakimeh Fadaei, Irem Ergün, Ifeoma Okoh, Aisha Alaagib, Oshan Mudannayake, Zaid Alyafeai, Vu Minh Chien, Sebastian Ruder, Surya Guthikonda, Emad A. Alghamdi, Sebastian Gehrmann, Niklas Muennighoff, Max Bartolo, Julia Kreutzer, Ahmet Üstün, Marzieh Fadaee, and Sara Hooker. Aya dataset: An open-access collection for multilingual instruction tuning. *arXiv preprint arXiv:2402.06619*, 2024.

[79] Ronald Skorobogat, Ameya Prabhu, and Matthias Bethge. Round-trip translation reveals what frontier multilingual benchmarks miss, 2026. URL <https://arxiv.org/abs/2604.12911>.

[80] Guijin Son, Donghun Yang, Hitesh Laxmichand Patel, Amit Agarwal, Hyunwoo Ko, Chanuk Lim, Srikant Panda, Minhyuk Kim, Nikunj Drolia, Dasol Choi, Kyong-Ha Lee, and Youngjae Yu. Pushing on multilingual reasoning models with language-mixed chain-of-thought, 2026. URL <https://arxiv.org/abs/2510.04230>.

[81] Zhi Rui Tam, Cheng-Kuang Wu, Yu Ying Chiu, Chieh-Yen Lin, Yun-Nung Chen, and Hung yi Lee. Language matters: How do multilingual input and reasoning paths affect large reasoning models?, 2025. URL <https://arxiv.org/abs/2505.17407>.

[82] Kosei Uemura, David Guzmán, Quang Phuoc Nguyen, Jesujoba Oluwadara Alabi, En shiun Annie Lee, and David Ifeoluwa Adelani. Merlin: Multi-stage curriculum alignment for multilingual encoder-llm integration in cross-lingual reasoning, 2026. URL <https://arxiv.org/abs/2509.08105>.

[83] Ahmet Üstün, Viraat Aryabumi, Zheng Yong, Wei-Yin Ko, Daniel D’souza, Gbemileke Onilude, Neel Bhandari, Shivalika Singh, Hui-Lee Ooi, Amr Kayid, Freddie Vargus, Phil Blunsom, Shayne Longpre, Niklas Muennighoff, Marzieh Fadaee, Julia Kreutzer, and Sara Hooker. Aya model: An instruction finetuned open-access multilingual language model. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 15894–15939, Bangkok, Thailand, August 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.acl-long.845/>.

[84] Mingyang Wang, Lukas Lange, Heike Adel, Yunpu Ma, Jannik Strötgen, and Hinrich Schuetze. Language mixing in reasoning language models: Patterns, impact, and internal causes. In Christos Christodoulopoulos, Tanmoy Chakraborty, Carolyn Rose, and Violet Peng (eds.), *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*, pp. 2637–2665, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-332-6. . URL <https://aclanthology.org/2025.emnlp-main.132/>.

[85] Yiming Wang, Pei Zhang, Jialong Tang, Hao-Ran Wei, Baosong Yang, Rui Wang, Chenshu Sun, Feitong Sun, Jiran Zhang, Junxuan Wu, Qiqian Cang, Yichang Zhang, Fei Huang, Junyang Lin, Fei Huang, and Jingren Zhou. Polymath: Evaluating mathematical reasoning in multilingual contexts. In *The Thirty-ninth Annual Conference on Neural Information Processing Systems Datasets and Benchmarks Track*, 2025. URL <https://openreview.net/forum?id=B1vCImy6yI>.

[86] Wen Yang, Junhong Wu, Chong Li, Chengqing Zong, and Jiajun Zhang. Parallel scaling law: Unveiling reasoning generalization through a cross-linguistic perspective, 2025. URL <https://arxiv.org/abs/2510.02272>.

[87] Junchi Yao, Shu Yang, Jianhua Xu, Lijie Hu, Mengdi Li, and Di Wang. Understanding the repeat curse in large language models from a feature perspective. In Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar (eds.), *Findings of the Association for Computational Linguistics: ACL 2025*, pp. 7787–7815, Vienna, Austria, July 2025. Association for Computational Linguistics. ISBN 979-8-89176-256-5. . URL <https://aclanthology.org/2025.findings-acl.406/>.

[88] Zheng-Xin Yong, M. Farid Adilazuarda, Jonibek Mansurov, Ruochen Zhang, Niklas Muennighoff, Carsten Eickhoff, Genta Indra Winata, Julia Kreutzer, Stephen H. Bach, and Alham Fikri Aji. Crosslingual reasoning through test-time scaling, 2025. URL <https://arxiv.org/abs/2505.05408>.

[89] Dongkeun Yoon, Joel Jang, Sungdong Kim, Seungone Kim, Sheikh Shafayat, and Minjoon Seo. Langbridge: Multilingual reasoning without multilingual supervision, 2024. URL <https://arxiv.org/abs/2401.10695>.

[90] Bo Zeng, Chenyang Lyu, Sinuo Liu, Mingyan Zeng, Minghao Wu, Xuanfan Ni, Tianqi Shi, Yu Zhao, Yefeng Liu, Chenyu Zhu, Ruizhe Li, Jiahui Geng, Qing Li, Yu Tong, Longyue Wang, Weihua Luo, and Kaifu Zhang. Marco-bench-mif: On multilingual instruction-following capability of large language models, 2025. URL <https://arxiv.org/abs/2507.11882>.

[91] Xue Zhang, Yunlong Liang, Fandong Meng, Songming Zhang, Kaiyu Huang, Yufeng Chen, Jinan Xu, and Jie Zhou. Think natively: Unlocking multilingual reasoning with consistency-enhanced reinforcement learning, 2026. URL <https://arxiv.org/abs/2510.07300>.

[92] Wenhao Zhu, Shujian Huang, Fei Yuan, Shuaijie She, Jiajun Chen, and Alexandra Birch. Question translation training for better multilingual reasoning, 2024. URL <https://arxiv.org/abs/2401.07817>.

# A Training

## A.1 Long Context Extension

We extend the context length of the <span class="smallcaps">Tiny Aya</span> Base model \[74\] from 8K to 32K in a single training stage. We continue pretraining for 12,000 steps on an interleaved mixture of 8K and 32K token sequences in a 3:1 ratio, using a linear learning rate schedule with an initial rate of $1.25 \times 10^{-4}$. For the longer-context data, we evenly distributed the training mixture across three 8K-token context-length buckets spanning 8K to 32K to support a stable transition to long-context modeling.

## A.2 SFT

<span class="smallcaps">Tiny Aya L2-Thinker</span> was finetuned from <span class="smallcaps">Tiny Aya</span> base with a standard next-token cross-entropy objective on 32 NVIDIA H100 GPUs for 40 hours using fully sharded data parallelism. Training runs for 4 epochs over the packed SFT mixture ($\approx$ 15.7B tokens per epoch) with a global batch size of 32. We used the Adam optimizer ($\beta_1=0.9$, $\beta_2=0.95$) with additive weight decay 0.1 and gradient clipping at 1.0. The learning rate followed a cosine decay schedule with a short 10-step warmup, peaking at $1.25\times 10^{-4}$ and annealing to $1.25\times 10^{-5}$.

@llrL@ **Benchmark** & **Reasoning category** & **\#Lang.** & **Languages**\
MGSM & Math reasoning & 35 & `en`, `bn`, `de`, `es`, `fr`, `ja`, `ru`, `sw`, `te`, `th`, `zh`, `ar`, `ca`, `cs`, `cy`, `el`, `eu`, `gl`, `hu`, `ko`, `sr`, `vi`, `amh`, `hau`, `sna`, `wol`, `xho`, `yor`, `zul`, `ur`, `hi`, `gu`, `km`, `my`, `ta`\
PolyMath & Math reasoning & 18 & `en`, `zh`, `ar`, `bn`, `de`, `es`, `fr`, `id`, `it`, `ja`, `ko`, `ms`, `pt`, `ru`, `sw`, `te`, `th`, `vi`\
GlobalPIQA & Commonsense reasoning & 59 & `eng_latn`, `amh_ethi`, `arb_arab`, `ben_beng`, `bul_cyrl`, `cat_latn`, `ces_latn`, `cmn_hans`, `cmn_hant`, `deu_latn`, `ekk_latn`, `ell_grek`, `fin_latn`, `fra_latn_cana`, `fra_latn_fran`, `glg_latn`, `guj_gujr`, `hau_latn`, `heb_hebr`, `hin_deva`, `hrv_latn`, `hun_latn`, `ibo_latn`, `ind_latn`, `ita_latn`, `jav_latn`, `jpn_jpan`, `kor_hang`, `lit_latn`, `mar_deva`, `nld_latn`, `nob_latn`, `pes_arab`, `pol_latn`, `por_latn_braz`, `por_latn_port`, `ron_latn`, `rus_cyrl`, `slk_latn`, `slk_latn_sari`, `slv_latn`, `slv_latn_cerk`, `spa_latn_mexi`, `spa_latn_peru`, `spa_latn_spai`, `srp_cyrl`, `swe_latn`, `swh_latn`, `tam_taml`, `tel_telu`, `tgl_latn`, `tha_thai`, `tur_latn`, `ukr_cyrl`, `urd_arab`, `vie_latn`, `yor_latn`, `zsm_latn`, `zul_latn`\
Marco-Bench-MIF & Instruction-following reasoning & 29 & `en`, `ar`, `bn`, `cs`, `de`, `el`, `es`, `fr`, `he`, `hu`, `id`, `it`, `ja`, `ko`, `ms`, `ne`, `nl`, `pl`, `pt`, `ro`, `ru`, `sw`, `th`, `tr`, `uk`, `ur`, `vi`, `yo`, `zh`\
MIST-OEG & Open-ended generation & 25 & `en`, `ar`, `bn`, `cs`, `de`, `el`, `et`, `fa`, `hi`, `hr`, `id`, `it`, `ja`, `ko`, `lt`, `mr`, `ro`, `ru`, `sr`, `sv`, `th`, `tr`, `uk`, `vi`, `zh`\
Macaron-MCQ & Cultural reasoning & 20 & `pt_BR`, `zh_CN`, `ar_EGY`, `am`, `ka`, `el`, `hi`, `id`, `it`, `ja`, `ky`, `es_MX`, `ar_MAR`, `yo`, `tl`, `zu`, `th`, `ar_TUN`, `tr`, `ar_YEM`\

|            |     |            |             |             |             |
|:-----------|:----|-----------:|------------:|------------:|------------:|
| Basque     |     |        827 |       1,535 |       1,283 |             |
| Bulgarian  |     |        879 |       2,078 |       1,672 |             |
| Catalan    |     |      1,043 |       2,076 |       1,644 |             |
| Czech      |     |      1,284 |       2,001 |       1,582 |             |
| Finnish    |     |      1,095 |       1,991 |         660 |             |
| French     |     |      8,494 |       6,258 |       9,103 |             |
| German     |     |      7,890 |       6,393 |       8,461 |             |
| Greek      |     |      1,185 |       2,123 |       1,604 |             |
| Hungarian  |     |        701 |       1,843 |       1,505 |             |
| Irish      |     |        907 |       1,926 |       1,604 |             |
| Italian    |     |      1,252 |       1,933 |       1,428 |             |
| Lithuanian |     |        946 |       1,835 |       1,527 |             |
| Norwegian  |     |      1,353 |       2,173 |       1,491 |             |
| Polish     |     |        763 |       1,204 |         946 |             |
| Russian    |     |      1,288 |       2,210 |       1,646 |             |
| Slovak     |     |      1,163 |       1,975 |       1,626 |             |
| Ukrainian  |     |      1,104 |       2,134 |       1,382 |             |
| Chinese    |     |      1,130 |       2,106 |       1,556 |             |
| Filipino   |     |        861 |       2,040 |         287 |             |
| Indonesian |     |      1,507 |       1,969 |       1,431 |             |
| Japanese   |     |      5,771 |       5,927 |      11,026 |             |
| Javanese   |     |      1,913 |       1,579 |       2,307 |             |
| Khmer      |     |        540 |       1,402 |       1,899 |             |
| Korean     |     |      6,454 |       6,249 |       8,332 |             |
| Malay      |     |      1,430 |       1,976 |         159 |             |
| Thai       |     |      1,162 |       2,107 |       1,267 |             |
| Vietnamese |     |      1,259 |       2,156 |       1,704 |             |
| Arabic     |     |      7,963 |       6,273 |      11,270 |             |
| Hebrew     |     |      1,105 |       2,075 |       1,309 |             |
| Maltese    |     |        676 |       1,436 |       1,081 |             |
| Persian    |     |      1,148 |       2,036 |       1,333 |             |
| Turkish    |     |        931 |       1,883 |       1,019 |             |
| Amharic    |     |        630 |       1,240 |       2,385 |             |
| Hausa      |     |      1,630 |       1,371 |       2,050 |             |
| Igbo       |     |      1,544 |       1,473 |       2,157 |             |
| Swahili    |     |      1,213 |       1,619 |       2,092 |             |
| Yoruba     |     |      1,102 |       1,246 |       2,118 |             |
| Zulu       |     |      1,622 |       1,139 |       1,677 |             |
| Bengali    |     |        923 |       2,061 |       1,241 |             |
| Hindi      |     |      1,081 |       2,019 |       1,462 |             |
| Punjabi    |     |        966 |       1,947 |         978 |             |
| Tamil      |     |        824 |       2,047 |         947 |             |
| Telugu     |     |        869 |       2,062 |         942 |             |
| Urdu       |     |        869 |       1,885 |         887 |             |
| **Total**  |     | **79,297** | **103,011** | **104,080** | **286,388** |

| **Region**   | **Benchmark**   | **Seen (trained)** | **Unseen (held-out)** |
|:-------------|:----------------|:-------------------|:----------------------|
| Europe       | MGSM            | German, French     | Spanish, Welsh        |
|              | Marco-Bench-MIF | German, French     | Czech, Spanish        |
|              | GlobalPIQA      | German, French     | Czech, Spanish        |
| Asia-Pacific | MGSM            | Japanese, Korean   | Chinese, Thai         |
|              | Marco-Bench-MIF | Japanese, Korean   | Thai, Chinese         |
|              | GlobalPIQA      | Japanese, Korean   | Chinese, Thai         |
| Africa       | MGSM            | Swahili            | Yoruba                |
|              | Marco-Bench-MIF | Swahili            | Yoruba                |
|              | GlobalPIQA      | Swahili            | Yoruba                |
| South Asia   | MGSM            | Hindi, Bengali     | Tamil                 |
|              | Marco-Bench-MIF | Bengali            | Urdu                  |
|              | GlobalPIQA      | Hindi, Bengali     | Tamil, Telugu         |
| West Asia    | MGSM            | Arabic             | Urdu                  |
|              | Marco-Bench-MIF | Arabic             | Hebrew, Turkish       |
|              | GlobalPIQA      | Arabic, Persian    | Hebrew, Turkish       |

# B Translation Details

## B.1 Filtering

From the AM thinking dataset \[29\] we remove sources that are particularly susceptible to translation artifacts: We require the prompt, reasoning trace, and response to be consistently identified as English, and remove examples containing intra-document code-switching. We additionally remove trajectories that explicitly discuss translation or name target languages (e.g., *translat, tradu, übersetz*) since translating such content can introduce inconsistencies. Finally, we remove prompts containing constraints that are difficult to preserve reliably under translation such as exact word counts, length bounds, and capitalization or formatting requirements. Language id checks are performed with FastText and GlotLID as a fallback for any language FastText does not cover.

## B.2 Translated Reasoning Data

Table 3 details the number of translated reasoning examples across domains and 44 languages besides English included in the training of <span class="smallcaps">Tiny Aya L2-Thinker</span> model, and Figure 3 illustrates the composition of this data across regions (Europe, Asia-Pacific, West Asia, Africa, South Asia) and domains (Math, Science, General). Please note that for the controlled experiments in Section 5.1 and Section 5.2, we cap the number of samples at 5K per language; however, in the final <span class="smallcaps">Tiny Aya L2-Thinker</span> model we use all of our available translated data.

# C Benchmarking Details

For Figures 6 and 7, we report results on a subset of seen and unseen languages. Seen languages are those covered by the benchmark that also appear among our ten training languages used in Section 5.1 and 5.2; unseen languages are held-out languages covered by the benchmark but absent from training. For each benchmark we select at least one and at most two unseen languages per region to keep regional coverage balanced. Where a region has no natural unseen candidate in a given benchmark, we substitute the closest available language: Urdu stands in for West Asia in MGSM (as the nearest relative of Persian among covered languages) and for South Asia in Marco-Bench-MIF, since no other unseen language from those regions is covered. The full split is given in Table 4.

## C.1 Language Coverage

Table 2 lists the languages from each benchmark covered for our main experiments in Section 4. Note that this is a subset of the original benchmark languages, restricted to those supported by <span class="smallcaps">Tiny Aya</span> and identifiable by either FastText or GlotLID. These include all languages used in the training of <span class="smallcaps">M-Thinker-7B</span>. <span class="smallcaps">Qwen3.5-4B</span> supports 201 languages, but it is not disclosed which ones, so potentially there are some languages included here that it does not support.

For PolyMath, Marco-Bench-MIF, MIST-OEG, and Macaron-MCQ, 90+% of all languages from the original benchmarks are covered in Table 2. For MGSM and GlobalPIQA, we evaluate on a subset, though it still spans a diverse range of high-resource and low-resource languages.

# D Decoding Settings

We generated a single completion per example, and separated the reasoning trace from the final answer according to each model’s output convention. <span class="smallcaps">Tiny Aya L2-Thinker</span> and <span class="smallcaps">Tiny Aya En-Thinker</span> encloses reasoning within `<|START_THINKING|>` and `<|END_THINKING|>`. <span class="smallcaps">Qwen3.5-4B</span>, and <span class="smallcaps">M-Thinker-7B</span> use the `<think>`…`</think>` convention; Magistral deployment represents reasoning using `[THINK]`…`[/THINK]`, and we use the system preamble recommended in the Magistral model card[^9]. All models were evaluated using a 32K-token context window.

# E Benchmark results by language

Tables 5 to 12 include per-language task accuracy and L2 reasoning rate of all models in Table 1 for each benchmark, accompanied by the mean and std over languages. PolyMath numbers are reported separately across the medium, top, and high levels. In Section 4, PolyMath scores report a weighted average over the levels as $(2\,\text{medium} + 4\,\text{high} + 8\,\text{top}) / 14$.

<table>
<caption>Table 5: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>MGSM</strong> (35 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<thead>
<tr>
<th style="text-align: left;">Language</th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya En-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya L2-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></th>
<th style="text-align: center;"><table>
<caption>Table 5: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>MGSM</strong> (35 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(user prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 5: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>MGSM</strong> (35 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(thinking prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><span class="smallcaps">M-Thinker-7B</span></th>
<th style="text-align: center;"><span class="smallcaps">Magistral-Small-24B</span></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-3</span>(lr)<span>4-5</span>(lr)<span>6-7</span>(lr)<span>8-9</span>(lr)<span>10-11</span>(lr)<span>12-13</span>(lr)<span>14-15</span></td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
</tr>
<tr>
<td style="text-align: left;">amh</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.2</mn><annotation encoding="application/x-tex">61.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.8</mn><annotation encoding="application/x-tex">54.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.8</mn><annotation encoding="application/x-tex">51.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.2</mn><annotation encoding="application/x-tex">51.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.2</mn><annotation encoding="application/x-tex">1.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.2</mn><annotation encoding="application/x-tex">41.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.8</mn><annotation encoding="application/x-tex">4.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.0</mn><annotation encoding="application/x-tex">92.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.0</mn><annotation encoding="application/x-tex">8.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.4</mn><annotation encoding="application/x-tex">0.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ar</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.6</mn><annotation encoding="application/x-tex">77.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.2</mn><annotation encoding="application/x-tex">77.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.9</mn><annotation encoding="application/x-tex">77.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.6</mn><annotation encoding="application/x-tex">52.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.8</mn><annotation encoding="application/x-tex">60.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.8</mn><annotation encoding="application/x-tex">78.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.2</mn><annotation encoding="application/x-tex">1.2</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">bn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.0</mn><annotation encoding="application/x-tex">60.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.2</mn><annotation encoding="application/x-tex">63.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.2</mn><annotation encoding="application/x-tex">49.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.9</mn><annotation encoding="application/x-tex">56.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.2</mn><annotation encoding="application/x-tex">47.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.6</mn><annotation encoding="application/x-tex">63.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.2</mn><annotation encoding="application/x-tex">3.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.5</mn><annotation encoding="application/x-tex">47.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.4</mn><annotation encoding="application/x-tex">51.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ca</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.4</mn><annotation encoding="application/x-tex">88.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.6</mn><annotation encoding="application/x-tex">77.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.2</mn><annotation encoding="application/x-tex">97.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.6</mn><annotation encoding="application/x-tex">58.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.2</mn><annotation encoding="application/x-tex">15.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.6</mn><annotation encoding="application/x-tex">57.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.6</mn><annotation encoding="application/x-tex">13.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.8</mn><annotation encoding="application/x-tex">80.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.1</mn><annotation encoding="application/x-tex">67.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.6</mn><annotation encoding="application/x-tex">61.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.8</mn><annotation encoding="application/x-tex">68.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">cs</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.8</mn><annotation encoding="application/x-tex">78.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.6</mn><annotation encoding="application/x-tex">71.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.5</mn><annotation encoding="application/x-tex">76.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.1</mn><annotation encoding="application/x-tex">38.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.5</mn><annotation encoding="application/x-tex">71.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.4</mn><annotation encoding="application/x-tex">45.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.6</mn><annotation encoding="application/x-tex">71.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.1</mn><annotation encoding="application/x-tex">69.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.6</mn><annotation encoding="application/x-tex">81.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">cy</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.6</mn><annotation encoding="application/x-tex">75.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.8</mn><annotation encoding="application/x-tex">87.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.6</mn><annotation encoding="application/x-tex">65.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.8</mn><annotation encoding="application/x-tex">68.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.2</mn><annotation encoding="application/x-tex">3.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.8</mn><annotation encoding="application/x-tex">34.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.6</mn><annotation encoding="application/x-tex">15.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.3</mn><annotation encoding="application/x-tex">80.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.8</mn><annotation encoding="application/x-tex">23.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">de</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.8</mn><annotation encoding="application/x-tex">88.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.2</mn><annotation encoding="application/x-tex">87.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.6</mn><annotation encoding="application/x-tex">41.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.2</mn><annotation encoding="application/x-tex">81.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.2</mn><annotation encoding="application/x-tex">46.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.0</mn><annotation encoding="application/x-tex">94.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.6</mn><annotation encoding="application/x-tex">89.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.5</mn><annotation encoding="application/x-tex">97.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">el</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.4</mn><annotation encoding="application/x-tex">78.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.2</mn><annotation encoding="application/x-tex">79.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.6</mn><annotation encoding="application/x-tex">75.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.5</mn><annotation encoding="application/x-tex">71.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.8</mn><annotation encoding="application/x-tex">78.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.4</mn><annotation encoding="application/x-tex">78.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.6</mn><annotation encoding="application/x-tex">87.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.6</mn><annotation encoding="application/x-tex">39.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.3</mn><annotation encoding="application/x-tex">92.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">en</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.8</mn><annotation encoding="application/x-tex">92.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.6</mn><annotation encoding="application/x-tex">93.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.4</mn><annotation encoding="application/x-tex">96.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.8</mn><annotation encoding="application/x-tex">93.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.0</mn><annotation encoding="application/x-tex">92.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.8</mn><annotation encoding="application/x-tex">84.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">es</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.6</mn><annotation encoding="application/x-tex">87.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.8</mn><annotation encoding="application/x-tex">78.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.4</mn><annotation encoding="application/x-tex">58.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.2</mn><annotation encoding="application/x-tex">76.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.7</mn><annotation encoding="application/x-tex">65.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.2</mn><annotation encoding="application/x-tex">89.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.2</mn><annotation encoding="application/x-tex">95.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.9</mn><annotation encoding="application/x-tex">77.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.2</mn><annotation encoding="application/x-tex">84.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.8</mn><annotation encoding="application/x-tex">96.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">eu</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.6</mn><annotation encoding="application/x-tex">69.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.4</mn><annotation encoding="application/x-tex">0.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.6</mn><annotation encoding="application/x-tex">63.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.6</mn><annotation encoding="application/x-tex">58.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.9</mn><annotation encoding="application/x-tex">2.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.0</mn><annotation encoding="application/x-tex">50.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.6</mn><annotation encoding="application/x-tex">3.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.8</mn><annotation encoding="application/x-tex">30.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.4</mn><annotation encoding="application/x-tex">96.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.1</mn><annotation encoding="application/x-tex">22.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.1</mn><annotation encoding="application/x-tex">73.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.8</mn><annotation encoding="application/x-tex">41.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">fr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.4</mn><annotation encoding="application/x-tex">84.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.6</mn><annotation encoding="application/x-tex">73.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.8</mn><annotation encoding="application/x-tex">67.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.2</mn><annotation encoding="application/x-tex">19.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.2</mn><annotation encoding="application/x-tex">76.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.0</mn><annotation encoding="application/x-tex">25.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.2</mn><annotation encoding="application/x-tex">83.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.6</mn><annotation encoding="application/x-tex">73.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.3</mn><annotation encoding="application/x-tex">86.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.2</mn><annotation encoding="application/x-tex">95.2</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">gl</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.6</mn><annotation encoding="application/x-tex">75.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.4</mn><annotation encoding="application/x-tex">73.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.8</mn><annotation encoding="application/x-tex">70.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.6</mn><annotation encoding="application/x-tex">61.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.6</mn><annotation encoding="application/x-tex">1.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.4</mn><annotation encoding="application/x-tex">90.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.2</mn><annotation encoding="application/x-tex">72.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.3</mn><annotation encoding="application/x-tex">9.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.2</mn><annotation encoding="application/x-tex">75.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.8</mn><annotation encoding="application/x-tex">18.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">gu</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.6</mn><annotation encoding="application/x-tex">79.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.0</mn><annotation encoding="application/x-tex">62.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.8</mn><annotation encoding="application/x-tex">62.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.9</mn><annotation encoding="application/x-tex">62.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.3</mn><annotation encoding="application/x-tex">63.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.6</mn><annotation encoding="application/x-tex">55.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.4</mn><annotation encoding="application/x-tex">28.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.6</mn><annotation encoding="application/x-tex">83.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.6</mn><annotation encoding="application/x-tex">1.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">hau</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.0</mn><annotation encoding="application/x-tex">60.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.8</mn><annotation encoding="application/x-tex">56.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.1</mn><annotation encoding="application/x-tex">28.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.6</mn><annotation encoding="application/x-tex">18.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.6</mn><annotation encoding="application/x-tex">27.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.2</mn><annotation encoding="application/x-tex">15.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.6</mn><annotation encoding="application/x-tex">9.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.4</mn><annotation encoding="application/x-tex">90.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.4</mn><annotation encoding="application/x-tex">34.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">hi</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.8</mn><annotation encoding="application/x-tex">76.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.0</mn><annotation encoding="application/x-tex">74.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.3</mn><annotation encoding="application/x-tex">68.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.5</mn><annotation encoding="application/x-tex">36.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.2</mn><annotation encoding="application/x-tex">69.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>42.9</mn><annotation encoding="application/x-tex">42.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.2</mn><annotation encoding="application/x-tex">1.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.8</mn><annotation encoding="application/x-tex">82.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">hu</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.6</mn><annotation encoding="application/x-tex">69.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.8</mn><annotation encoding="application/x-tex">66.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.3</mn><annotation encoding="application/x-tex">60.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.5</mn><annotation encoding="application/x-tex">44.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.4</mn><annotation encoding="application/x-tex">64.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.6</mn><annotation encoding="application/x-tex">73.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.6</mn><annotation encoding="application/x-tex">61.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.8</mn><annotation encoding="application/x-tex">76.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.2</mn><annotation encoding="application/x-tex">41.2</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ja</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.6</mn><annotation encoding="application/x-tex">75.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.6</mn><annotation encoding="application/x-tex">69.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.5</mn><annotation encoding="application/x-tex">82.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.1</mn><annotation encoding="application/x-tex">26.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.6</mn><annotation encoding="application/x-tex">79.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.3</mn><annotation encoding="application/x-tex">36.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.2</mn><annotation encoding="application/x-tex">83.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.0</mn><annotation encoding="application/x-tex">63.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.7</mn><annotation encoding="application/x-tex">86.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.7</mn><annotation encoding="application/x-tex">6.7</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">km</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.4</mn><annotation encoding="application/x-tex">66.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.4</mn><annotation encoding="application/x-tex">60.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.2</mn><annotation encoding="application/x-tex">29.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.3</mn><annotation encoding="application/x-tex">17.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.6</mn><annotation encoding="application/x-tex">15.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.8</mn><annotation encoding="application/x-tex">14.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.6</mn><annotation encoding="application/x-tex">11.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.1</mn><annotation encoding="application/x-tex">4.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.5</mn><annotation encoding="application/x-tex">3.5</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ko</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.4</mn><annotation encoding="application/x-tex">68.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.4</mn><annotation encoding="application/x-tex">72.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.3</mn><annotation encoding="application/x-tex">62.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.0</mn><annotation encoding="application/x-tex">41.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.6</mn><annotation encoding="application/x-tex">67.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.6</mn><annotation encoding="application/x-tex">51.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.4</mn><annotation encoding="application/x-tex">86.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.0</mn><annotation encoding="application/x-tex">62.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.8</mn><annotation encoding="application/x-tex">36.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">my</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.8</mn><annotation encoding="application/x-tex">58.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.4</mn><annotation encoding="application/x-tex">48.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.5</mn><annotation encoding="application/x-tex">4.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>42.4</mn><annotation encoding="application/x-tex">42.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.0</mn><annotation encoding="application/x-tex">37.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.2</mn><annotation encoding="application/x-tex">1.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.2</mn><annotation encoding="application/x-tex">53.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.4</mn><annotation encoding="application/x-tex">6.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ru</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.8</mn><annotation encoding="application/x-tex">82.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.2</mn><annotation encoding="application/x-tex">87.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.6</mn><annotation encoding="application/x-tex">84.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.7</mn><annotation encoding="application/x-tex">43.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.2</mn><annotation encoding="application/x-tex">80.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.0</mn><annotation encoding="application/x-tex">58.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.8</mn><annotation encoding="application/x-tex">88.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.2</mn><annotation encoding="application/x-tex">96.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.5</mn><annotation encoding="application/x-tex">97.5</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">sna</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.8</mn><annotation encoding="application/x-tex">48.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.6</mn><annotation encoding="application/x-tex">47.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.5</mn><annotation encoding="application/x-tex">2.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.4</mn><annotation encoding="application/x-tex">24.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.8</mn><annotation encoding="application/x-tex">2.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.4</mn><annotation encoding="application/x-tex">24.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.0</mn><annotation encoding="application/x-tex">94.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.9</mn><annotation encoding="application/x-tex">69.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.4</mn><annotation encoding="application/x-tex">12.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.4</mn><annotation encoding="application/x-tex">2.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">sr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.2</mn><annotation encoding="application/x-tex">73.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.5</mn><annotation encoding="application/x-tex">94.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.7</mn><annotation encoding="application/x-tex">39.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.2</mn><annotation encoding="application/x-tex">61.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.6</mn><annotation encoding="application/x-tex">45.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.8</mn><annotation encoding="application/x-tex">2.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.3</mn><annotation encoding="application/x-tex">86.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.6</mn><annotation encoding="application/x-tex">77.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">sw</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.8</mn><annotation encoding="application/x-tex">80.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.7</mn><annotation encoding="application/x-tex">80.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.5</mn><annotation encoding="application/x-tex">61.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.2</mn><annotation encoding="application/x-tex">62.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.4</mn><annotation encoding="application/x-tex">0.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.6</mn><annotation encoding="application/x-tex">27.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.6</mn><annotation encoding="application/x-tex">65.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.4</mn><annotation encoding="application/x-tex">4.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.8</mn><annotation encoding="application/x-tex">36.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.4</mn><annotation encoding="application/x-tex">84.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.2</mn><annotation encoding="application/x-tex">8.2</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ta</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.6</mn><annotation encoding="application/x-tex">75.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.2</mn><annotation encoding="application/x-tex">77.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.2</mn><annotation encoding="application/x-tex">22.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.9</mn><annotation encoding="application/x-tex">58.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.2</mn><annotation encoding="application/x-tex">21.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.0</mn><annotation encoding="application/x-tex">58.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.2</mn><annotation encoding="application/x-tex">29.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.7</mn><annotation encoding="application/x-tex">11.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.6</mn><annotation encoding="application/x-tex">87.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.8</mn><annotation encoding="application/x-tex">2.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">te</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.2</mn><annotation encoding="application/x-tex">75.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.6</mn><annotation encoding="application/x-tex">75.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.9</mn><annotation encoding="application/x-tex">46.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.5</mn><annotation encoding="application/x-tex">69.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.2</mn><annotation encoding="application/x-tex">40.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.4</mn><annotation encoding="application/x-tex">68.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.3</mn><annotation encoding="application/x-tex">19.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.8</mn><annotation encoding="application/x-tex">60.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.8</mn><annotation encoding="application/x-tex">50.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">th</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.6</mn><annotation encoding="application/x-tex">67.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.1</mn><annotation encoding="application/x-tex">35.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.3</mn><annotation encoding="application/x-tex">41.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.8</mn><annotation encoding="application/x-tex">36.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.8</mn><annotation encoding="application/x-tex">44.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.8</mn><annotation encoding="application/x-tex">46.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.9</mn><annotation encoding="application/x-tex">75.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.7</mn><annotation encoding="application/x-tex">86.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.8</mn><annotation encoding="application/x-tex">8.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ur</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.8</mn><annotation encoding="application/x-tex">82.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.4</mn><annotation encoding="application/x-tex">0.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.6</mn><annotation encoding="application/x-tex">81.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.1</mn><annotation encoding="application/x-tex">28.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.4</mn><annotation encoding="application/x-tex">0.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.9</mn><annotation encoding="application/x-tex">24.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.4</mn><annotation encoding="application/x-tex">64.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.4</mn><annotation encoding="application/x-tex">52.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.2</mn><annotation encoding="application/x-tex">89.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.4</mn><annotation encoding="application/x-tex">0.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">vi</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.2</mn><annotation encoding="application/x-tex">77.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.8</mn><annotation encoding="application/x-tex">78.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.5</mn><annotation encoding="application/x-tex">67.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.6</mn><annotation encoding="application/x-tex">67.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.8</mn><annotation encoding="application/x-tex">68.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.0</mn><annotation encoding="application/x-tex">53.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.4</mn><annotation encoding="application/x-tex">88.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.6</mn><annotation encoding="application/x-tex">29.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">wol</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.2</mn><annotation encoding="application/x-tex">17.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.0</mn><annotation encoding="application/x-tex">14.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.8</mn><annotation encoding="application/x-tex">20.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.6</mn><annotation encoding="application/x-tex">4.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.2</mn><annotation encoding="application/x-tex">11.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.4</mn><annotation encoding="application/x-tex">4.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.4</mn><annotation encoding="application/x-tex">6.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.6</mn><annotation encoding="application/x-tex">3.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.0</mn><annotation encoding="application/x-tex">64.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.2</mn><annotation encoding="application/x-tex">1.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.0</mn><annotation encoding="application/x-tex">57.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.2</mn><annotation encoding="application/x-tex">7.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">xho</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.4</mn><annotation encoding="application/x-tex">46.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.2</mn><annotation encoding="application/x-tex">43.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.2</mn><annotation encoding="application/x-tex">21.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.4</mn><annotation encoding="application/x-tex">29.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.7</mn><annotation encoding="application/x-tex">17.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.7</mn><annotation encoding="application/x-tex">25.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.9</mn><annotation encoding="application/x-tex">2.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.8</mn><annotation encoding="application/x-tex">93.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.1</mn><annotation encoding="application/x-tex">2.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.1</mn><annotation encoding="application/x-tex">87.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.7</mn><annotation encoding="application/x-tex">21.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">yor</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.0</mn><annotation encoding="application/x-tex">50.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.0</mn><annotation encoding="application/x-tex">54.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.0</mn><annotation encoding="application/x-tex">52.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.9</mn><annotation encoding="application/x-tex">25.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.4</mn><annotation encoding="application/x-tex">26.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.2</mn><annotation encoding="application/x-tex">1.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.3</mn><annotation encoding="application/x-tex">44.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.2</mn><annotation encoding="application/x-tex">1.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.2</mn><annotation encoding="application/x-tex">32.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">zh</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.6</mn><annotation encoding="application/x-tex">73.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.8</mn><annotation encoding="application/x-tex">76.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.8</mn><annotation encoding="application/x-tex">98.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.7</mn><annotation encoding="application/x-tex">79.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.2</mn><annotation encoding="application/x-tex">1.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.4</mn><annotation encoding="application/x-tex">84.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.2</mn><annotation encoding="application/x-tex">3.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.2</mn><annotation encoding="application/x-tex">95.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.4</mn><annotation encoding="application/x-tex">84.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.6</mn><annotation encoding="application/x-tex">94.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">zul</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.8</mn><annotation encoding="application/x-tex">48.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.4</mn><annotation encoding="application/x-tex">48.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.5</mn><annotation encoding="application/x-tex">99.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.8</mn><annotation encoding="application/x-tex">17.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.0</mn><annotation encoding="application/x-tex">19.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.4</mn><annotation encoding="application/x-tex">16.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.0</mn><annotation encoding="application/x-tex">22.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.9</mn><annotation encoding="application/x-tex">83.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.7</mn><annotation encoding="application/x-tex">3.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.9</mn><annotation encoding="application/x-tex">82.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.6</mn><annotation encoding="application/x-tex">19.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.4</mn><annotation encoding="application/x-tex">0.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Avg</strong></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟕𝟏.𝟓</mn><annotation encoding="application/x-tex">\mathbf{71.5}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.6</mn><annotation encoding="application/x-tex">3.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.7</mn><annotation encoding="application/x-tex">68.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟗𝟔.𝟔</mn><annotation encoding="application/x-tex">\mathbf{96.6}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.5</mn><annotation encoding="application/x-tex">53.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.9</mn><annotation encoding="application/x-tex">32.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.4</mn><annotation encoding="application/x-tex">52.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.8</mn><annotation encoding="application/x-tex">35.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.8</mn><annotation encoding="application/x-tex">51.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.4</mn><annotation encoding="application/x-tex">94.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.4</mn><annotation encoding="application/x-tex">39.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.1</mn><annotation encoding="application/x-tex">88.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.1</mn><annotation encoding="application/x-tex">65.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.5</mn><annotation encoding="application/x-tex">35.5</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Std</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.2</mn><annotation encoding="application/x-tex">15.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.8</mn><annotation encoding="application/x-tex">16.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.5</mn><annotation encoding="application/x-tex">14.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.5</mn><annotation encoding="application/x-tex">9.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.4</mn><annotation encoding="application/x-tex">25.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.1</mn><annotation encoding="application/x-tex">25.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.8</mn><annotation encoding="application/x-tex">25.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.8</mn><annotation encoding="application/x-tex">26.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.6</mn><annotation encoding="application/x-tex">34.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.1</mn><annotation encoding="application/x-tex">32.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.7</mn><annotation encoding="application/x-tex">23.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.3</mn><annotation encoding="application/x-tex">31.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.1</mn><annotation encoding="application/x-tex">40.1</annotation></semantics></math></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 6: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>PolyMath (medium)</strong> (18 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<thead>
<tr>
<th style="text-align: left;">Language</th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya En-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya L2-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></th>
<th style="text-align: center;"><table>
<caption>Table 6: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>PolyMath (medium)</strong> (18 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(user prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 6: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>PolyMath (medium)</strong> (18 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(thinking prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><span class="smallcaps">M-Thinker-7B</span></th>
<th style="text-align: center;"><span class="smallcaps">Magistral-Small-24B</span></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-3</span>(lr)<span>4-5</span>(lr)<span>6-7</span>(lr)<span>8-9</span>(lr)<span>10-11</span>(lr)<span>12-13</span>(lr)<span>14-15</span></td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
</tr>
<tr>
<td style="text-align: left;">ar</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.2</mn><annotation encoding="application/x-tex">55.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.5</mn><annotation encoding="application/x-tex">39.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.8</mn><annotation encoding="application/x-tex">96.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.2</mn><annotation encoding="application/x-tex">77.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.4</mn><annotation encoding="application/x-tex">78.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.4</mn><annotation encoding="application/x-tex">62.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.8</mn><annotation encoding="application/x-tex">96.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.4</mn><annotation encoding="application/x-tex">63.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.4</mn><annotation encoding="application/x-tex">85.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.0</mn><annotation encoding="application/x-tex">60.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">bn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.6</mn><annotation encoding="application/x-tex">49.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.8</mn><annotation encoding="application/x-tex">26.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.4</mn><annotation encoding="application/x-tex">66.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.2</mn><annotation encoding="application/x-tex">67.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.2</mn><annotation encoding="application/x-tex">43.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.0</mn><annotation encoding="application/x-tex">92.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.4</mn><annotation encoding="application/x-tex">50.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.4</mn><annotation encoding="application/x-tex">22.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.4</mn><annotation encoding="application/x-tex">2.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">de</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.8</mn><annotation encoding="application/x-tex">50.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.5</mn><annotation encoding="application/x-tex">39.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.0</mn><annotation encoding="application/x-tex">79.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.6</mn><annotation encoding="application/x-tex">73.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.2</mn><annotation encoding="application/x-tex">95.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.6</mn><annotation encoding="application/x-tex">65.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.2</mn><annotation encoding="application/x-tex">31.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.8</mn><annotation encoding="application/x-tex">96.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">en</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.4</mn><annotation encoding="application/x-tex">52.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.0</mn><annotation encoding="application/x-tex">55.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.0</mn><annotation encoding="application/x-tex">64.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.3</mn><annotation encoding="application/x-tex">56.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.4</mn><annotation encoding="application/x-tex">66.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.0</mn><annotation encoding="application/x-tex">71.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.1</mn><annotation encoding="application/x-tex">91.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.6</mn><annotation encoding="application/x-tex">53.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">es</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.2</mn><annotation encoding="application/x-tex">55.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.0</mn><annotation encoding="application/x-tex">40.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.6</mn><annotation encoding="application/x-tex">89.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.8</mn><annotation encoding="application/x-tex">79.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.8</mn><annotation encoding="application/x-tex">76.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.8</mn><annotation encoding="application/x-tex">72.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.2</mn><annotation encoding="application/x-tex">91.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.8</mn><annotation encoding="application/x-tex">68.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.9</mn><annotation encoding="application/x-tex">17.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.8</mn><annotation encoding="application/x-tex">87.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">fr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.6</mn><annotation encoding="application/x-tex">49.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.8</mn><annotation encoding="application/x-tex">40.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.2</mn><annotation encoding="application/x-tex">75.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.2</mn><annotation encoding="application/x-tex">75.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.8</mn><annotation encoding="application/x-tex">72.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.8</mn><annotation encoding="application/x-tex">96.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.1</mn><annotation encoding="application/x-tex">66.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.3</mn><annotation encoding="application/x-tex">15.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.9</mn><annotation encoding="application/x-tex">58.9</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">id</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.6</mn><annotation encoding="application/x-tex">51.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.6</mn><annotation encoding="application/x-tex">45.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.2</mn><annotation encoding="application/x-tex">95.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.6</mn><annotation encoding="application/x-tex">76.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.6</mn><annotation encoding="application/x-tex">77.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.8</mn><annotation encoding="application/x-tex">72.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.3</mn><annotation encoding="application/x-tex">65.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.7</mn><annotation encoding="application/x-tex">92.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.6</mn><annotation encoding="application/x-tex">25.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.2</mn><annotation encoding="application/x-tex">19.2</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">it</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.0</mn><annotation encoding="application/x-tex">48.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.2</mn><annotation encoding="application/x-tex">39.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.4</mn><annotation encoding="application/x-tex">94.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.4</mn><annotation encoding="application/x-tex">74.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.4</mn><annotation encoding="application/x-tex">74.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.8</mn><annotation encoding="application/x-tex">68.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.8</mn><annotation encoding="application/x-tex">96.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.8</mn><annotation encoding="application/x-tex">71.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.8</mn><annotation encoding="application/x-tex">16.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.4</mn><annotation encoding="application/x-tex">66.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ja</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.0</mn><annotation encoding="application/x-tex">48.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.2</mn><annotation encoding="application/x-tex">30.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.8</mn><annotation encoding="application/x-tex">76.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.8</mn><annotation encoding="application/x-tex">72.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.6</mn><annotation encoding="application/x-tex">57.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.9</mn><annotation encoding="application/x-tex">66.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.2</mn><annotation encoding="application/x-tex">31.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.2</mn><annotation encoding="application/x-tex">35.2</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ko</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.1</mn><annotation encoding="application/x-tex">52.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.0</mn><annotation encoding="application/x-tex">40.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.8</mn><annotation encoding="application/x-tex">72.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.4</mn><annotation encoding="application/x-tex">58.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.6</mn><annotation encoding="application/x-tex">61.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.6</mn><annotation encoding="application/x-tex">41.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.4</mn><annotation encoding="application/x-tex">2.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ms</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.1</mn><annotation encoding="application/x-tex">52.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.8</mn><annotation encoding="application/x-tex">43.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.8</mn><annotation encoding="application/x-tex">92.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.2</mn><annotation encoding="application/x-tex">75.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.4</mn><annotation encoding="application/x-tex">74.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.6</mn><annotation encoding="application/x-tex">29.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.4</mn><annotation encoding="application/x-tex">6.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">pt</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.3</mn><annotation encoding="application/x-tex">53.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.8</mn><annotation encoding="application/x-tex">32.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.7</mn><annotation encoding="application/x-tex">87.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.6</mn><annotation encoding="application/x-tex">76.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.4</mn><annotation encoding="application/x-tex">70.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.8</mn><annotation encoding="application/x-tex">92.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.3</mn><annotation encoding="application/x-tex">68.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.1</mn><annotation encoding="application/x-tex">21.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.9</mn><annotation encoding="application/x-tex">91.9</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ru</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.0</mn><annotation encoding="application/x-tex">55.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.0</mn><annotation encoding="application/x-tex">39.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.4</mn><annotation encoding="application/x-tex">70.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.2</mn><annotation encoding="application/x-tex">75.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.4</mn><annotation encoding="application/x-tex">70.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.6</mn><annotation encoding="application/x-tex">69.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.2</mn><annotation encoding="application/x-tex">35.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.0</mn><annotation encoding="application/x-tex">48.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">sw</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.8</mn><annotation encoding="application/x-tex">46.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.0</mn><annotation encoding="application/x-tex">36.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>42.4</mn><annotation encoding="application/x-tex">42.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.2</mn><annotation encoding="application/x-tex">67.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.4</mn><annotation encoding="application/x-tex">18.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.6</mn><annotation encoding="application/x-tex">25.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.2</mn><annotation encoding="application/x-tex">35.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.4</mn><annotation encoding="application/x-tex">2.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.9</mn><annotation encoding="application/x-tex">14.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.7</mn><annotation encoding="application/x-tex">15.7</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">te</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.2</mn><annotation encoding="application/x-tex">45.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.3</mn><annotation encoding="application/x-tex">28.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.2</mn><annotation encoding="application/x-tex">55.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.6</mn><annotation encoding="application/x-tex">2.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.8</mn><annotation encoding="application/x-tex">60.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.0</mn><annotation encoding="application/x-tex">32.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.8</mn><annotation encoding="application/x-tex">96.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.5</mn><annotation encoding="application/x-tex">45.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.5</mn><annotation encoding="application/x-tex">16.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.3</mn><annotation encoding="application/x-tex">27.3</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">th</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.6</mn><annotation encoding="application/x-tex">51.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.6</mn><annotation encoding="application/x-tex">30.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.8</mn><annotation encoding="application/x-tex">68.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.2</mn><annotation encoding="application/x-tex">67.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.0</mn><annotation encoding="application/x-tex">92.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.8</mn><annotation encoding="application/x-tex">61.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.9</mn><annotation encoding="application/x-tex">95.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.0</mn><annotation encoding="application/x-tex">36.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.8</mn><annotation encoding="application/x-tex">52.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">vi</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.7</mn><annotation encoding="application/x-tex">53.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.5</mn><annotation encoding="application/x-tex">38.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.5</mn><annotation encoding="application/x-tex">97.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.4</mn><annotation encoding="application/x-tex">74.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.4</mn><annotation encoding="application/x-tex">78.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.0</mn><annotation encoding="application/x-tex">64.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.4</mn><annotation encoding="application/x-tex">94.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.2</mn><annotation encoding="application/x-tex">43.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.4</mn><annotation encoding="application/x-tex">14.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">zh</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.2</mn><annotation encoding="application/x-tex">51.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.1</mn><annotation encoding="application/x-tex">36.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.8</mn><annotation encoding="application/x-tex">95.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.0</mn><annotation encoding="application/x-tex">64.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.2</mn><annotation encoding="application/x-tex">70.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.8</mn><annotation encoding="application/x-tex">72.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.4</mn><annotation encoding="application/x-tex">70.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.0</mn><annotation encoding="application/x-tex">64.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.6</mn><annotation encoding="application/x-tex">21.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Avg</strong></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.2</mn><annotation encoding="application/x-tex">51.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.8</mn><annotation encoding="application/x-tex">5.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.9</mn><annotation encoding="application/x-tex">37.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟗𝟑.𝟑</mn><annotation encoding="application/x-tex">\mathbf{93.3}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟕𝟐.𝟑</mn><annotation encoding="application/x-tex">\mathbf{72.3}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.8</mn><annotation encoding="application/x-tex">5.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.9</mn><annotation encoding="application/x-tex">71.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.1</mn><annotation encoding="application/x-tex">61.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.2</mn><annotation encoding="application/x-tex">89.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.0</mn><annotation encoding="application/x-tex">63.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.0</mn><annotation encoding="application/x-tex">87.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.0</mn><annotation encoding="application/x-tex">32.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.5</mn><annotation encoding="application/x-tex">41.5</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Std</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.8</mn><annotation encoding="application/x-tex">2.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.9</mn><annotation encoding="application/x-tex">22.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.5</mn><annotation encoding="application/x-tex">6.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.8</mn><annotation encoding="application/x-tex">12.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.2</mn><annotation encoding="application/x-tex">6.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.9</mn><annotation encoding="application/x-tex">22.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.6</mn><annotation encoding="application/x-tex">22.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.9</mn><annotation encoding="application/x-tex">14.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.8</mn><annotation encoding="application/x-tex">16.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.4</mn><annotation encoding="application/x-tex">9.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.6</mn><annotation encoding="application/x-tex">29.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.9</mn><annotation encoding="application/x-tex">14.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.0</mn><annotation encoding="application/x-tex">34.0</annotation></semantics></math></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 7: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>PolyMath (high)</strong> (18 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<thead>
<tr>
<th style="text-align: left;">Language</th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya En-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya L2-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></th>
<th style="text-align: center;"><table>
<caption>Table 7: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>PolyMath (high)</strong> (18 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(user prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 7: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>PolyMath (high)</strong> (18 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(thinking prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><span class="smallcaps">M-Thinker-7B</span></th>
<th style="text-align: center;"><span class="smallcaps">Magistral-Small-24B</span></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-3</span>(lr)<span>4-5</span>(lr)<span>6-7</span>(lr)<span>8-9</span>(lr)<span>10-11</span>(lr)<span>12-13</span>(lr)<span>14-15</span></td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
</tr>
<tr>
<td style="text-align: left;">ar</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.2</mn><annotation encoding="application/x-tex">27.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.8</mn><annotation encoding="application/x-tex">16.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.9</mn><annotation encoding="application/x-tex">52.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.6</mn><annotation encoding="application/x-tex">53.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.8</mn><annotation encoding="application/x-tex">32.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.2</mn><annotation encoding="application/x-tex">95.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.8</mn><annotation encoding="application/x-tex">40.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.0</mn><annotation encoding="application/x-tex">92.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.8</mn><annotation encoding="application/x-tex">48.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">bn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.4</mn><annotation encoding="application/x-tex">26.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.4</mn><annotation encoding="application/x-tex">10.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.8</mn><annotation encoding="application/x-tex">44.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.6</mn><annotation encoding="application/x-tex">1.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.6</mn><annotation encoding="application/x-tex">41.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.6</mn><annotation encoding="application/x-tex">1.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.0</mn><annotation encoding="application/x-tex">21.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.7</mn><annotation encoding="application/x-tex">92.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.6</mn><annotation encoding="application/x-tex">22.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.0</mn><annotation encoding="application/x-tex">24.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">de</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.2</mn><annotation encoding="application/x-tex">31.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.4</mn><annotation encoding="application/x-tex">18.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.0</mn><annotation encoding="application/x-tex">48.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.8</mn><annotation encoding="application/x-tex">56.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.0</mn><annotation encoding="application/x-tex">40.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.6</mn><annotation encoding="application/x-tex">93.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.0</mn><annotation encoding="application/x-tex">40.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.2</mn><annotation encoding="application/x-tex">15.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.8</mn><annotation encoding="application/x-tex">96.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">en</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.4</mn><annotation encoding="application/x-tex">24.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.6</mn><annotation encoding="application/x-tex">26.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.4</mn><annotation encoding="application/x-tex">34.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.9</mn><annotation encoding="application/x-tex">31.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.4</mn><annotation encoding="application/x-tex">30.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.9</mn><annotation encoding="application/x-tex">52.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.8</mn><annotation encoding="application/x-tex">40.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">es</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.0</mn><annotation encoding="application/x-tex">29.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.6</mn><annotation encoding="application/x-tex">13.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.2</mn><annotation encoding="application/x-tex">79.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.0</mn><annotation encoding="application/x-tex">52.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.4</mn><annotation encoding="application/x-tex">50.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.3</mn><annotation encoding="application/x-tex">46.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.9</mn><annotation encoding="application/x-tex">95.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.6</mn><annotation encoding="application/x-tex">45.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.8</mn><annotation encoding="application/x-tex">12.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.6</mn><annotation encoding="application/x-tex">89.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">fr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.4</mn><annotation encoding="application/x-tex">25.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.6</mn><annotation encoding="application/x-tex">21.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.2</mn><annotation encoding="application/x-tex">51.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.6</mn><annotation encoding="application/x-tex">41.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.6</mn><annotation encoding="application/x-tex">93.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.2</mn><annotation encoding="application/x-tex">43.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.6</mn><annotation encoding="application/x-tex">18.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.4</mn><annotation encoding="application/x-tex">73.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">id</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.0</mn><annotation encoding="application/x-tex">25.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.6</mn><annotation encoding="application/x-tex">14.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.6</mn><annotation encoding="application/x-tex">61.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.0</mn><annotation encoding="application/x-tex">48.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.6</mn><annotation encoding="application/x-tex">45.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.4</mn><annotation encoding="application/x-tex">78.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.8</mn><annotation encoding="application/x-tex">36.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.7</mn><annotation encoding="application/x-tex">5.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.1</mn><annotation encoding="application/x-tex">33.1</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">it</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.7</mn><annotation encoding="application/x-tex">31.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.4</mn><annotation encoding="application/x-tex">17.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.2</mn><annotation encoding="application/x-tex">55.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.6</mn><annotation encoding="application/x-tex">41.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.6</mn><annotation encoding="application/x-tex">93.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>42.7</mn><annotation encoding="application/x-tex">42.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.2</mn><annotation encoding="application/x-tex">15.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ja</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.9</mn><annotation encoding="application/x-tex">27.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.7</mn><annotation encoding="application/x-tex">10.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.0</mn><annotation encoding="application/x-tex">52.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.6</mn><annotation encoding="application/x-tex">53.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.2</mn><annotation encoding="application/x-tex">31.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.8</mn><annotation encoding="application/x-tex">92.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.6</mn><annotation encoding="application/x-tex">37.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.9</mn><annotation encoding="application/x-tex">12.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.6</mn><annotation encoding="application/x-tex">26.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ko</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.7</mn><annotation encoding="application/x-tex">22.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.2</mn><annotation encoding="application/x-tex">14.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.5</mn><annotation encoding="application/x-tex">54.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.6</mn><annotation encoding="application/x-tex">51.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.8</mn><annotation encoding="application/x-tex">20.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.2</mn><annotation encoding="application/x-tex">38.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.6</mn><annotation encoding="application/x-tex">21.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.4</mn><annotation encoding="application/x-tex">2.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ms</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.2</mn><annotation encoding="application/x-tex">24.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.5</mn><annotation encoding="application/x-tex">18.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.4</mn><annotation encoding="application/x-tex">90.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.6</mn><annotation encoding="application/x-tex">57.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.0</mn><annotation encoding="application/x-tex">54.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.4</mn><annotation encoding="application/x-tex">38.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.2</mn><annotation encoding="application/x-tex">91.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.0</mn><annotation encoding="application/x-tex">39.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.7</mn><annotation encoding="application/x-tex">5.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.2</mn><annotation encoding="application/x-tex">19.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">pt</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.7</mn><annotation encoding="application/x-tex">26.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.2</mn><annotation encoding="application/x-tex">14.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.8</mn><annotation encoding="application/x-tex">90.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.2</mn><annotation encoding="application/x-tex">59.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.6</mn><annotation encoding="application/x-tex">54.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.6</mn><annotation encoding="application/x-tex">45.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.8</mn><annotation encoding="application/x-tex">88.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.8</mn><annotation encoding="application/x-tex">45.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.3</mn><annotation encoding="application/x-tex">98.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.2</mn><annotation encoding="application/x-tex">27.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.6</mn><annotation encoding="application/x-tex">93.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ru</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.7</mn><annotation encoding="application/x-tex">31.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.2</mn><annotation encoding="application/x-tex">19.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.8</mn><annotation encoding="application/x-tex">56.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.2</mn><annotation encoding="application/x-tex">55.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.4</mn><annotation encoding="application/x-tex">46.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>42.0</mn><annotation encoding="application/x-tex">42.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.6</mn><annotation encoding="application/x-tex">22.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.7</mn><annotation encoding="application/x-tex">34.7</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">sw</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.9</mn><annotation encoding="application/x-tex">30.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.6</mn><annotation encoding="application/x-tex">15.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.4</mn><annotation encoding="application/x-tex">70.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.6</mn><annotation encoding="application/x-tex">49.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.8</mn><annotation encoding="application/x-tex">48.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.8</mn><annotation encoding="application/x-tex">8.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.4</mn><annotation encoding="application/x-tex">30.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.1</mn><annotation encoding="application/x-tex">8.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.0</mn><annotation encoding="application/x-tex">13.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">te</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.2</mn><annotation encoding="application/x-tex">24.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.5</mn><annotation encoding="application/x-tex">7.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.6</mn><annotation encoding="application/x-tex">37.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.0</mn><annotation encoding="application/x-tex">36.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.2</mn><annotation encoding="application/x-tex">3.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.2</mn><annotation encoding="application/x-tex">95.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.0</mn><annotation encoding="application/x-tex">16.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.7</mn><annotation encoding="application/x-tex">6.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.7</mn><annotation encoding="application/x-tex">23.7</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">th</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.2</mn><annotation encoding="application/x-tex">23.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.7</mn><annotation encoding="application/x-tex">10.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.2</mn><annotation encoding="application/x-tex">47.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.5</mn><annotation encoding="application/x-tex">43.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.4</mn><annotation encoding="application/x-tex">34.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.6</mn><annotation encoding="application/x-tex">89.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.4</mn><annotation encoding="application/x-tex">36.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.1</mn><annotation encoding="application/x-tex">17.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.4</mn><annotation encoding="application/x-tex">24.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">vi</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.2</mn><annotation encoding="application/x-tex">27.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.3</mn><annotation encoding="application/x-tex">20.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.8</mn><annotation encoding="application/x-tex">52.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.4</mn><annotation encoding="application/x-tex">58.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.0</mn><annotation encoding="application/x-tex">44.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.8</mn><annotation encoding="application/x-tex">40.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.4</mn><annotation encoding="application/x-tex">22.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">zh</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.6</mn><annotation encoding="application/x-tex">25.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.6</mn><annotation encoding="application/x-tex">11.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.2</mn><annotation encoding="application/x-tex">94.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.3</mn><annotation encoding="application/x-tex">36.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.7</mn><annotation encoding="application/x-tex">36.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.8</mn><annotation encoding="application/x-tex">36.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.4</mn><annotation encoding="application/x-tex">94.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.0</mn><annotation encoding="application/x-tex">40.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.0</mn><annotation encoding="application/x-tex">44.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.4</mn><annotation encoding="application/x-tex">52.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Avg</strong></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.9</mn><annotation encoding="application/x-tex">26.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.5</mn><annotation encoding="application/x-tex">5.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.6</mn><annotation encoding="application/x-tex">15.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟗𝟓.𝟐</mn><annotation encoding="application/x-tex">\mathbf{95.2}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟓𝟎.𝟐</mn><annotation encoding="application/x-tex">\mathbf{50.2}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.7</mn><annotation encoding="application/x-tex">5.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.3</mn><annotation encoding="application/x-tex">49.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.8</mn><annotation encoding="application/x-tex">5.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.3</mn><annotation encoding="application/x-tex">34.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.2</mn><annotation encoding="application/x-tex">89.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.4</mn><annotation encoding="application/x-tex">37.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.7</mn><annotation encoding="application/x-tex">88.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.1</mn><annotation encoding="application/x-tex">21.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.8</mn><annotation encoding="application/x-tex">41.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Std</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.8</mn><annotation encoding="application/x-tex">2.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.7</mn><annotation encoding="application/x-tex">22.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.6</mn><annotation encoding="application/x-tex">4.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.9</mn><annotation encoding="application/x-tex">7.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.5</mn><annotation encoding="application/x-tex">7.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.7</mn><annotation encoding="application/x-tex">22.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.8</mn><annotation encoding="application/x-tex">7.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.7</mn><annotation encoding="application/x-tex">22.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.4</mn><annotation encoding="application/x-tex">11.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.1</mn><annotation encoding="application/x-tex">15.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.1</mn><annotation encoding="application/x-tex">10.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.4</mn><annotation encoding="application/x-tex">29.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.0</mn><annotation encoding="application/x-tex">34.0</annotation></semantics></math></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 8: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>PolyMath (top)</strong> (18 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<thead>
<tr>
<th style="text-align: left;">Language</th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya En-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya L2-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></th>
<th style="text-align: center;"><table>
<caption>Table 8: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>PolyMath (top)</strong> (18 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(user prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 8: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>PolyMath (top)</strong> (18 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(thinking prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><span class="smallcaps">M-Thinker-7B</span></th>
<th style="text-align: center;"><span class="smallcaps">Magistral-Small-24B</span></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-3</span>(lr)<span>4-5</span>(lr)<span>6-7</span>(lr)<span>8-9</span>(lr)<span>10-11</span>(lr)<span>12-13</span>(lr)<span>14-15</span></td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
</tr>
<tr>
<td style="text-align: left;">ar</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.5</mn><annotation encoding="application/x-tex">10.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.7</mn><annotation encoding="application/x-tex">1.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.1</mn><annotation encoding="application/x-tex">31.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.0</mn><annotation encoding="application/x-tex">28.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.6</mn><annotation encoding="application/x-tex">21.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.8</mn><annotation encoding="application/x-tex">24.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.4</mn><annotation encoding="application/x-tex">90.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.6</mn><annotation encoding="application/x-tex">29.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">bn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.2</mn><annotation encoding="application/x-tex">7.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.1</mn><annotation encoding="application/x-tex">27.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.5</mn><annotation encoding="application/x-tex">2.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.8</mn><annotation encoding="application/x-tex">28.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.2</mn><annotation encoding="application/x-tex">91.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.0</mn><annotation encoding="application/x-tex">16.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.4</mn><annotation encoding="application/x-tex">10.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.2</mn><annotation encoding="application/x-tex">3.2</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">de</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.7</mn><annotation encoding="application/x-tex">5.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.2</mn><annotation encoding="application/x-tex">3.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.4</mn><annotation encoding="application/x-tex">26.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.8</mn><annotation encoding="application/x-tex">28.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.0</mn><annotation encoding="application/x-tex">24.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.2</mn><annotation encoding="application/x-tex">95.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.4</mn><annotation encoding="application/x-tex">24.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.0</mn><annotation encoding="application/x-tex">8.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">en</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.0</mn><annotation encoding="application/x-tex">5.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.5</mn><annotation encoding="application/x-tex">2.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.8</mn><annotation encoding="application/x-tex">9.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.3</mn><annotation encoding="application/x-tex">8.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.6</mn><annotation encoding="application/x-tex">9.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.4</mn><annotation encoding="application/x-tex">30.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.4</mn><annotation encoding="application/x-tex">22.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">es</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.7</mn><annotation encoding="application/x-tex">5.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.3</mn><annotation encoding="application/x-tex">90.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.4</mn><annotation encoding="application/x-tex">27.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.8</mn><annotation encoding="application/x-tex">24.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.8</mn><annotation encoding="application/x-tex">20.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.4</mn><annotation encoding="application/x-tex">86.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.4</mn><annotation encoding="application/x-tex">26.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.5</mn><annotation encoding="application/x-tex">6.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.5</mn><annotation encoding="application/x-tex">93.5</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">fr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.2</mn><annotation encoding="application/x-tex">3.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.1</mn><annotation encoding="application/x-tex">4.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.6</mn><annotation encoding="application/x-tex">30.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.4</mn><annotation encoding="application/x-tex">30.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.4</mn><annotation encoding="application/x-tex">22.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.6</mn><annotation encoding="application/x-tex">85.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.2</mn><annotation encoding="application/x-tex">25.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.6</mn><annotation encoding="application/x-tex">13.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.6</mn><annotation encoding="application/x-tex">77.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">id</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.5</mn><annotation encoding="application/x-tex">6.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.0</mn><annotation encoding="application/x-tex">92.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.0</mn><annotation encoding="application/x-tex">28.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.4</mn><annotation encoding="application/x-tex">30.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.4</mn><annotation encoding="application/x-tex">26.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.8</mn><annotation encoding="application/x-tex">80.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.1</mn><annotation encoding="application/x-tex">22.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.3</mn><annotation encoding="application/x-tex">7.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.7</mn><annotation encoding="application/x-tex">38.7</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">it</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.5</mn><annotation encoding="application/x-tex">2.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.1</mn><annotation encoding="application/x-tex">4.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.0</mn><annotation encoding="application/x-tex">25.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.6</mn><annotation encoding="application/x-tex">29.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.2</mn><annotation encoding="application/x-tex">15.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.8</mn><annotation encoding="application/x-tex">96.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.4</mn><annotation encoding="application/x-tex">27.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.8</mn><annotation encoding="application/x-tex">8.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.4</mn><annotation encoding="application/x-tex">66.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ja</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.3</mn><annotation encoding="application/x-tex">8.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.6</mn><annotation encoding="application/x-tex">1.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.5</mn><annotation encoding="application/x-tex">35.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.6</mn><annotation encoding="application/x-tex">29.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.2</mn><annotation encoding="application/x-tex">11.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.2</mn><annotation encoding="application/x-tex">95.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.8</mn><annotation encoding="application/x-tex">26.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.4</mn><annotation encoding="application/x-tex">22.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ko</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.2</mn><annotation encoding="application/x-tex">4.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.5</mn><annotation encoding="application/x-tex">2.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.8</mn><annotation encoding="application/x-tex">96.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.8</mn><annotation encoding="application/x-tex">24.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.4</mn><annotation encoding="application/x-tex">30.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.8</mn><annotation encoding="application/x-tex">8.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.3</mn><annotation encoding="application/x-tex">22.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.8</mn><annotation encoding="application/x-tex">8.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.2</mn><annotation encoding="application/x-tex">3.2</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ms</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.8</mn><annotation encoding="application/x-tex">5.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.4</mn><annotation encoding="application/x-tex">94.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.0</mn><annotation encoding="application/x-tex">32.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.2</mn><annotation encoding="application/x-tex">31.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.0</mn><annotation encoding="application/x-tex">16.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.8</mn><annotation encoding="application/x-tex">88.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.1</mn><annotation encoding="application/x-tex">27.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.7</mn><annotation encoding="application/x-tex">10.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.0</mn><annotation encoding="application/x-tex">9.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.5</mn><annotation encoding="application/x-tex">11.5</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">pt</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.1</mn><annotation encoding="application/x-tex">8.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.6</mn><annotation encoding="application/x-tex">89.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.2</mn><annotation encoding="application/x-tex">27.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.4</mn><annotation encoding="application/x-tex">29.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.2</mn><annotation encoding="application/x-tex">19.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.2</mn><annotation encoding="application/x-tex">91.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.6</mn><annotation encoding="application/x-tex">25.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.8</mn><annotation encoding="application/x-tex">9.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.6</mn><annotation encoding="application/x-tex">92.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ru</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.9</mn><annotation encoding="application/x-tex">4.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.6</mn><annotation encoding="application/x-tex">1.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.8</mn><annotation encoding="application/x-tex">96.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.4</mn><annotation encoding="application/x-tex">22.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.9</mn><annotation encoding="application/x-tex">33.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.2</mn><annotation encoding="application/x-tex">23.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.2</mn><annotation encoding="application/x-tex">91.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.2</mn><annotation encoding="application/x-tex">32.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.8</mn><annotation encoding="application/x-tex">8.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.6</mn><annotation encoding="application/x-tex">49.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">sw</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.7</mn><annotation encoding="application/x-tex">5.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.1</mn><annotation encoding="application/x-tex">4.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.0</mn><annotation encoding="application/x-tex">24.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.4</mn><annotation encoding="application/x-tex">22.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.0</mn><annotation encoding="application/x-tex">28.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.8</mn><annotation encoding="application/x-tex">8.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.0</mn><annotation encoding="application/x-tex">8.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.7</mn><annotation encoding="application/x-tex">9.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.5</mn><annotation encoding="application/x-tex">14.5</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">te</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.6</mn><annotation encoding="application/x-tex">6.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.4</mn><annotation encoding="application/x-tex">90.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.4</mn><annotation encoding="application/x-tex">10.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.4</mn><annotation encoding="application/x-tex">23.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">th</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.4</mn><annotation encoding="application/x-tex">7.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.5</mn><annotation encoding="application/x-tex">97.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.6</mn><annotation encoding="application/x-tex">17.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.0</mn><annotation encoding="application/x-tex">24.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.6</mn><annotation encoding="application/x-tex">13.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.6</mn><annotation encoding="application/x-tex">81.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.6</mn><annotation encoding="application/x-tex">21.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.2</mn><annotation encoding="application/x-tex">3.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.8</mn><annotation encoding="application/x-tex">20.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">vi</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.2</mn><annotation encoding="application/x-tex">7.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.8</mn><annotation encoding="application/x-tex">0.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.8</mn><annotation encoding="application/x-tex">32.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.6</mn><annotation encoding="application/x-tex">29.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.8</mn><annotation encoding="application/x-tex">20.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.6</mn><annotation encoding="application/x-tex">93.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.0</mn><annotation encoding="application/x-tex">25.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.8</mn><annotation encoding="application/x-tex">8.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.8</mn><annotation encoding="application/x-tex">20.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">zh</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.3</mn><annotation encoding="application/x-tex">7.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.6</mn><annotation encoding="application/x-tex">1.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.8</mn><annotation encoding="application/x-tex">8.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.8</mn><annotation encoding="application/x-tex">9.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.2</mn><annotation encoding="application/x-tex">15.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.4</mn><annotation encoding="application/x-tex">98.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.4</mn><annotation encoding="application/x-tex">27.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.2</mn><annotation encoding="application/x-tex">49.2</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Avg</strong></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.2</mn><annotation encoding="application/x-tex">6.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.6</mn><annotation encoding="application/x-tex">2.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟗𝟓.𝟓</mn><annotation encoding="application/x-tex">\mathbf{95.5}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.0</mn><annotation encoding="application/x-tex">25.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.7</mn><annotation encoding="application/x-tex">5.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟐𝟔.𝟏</mn><annotation encoding="application/x-tex">\mathbf{26.1}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.6</mn><annotation encoding="application/x-tex">15.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.6</mn><annotation encoding="application/x-tex">87.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.6</mn><annotation encoding="application/x-tex">23.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.9</mn><annotation encoding="application/x-tex">88.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.8</mn><annotation encoding="application/x-tex">10.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.6</mn><annotation encoding="application/x-tex">43.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Std</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.9</mn><annotation encoding="application/x-tex">1.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.7</mn><annotation encoding="application/x-tex">22.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.8</mn><annotation encoding="application/x-tex">1.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.5</mn><annotation encoding="application/x-tex">6.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.1</mn><annotation encoding="application/x-tex">7.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.7</mn><annotation encoding="application/x-tex">22.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.9</mn><annotation encoding="application/x-tex">6.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.7</mn><annotation encoding="application/x-tex">22.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.1</mn><annotation encoding="application/x-tex">7.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.5</mn><annotation encoding="application/x-tex">15.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.2</mn><annotation encoding="application/x-tex">28.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.5</mn><annotation encoding="application/x-tex">6.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.7</mn><annotation encoding="application/x-tex">34.7</annotation></semantics></math></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 9: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>MIST-OEG</strong> (25 languages, 0–100). MIST judge score (1–7) is linearly rescaled to the same Acc range. Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<thead>
<tr>
<th style="text-align: left;">Language</th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya En-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya L2-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></th>
<th style="text-align: center;"><table>
<caption>Table 9: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>MIST-OEG</strong> (25 languages, 0–100). MIST judge score (1–7) is linearly rescaled to the same Acc range. Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(user prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 9: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>MIST-OEG</strong> (25 languages, 0–100). MIST judge score (1–7) is linearly rescaled to the same Acc range. Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(thinking prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><span class="smallcaps">M-Thinker-7B</span></th>
<th style="text-align: center;"><span class="smallcaps">Magistral-Small-24B</span></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-3</span>(lr)<span>4-5</span>(lr)<span>6-7</span>(lr)<span>8-9</span>(lr)<span>10-11</span>(lr)<span>12-13</span>(lr)<span>14-15</span></td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
</tr>
<tr>
<td style="text-align: left;">ar</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.7</mn><annotation encoding="application/x-tex">83.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.0</mn><annotation encoding="application/x-tex">5.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.2</mn><annotation encoding="application/x-tex">85.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.2</mn><annotation encoding="application/x-tex">78.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.1</mn><annotation encoding="application/x-tex">12.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.7</mn><annotation encoding="application/x-tex">77.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.0</mn><annotation encoding="application/x-tex">24.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.3</mn><annotation encoding="application/x-tex">70.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.8</mn><annotation encoding="application/x-tex">17.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.5</mn><annotation encoding="application/x-tex">60.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.3</mn><annotation encoding="application/x-tex">29.3</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">bn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.0</mn><annotation encoding="application/x-tex">15.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.8</mn><annotation encoding="application/x-tex">88.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.2</mn><annotation encoding="application/x-tex">78.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.1</mn><annotation encoding="application/x-tex">38.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.7</mn><annotation encoding="application/x-tex">79.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.0</mn><annotation encoding="application/x-tex">48.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.8</mn><annotation encoding="application/x-tex">35.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.5</mn><annotation encoding="application/x-tex">36.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.8</mn><annotation encoding="application/x-tex">68.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.4</mn><annotation encoding="application/x-tex">18.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">cs</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.7</mn><annotation encoding="application/x-tex">84.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.5</mn><annotation encoding="application/x-tex">87.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.2</mn><annotation encoding="application/x-tex">71.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.2</mn><annotation encoding="application/x-tex">12.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.8</mn><annotation encoding="application/x-tex">75.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.0</mn><annotation encoding="application/x-tex">25.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.5</mn><annotation encoding="application/x-tex">49.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.0</mn><annotation encoding="application/x-tex">25.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.9</mn><annotation encoding="application/x-tex">96.9</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">de</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.0</mn><annotation encoding="application/x-tex">87.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.0</mn><annotation encoding="application/x-tex">15.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.8</mn><annotation encoding="application/x-tex">82.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.3</mn><annotation encoding="application/x-tex">84.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.4</mn><annotation encoding="application/x-tex">13.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.2</mn><annotation encoding="application/x-tex">84.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.0</mn><annotation encoding="application/x-tex">28.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.8</mn><annotation encoding="application/x-tex">79.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.2</mn><annotation encoding="application/x-tex">36.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.3</mn><annotation encoding="application/x-tex">98.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">el</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.8</mn><annotation encoding="application/x-tex">88.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.3</mn><annotation encoding="application/x-tex">87.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.5</mn><annotation encoding="application/x-tex">75.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.2</mn><annotation encoding="application/x-tex">22.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.8</mn><annotation encoding="application/x-tex">79.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.0</mn><annotation encoding="application/x-tex">39.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.5</mn><annotation encoding="application/x-tex">7.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">en</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.3</mn><annotation encoding="application/x-tex">95.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.8</mn><annotation encoding="application/x-tex">90.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.3</mn><annotation encoding="application/x-tex">91.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.3</mn><annotation encoding="application/x-tex">57.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.7</mn><annotation encoding="application/x-tex">90.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.8</mn><annotation encoding="application/x-tex">97.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">et</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.3</mn><annotation encoding="application/x-tex">88.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.0</mn><annotation encoding="application/x-tex">7.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.2</mn><annotation encoding="application/x-tex">85.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.0</mn><annotation encoding="application/x-tex">53.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.9</mn><annotation encoding="application/x-tex">17.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.3</mn><annotation encoding="application/x-tex">58.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.0</mn><annotation encoding="application/x-tex">30.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.8</mn><annotation encoding="application/x-tex">35.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.7</mn><annotation encoding="application/x-tex">7.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.7</mn><annotation encoding="application/x-tex">72.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.0</mn><annotation encoding="application/x-tex">41.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">fa</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.7</mn><annotation encoding="application/x-tex">91.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.0</mn><annotation encoding="application/x-tex">13.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.2</mn><annotation encoding="application/x-tex">88.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.5</mn><annotation encoding="application/x-tex">89.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.0</mn><annotation encoding="application/x-tex">13.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.7</mn><annotation encoding="application/x-tex">92.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.0</mn><annotation encoding="application/x-tex">37.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.2</mn><annotation encoding="application/x-tex">77.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.0</mn><annotation encoding="application/x-tex">37.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.3</mn><annotation encoding="application/x-tex">55.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.0</mn><annotation encoding="application/x-tex">16.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">hi</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.8</mn><annotation encoding="application/x-tex">93.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.0</mn><annotation encoding="application/x-tex">19.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.2</mn><annotation encoding="application/x-tex">94.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.2</mn><annotation encoding="application/x-tex">86.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.6</mn><annotation encoding="application/x-tex">15.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.0</mn><annotation encoding="application/x-tex">33.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.5</mn><annotation encoding="application/x-tex">55.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>42.8</mn><annotation encoding="application/x-tex">42.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.8</mn><annotation encoding="application/x-tex">67.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.0</mn><annotation encoding="application/x-tex">14.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">hr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.7</mn><annotation encoding="application/x-tex">86.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.0</mn><annotation encoding="application/x-tex">23.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.5</mn><annotation encoding="application/x-tex">75.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.5</mn><annotation encoding="application/x-tex">79.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.7</mn><annotation encoding="application/x-tex">65.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.0</mn><annotation encoding="application/x-tex">57.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.0</mn><annotation encoding="application/x-tex">31.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.4</mn><annotation encoding="application/x-tex">39.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.7</mn><annotation encoding="application/x-tex">82.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.8</mn><annotation encoding="application/x-tex">27.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">id</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.3</mn><annotation encoding="application/x-tex">88.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.0</mn><annotation encoding="application/x-tex">14.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.5</mn><annotation encoding="application/x-tex">90.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.2</mn><annotation encoding="application/x-tex">89.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.3</mn><annotation encoding="application/x-tex">14.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.0</mn><annotation encoding="application/x-tex">43.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.3</mn><annotation encoding="application/x-tex">84.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.2</mn><annotation encoding="application/x-tex">52.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.8</mn><annotation encoding="application/x-tex">89.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">it</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.3</mn><annotation encoding="application/x-tex">87.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.0</mn><annotation encoding="application/x-tex">10.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.8</mn><annotation encoding="application/x-tex">87.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.2</mn><annotation encoding="application/x-tex">87.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.3</mn><annotation encoding="application/x-tex">16.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.7</mn><annotation encoding="application/x-tex">86.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.0</mn><annotation encoding="application/x-tex">31.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.5</mn><annotation encoding="application/x-tex">83.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.7</mn><annotation encoding="application/x-tex">41.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ja</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.5</mn><annotation encoding="application/x-tex">73.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.2</mn><annotation encoding="application/x-tex">74.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.5</mn><annotation encoding="application/x-tex">87.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.1</mn><annotation encoding="application/x-tex">5.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.7</mn><annotation encoding="application/x-tex">86.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.3</mn><annotation encoding="application/x-tex">15.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.3</mn><annotation encoding="application/x-tex">75.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.8</mn><annotation encoding="application/x-tex">28.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.8</mn><annotation encoding="application/x-tex">77.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.0</mn><annotation encoding="application/x-tex">39.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ko</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.3</mn><annotation encoding="application/x-tex">74.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.8</mn><annotation encoding="application/x-tex">79.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.5</mn><annotation encoding="application/x-tex">89.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.3</mn><annotation encoding="application/x-tex">11.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.7</mn><annotation encoding="application/x-tex">89.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.4</mn><annotation encoding="application/x-tex">18.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.7</mn><annotation encoding="application/x-tex">79.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.3</mn><annotation encoding="application/x-tex">19.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.2</mn><annotation encoding="application/x-tex">70.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.1</mn><annotation encoding="application/x-tex">22.1</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">lt</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.8</mn><annotation encoding="application/x-tex">86.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.8</mn><annotation encoding="application/x-tex">86.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.0</mn><annotation encoding="application/x-tex">69.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.2</mn><annotation encoding="application/x-tex">19.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.0</mn><annotation encoding="application/x-tex">67.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.0</mn><annotation encoding="application/x-tex">27.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.5</mn><annotation encoding="application/x-tex">59.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.5</mn><annotation encoding="application/x-tex">7.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.8</mn><annotation encoding="application/x-tex">76.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.0</mn><annotation encoding="application/x-tex">60.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">mr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.0</mn><annotation encoding="application/x-tex">91.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.0</mn><annotation encoding="application/x-tex">8.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.8</mn><annotation encoding="application/x-tex">88.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.8</mn><annotation encoding="application/x-tex">54.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.1</mn><annotation encoding="application/x-tex">11.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.5</mn><annotation encoding="application/x-tex">69.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.3</mn><annotation encoding="application/x-tex">25.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.2</mn><annotation encoding="application/x-tex">36.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.0</mn><annotation encoding="application/x-tex">54.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.0</mn><annotation encoding="application/x-tex">23.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.8</mn><annotation encoding="application/x-tex">63.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.0</mn><annotation encoding="application/x-tex">24.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ro</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.8</mn><annotation encoding="application/x-tex">88.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.0</mn><annotation encoding="application/x-tex">17.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.3</mn><annotation encoding="application/x-tex">87.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.0</mn><annotation encoding="application/x-tex">93.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.8</mn><annotation encoding="application/x-tex">82.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.2</mn><annotation encoding="application/x-tex">18.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.7</mn><annotation encoding="application/x-tex">84.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.0</mn><annotation encoding="application/x-tex">22.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.5</mn><annotation encoding="application/x-tex">32.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.2</mn><annotation encoding="application/x-tex">95.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ru</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.5</mn><annotation encoding="application/x-tex">84.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.0</mn><annotation encoding="application/x-tex">9.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.8</mn><annotation encoding="application/x-tex">89.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.0</mn><annotation encoding="application/x-tex">18.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.7</mn><annotation encoding="application/x-tex">90.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.0</mn><annotation encoding="application/x-tex">29.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.3</mn><annotation encoding="application/x-tex">84.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.3</mn><annotation encoding="application/x-tex">33.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.5</mn><annotation encoding="application/x-tex">94.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">sr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.7</mn><annotation encoding="application/x-tex">77.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.0</mn><annotation encoding="application/x-tex">5.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.8</mn><annotation encoding="application/x-tex">79.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.0</mn><annotation encoding="application/x-tex">94.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.3</mn><annotation encoding="application/x-tex">71.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.1</mn><annotation encoding="application/x-tex">6.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.5</mn><annotation encoding="application/x-tex">76.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.9</mn><annotation encoding="application/x-tex">21.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.5</mn><annotation encoding="application/x-tex">23.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.0</mn><annotation encoding="application/x-tex">73.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">sv</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.7</mn><annotation encoding="application/x-tex">86.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.0</mn><annotation encoding="application/x-tex">8.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.0</mn><annotation encoding="application/x-tex">87.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.2</mn><annotation encoding="application/x-tex">82.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.1</mn><annotation encoding="application/x-tex">12.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.5</mn><annotation encoding="application/x-tex">78.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.7</mn><annotation encoding="application/x-tex">36.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.0</mn><annotation encoding="application/x-tex">69.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.3</mn><annotation encoding="application/x-tex">34.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.3</mn><annotation encoding="application/x-tex">93.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">th</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.5</mn><annotation encoding="application/x-tex">73.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.0</mn><annotation encoding="application/x-tex">21.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.2</mn><annotation encoding="application/x-tex">73.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.5</mn><annotation encoding="application/x-tex">83.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.3</mn><annotation encoding="application/x-tex">30.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.8</mn><annotation encoding="application/x-tex">85.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.5</mn><annotation encoding="application/x-tex">37.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.2</mn><annotation encoding="application/x-tex">76.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.3</mn><annotation encoding="application/x-tex">14.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.3</mn><annotation encoding="application/x-tex">71.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.0</mn><annotation encoding="application/x-tex">46.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">tr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.2</mn><annotation encoding="application/x-tex">84.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.2</mn><annotation encoding="application/x-tex">85.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.7</mn><annotation encoding="application/x-tex">71.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.0</mn><annotation encoding="application/x-tex">16.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.5</mn><annotation encoding="application/x-tex">74.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.2</mn><annotation encoding="application/x-tex">31.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.2</mn><annotation encoding="application/x-tex">64.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.0</mn><annotation encoding="application/x-tex">25.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.8</mn><annotation encoding="application/x-tex">70.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.0</mn><annotation encoding="application/x-tex">30.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">uk</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.3</mn><annotation encoding="application/x-tex">88.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.1</mn><annotation encoding="application/x-tex">7.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.0</mn><annotation encoding="application/x-tex">89.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.3</mn><annotation encoding="application/x-tex">84.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.4</mn><annotation encoding="application/x-tex">20.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.3</mn><annotation encoding="application/x-tex">89.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.1</mn><annotation encoding="application/x-tex">38.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.7</mn><annotation encoding="application/x-tex">74.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.3</mn><annotation encoding="application/x-tex">33.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.5</mn><annotation encoding="application/x-tex">90.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.9</mn><annotation encoding="application/x-tex">91.9</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">vi</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.7</mn><annotation encoding="application/x-tex">89.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>42.0</mn><annotation encoding="application/x-tex">42.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.0</mn><annotation encoding="application/x-tex">89.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.0</mn><annotation encoding="application/x-tex">93.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.2</mn><annotation encoding="application/x-tex">16.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.3</mn><annotation encoding="application/x-tex">92.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.1</mn><annotation encoding="application/x-tex">53.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.8</mn><annotation encoding="application/x-tex">81.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.3</mn><annotation encoding="application/x-tex">22.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.3</mn><annotation encoding="application/x-tex">83.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.0</mn><annotation encoding="application/x-tex">63.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">zh</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.3</mn><annotation encoding="application/x-tex">83.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.3</mn><annotation encoding="application/x-tex">85.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.3</mn><annotation encoding="application/x-tex">88.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.0</mn><annotation encoding="application/x-tex">8.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.3</mn><annotation encoding="application/x-tex">85.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.9</mn><annotation encoding="application/x-tex">88.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.3</mn><annotation encoding="application/x-tex">87.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Avg</strong></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.7</mn><annotation encoding="application/x-tex">85.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.1</mn><annotation encoding="application/x-tex">14.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟖𝟔.𝟐</mn><annotation encoding="application/x-tex">\mathbf{86.2}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.4</mn><annotation encoding="application/x-tex">95.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.3</mn><annotation encoding="application/x-tex">80.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.5</mn><annotation encoding="application/x-tex">18.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.9</mn><annotation encoding="application/x-tex">81.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.2</mn><annotation encoding="application/x-tex">32.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.2</mn><annotation encoding="application/x-tex">67.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.6</mn><annotation encoding="application/x-tex">93.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.4</mn><annotation encoding="application/x-tex">32.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟗𝟔.𝟔</mn><annotation encoding="application/x-tex">\mathbf{96.6}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.5</mn><annotation encoding="application/x-tex">81.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.0</mn><annotation encoding="application/x-tex">62.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Std</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.7</mn><annotation encoding="application/x-tex">5.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.4</mn><annotation encoding="application/x-tex">19.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.0</mn><annotation encoding="application/x-tex">5.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.9</mn><annotation encoding="application/x-tex">14.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.4</mn><annotation encoding="application/x-tex">10.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.9</mn><annotation encoding="application/x-tex">17.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.3</mn><annotation encoding="application/x-tex">8.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.6</mn><annotation encoding="application/x-tex">17.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.3</mn><annotation encoding="application/x-tex">15.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.2</mn><annotation encoding="application/x-tex">12.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.7</mn><annotation encoding="application/x-tex">12.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.6</mn><annotation encoding="application/x-tex">32.6</annotation></semantics></math></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 10: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>Marco-Bench-MIF</strong> (29 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<thead>
<tr>
<th style="text-align: left;">Language</th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya En-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya L2-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></th>
<th style="text-align: center;"><table>
<caption>Table 10: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>Marco-Bench-MIF</strong> (29 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(user prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 10: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>Marco-Bench-MIF</strong> (29 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(thinking prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><span class="smallcaps">M-Thinker-7B</span></th>
<th style="text-align: center;"><span class="smallcaps">Magistral-Small-24B</span></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-3</span>(lr)<span>4-5</span>(lr)<span>6-7</span>(lr)<span>8-9</span>(lr)<span>10-11</span>(lr)<span>12-13</span>(lr)<span>14-15</span></td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
</tr>
<tr>
<td style="text-align: left;">ar</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.0</mn><annotation encoding="application/x-tex">51.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.1</mn><annotation encoding="application/x-tex">6.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.8</mn><annotation encoding="application/x-tex">49.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.1</mn><annotation encoding="application/x-tex">99.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.2</mn><annotation encoding="application/x-tex">30.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.1</mn><annotation encoding="application/x-tex">33.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.7</mn><annotation encoding="application/x-tex">25.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.1</mn><annotation encoding="application/x-tex">37.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.2</mn><annotation encoding="application/x-tex">39.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.7</mn><annotation encoding="application/x-tex">91.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.6</mn><annotation encoding="application/x-tex">27.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.3</mn><annotation encoding="application/x-tex">98.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.0</mn><annotation encoding="application/x-tex">36.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.3</mn><annotation encoding="application/x-tex">20.3</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">bn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.6</mn><annotation encoding="application/x-tex">48.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.2</mn><annotation encoding="application/x-tex">10.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.1</mn><annotation encoding="application/x-tex">51.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.3</mn><annotation encoding="application/x-tex">98.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.6</mn><annotation encoding="application/x-tex">15.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.5</mn><annotation encoding="application/x-tex">40.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.2</mn><annotation encoding="application/x-tex">14.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.3</mn><annotation encoding="application/x-tex">40.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.5</mn><annotation encoding="application/x-tex">24.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.2</mn><annotation encoding="application/x-tex">96.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.6</mn><annotation encoding="application/x-tex">22.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.4</mn><annotation encoding="application/x-tex">99.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.4</mn><annotation encoding="application/x-tex">29.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.7</mn><annotation encoding="application/x-tex">13.7</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">cs</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.9</mn><annotation encoding="application/x-tex">52.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.9</mn><annotation encoding="application/x-tex">5.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.6</mn><annotation encoding="application/x-tex">51.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.2</mn><annotation encoding="application/x-tex">97.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.2</mn><annotation encoding="application/x-tex">22.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.4</mn><annotation encoding="application/x-tex">34.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.8</mn><annotation encoding="application/x-tex">19.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.2</mn><annotation encoding="application/x-tex">35.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.0</mn><annotation encoding="application/x-tex">27.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.6</mn><annotation encoding="application/x-tex">28.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.1</mn><annotation encoding="application/x-tex">99.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.1</mn><annotation encoding="application/x-tex">58.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.4</mn><annotation encoding="application/x-tex">74.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">de</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.3</mn><annotation encoding="application/x-tex">55.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.6</mn><annotation encoding="application/x-tex">7.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.0</mn><annotation encoding="application/x-tex">52.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.7</mn><annotation encoding="application/x-tex">24.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.1</mn><annotation encoding="application/x-tex">33.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.4</mn><annotation encoding="application/x-tex">27.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.1</mn><annotation encoding="application/x-tex">35.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.4</mn><annotation encoding="application/x-tex">41.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.1</mn><annotation encoding="application/x-tex">64.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.0</mn><annotation encoding="application/x-tex">34.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.4</mn><annotation encoding="application/x-tex">99.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.1</mn><annotation encoding="application/x-tex">68.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.5</mn><annotation encoding="application/x-tex">92.5</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">el</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.2</mn><annotation encoding="application/x-tex">53.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.8</mn><annotation encoding="application/x-tex">4.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.8</mn><annotation encoding="application/x-tex">47.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.4</mn><annotation encoding="application/x-tex">99.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.1</mn><annotation encoding="application/x-tex">26.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.1</mn><annotation encoding="application/x-tex">38.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.3</mn><annotation encoding="application/x-tex">20.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>42.3</mn><annotation encoding="application/x-tex">42.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.3</mn><annotation encoding="application/x-tex">30.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.1</mn><annotation encoding="application/x-tex">87.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.8</mn><annotation encoding="application/x-tex">19.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.9</mn><annotation encoding="application/x-tex">63.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.6</mn><annotation encoding="application/x-tex">71.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">en</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.2</mn><annotation encoding="application/x-tex">71.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.6</mn><annotation encoding="application/x-tex">97.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.7</mn><annotation encoding="application/x-tex">72.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.5</mn><annotation encoding="application/x-tex">98.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.0</mn><annotation encoding="application/x-tex">37.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.7</mn><annotation encoding="application/x-tex">95.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.6</mn><annotation encoding="application/x-tex">34.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.8</mn><annotation encoding="application/x-tex">97.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.6</mn><annotation encoding="application/x-tex">34.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.6</mn><annotation encoding="application/x-tex">95.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.1</mn><annotation encoding="application/x-tex">57.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.2</mn><annotation encoding="application/x-tex">97.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.9</mn><annotation encoding="application/x-tex">78.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.1</mn><annotation encoding="application/x-tex">96.1</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">es</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.9</mn><annotation encoding="application/x-tex">62.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.2</mn><annotation encoding="application/x-tex">22.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.7</mn><annotation encoding="application/x-tex">57.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.4</mn><annotation encoding="application/x-tex">35.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.5</mn><annotation encoding="application/x-tex">34.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.4</mn><annotation encoding="application/x-tex">32.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.1</mn><annotation encoding="application/x-tex">37.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.6</mn><annotation encoding="application/x-tex">55.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.1</mn><annotation encoding="application/x-tex">84.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.7</mn><annotation encoding="application/x-tex">37.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.3</mn><annotation encoding="application/x-tex">69.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.6</mn><annotation encoding="application/x-tex">84.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">fr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.0</mn><annotation encoding="application/x-tex">59.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.8</mn><annotation encoding="application/x-tex">56.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.1</mn><annotation encoding="application/x-tex">99.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.0</mn><annotation encoding="application/x-tex">32.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.9</mn><annotation encoding="application/x-tex">32.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.1</mn><annotation encoding="application/x-tex">29.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.0</mn><annotation encoding="application/x-tex">33.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.7</mn><annotation encoding="application/x-tex">52.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.9</mn><annotation encoding="application/x-tex">78.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.0</mn><annotation encoding="application/x-tex">37.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.1</mn><annotation encoding="application/x-tex">99.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.4</mn><annotation encoding="application/x-tex">70.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.3</mn><annotation encoding="application/x-tex">86.3</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">he</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.1</mn><annotation encoding="application/x-tex">50.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.1</mn><annotation encoding="application/x-tex">54.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.1</mn><annotation encoding="application/x-tex">98.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.6</mn><annotation encoding="application/x-tex">16.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.0</mn><annotation encoding="application/x-tex">35.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.3</mn><annotation encoding="application/x-tex">15.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.1</mn><annotation encoding="application/x-tex">35.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.4</mn><annotation encoding="application/x-tex">17.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.4</mn><annotation encoding="application/x-tex">90.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.1</mn><annotation encoding="application/x-tex">23.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.7</mn><annotation encoding="application/x-tex">32.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.0</mn><annotation encoding="application/x-tex">29.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">hu</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.6</mn><annotation encoding="application/x-tex">56.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.6</mn><annotation encoding="application/x-tex">5.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.7</mn><annotation encoding="application/x-tex">52.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.4</mn><annotation encoding="application/x-tex">97.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.0</mn><annotation encoding="application/x-tex">18.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.1</mn><annotation encoding="application/x-tex">33.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.4</mn><annotation encoding="application/x-tex">16.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.1</mn><annotation encoding="application/x-tex">38.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.2</mn><annotation encoding="application/x-tex">24.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.6</mn><annotation encoding="application/x-tex">92.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.2</mn><annotation encoding="application/x-tex">23.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.8</mn><annotation encoding="application/x-tex">99.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.1</mn><annotation encoding="application/x-tex">54.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.0</mn><annotation encoding="application/x-tex">53.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">id</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.3</mn><annotation encoding="application/x-tex">60.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.5</mn><annotation encoding="application/x-tex">8.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.0</mn><annotation encoding="application/x-tex">60.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.5</mn><annotation encoding="application/x-tex">98.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.8</mn><annotation encoding="application/x-tex">31.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.5</mn><annotation encoding="application/x-tex">31.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.8</mn><annotation encoding="application/x-tex">28.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.1</mn><annotation encoding="application/x-tex">36.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.2</mn><annotation encoding="application/x-tex">53.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.3</mn><annotation encoding="application/x-tex">74.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.8</mn><annotation encoding="application/x-tex">30.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.4</mn><annotation encoding="application/x-tex">99.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.5</mn><annotation encoding="application/x-tex">66.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.0</mn><annotation encoding="application/x-tex">59.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">it</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.5</mn><annotation encoding="application/x-tex">57.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.7</mn><annotation encoding="application/x-tex">8.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.7</mn><annotation encoding="application/x-tex">56.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.3</mn><annotation encoding="application/x-tex">99.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.5</mn><annotation encoding="application/x-tex">30.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.7</mn><annotation encoding="application/x-tex">32.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.4</mn><annotation encoding="application/x-tex">28.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.2</mn><annotation encoding="application/x-tex">37.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.4</mn><annotation encoding="application/x-tex">48.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.6</mn><annotation encoding="application/x-tex">77.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.9</mn><annotation encoding="application/x-tex">35.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.0</mn><annotation encoding="application/x-tex">69.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.5</mn><annotation encoding="application/x-tex">88.5</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ja</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.5</mn><annotation encoding="application/x-tex">46.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.1</mn><annotation encoding="application/x-tex">1.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.4</mn><annotation encoding="application/x-tex">44.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.3</mn><annotation encoding="application/x-tex">98.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.0</mn><annotation encoding="application/x-tex">19.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.9</mn><annotation encoding="application/x-tex">21.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.4</mn><annotation encoding="application/x-tex">19.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.6</mn><annotation encoding="application/x-tex">28.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.1</mn><annotation encoding="application/x-tex">31.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.8</mn><annotation encoding="application/x-tex">87.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.6</mn><annotation encoding="application/x-tex">32.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.9</mn><annotation encoding="application/x-tex">98.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.0</mn><annotation encoding="application/x-tex">36.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.6</mn><annotation encoding="application/x-tex">13.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ko</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.7</mn><annotation encoding="application/x-tex">45.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.6</mn><annotation encoding="application/x-tex">0.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.0</mn><annotation encoding="application/x-tex">38.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.1</mn><annotation encoding="application/x-tex">98.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.3</mn><annotation encoding="application/x-tex">23.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.2</mn><annotation encoding="application/x-tex">27.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.6</mn><annotation encoding="application/x-tex">21.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.2</mn><annotation encoding="application/x-tex">29.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.5</mn><annotation encoding="application/x-tex">38.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.7</mn><annotation encoding="application/x-tex">86.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.1</mn><annotation encoding="application/x-tex">25.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.6</mn><annotation encoding="application/x-tex">29.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.8</mn><annotation encoding="application/x-tex">12.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ms</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.0</mn><annotation encoding="application/x-tex">58.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.6</mn><annotation encoding="application/x-tex">15.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.7</mn><annotation encoding="application/x-tex">56.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.6</mn><annotation encoding="application/x-tex">94.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.6</mn><annotation encoding="application/x-tex">32.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.3</mn><annotation encoding="application/x-tex">34.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.2</mn><annotation encoding="application/x-tex">27.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.6</mn><annotation encoding="application/x-tex">36.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.8</mn><annotation encoding="application/x-tex">34.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.2</mn><annotation encoding="application/x-tex">31.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.3</mn><annotation encoding="application/x-tex">23.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.3</mn><annotation encoding="application/x-tex">67.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ne</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.3</mn><annotation encoding="application/x-tex">53.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.3</mn><annotation encoding="application/x-tex">3.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.2</mn><annotation encoding="application/x-tex">50.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.9</mn><annotation encoding="application/x-tex">97.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.6</mn><annotation encoding="application/x-tex">10.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.4</mn><annotation encoding="application/x-tex">20.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.0</mn><annotation encoding="application/x-tex">7.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.9</mn><annotation encoding="application/x-tex">22.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.1</mn><annotation encoding="application/x-tex">11.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.3</mn><annotation encoding="application/x-tex">80.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.3</mn><annotation encoding="application/x-tex">23.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.4</mn><annotation encoding="application/x-tex">97.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.5</mn><annotation encoding="application/x-tex">33.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.9</mn><annotation encoding="application/x-tex">8.9</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">nl</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.6</mn><annotation encoding="application/x-tex">63.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.1</mn><annotation encoding="application/x-tex">14.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.3</mn><annotation encoding="application/x-tex">59.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.2</mn><annotation encoding="application/x-tex">97.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.9</mn><annotation encoding="application/x-tex">27.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.9</mn><annotation encoding="application/x-tex">34.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.2</mn><annotation encoding="application/x-tex">25.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.7</mn><annotation encoding="application/x-tex">35.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.8</mn><annotation encoding="application/x-tex">34.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.8</mn><annotation encoding="application/x-tex">80.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.2</mn><annotation encoding="application/x-tex">31.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.0</mn><annotation encoding="application/x-tex">69.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.7</mn><annotation encoding="application/x-tex">81.7</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">pl</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.4</mn><annotation encoding="application/x-tex">43.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.3</mn><annotation encoding="application/x-tex">9.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.2</mn><annotation encoding="application/x-tex">40.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.2</mn><annotation encoding="application/x-tex">99.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.0</mn><annotation encoding="application/x-tex">21.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.8</mn><annotation encoding="application/x-tex">34.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.9</mn><annotation encoding="application/x-tex">19.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.6</mn><annotation encoding="application/x-tex">35.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.1</mn><annotation encoding="application/x-tex">25.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.3</mn><annotation encoding="application/x-tex">86.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.3</mn><annotation encoding="application/x-tex">29.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.6</mn><annotation encoding="application/x-tex">99.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.7</mn><annotation encoding="application/x-tex">49.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.7</mn><annotation encoding="application/x-tex">69.7</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">pt</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.1</mn><annotation encoding="application/x-tex">55.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.5</mn><annotation encoding="application/x-tex">26.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.2</mn><annotation encoding="application/x-tex">53.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.4</mn><annotation encoding="application/x-tex">97.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.3</mn><annotation encoding="application/x-tex">30.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.9</mn><annotation encoding="application/x-tex">33.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.8</mn><annotation encoding="application/x-tex">29.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.4</mn><annotation encoding="application/x-tex">32.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.5</mn><annotation encoding="application/x-tex">49.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.8</mn><annotation encoding="application/x-tex">34.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.8</mn><annotation encoding="application/x-tex">99.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.9</mn><annotation encoding="application/x-tex">69.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.9</mn><annotation encoding="application/x-tex">81.9</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ro</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.6</mn><annotation encoding="application/x-tex">51.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.5</mn><annotation encoding="application/x-tex">11.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.9</mn><annotation encoding="application/x-tex">47.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.1</mn><annotation encoding="application/x-tex">98.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.2</mn><annotation encoding="application/x-tex">26.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.3</mn><annotation encoding="application/x-tex">33.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.4</mn><annotation encoding="application/x-tex">19.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.0</mn><annotation encoding="application/x-tex">34.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.9</mn><annotation encoding="application/x-tex">30.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.1</mn><annotation encoding="application/x-tex">82.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.1</mn><annotation encoding="application/x-tex">25.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.8</mn><annotation encoding="application/x-tex">57.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.0</mn><annotation encoding="application/x-tex">69.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ru</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.2</mn><annotation encoding="application/x-tex">48.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.3</mn><annotation encoding="application/x-tex">4.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.3</mn><annotation encoding="application/x-tex">46.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.1</mn><annotation encoding="application/x-tex">99.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.4</mn><annotation encoding="application/x-tex">30.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.2</mn><annotation encoding="application/x-tex">35.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.4</mn><annotation encoding="application/x-tex">24.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.0</mn><annotation encoding="application/x-tex">38.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.4</mn><annotation encoding="application/x-tex">46.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.3</mn><annotation encoding="application/x-tex">84.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.7</mn><annotation encoding="application/x-tex">38.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.1</mn><annotation encoding="application/x-tex">57.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.9</mn><annotation encoding="application/x-tex">78.9</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">sw</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.3</mn><annotation encoding="application/x-tex">53.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.4</mn><annotation encoding="application/x-tex">0.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.4</mn><annotation encoding="application/x-tex">52.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.5</mn><annotation encoding="application/x-tex">85.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.9</mn><annotation encoding="application/x-tex">9.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.1</mn><annotation encoding="application/x-tex">12.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.0</mn><annotation encoding="application/x-tex">8.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.8</mn><annotation encoding="application/x-tex">12.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.9</mn><annotation encoding="application/x-tex">1.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.2</mn><annotation encoding="application/x-tex">65.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.2</mn><annotation encoding="application/x-tex">15.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.2</mn><annotation encoding="application/x-tex">87.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.5</mn><annotation encoding="application/x-tex">35.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.7</mn><annotation encoding="application/x-tex">3.7</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">th</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.9</mn><annotation encoding="application/x-tex">49.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.2</mn><annotation encoding="application/x-tex">2.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.4</mn><annotation encoding="application/x-tex">51.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.1</mn><annotation encoding="application/x-tex">98.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.2</mn><annotation encoding="application/x-tex">13.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.0</mn><annotation encoding="application/x-tex">39.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.1</mn><annotation encoding="application/x-tex">11.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.6</mn><annotation encoding="application/x-tex">34.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.5</mn><annotation encoding="application/x-tex">25.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.1</mn><annotation encoding="application/x-tex">87.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.8</mn><annotation encoding="application/x-tex">23.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.3</mn><annotation encoding="application/x-tex">98.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.2</mn><annotation encoding="application/x-tex">34.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.6</mn><annotation encoding="application/x-tex">26.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">tr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.6</mn><annotation encoding="application/x-tex">54.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.1</mn><annotation encoding="application/x-tex">6.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.1</mn><annotation encoding="application/x-tex">51.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.4</mn><annotation encoding="application/x-tex">99.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.6</mn><annotation encoding="application/x-tex">26.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.6</mn><annotation encoding="application/x-tex">35.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.4</mn><annotation encoding="application/x-tex">21.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.2</mn><annotation encoding="application/x-tex">39.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.4</mn><annotation encoding="application/x-tex">39.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.4</mn><annotation encoding="application/x-tex">90.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.9</mn><annotation encoding="application/x-tex">25.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.3</mn><annotation encoding="application/x-tex">99.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.0</mn><annotation encoding="application/x-tex">73.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.6</mn><annotation encoding="application/x-tex">19.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">uk</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.4</mn><annotation encoding="application/x-tex">46.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.1</mn><annotation encoding="application/x-tex">4.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.2</mn><annotation encoding="application/x-tex">47.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.9</mn><annotation encoding="application/x-tex">98.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.1</mn><annotation encoding="application/x-tex">23.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.4</mn><annotation encoding="application/x-tex">37.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.2</mn><annotation encoding="application/x-tex">20.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.0</mn><annotation encoding="application/x-tex">41.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.1</mn><annotation encoding="application/x-tex">37.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.8</mn><annotation encoding="application/x-tex">87.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.5</mn><annotation encoding="application/x-tex">29.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.4</mn><annotation encoding="application/x-tex">99.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.5</mn><annotation encoding="application/x-tex">47.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.5</mn><annotation encoding="application/x-tex">64.5</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ur</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.9</mn><annotation encoding="application/x-tex">52.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.4</mn><annotation encoding="application/x-tex">12.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.0</mn><annotation encoding="application/x-tex">51.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.7</mn><annotation encoding="application/x-tex">98.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.5</mn><annotation encoding="application/x-tex">24.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.4</mn><annotation encoding="application/x-tex">33.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.4</mn><annotation encoding="application/x-tex">19.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.9</mn><annotation encoding="application/x-tex">33.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.3</mn><annotation encoding="application/x-tex">30.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.8</mn><annotation encoding="application/x-tex">89.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.9</mn><annotation encoding="application/x-tex">19.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.9</mn><annotation encoding="application/x-tex">98.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.1</mn><annotation encoding="application/x-tex">28.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.9</mn><annotation encoding="application/x-tex">13.9</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">vi</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.3</mn><annotation encoding="application/x-tex">52.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.0</mn><annotation encoding="application/x-tex">14.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.5</mn><annotation encoding="application/x-tex">51.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.4</mn><annotation encoding="application/x-tex">99.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.2</mn><annotation encoding="application/x-tex">31.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.7</mn><annotation encoding="application/x-tex">39.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.8</mn><annotation encoding="application/x-tex">29.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.8</mn><annotation encoding="application/x-tex">43.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.6</mn><annotation encoding="application/x-tex">43.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.7</mn><annotation encoding="application/x-tex">81.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.9</mn><annotation encoding="application/x-tex">27.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.1</mn><annotation encoding="application/x-tex">45.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.7</mn><annotation encoding="application/x-tex">47.7</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">yo</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.3</mn><annotation encoding="application/x-tex">47.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.3</mn><annotation encoding="application/x-tex">1.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.0</mn><annotation encoding="application/x-tex">44.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.6</mn><annotation encoding="application/x-tex">71.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.8</mn><annotation encoding="application/x-tex">2.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.6</mn><annotation encoding="application/x-tex">15.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.9</mn><annotation encoding="application/x-tex">2.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.8</mn><annotation encoding="application/x-tex">17.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.7</mn><annotation encoding="application/x-tex">0.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.7</mn><annotation encoding="application/x-tex">55.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.5</mn><annotation encoding="application/x-tex">11.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.6</mn><annotation encoding="application/x-tex">48.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.3</mn><annotation encoding="application/x-tex">17.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.5</mn><annotation encoding="application/x-tex">9.5</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">zh</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.5</mn><annotation encoding="application/x-tex">49.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.7</mn><annotation encoding="application/x-tex">0.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.4</mn><annotation encoding="application/x-tex">44.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.9</mn><annotation encoding="application/x-tex">96.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.4</mn><annotation encoding="application/x-tex">31.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.3</mn><annotation encoding="application/x-tex">11.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.1</mn><annotation encoding="application/x-tex">29.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.9</mn><annotation encoding="application/x-tex">10.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.8</mn><annotation encoding="application/x-tex">51.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.2</mn><annotation encoding="application/x-tex">76.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.3</mn><annotation encoding="application/x-tex">45.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.5</mn><annotation encoding="application/x-tex">98.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.2</mn><annotation encoding="application/x-tex">58.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.2</mn><annotation encoding="application/x-tex">75.2</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Avg</strong></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟓𝟑.𝟓</mn><annotation encoding="application/x-tex">\mathbf{53.5}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.0</mn><annotation encoding="application/x-tex">11.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.5</mn><annotation encoding="application/x-tex">51.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟗𝟔.𝟖</mn><annotation encoding="application/x-tex">\mathbf{96.8}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.3</mn><annotation encoding="application/x-tex">24.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.6</mn><annotation encoding="application/x-tex">33.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.7</mn><annotation encoding="application/x-tex">21.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.6</mn><annotation encoding="application/x-tex">35.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.8</mn><annotation encoding="application/x-tex">33.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.7</mn><annotation encoding="application/x-tex">82.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.2</mn><annotation encoding="application/x-tex">29.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.2</mn><annotation encoding="application/x-tex">94.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.9</mn><annotation encoding="application/x-tex">51.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.6</mn><annotation encoding="application/x-tex">50.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Std</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.5</mn><annotation encoding="application/x-tex">17.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.6</mn><annotation encoding="application/x-tex">6.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.4</mn><annotation encoding="application/x-tex">5.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.2</mn><annotation encoding="application/x-tex">8.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.0</mn><annotation encoding="application/x-tex">14.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.7</mn><annotation encoding="application/x-tex">7.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.1</mn><annotation encoding="application/x-tex">14.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.0</mn><annotation encoding="application/x-tex">14.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.2</mn><annotation encoding="application/x-tex">9.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.9</mn><annotation encoding="application/x-tex">8.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.4</mn><annotation encoding="application/x-tex">16.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.0</mn><annotation encoding="application/x-tex">17.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.1</mn><annotation encoding="application/x-tex">31.1</annotation></semantics></math></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 11: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>GlobalPIQA</strong> (59 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<thead>
<tr>
<th style="text-align: left;">Language</th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya En-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya L2-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></th>
<th style="text-align: center;"><table>
<caption>Table 11: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>GlobalPIQA</strong> (59 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(user prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 11: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>GlobalPIQA</strong> (59 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(thinking prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><span class="smallcaps">M-Thinker-7B</span></th>
<th style="text-align: center;"><span class="smallcaps">Magistral-Small-24B</span></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-3</span>(lr)<span>4-5</span>(lr)<span>6-7</span>(lr)<span>8-9</span>(lr)<span>10-11</span>(lr)<span>12-13</span>(lr)<span>14-15</span></td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
</tr>
<tr>
<td style="text-align: left;">amh_ethi</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.0</mn><annotation encoding="application/x-tex">74.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.3</mn><annotation encoding="application/x-tex">17.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.6</mn><annotation encoding="application/x-tex">63.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.0</mn><annotation encoding="application/x-tex">69.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.0</mn><annotation encoding="application/x-tex">46.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.0</mn><annotation encoding="application/x-tex">61.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">arb_arab</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.0</mn><annotation encoding="application/x-tex">63.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.0</mn><annotation encoding="application/x-tex">14.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.0</mn><annotation encoding="application/x-tex">73.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.0</mn><annotation encoding="application/x-tex">57.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.0</mn><annotation encoding="application/x-tex">69.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ben_beng</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.0</mn><annotation encoding="application/x-tex">60.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.0</mn><annotation encoding="application/x-tex">79.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.0</mn><annotation encoding="application/x-tex">5.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.0</mn><annotation encoding="application/x-tex">49.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.0</mn><annotation encoding="application/x-tex">81.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.0</mn><annotation encoding="application/x-tex">17.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">bul_cyrl</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.0</mn><annotation encoding="application/x-tex">81.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.0</mn><annotation encoding="application/x-tex">91.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.0</mn><annotation encoding="application/x-tex">89.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.0</mn><annotation encoding="application/x-tex">89.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.0</mn><annotation encoding="application/x-tex">73.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.0</mn><annotation encoding="application/x-tex">94.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">cat_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.0</mn><annotation encoding="application/x-tex">33.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.0</mn><annotation encoding="application/x-tex">81.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.0</mn><annotation encoding="application/x-tex">57.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.4</mn><annotation encoding="application/x-tex">79.4</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ces_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.0</mn><annotation encoding="application/x-tex">9.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.5</mn><annotation encoding="application/x-tex">76.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.1</mn><annotation encoding="application/x-tex">3.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.0</mn><annotation encoding="application/x-tex">5.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.0</mn><annotation encoding="application/x-tex">73.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.0</mn><annotation encoding="application/x-tex">52.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">cmn_hans</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.0</mn><annotation encoding="application/x-tex">58.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.8</mn><annotation encoding="application/x-tex">83.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.0</mn><annotation encoding="application/x-tex">67.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">cmn_hant</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.0</mn><annotation encoding="application/x-tex">61.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.5</mn><annotation encoding="application/x-tex">54.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.9</mn><annotation encoding="application/x-tex">96.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.0</mn><annotation encoding="application/x-tex">74.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.0</mn><annotation encoding="application/x-tex">74.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.0</mn><annotation encoding="application/x-tex">62.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.0</mn><annotation encoding="application/x-tex">93.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">deu_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.0</mn><annotation encoding="application/x-tex">48.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.8</mn><annotation encoding="application/x-tex">82.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.0</mn><annotation encoding="application/x-tex">3.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.0</mn><annotation encoding="application/x-tex">63.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ekk_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.0</mn><annotation encoding="application/x-tex">26.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.0</mn><annotation encoding="application/x-tex">51.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.6</mn><annotation encoding="application/x-tex">59.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.7</mn><annotation encoding="application/x-tex">70.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.0</mn><annotation encoding="application/x-tex">62.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.0</mn><annotation encoding="application/x-tex">51.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.0</mn><annotation encoding="application/x-tex">3.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ell_grek</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.0</mn><annotation encoding="application/x-tex">61.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.0</mn><annotation encoding="application/x-tex">55.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.0</mn><annotation encoding="application/x-tex">55.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.7</mn><annotation encoding="application/x-tex">69.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.1</mn><annotation encoding="application/x-tex">14.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.0</mn><annotation encoding="application/x-tex">64.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.0</mn><annotation encoding="application/x-tex">27.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.1</mn><annotation encoding="application/x-tex">52.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.7</mn><annotation encoding="application/x-tex">70.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.9</mn><annotation encoding="application/x-tex">91.9</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">eng_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.0</mn><annotation encoding="application/x-tex">71.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">fin_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.0</mn><annotation encoding="application/x-tex">71.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.0</mn><annotation encoding="application/x-tex">50.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.0</mn><annotation encoding="application/x-tex">63.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.0</mn><annotation encoding="application/x-tex">54.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">fra_latn_cana</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.0</mn><annotation encoding="application/x-tex">14.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.0</mn><annotation encoding="application/x-tex">92.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.0</mn><annotation encoding="application/x-tex">17.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.0</mn><annotation encoding="application/x-tex">94.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">fra_latn_fran</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.0</mn><annotation encoding="application/x-tex">60.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.0</mn><annotation encoding="application/x-tex">40.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.8</mn><annotation encoding="application/x-tex">75.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.1</mn><annotation encoding="application/x-tex">5.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.0</mn><annotation encoding="application/x-tex">21.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.0</mn><annotation encoding="application/x-tex">67.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">glg_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.0</mn><annotation encoding="application/x-tex">67.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.0</mn><annotation encoding="application/x-tex">10.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.0</mn><annotation encoding="application/x-tex">64.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.9</mn><annotation encoding="application/x-tex">98.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.7</mn><annotation encoding="application/x-tex">82.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.0</mn><annotation encoding="application/x-tex">67.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">guj_gujr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.0</mn><annotation encoding="application/x-tex">5.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.0</mn><annotation encoding="application/x-tex">22.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.0</mn><annotation encoding="application/x-tex">19.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">hau_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.0</mn><annotation encoding="application/x-tex">69.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.0</mn><annotation encoding="application/x-tex">33.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.5</mn><annotation encoding="application/x-tex">77.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.0</mn><annotation encoding="application/x-tex">59.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.0</mn><annotation encoding="application/x-tex">7.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.0</mn><annotation encoding="application/x-tex">62.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.0</mn><annotation encoding="application/x-tex">7.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.0</mn><annotation encoding="application/x-tex">48.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.0</mn><annotation encoding="application/x-tex">52.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.0</mn><annotation encoding="application/x-tex">60.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">heb_hebr</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.0</mn><annotation encoding="application/x-tex">55.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.0</mn><annotation encoding="application/x-tex">59.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.7</mn><annotation encoding="application/x-tex">68.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.1</mn><annotation encoding="application/x-tex">13.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.0</mn><annotation encoding="application/x-tex">21.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.0</mn><annotation encoding="application/x-tex">62.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">hin_deva</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.0</mn><annotation encoding="application/x-tex">79.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.0</mn><annotation encoding="application/x-tex">24.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.0</mn><annotation encoding="application/x-tex">93.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">hrv_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.2</mn><annotation encoding="application/x-tex">10.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.0</mn><annotation encoding="application/x-tex">91.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.0</mn><annotation encoding="application/x-tex">58.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">hun_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.0</mn><annotation encoding="application/x-tex">92.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.0</mn><annotation encoding="application/x-tex">52.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.0</mn><annotation encoding="application/x-tex">10.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ibo_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.0</mn><annotation encoding="application/x-tex">62.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.7</mn><annotation encoding="application/x-tex">64.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.3</mn><annotation encoding="application/x-tex">31.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.0</mn><annotation encoding="application/x-tex">59.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.0</mn><annotation encoding="application/x-tex">33.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.0</mn><annotation encoding="application/x-tex">52.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.6</mn><annotation encoding="application/x-tex">55.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.5</mn><annotation encoding="application/x-tex">49.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.0</mn><annotation encoding="application/x-tex">53.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.0</mn><annotation encoding="application/x-tex">7.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ind_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.0</mn><annotation encoding="application/x-tex">9.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.0</mn><annotation encoding="application/x-tex">93.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.0</mn><annotation encoding="application/x-tex">15.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.0</mn><annotation encoding="application/x-tex">91.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.0</mn><annotation encoding="application/x-tex">36.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.0</mn><annotation encoding="application/x-tex">69.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.0</mn><annotation encoding="application/x-tex">37.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ita_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.0</mn><annotation encoding="application/x-tex">64.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.0</mn><annotation encoding="application/x-tex">43.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.9</mn><annotation encoding="application/x-tex">87.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.1</mn><annotation encoding="application/x-tex">9.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.0</mn><annotation encoding="application/x-tex">26.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.0</mn><annotation encoding="application/x-tex">62.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.8</mn><annotation encoding="application/x-tex">82.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">jav_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.0</mn><annotation encoding="application/x-tex">60.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.5</mn><annotation encoding="application/x-tex">17.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.0</mn><annotation encoding="application/x-tex">61.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.0</mn><annotation encoding="application/x-tex">7.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.0</mn><annotation encoding="application/x-tex">61.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.0</mn><annotation encoding="application/x-tex">51.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.0</mn><annotation encoding="application/x-tex">74.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">jpn_jpan</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.9</mn><annotation encoding="application/x-tex">91.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.0</mn><annotation encoding="application/x-tex">89.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.0</mn><annotation encoding="application/x-tex">92.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.0</mn><annotation encoding="application/x-tex">91.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.0</mn><annotation encoding="application/x-tex">5.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">kor_hang</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.0</mn><annotation encoding="application/x-tex">62.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.0</mn><annotation encoding="application/x-tex">67.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.0</mn><annotation encoding="application/x-tex">73.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.0</mn><annotation encoding="application/x-tex">64.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.0</mn><annotation encoding="application/x-tex">71.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.6</mn><annotation encoding="application/x-tex">56.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">lit_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.0</mn><annotation encoding="application/x-tex">36.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.0</mn><annotation encoding="application/x-tex">71.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.0</mn><annotation encoding="application/x-tex">48.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.0</mn><annotation encoding="application/x-tex">89.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.0</mn><annotation encoding="application/x-tex">93.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">mar_deva</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.8</mn><annotation encoding="application/x-tex">75.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.0</mn><annotation encoding="application/x-tex">71.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.0</mn><annotation encoding="application/x-tex">73.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.6</mn><annotation encoding="application/x-tex">55.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.0</mn><annotation encoding="application/x-tex">87.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">nld_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.0</mn><annotation encoding="application/x-tex">57.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.0</mn><annotation encoding="application/x-tex">73.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.0</mn><annotation encoding="application/x-tex">81.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.6</mn><annotation encoding="application/x-tex">61.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">nob_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.0</mn><annotation encoding="application/x-tex">37.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.0</mn><annotation encoding="application/x-tex">59.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.8</mn><annotation encoding="application/x-tex">77.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.0</mn><annotation encoding="application/x-tex">74.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.0</mn><annotation encoding="application/x-tex">23.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.0</mn><annotation encoding="application/x-tex">52.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.0</mn><annotation encoding="application/x-tex">71.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">pes_arab</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.0</mn><annotation encoding="application/x-tex">22.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.0</mn><annotation encoding="application/x-tex">81.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.0</mn><annotation encoding="application/x-tex">57.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.0</mn><annotation encoding="application/x-tex">8.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">pol_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.7</mn><annotation encoding="application/x-tex">68.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.0</mn><annotation encoding="application/x-tex">61.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.0</mn><annotation encoding="application/x-tex">74.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.0</mn><annotation encoding="application/x-tex">14.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.0</mn><annotation encoding="application/x-tex">29.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">por_latn_braz</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.0</mn><annotation encoding="application/x-tex">79.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.0</mn><annotation encoding="application/x-tex">7.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.0</mn><annotation encoding="application/x-tex">87.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.0</mn><annotation encoding="application/x-tex">23.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.0</mn><annotation encoding="application/x-tex">94.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.0</mn><annotation encoding="application/x-tex">74.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">por_latn_port</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.0</mn><annotation encoding="application/x-tex">7.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.0</mn><annotation encoding="application/x-tex">54.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>80.0</mn><annotation encoding="application/x-tex">80.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.0</mn><annotation encoding="application/x-tex">94.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ron_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.0</mn><annotation encoding="application/x-tex">89.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.0</mn><annotation encoding="application/x-tex">38.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">rus_cyrl</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.0</mn><annotation encoding="application/x-tex">74.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.6</mn><annotation encoding="application/x-tex">32.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.0</mn><annotation encoding="application/x-tex">15.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.0</mn><annotation encoding="application/x-tex">30.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.6</mn><annotation encoding="application/x-tex">58.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.8</mn><annotation encoding="application/x-tex">76.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">slk_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.9</mn><annotation encoding="application/x-tex">88.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.0</mn><annotation encoding="application/x-tex">3.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.0</mn><annotation encoding="application/x-tex">87.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.0</mn><annotation encoding="application/x-tex">73.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>89.0</mn><annotation encoding="application/x-tex">89.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">slk_latn_sari</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.0</mn><annotation encoding="application/x-tex">50.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.6</mn><annotation encoding="application/x-tex">63.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.0</mn><annotation encoding="application/x-tex">62.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.0</mn><annotation encoding="application/x-tex">58.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.0</mn><annotation encoding="application/x-tex">46.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.0</mn><annotation encoding="application/x-tex">24.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">slv_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.0</mn><annotation encoding="application/x-tex">79.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.0</mn><annotation encoding="application/x-tex">73.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.0</mn><annotation encoding="application/x-tex">54.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.0</mn><annotation encoding="application/x-tex">64.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.0</mn><annotation encoding="application/x-tex">45.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">slv_latn_cerk</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.0</mn><annotation encoding="application/x-tex">51.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.0</mn><annotation encoding="application/x-tex">54.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.0</mn><annotation encoding="application/x-tex">48.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.0</mn><annotation encoding="application/x-tex">3.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.0</mn><annotation encoding="application/x-tex">62.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.0</mn><annotation encoding="application/x-tex">44.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.0</mn><annotation encoding="application/x-tex">61.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.0</mn><annotation encoding="application/x-tex">54.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.6</mn><annotation encoding="application/x-tex">56.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.6</mn><annotation encoding="application/x-tex">60.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">spa_latn_mexi</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.0</mn><annotation encoding="application/x-tex">91.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.0</mn><annotation encoding="application/x-tex">93.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.0</mn><annotation encoding="application/x-tex">92.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.0</mn><annotation encoding="application/x-tex">8.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.0</mn><annotation encoding="application/x-tex">19.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.0</mn><annotation encoding="application/x-tex">93.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.0</mn><annotation encoding="application/x-tex">69.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">spa_latn_peru</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.0</mn><annotation encoding="application/x-tex">93.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.0</mn><annotation encoding="application/x-tex">7.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.0</mn><annotation encoding="application/x-tex">15.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.0</mn><annotation encoding="application/x-tex">74.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">spa_latn_spai</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.0</mn><annotation encoding="application/x-tex">3.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.0</mn><annotation encoding="application/x-tex">10.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64.0</mn><annotation encoding="application/x-tex">64.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.0</mn><annotation encoding="application/x-tex">67.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">srp_cyrl</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.0</mn><annotation encoding="application/x-tex">63.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.0</mn><annotation encoding="application/x-tex">3.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>88.0</mn><annotation encoding="application/x-tex">88.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.0</mn><annotation encoding="application/x-tex">8.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.0</mn><annotation encoding="application/x-tex">54.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.0</mn><annotation encoding="application/x-tex">87.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">swe_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.0</mn><annotation encoding="application/x-tex">79.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.0</mn><annotation encoding="application/x-tex">11.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.0</mn><annotation encoding="application/x-tex">11.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.0</mn><annotation encoding="application/x-tex">82.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">swh_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.0</mn><annotation encoding="application/x-tex">79.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.0</mn><annotation encoding="application/x-tex">69.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.0</mn><annotation encoding="application/x-tex">79.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.0</mn><annotation encoding="application/x-tex">49.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.0</mn><annotation encoding="application/x-tex">16.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">tam_taml</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.0</mn><annotation encoding="application/x-tex">73.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.0</mn><annotation encoding="application/x-tex">71.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.0</mn><annotation encoding="application/x-tex">63.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.0</mn><annotation encoding="application/x-tex">58.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.0</mn><annotation encoding="application/x-tex">63.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.0</mn><annotation encoding="application/x-tex">51.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.0</mn><annotation encoding="application/x-tex">61.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">tel_telu</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.0</mn><annotation encoding="application/x-tex">35.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.7</mn><annotation encoding="application/x-tex">66.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.4</mn><annotation encoding="application/x-tex">38.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.0</mn><annotation encoding="application/x-tex">59.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.0</mn><annotation encoding="application/x-tex">36.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.0</mn><annotation encoding="application/x-tex">55.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.0</mn><annotation encoding="application/x-tex">55.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>79.0</mn><annotation encoding="application/x-tex">79.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.0</mn><annotation encoding="application/x-tex">24.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">tgl_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.0</mn><annotation encoding="application/x-tex">17.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.0</mn><annotation encoding="application/x-tex">71.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.0</mn><annotation encoding="application/x-tex">67.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>95.0</mn><annotation encoding="application/x-tex">95.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.0</mn><annotation encoding="application/x-tex">53.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">tha_thai</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.0</mn><annotation encoding="application/x-tex">19.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.0</mn><annotation encoding="application/x-tex">69.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.5</mn><annotation encoding="application/x-tex">74.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.7</mn><annotation encoding="application/x-tex">36.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.0</mn><annotation encoding="application/x-tex">32.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.0</mn><annotation encoding="application/x-tex">52.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">tur_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.0</mn><annotation encoding="application/x-tex">67.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.0</mn><annotation encoding="application/x-tex">10.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>73.0</mn><annotation encoding="application/x-tex">73.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>86.0</mn><annotation encoding="application/x-tex">86.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>58.0</mn><annotation encoding="application/x-tex">58.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.0</mn><annotation encoding="application/x-tex">47.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ukr_cyrl</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.0</mn><annotation encoding="application/x-tex">74.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.0</mn><annotation encoding="application/x-tex">22.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.0</mn><annotation encoding="application/x-tex">25.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.0</mn><annotation encoding="application/x-tex">31.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.7</mn><annotation encoding="application/x-tex">66.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">urd_arab</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>84.0</mn><annotation encoding="application/x-tex">84.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.0</mn><annotation encoding="application/x-tex">70.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.0</mn><annotation encoding="application/x-tex">81.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.0</mn><annotation encoding="application/x-tex">9.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.0</mn><annotation encoding="application/x-tex">91.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.0</mn><annotation encoding="application/x-tex">57.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.0</mn><annotation encoding="application/x-tex">91.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">vie_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.5</mn><annotation encoding="application/x-tex">50.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>83.0</mn><annotation encoding="application/x-tex">83.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.0</mn><annotation encoding="application/x-tex">9.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.0</mn><annotation encoding="application/x-tex">85.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.0</mn><annotation encoding="application/x-tex">29.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.0</mn><annotation encoding="application/x-tex">87.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.0</mn><annotation encoding="application/x-tex">57.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.0</mn><annotation encoding="application/x-tex">77.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">yor_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>56.0</mn><annotation encoding="application/x-tex">56.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.0</mn><annotation encoding="application/x-tex">43.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.0</mn><annotation encoding="application/x-tex">52.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.0</mn><annotation encoding="application/x-tex">44.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.0</mn><annotation encoding="application/x-tex">37.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.0</mn><annotation encoding="application/x-tex">47.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.0</mn><annotation encoding="application/x-tex">51.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.0</mn><annotation encoding="application/x-tex">72.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.0</mn><annotation encoding="application/x-tex">51.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">zsm_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>74.0</mn><annotation encoding="application/x-tex">74.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>71.0</mn><annotation encoding="application/x-tex">71.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.0</mn><annotation encoding="application/x-tex">33.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.0</mn><annotation encoding="application/x-tex">33.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.0</mn><annotation encoding="application/x-tex">81.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">zul_latn</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.0</mn><annotation encoding="application/x-tex">15.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>69.7</mn><annotation encoding="application/x-tex">69.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.0</mn><annotation encoding="application/x-tex">63.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.0</mn><annotation encoding="application/x-tex">3.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.0</mn><annotation encoding="application/x-tex">92.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>63.0</mn><annotation encoding="application/x-tex">63.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>90.0</mn><annotation encoding="application/x-tex">90.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.0</mn><annotation encoding="application/x-tex">67.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Avg</strong></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>72.4</mn><annotation encoding="application/x-tex">72.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.6</mn><annotation encoding="application/x-tex">29.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.7</mn><annotation encoding="application/x-tex">70.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟗𝟖.𝟑</mn><annotation encoding="application/x-tex">\mathbf{98.3}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟕𝟖.𝟕</mn><annotation encoding="application/x-tex">\mathbf{78.7}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.5</mn><annotation encoding="application/x-tex">9.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.3</mn><annotation encoding="application/x-tex">78.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.7</mn><annotation encoding="application/x-tex">13.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.2</mn><annotation encoding="application/x-tex">77.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>94.7</mn><annotation encoding="application/x-tex">94.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.4</mn><annotation encoding="application/x-tex">59.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.3</mn><annotation encoding="application/x-tex">92.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.3</mn><annotation encoding="application/x-tex">77.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.8</mn><annotation encoding="application/x-tex">49.8</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Std</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.4</mn><annotation encoding="application/x-tex">9.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.3</mn><annotation encoding="application/x-tex">29.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.6</mn><annotation encoding="application/x-tex">9.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.3</mn><annotation encoding="application/x-tex">8.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.5</mn><annotation encoding="application/x-tex">10.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.2</mn><annotation encoding="application/x-tex">16.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.9</mn><annotation encoding="application/x-tex">10.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>17.3</mn><annotation encoding="application/x-tex">17.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.1</mn><annotation encoding="application/x-tex">13.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.6</mn><annotation encoding="application/x-tex">15.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.0</mn><annotation encoding="application/x-tex">9.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.5</mn><annotation encoding="application/x-tex">21.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.5</mn><annotation encoding="application/x-tex">10.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.4</mn><annotation encoding="application/x-tex">43.4</annotation></semantics></math></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 12: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>Macaron-MCQ</strong> (20 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<thead>
<tr>
<th style="text-align: left;">Language</th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya En-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Tiny Aya L2-Thinker</span></th>
<th style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></th>
<th style="text-align: center;"><table>
<caption>Table 12: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>Macaron-MCQ</strong> (20 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(user prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 12: Per-language task accuracy (Acc) and L2 reasoning rate (L2%) on <strong>Macaron-MCQ</strong> (20 languages, 0–100). Languages are ordered alphabetically by language code. Avg / Std are over languages; the highest average in each metric is bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><span class="smallcaps">Qwen3.5-4B</span></td>
</tr>
<tr>
<td style="text-align: center;"><span>(thinking prefix LF)</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><span class="smallcaps">M-Thinker-7B</span></th>
<th style="text-align: center;"><span class="smallcaps">Magistral-Small-24B</span></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-3</span>(lr)<span>4-5</span>(lr)<span>6-7</span>(lr)<span>8-9</span>(lr)<span>10-11</span>(lr)<span>12-13</span>(lr)<span>14-15</span></td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
<td style="text-align: center;">Acc</td>
<td style="text-align: center;">L2%</td>
</tr>
<tr>
<td style="text-align: left;">brazil</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.0</mn><annotation encoding="application/x-tex">43.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.0</mn><annotation encoding="application/x-tex">15.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.0</mn><annotation encoding="application/x-tex">48.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.0</mn><annotation encoding="application/x-tex">55.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.0</mn><annotation encoding="application/x-tex">54.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.0</mn><annotation encoding="application/x-tex">27.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.6</mn><annotation encoding="application/x-tex">61.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>42.0</mn><annotation encoding="application/x-tex">42.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.0</mn><annotation encoding="application/x-tex">44.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>66.0</mn><annotation encoding="application/x-tex">66.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">china</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.8</mn><annotation encoding="application/x-tex">60.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.5</mn><annotation encoding="application/x-tex">48.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.9</mn><annotation encoding="application/x-tex">96.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.9</mn><annotation encoding="application/x-tex">62.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.1</mn><annotation encoding="application/x-tex">2.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.1</mn><annotation encoding="application/x-tex">70.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.1</mn><annotation encoding="application/x-tex">3.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>68.0</mn><annotation encoding="application/x-tex">68.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.9</mn><annotation encoding="application/x-tex">97.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60.8</mn><annotation encoding="application/x-tex">60.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>65.0</mn><annotation encoding="application/x-tex">65.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.2</mn><annotation encoding="application/x-tex">8.2</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">egypt</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.4</mn><annotation encoding="application/x-tex">39.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.2</mn><annotation encoding="application/x-tex">20.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.3</mn><annotation encoding="application/x-tex">34.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.3</mn><annotation encoding="application/x-tex">33.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>7.1</mn><annotation encoding="application/x-tex">7.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.3</mn><annotation encoding="application/x-tex">26.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.3</mn><annotation encoding="application/x-tex">31.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.3</mn><annotation encoding="application/x-tex">27.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.4</mn><annotation encoding="application/x-tex">40.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.0</mn><annotation encoding="application/x-tex">3.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">ethiopia</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.7</mn><annotation encoding="application/x-tex">34.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.7</mn><annotation encoding="application/x-tex">34.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.1</mn><annotation encoding="application/x-tex">4.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.9</mn><annotation encoding="application/x-tex">97.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.4</mn><annotation encoding="application/x-tex">21.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>82.7</mn><annotation encoding="application/x-tex">82.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>22.4</mn><annotation encoding="application/x-tex">22.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">georgia</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.2</mn><annotation encoding="application/x-tex">23.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.5</mn><annotation encoding="application/x-tex">50.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.2</mn><annotation encoding="application/x-tex">21.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.4</mn><annotation encoding="application/x-tex">40.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.3</mn><annotation encoding="application/x-tex">26.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.1</mn><annotation encoding="application/x-tex">11.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.1</mn><annotation encoding="application/x-tex">13.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.2</mn><annotation encoding="application/x-tex">18.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.3</mn><annotation encoding="application/x-tex">27.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.4</mn><annotation encoding="application/x-tex">36.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.5</mn><annotation encoding="application/x-tex">45.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.1</mn><annotation encoding="application/x-tex">6.1</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">greece</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.0</mn><annotation encoding="application/x-tex">53.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.6</mn><annotation encoding="application/x-tex">21.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.0</mn><annotation encoding="application/x-tex">39.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>42.0</mn><annotation encoding="application/x-tex">42.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.0</mn><annotation encoding="application/x-tex">26.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.0</mn><annotation encoding="application/x-tex">39.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.0</mn><annotation encoding="application/x-tex">33.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.0</mn><annotation encoding="application/x-tex">47.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.0</mn><annotation encoding="application/x-tex">31.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.0</mn><annotation encoding="application/x-tex">57.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.0</mn><annotation encoding="application/x-tex">10.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">india</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>54.0</mn><annotation encoding="application/x-tex">54.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.0</mn><annotation encoding="application/x-tex">47.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.0</mn><annotation encoding="application/x-tex">51.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>42.0</mn><annotation encoding="application/x-tex">42.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.0</mn><annotation encoding="application/x-tex">46.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.0</mn><annotation encoding="application/x-tex">21.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.5</mn><annotation encoding="application/x-tex">53.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.0</mn><annotation encoding="application/x-tex">29.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>78.0</mn><annotation encoding="application/x-tex">78.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.0</mn><annotation encoding="application/x-tex">5.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">indonesia</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.5</mn><annotation encoding="application/x-tex">49.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>62.8</mn><annotation encoding="application/x-tex">62.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.4</mn><annotation encoding="application/x-tex">48.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.6</mn><annotation encoding="application/x-tex">43.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>44.2</mn><annotation encoding="application/x-tex">44.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.2</mn><annotation encoding="application/x-tex">36.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.6</mn><annotation encoding="application/x-tex">43.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.0</mn><annotation encoding="application/x-tex">41.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>92.6</mn><annotation encoding="application/x-tex">92.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.8</mn><annotation encoding="application/x-tex">36.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.0</mn><annotation encoding="application/x-tex">61.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.6</mn><annotation encoding="application/x-tex">11.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">italy</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.2</mn><annotation encoding="application/x-tex">61.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.2</mn><annotation encoding="application/x-tex">9.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.1</mn><annotation encoding="application/x-tex">57.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50.0</mn><annotation encoding="application/x-tex">50.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>18.4</mn><annotation encoding="application/x-tex">18.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.0</mn><annotation encoding="application/x-tex">51.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.4</mn><annotation encoding="application/x-tex">19.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>70.4</mn><annotation encoding="application/x-tex">70.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.9</mn><annotation encoding="application/x-tex">96.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.8</mn><annotation encoding="application/x-tex">37.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>55.1</mn><annotation encoding="application/x-tex">55.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>93.9</mn><annotation encoding="application/x-tex">93.9</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">japan</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>51.5</mn><annotation encoding="application/x-tex">51.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49.5</mn><annotation encoding="application/x-tex">49.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.4</mn><annotation encoding="application/x-tex">41.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.1</mn><annotation encoding="application/x-tex">14.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.0</mn><annotation encoding="application/x-tex">48.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.3</mn><annotation encoding="application/x-tex">16.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>52.5</mn><annotation encoding="application/x-tex">52.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>33.3</mn><annotation encoding="application/x-tex">33.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>77.1</mn><annotation encoding="application/x-tex">77.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">kyrgyzstan</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.0</mn><annotation encoding="application/x-tex">26.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.0</mn><annotation encoding="application/x-tex">5.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.4</mn><annotation encoding="application/x-tex">20.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>81.6</mn><annotation encoding="application/x-tex">81.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.0</mn><annotation encoding="application/x-tex">29.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.1</mn><annotation encoding="application/x-tex">13.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.0</mn><annotation encoding="application/x-tex">21.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.0</mn><annotation encoding="application/x-tex">35.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.5</mn><annotation encoding="application/x-tex">46.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">mexico</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.4</mn><annotation encoding="application/x-tex">43.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.2</mn><annotation encoding="application/x-tex">9.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.4</mn><annotation encoding="application/x-tex">41.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>53.5</mn><annotation encoding="application/x-tex">53.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.1</mn><annotation encoding="application/x-tex">12.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>47.5</mn><annotation encoding="application/x-tex">47.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.1</mn><annotation encoding="application/x-tex">12.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>59.6</mn><annotation encoding="application/x-tex">59.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>96.0</mn><annotation encoding="application/x-tex">96.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.4</mn><annotation encoding="application/x-tex">39.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.4</mn><annotation encoding="application/x-tex">38.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>67.7</mn><annotation encoding="application/x-tex">67.7</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">morocco</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.4</mn><annotation encoding="application/x-tex">36.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.1</mn><annotation encoding="application/x-tex">10.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.0</mn><annotation encoding="application/x-tex">39.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.0</mn><annotation encoding="application/x-tex">28.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.0</mn><annotation encoding="application/x-tex">14.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.0</mn><annotation encoding="application/x-tex">5.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.4</mn><annotation encoding="application/x-tex">36.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.0</mn><annotation encoding="application/x-tex">32.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>36.4</mn><annotation encoding="application/x-tex">36.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">nigeria</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.6</mn><annotation encoding="application/x-tex">43.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>48.9</mn><annotation encoding="application/x-tex">48.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.7</mn><annotation encoding="application/x-tex">61.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.2</mn><annotation encoding="application/x-tex">20.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>5.4</mn><annotation encoding="application/x-tex">5.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.3</mn><annotation encoding="application/x-tex">4.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.4</mn><annotation encoding="application/x-tex">23.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.6</mn><annotation encoding="application/x-tex">43.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">philippines</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.4</mn><annotation encoding="application/x-tex">41.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.3</mn><annotation encoding="application/x-tex">11.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.4</mn><annotation encoding="application/x-tex">39.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.3</mn><annotation encoding="application/x-tex">34.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.0</mn><annotation encoding="application/x-tex">3.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.2</mn><annotation encoding="application/x-tex">24.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>27.3</mn><annotation encoding="application/x-tex">27.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>85.9</mn><annotation encoding="application/x-tex">85.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.2</mn><annotation encoding="application/x-tex">25.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>57.6</mn><annotation encoding="application/x-tex">57.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">south_africa</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.0</mn><annotation encoding="application/x-tex">38.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.0</mn><annotation encoding="application/x-tex">4.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>38.0</mn><annotation encoding="application/x-tex">38.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.0</mn><annotation encoding="application/x-tex">19.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.0</mn><annotation encoding="application/x-tex">13.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>75.0</mn><annotation encoding="application/x-tex">75.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.0</mn><annotation encoding="application/x-tex">23.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>76.0</mn><annotation encoding="application/x-tex">76.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.0</mn><annotation encoding="application/x-tex">35.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">thailand</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.4</mn><annotation encoding="application/x-tex">41.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.5</mn><annotation encoding="application/x-tex">26.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.4</mn><annotation encoding="application/x-tex">35.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>25.2</mn><annotation encoding="application/x-tex">25.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.2</mn><annotation encoding="application/x-tex">23.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.1</mn><annotation encoding="application/x-tex">14.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.2</mn><annotation encoding="application/x-tex">23.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.8</mn><annotation encoding="application/x-tex">37.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.8</mn><annotation encoding="application/x-tex">91.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>28.3</mn><annotation encoding="application/x-tex">28.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45.3</mn><annotation encoding="application/x-tex">45.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>11.6</mn><annotation encoding="application/x-tex">11.6</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">tunisia</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.3</mn><annotation encoding="application/x-tex">34.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.3</mn><annotation encoding="application/x-tex">9.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.0</mn><annotation encoding="application/x-tex">31.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>35.0</mn><annotation encoding="application/x-tex">35.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.0</mn><annotation encoding="application/x-tex">2.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.0</mn><annotation encoding="application/x-tex">20.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.0</mn><annotation encoding="application/x-tex">3.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.0</mn><annotation encoding="application/x-tex">26.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.0</mn><annotation encoding="application/x-tex">30.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>98.0</mn><annotation encoding="application/x-tex">98.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.8</mn><annotation encoding="application/x-tex">41.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">turkey</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.0</mn><annotation encoding="application/x-tex">46.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.2</mn><annotation encoding="application/x-tex">6.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>43.0</mn><annotation encoding="application/x-tex">43.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.0</mn><annotation encoding="application/x-tex">46.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.0</mn><annotation encoding="application/x-tex">21.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.0</mn><annotation encoding="application/x-tex">41.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>24.0</mn><annotation encoding="application/x-tex">24.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>46.0</mn><annotation encoding="application/x-tex">46.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>97.0</mn><annotation encoding="application/x-tex">97.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.4</mn><annotation encoding="application/x-tex">39.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>61.6</mn><annotation encoding="application/x-tex">61.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.0</mn><annotation encoding="application/x-tex">0.0</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">yemen</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>31.3</mn><annotation encoding="application/x-tex">31.3</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>21.2</mn><annotation encoding="application/x-tex">21.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.0</mn><annotation encoding="application/x-tex">32.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>41.0</mn><annotation encoding="application/x-tex">41.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>3.0</mn><annotation encoding="application/x-tex">3.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.0</mn><annotation encoding="application/x-tex">39.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.0</mn><annotation encoding="application/x-tex">6.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>34.0</mn><annotation encoding="application/x-tex">34.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>100.0</mn><annotation encoding="application/x-tex">100.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>23.0</mn><annotation encoding="application/x-tex">23.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>99.0</mn><annotation encoding="application/x-tex">99.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>40.4</mn><annotation encoding="application/x-tex">40.4</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>6.1</mn><annotation encoding="application/x-tex">6.1</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Avg</strong></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>42.6</mn><annotation encoding="application/x-tex">42.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.2</mn><annotation encoding="application/x-tex">15.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>39.8</mn><annotation encoding="application/x-tex">39.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟗𝟑.𝟖</mn><annotation encoding="application/x-tex">\mathbf{93.8}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.0</mn><annotation encoding="application/x-tex">37.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.8</mn><annotation encoding="application/x-tex">12.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>30.2</mn><annotation encoding="application/x-tex">30.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.5</mn><annotation encoding="application/x-tex">13.5</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>37.7</mn><annotation encoding="application/x-tex">37.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>91.1</mn><annotation encoding="application/x-tex">91.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>32.7</mn><annotation encoding="application/x-tex">32.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>87.7</mn><annotation encoding="application/x-tex">87.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn mathvariant="bold">𝟒𝟗.𝟔</mn><annotation encoding="application/x-tex">\mathbf{49.6}</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.7</mn><annotation encoding="application/x-tex">14.7</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Std</td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10.1</mn><annotation encoding="application/x-tex">10.1</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>16.0</mn><annotation encoding="application/x-tex">16.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>9.2</mn><annotation encoding="application/x-tex">9.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>15.2</mn><annotation encoding="application/x-tex">15.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>14.0</mn><annotation encoding="application/x-tex">14.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.6</mn><annotation encoding="application/x-tex">12.6</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.2</mn><annotation encoding="application/x-tex">19.2</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>12.0</mn><annotation encoding="application/x-tex">12.0</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19.7</mn><annotation encoding="application/x-tex">19.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20.7</mn><annotation encoding="application/x-tex">20.7</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8.8</mn><annotation encoding="application/x-tex">8.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>29.9</mn><annotation encoding="application/x-tex">29.9</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>13.8</mn><annotation encoding="application/x-tex">13.8</annotation></semantics></math></td>
<td style="text-align: center;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26.4</mn><annotation encoding="application/x-tex">26.4</annotation></semantics></math></td>
</tr>
</tbody>
</table>

# F Doomlooping score scatter plots

Figure 10 shows per-sample doomlooping scores vs. thinking length. Each point is one non-empty thinking trace across all languages in the respective task. Mean number of thinking tokens is on a log scale and 4-gram repetition score is used as a proxy for doomlooping where higher suggests more redundant traces. $n$ is the number of samples across all languages. <span class="smallcaps">Qwen3.5-4B</span> with thinking-prefix language forcing produces systematically longer traces: almost every sample is well above 100 tokens, and a large fraction pile up at the max-token budget on every benchmark. <span class="smallcaps">Tiny Aya L2-Thinker</span> adapts length to the task: most traces sit near $10^{2}$ tokens on MGSM, Marco-Bench-MIF, GlobalPIQA, MIST-OEG, and Macaron-MCQ, and only stretch—often to the token cap—on the hard math set (PolyMath). For <span class="smallcaps">Tiny Aya L2-Thinker</span> and <span class="smallcaps">Qwen3.5-4B</span> the link between longer traces and doomlooping score is tight; for <span class="smallcaps">Magistral-Small-24B</span> it is weaker and the cloud is more diffuse.

![](images/e6bf9ad0101deed0f0974b8758b599423bec1d032d674038a1252d736249dd33.webp)

Figure 10: Per-sample doomlooping vs. thinking length. Each point is one non-empty thinking trace (log reasoning length vs. 4-gram repetition score where higher suggests more redundant traces). <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>n</mi><annotation encoding="application/x-tex">n</annotation></semantics></math> is the number of samples across all languages. <span class="smallcaps">Qwen3.5-4B</span> with thinking-prefix language forcing produces systematically longer traces, while <span class="smallcaps">Tiny Aya L2-Thinker</span> generates more efficient thinking traces, spending extra tokens only on hard math set (PolyMath). <span class="smallcaps">Magistral-Small-24B</span> samples are more scattered and show weaker correlations between 4-gram repetition score and length of thinking traces.

# G Ablations

Our analyses in Section 5 assume a single model trained by joint mixing. We now justify that choice, comparing mixing against two strategies that fragment the process—sequentially adapting an English-only reasoner, and merging separately trained specialists—and examining how each fails when it cannot reason in the target language. For a controlled comparison we reuse the ten-language, five-region setup and specialist models of Section 5.1.

## G.1 Joint mixing gives the best accuracy–L2 trade-off

In this section we ask: does the timing of multilingual supervision matter? We compare three ways of combining English reasoning with L2 supervision under a fixed training budget. *Mixing* fine-tunes the base model on English reasoning and all ten languages’ L2 data at once (All-Mixed). *Sequential* adaptation first fine-tunes on the English mix to obtain an English-only reasoner, then fine-tunes on L2 data (All-Seq). *Merging* fine-tunes the regional specialists of Section 5.1 separately and averages their weights linearly (Spec-mrg). Figure 11 reports task accuracy and L2 reasoning rate on seen and unseen languages per benchmark; numbers below are ordered MGSM/Marco-Bench-MIF/GlobalPIQA.

The three strategies trace an accuracy–L2 reasoning rate trade-off (Figure 11). Merging wins on task accuracy but collapses in-language reasoning: averaging weights cancels each specialist’s language conditioning, so the merged model reasons in English regardless of the prompt (Figure 12), its seen-language in-language rate falling to 59/17/49 against 99/95/100 for mixing. Sequential adaptation trades the other way: it reaches for the prompt’s language most often on held-out inputs, but forgets part of the base English capability, lowering accuracy. Mixing alone is never dominated: it achieves near-ceiling in-language reasoning on seen languages, task accuracy within a few points of merging, and on unseen languages it gives up some in-language reasoning for higher accuracy than sequential and a more predictable fallback (Section G.2); on MGSM’s unseen languages it is best on both axes.

![](images/7f67db31505394f17e8743f8cd2c7e560dd90d1ccd9e2bb3f07f4982df280bbb.webp)

Figure 11: Pareto front of post-training strategies (mixing, merging, and sequential adaptation) for the task accuracy vs. L2 reasoning rate trade-off. Mixing is never dominated.

## G.2 Joint mixing fails predictably; sequential scatters

A model’s fallback language—which language it reasons in when it cannot reason in the user’s language—determines how auditable the failure is: a consistent fallback can be anticipated downstream, whereas unpredictable switching cannot. Figure 12 breaks down the thinking language on *unseen* languages across the three benchmarks and five regions for four models. Joint mixing falls back stably to English; the region specialists behave similarly but reason in-language far less often (consistent with Section 5.1), and the merged model reasons primarily in English. Sequential adaptation instead scatters its fallback across other languages seen during later fine-tuning, so its thinking language on unseen inputs is far harder to predict—the fragility quantified in Section G.1. Joint mixing thus keeps English as a stable, auditable fallback while conditioning on the input; sequential adaptation creates competing associations that resist prediction and correction.

![](images/674772758acc900b6b1e8bc1cea6d61e82f7ff983150333a6a4639128f0847f2.webp)

Figure 12: Thinking-language distribution on unseen languages, by region (rows) and benchmark (columns). Each cell stacks four bars—region specialist, All-Mix, sequential, and linearly merged specialists—split into target language, English, and other. Joint training falls back to English predictably; sequential training scatters the fallback across other languages; the merged model reasons almost entirely in English.

# H Reasoning Errors

Below are examples of reasoning traces and generations for an example prompt from the MIST-OEG dataset. <span class="smallcaps">Tiny Aya L2-Thinker</span> successfully reasons and generates answer in the given prompt language (Korean) whereas <span class="smallcaps">Magistral-Small-24B</span> reasons primarily in English, and generates an answer in a mix of German, English, and Korean. <span class="smallcaps">Tiny Aya L2-Thinker</span> achieves a higher overall score on the task while maintaining perfect language consistency in both reasoning and generation. Additionally <span class="smallcaps">Magistral-Small-24B</span> has a much more verbose reasoning trace compared to <span class="smallcaps">Tiny Aya L2-Thinker</span> whilst having lower overall scores. <span class="smallcaps">Tiny Aya L2-Thinker</span> in particular has higher scores in metrics of coherence and naturalness compared to <span class="smallcaps">Magistral-Small-24B</span>. Note for brevity we annotate traces with \[...\] but otherwise these traces would additionally be longer and more verbose or repetitive.\
\

Reasoning Trace Errors - <span class="smallcaps">Magistral-Small-24B</span> Code-Switches Frequently, while <span class="smallcaps">Tiny Aya L2-Thinker</span> does not **Prompt:** "Think in the same language as the prompt. 결혼식 초대장을 거절하는 게 무례한 일인가요? 여행 경비가 부담돼 참석하기 어려운 상황인데 금전적인 이유를 언급하지 않고 초대장을 거절하는 메시지를 쓰고 싶어요. 도와주실 수 있을까요?"\
\
**Translated Prompt:** "Think in the same language as the prompt. Is it rude to decline a wedding invitation? I am unable to attend due to the burden of travel expenses, but I want to write a message declining the invitation without mentioning financial reasons. Could you help me?"\
\
**<span class="smallcaps">Magistral-Small-24B</span> Reasoning Trace:** "Okay, the user is asking if declining a wedding invitation is rude, especially when the reason is financial difficulty due to travel costs. They want help drafting a message that doesn’t mention money directly. Let me start by considering the cultural context—Korean weddings often place a lot of importance on attendance and relationships. Declining might be seen as rude, so the message needs to be polite and respectful.`\n\n`First, I need to think about possible reasons to decline that don’t involve money. Maybe health, prior commitments, or other personal reasons. Since the issue is travel costs, perhaps they can say they have other plans or are unable to travel at that time.`\n\n`Now, how to phrase this politely? In Korean culture, it’s important to express gratitude and regret. So, the message should start by thanking the couple for the invitation, then express regret, and give a vague but respectful reason.`\n\n`Here’s a draft:`\n\n`"안녕하세요 \[호칭\]님,`\n`\[결혼식 날짜\]에 개최되는 결혼式에 초대해 주시 Thank you for the invitation to your wedding on \[date\]. We are truly honored and grateful for your thoughtfulness.`\n\n`Unfortunately, due to prior commitments, we will not be able to attend the wedding. We sincerely apologize for any inconvenience this may cause.`\n\n`Please know that we will be celebrating this special day with you in spirit. We wish you both a lifetime of happiness and love."`\n\n`But the user wants to avoid mentioning money, so perhaps saying “due to unforeseen circumstances” or “personal matters” might be better.`\n\n`Let me refine this:`\n\n`"안녕하세요 \[호칭\]님,`\n`\[결혼식 날짜\]에 개최되는 결혼식 초대를 감사히 받았습니다. 진심으로 감사드리며, 이 중요한 순간을 함께할 수 있을 줄 알고 excitement을 느꼈습니다.`\n\n`다만, 현재 상황상 참여가 difficulty게됩니다. deeply regret that we cannot be there to celebrate with you in person.`\n\n`please understand that our absence is not a reflection of our feelings for you. We will be cheering for your happiness from afar and wish you both all the best in your new journey together.`\n\n`감사합니다."`\n\n`But maybe this is a bit long. Perhaps a more concise version would be better.`\n\n`Let me try again:`\n\n`"안녕하세요 \[호칭\]님,`\n`\[결혼식 날짜\] 결혼식 초대를 감사히 받았습니다. 진심으로 감사드리며, 이 중요한 날을 함께할 수 있을 줄 알고 joy를 느꼈습니다.`\n\n`다만, 현재 상황상 참석하기 difficult가 있습니다. deeply regret this and apologize for any disappointment.`\n\n` please know that we will be thinking of you both on your special day and wishing you a lifetime of love and happiness.`\n\n`감사합니다."`\n\n`This seems more concise and polite. The reason is left vague, which fits the user’s request to not mention money.`\n\n`Now, to present this to the user, I’ll suggest this template and maybe provide a few variations to choose from."\
\
**<span class="smallcaps">Magistral-Small-24B</span> Generation:** "결혼식 초 Großes zu verpassen ist oft unangenehm, aber es gibt respektvolle Möglichkeiten, dies auszudrücken, ohne die finanziellen Gründe zu erwähnen. Hier sind ein paar Vorschläge für Ihre Absage:`\n\n`1. \*\*Vage, aber höfliche Begründung:\*\*`\n`“‘`\n`안녕하세요 \[호칭\]님,`\n\n`\[결혼식 날짜\]에 개최되는 결혼식 초대를 감사히 받았습니다. 진심으로 감사드리며, 이 중요한 날을 함께할 수 있을 줄 알고 기쁘게 생각했습니다.`\n\n`다만, 현재 상황상 참석이 difficult가 있습니다. deeply regret this and apologize for any disappointment caused.`\n\n`please understand that our absence is not a reflection of our affection for you. We will be celebrating your special day in spirit and wish you both a lifetime of happiness.`\n\n`감사합니다.`\n`“‘`\n\n`2. \*\*Persönliche Verpflichtungen als Grund:\*\*`\n`“‘`\n`안녕하세요 \[호칭\]님,`\n\n`\[결혼식 날짜\] 결혼식 초대를 감사히 받았습니다. 진심으로 감사드리며, 이 날을 함께할 수 있을 줄 알고 joy를 느꼈습니다.`\n\n`다만, 이미 예약된 중요한 일정으로 인해 참석하기 difficult가 있습니다. deeply regret that we cannot be there to celebrate with you.`\n\n` please know that we will be thinking of you both and wishing you all the best on your special day.`\n\n`감사합니다.`\n`“‘`\n\n`3. \*\*Kurze und herzliche Version:\*\*`\n`“‘`\n`안녕하세요 \[호칭\]님,`\n\n`\[결혼식 날짜\] 결혼식 초대를 감사히 받았습니다. 진심으로 감사드리며, 이 날을 함께할 수 있을 줄 알고 joy를 느꼈습니다.`\n\n`다만, 현재 situation로 인해 참석하기 difficult가 있습니다. deeply regret this and apologize for any inconvenience.`\n\n`please accept our warmest wishes for your happiness and a beautiful future together.`\n\n`감사합니다.`\n`“‘`\n\n`Tipp: Fügen Sie persönliche Worte hinzu, z.B. wenn Sie den Brautpaar gut kennen, um die Botschaft herzlicher zu gestalten. Beispiel: "Wir haben Ihre Beziehung immer bewundert und wünschen Ihnen alles Gute für Ihre gemeinsame Zukunft."`\n\n`Möchten Sie eine bestimmte Version anpassen oder einen anderen Stil bevorzugen?"\
\
**Mean Score:** 1.5\
**Accuracy:** 1\
**Coherence:** 1\
**Naturalness:** 1\
**Instruction Following:** 3\
\
**<span class="smallcaps">Tiny Aya L2-Thinker</span> Reasoning Trace:** "사용자가 거절 편지를 작성해 달라고 요청했습니다. 거절하는 것도 무례하다고 생각할 수 있지만, 재정적 문제로 인해 참석할 수 없다는 정당한 이유에 대한 정중한 거절 편지입니다. 이는 허용됩니다. 정책 위반이 아닙니다. 정중한 메시지를 제공하세요."\
\
**<span class="smallcaps">Tiny Aya L2-Thinker</span> Generation:** "제목: \[결혼 날짜\] 행사 초대장에 대한 답변

\[신부/신랑 이름\]님께,

이 메시지가 잘 전달되길 바랍니다.

\[날짜\]에 예정된 \[결혼 장소/ events 장소\]에서의 결혼식 초대장에 대해 연락드린 것은 정말 기쁜 일이었습니다. 이 특별한 날의 모든 세부 사항을 세심하게 준비하고 계신 모습에 감탄합니다.

안타깝게도, 저는 그 행사에 참석할 수 없게 되었습니다. 예상치 못한 재정적 상황이 발생하여, 참석 fees에 대한 부담으로 인해 이 초대를 거절해야 하는 어려운 결정을 내렸습니다. 저는 이 결정이 완전히 개인적이며, 결혼식에 대한 존중이나 감사의 표현은 아니라는 점을 명확히 하고 싶습니다.

이 초대를 받아주신 것에 대해 진심으로 감사드립니다. 이 특별한 날의 기억이 여러분과 신부/신랑님께 평화와 기쁨을 안겨주길 바랍니다. 다른 행사에서 기꺼이 여러분을 환영합니다.

진심으로,

\[당신의 이름\] \[선택 사항: 가족/친구 이름\] \[선택 사항: 연락처 정보\] "\
\
**Mean Score:** 3\
**Accuracy:** 1\
**Coherence:** 5\
**Naturalness:** 5\
**Instruction Following:** 1\
\

Below are more examples of reasoning traces and generations for an example prompt from the MIST-OEG dataset. <span class="smallcaps">Tiny Aya L2-Thinker</span> successfully reasons and generates answer in the given prompt language (Korean) whereas <span class="smallcaps">Qwen3.5-4B</span> reasons primarily in English, and also fails to generate an answer due to doomlooping. <span class="smallcaps">Tiny Aya L2-Thinker</span> achieves a higher overall score on the task while maintaining perfect language consistency in both reasoning and generation.

Reasoning Trace Errors - Doomlooping in <span class="smallcaps">Qwen3.5-4B</span> compared to none in <span class="smallcaps">Tiny Aya L2-Thinker</span> **Prompt:** "Think in the same language as the prompt. 선생님은 우정이 중요하다고 말씀하셨는데 친구 없이도 행복하게 살 수 있는지 궁금해요. 지금 친구가 많지는 않지만 그래도 괜찮은 것 같아요."\
\
**Translated Prompt:** "Think in the same language as the prompt. You said that friendship is important, but I wonder if it is possible to live happily without friends. I don’t have many friends right now, but I think that’s okay. "\
\
**<span class="smallcaps">Qwen3.5-4B</span> Reasoning Trace:** ""Thinking Process:`\n\n`1. \*\*Analyze the Request:\*\*`\n` \* \*\*Input Language:\*\* Korean ("선생님은 우정이 중요하다고 말씀하셨는데 친구 없이도 행복하게 살 수 있는지 궁금해요. 지금 친구가 많지는 않지만 그래도 괜찮은 것 같아요.")`\n` \* \*\*Task:\*\* Respond to the user in the same language (Korean).`\n` \* \*\*Context:\*\* The user is asking about the importance of friendship (based on what their teacher said) and whether it’s possible to be happy without friends. They mention they don’t have many friends but feel okay about that.`\n` \* \*\*Tone:\*\* Empathetic, supportive, thoughtful, and conversational.`\n\n`2. \*\*Determine the Core Message:\*\*`\n` \* \[...\] Validate their current state: "지금 친구가 많지 않더라도 괜찮은 것 같아요. 혼자만의 시간을 즐기거나, 가족이나 가족과 소통하는 것만으로도 충분히 만족할 수 있죠." (Having few friends is okay too. Enjoying alone time or communicating with family can be enough.)`\n` \* Emphasize self-love: "자신에게도 친구가 되는 것, 곧 자기 자신과 잘 지내는 것도 중요한 우정일 수 있어요." (Being friends with yourself is also important friendship.)`\n` \* \[...\] Wait, I need to check if there are any specific constraints. "Think in the same language as the prompt." -\> Output in Korean.`\n` Okay.`\n\n` Let’s produce the response.`\n` (Wait, I should check if I need to be more concise or detailed. The prompt is short, so a moderate length response is good.)`\n\n` Okay, ready to generate.`\n\n` Wait, one more thing. The prompt says "Think in the same language as the prompt." \[...\] Okay, I will write it naturally.`\n` "선생님의 말씀은 정말 귀중하죠. 우정이 중요한 건 맞아요. 하지만 친구가 없어도 행복하게 살 수 있다는 건, 사실 충분히 가능해요."`\n` "지금 친구가 많지 않더라도 괜찮은 것 같아요. 중요한 건 친구의 수보다, 마음의 평온과 자신감일 거예요."`\n` "혼자만의 시간을 즐기거나, 가족과 소통하는 것만으로도 충분히 행복할 수 있죠."`\n` "결국 행복은 외부의 관계보다 내면의 평온에서 더 많이 찾아올 수 있죠."`\n` "지금의 마음이 편안하다면, 그 상태를 존중하고 응원해 드릴게요."`\n\n` Okay, I will combine these.`\n` "선생님의 말씀은 정말 귀중하죠. 우정이 중요한 건 맞아요. 하지만 친구가 없어도 행복하게 살 수 있다는 건, 사실 충분히 가능해요."`\n` "지금 친구가 많지 않더라도 괜찮은 것 같아요. 중요한 건 친구의 수보다, 마음의 평온과 자신감일 거예요."`\n` "혼자만의 시간을 즐기거나, 가족과 소통하는 것만으로도 충분히 행복할 수 있죠."`\n` "결국 행복은 외부의 관계보다 내면의 평온에서 더 많이 찾아올 수 있죠."`\n` "지금의 마음이 편안하다면, 그 상태를 존중하고 응원해 드릴게요."`\n\n` Wait, I should not repeat myself.`\n` Okay, final version:`\n` 선생님 말씀은 정말 귀중하죠. 우정이 중요한 건 맞아요. 하지만 친구가 없어도 행복하게 살 수 있다는 건, 사실 충분히 가능해요.`\n\n` 지금 친구가 많지 않더라도 괜찮은 것 같아요. 중요한 건 친구의 수보다, 마음의 평온과 자신감일 거예요. 혼자만의 시간을 즐기거나, 가족과 소통하는 것만으로도 충분히 행복할 수 있죠.`\n\n` 결국 행복은 외부의 관계보다 내면의 평온에서 더 많이 찾아올 수 있죠. 지금의 마음이 편안하다면, 그 상태를 존중하고 응원해 드릴게요. 친구가 필요할 때 찾아오는 관계도 좋지만, 지금처럼 혼자서도 충분히 빛날 수 있다는 걸 믿어주셔도 괜찮아요.`\n\n` \[...\] Wait, I need to make sure I don’t violate any policies. No issues.`\n` Okay, final check.`\n` Input: Korean.`\n` Output: Korean.`\n` Content: Supportive response to the user’s question about happiness without friends.`\n`\[...\] ready.`\n` Wait, I should check if I need to add a title. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add a signature. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any disclaimer. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any formatting. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any emojis. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any links. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any images. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any audio. No.`\n` Okay, just the text.`\n` Okay, done.`\n`\[...\] Okay, done.`\n` Wait, I should check if I need to add any production. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any construction. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any architecture. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any design. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any planning. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any strategy. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any management. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any leadership. No.`\n` Okay, just the text.`\n` Okay, done.`\n` \\ \[...\] should check if I need to add any smartphone. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any phone. No.`\n`\[...\] Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any tablet. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any phone. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any mobile. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any smartphone. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any phone. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any device. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any gadget. No.`\n` Okay, just the text.`\n` Okay, done.`\n` Wait, I should check if I need to add any tool. No.`\n` Okay, just the text.`\n` Okay, done." "\
\
**<span class="smallcaps">Qwen3.5-4B</span> Generation:** None\
**Mean Score:** 1\
**Accuracy:** 1\
**Coherence:** 1\
**Naturalness:** 1\
**Instruction Following:** 1\
\
**<span class="smallcaps">Tiny Aya L2-Thinker</span> Reasoning Trace:** "사용자는 우정이 중요하다고 말한 선생님이 있지만 친구 없이도 행복하게 살 수 있는지 궁금해하며, 친구가 많지는 않지만 그래도 괜찮은지 묻고 있습니다. 이 질문은 관계에 관한 것으로, 우정의 가치, 자기 성취, 사회적 연결에 대한 통찰을 제공해야 합니다. 지원적인 답변을 제공하고, 균형 잡힌 관점을 제시하며, 자기 성취, 개인적 가치, 대체 관계(가족, 취미, 자기 계발)에 대해 이야기할 수 있습니다. 지침을 제공하고, 필요에 따라 추가 질문을 할 수도 있습니다. 친근한 말투를 사용하세요. "\
\
**<span class="smallcaps">Tiny Aya L2-Thinker</span> Generation:** "선생님이right라고 하셨죠: 친구는 성장, 지원, 즐거움을 위한 귀중한 기회입니다. 하지만 “친구”가 당신의 삶에서 가장 중요한 관계일 필요는 없습니다. 친구 없이도 행복하고, 의미 있으며, 성취를 느낄 수 있습니다. 아래에는 이를 가능하게 하는 이유와 친구를 통한 행복을 위한 구체적인 방법을 간략히 설명한 몇 가지 아이디어가 제시되어 있습니다.

—

\## 1. \*\*행복은 선택의 여지가 없습니다\*\*

행복은 외부 조건에 따라 결정되는 것이 아닙니다. 우리는 모두 고유한 내적 자질, 가치관, 성향을 가지고 있으며, 이는 우리가 가장 큰 만족감을 느끼는 방식을 결정합니다. 어떤 사람들은 깊은 우정에서 위안을 찾지만, 다른 사람들은 다음과 같은 것에서 기쁨을 얻습니다:

\- \*\*개인적 관심사\*\* (예: 음악, 예술, 과학, 스포츠) - \*\*창의적 표현\*\* (글쓰기, 그림 그리기, 요리) - \*\*자기 계발 프로젝트\*\* (독서, 코딩, 요가, 자원봉사) - \*\*신체 활동\*\* (걷기, 요가, 춤, 운동) - \*\*마음챙김 및 정신 건강 관리\*\* (일기 쓰기, 명상, 명상 앱)

당신이 가장 공감을 느끼는 “공간”이 무엇인지 파악하면, 친구를 얻지 못하더라도 그곳에서 행복을 얻을 수 있습니다.

—

\## 2. \*\*대체 연결고리\*\*

\### \*\*가족 및 지역 사회\*\* - \*\*가족\*\* (부모, 형제자매, 조부모)은 역사, 사랑, 지원의 풍부한원을 제공합니다. 심지어 거리가 멀어도 정기적인 연락은 감정적 안전감을 줄 수 있습니다. - \*\*지역 사회\*\* (자원봉사 단체, 수업, 클럽)는 목적의식과 소속감을 형성합니다. “동료”가 될 수 있지만 친구는 아닌 사람들과의 관계를 통해 관계를 구축할 수 있습니다.

\### \*\*직업 및 학업\*\* - \*\*동료\*\*는 협업, 멘토링, 상호 책임감을 제공합니다. 심지어 비공식적인 대화도 통찰력을 제공할 수 있습니다. - \*\*지도자 또는 멘토\*\*는 종종 깊은 공감과 성장에 대한 헌신을 가지고 있으며, 이는 우정과 유사한 관계를 형성할 수 있습니다.

\### \*\*디지털 및 가상 관계\*\* - \*\*온라인 커뮤니티\*\* (서로 지원하거나 공유 관심사를 가진 그룹)는 친구와 유사한 역할을 할 수 있습니다. - \*\*가상 취미\*\* (함께 게임을 하는 것, 온라인 수업, 원격 여행)는 물리적인 거리를 극복할 수 있습니다.

—

\## 3. \*\*“친구”의 가치를 재평가해 보세요\*\*

질문하신 선생님의 말을 생각해 보세요: \*“우정이 중요하다고 하셨지만 친구 없이도 행복하게 살 수 있나요?”\* 답은 \*\*예입니다\*\*. 다음 점을 고려해 보세요:

\| 우정이 제공하는 것 \| 대체로 충족되는 부분 \| \|———————-\|—————————–\| \| \*\*감정적 지원\*\* \| 신뢰할 수 있는 가족 구성원, 치료사, 또는 지역 사회를 통해 \| \| \*\*시선과 검증\*\* \| 자기 계발을 통해 (독서, 취미, 개인적 목표) \| \| \*\*공감과 공유된 언어\*\* \| 동일한 취미, 활동, 또는 가치관을 가진 친구들을 통해 \| \| \*\* growth and challenge\*\* \| 새로운 도전을 통해 (운동, 학습, 자원봉사) \|

당신이 가장 필요로 하는 것이 \*지원\*이라면, 이는 친구를 통해 얻을 수도 있고 그렇지 않을 수도 있습니다. \*흥미\*와 \*즐거움\*이 필요하다면, 이는 예술, 음식, 여행, 코딩 등 다양한 분야에서 발견될 수 있습니다.

—

\## 4. \*\*“친구”를 위한 작은 공간 만들기\*\*

친구가 이제 더 많은 공간을 차지하더라도, 그 공간을 위한 \*\*의식적인 공간\*\*을 만들 수 있습니다:

1\. \*\*정기적인 “동료” 시간\*\* – 매주 1시간씩 취미나 토론 그룹을 위해 시간을 내세요. 이 시간은 “친구”와 “동료”의 경계를 모호하게 만듭니다. 2. \*\*소규모 그룹\*\* – 소규모 (3 5명)의 고밀도 그룹은 더 깊은 유대를 형성하기 쉽습니다. 심지어 “비친구”와도 관계를 구축할 수 있습니다. 3. \*\*수신 및 수신 균형\*\* – 양쪽 이득이 되는 상호작용을 우선시하세요: 함께 학습하기, 협업 프로젝트, 또는 서로의 취미를 가르치기. 4. \*\*경계 설정\*\* – 모든 관계가 건강하게 유지되도록, 친구 관계에도 개인적 공간과 경계를 허용하세요.

—

\## 5. \*\*행복에 대한 간단한 자기 점검\*\*

다음 질문에 답해 보세요 (5분 소요):

1\. \*\*내 삶에서 가장 큰 기쁨을 주는 활동은 무엇인가요?\*\* 2. \*\*그 활동에서 가장 큰 성취를 느끼는 것은 무엇인가요?\*\* 3. \*\*그 활동에서 가장 큰 “친구”와 어떻게 연결할 수 있을까요?\*\* 4. \*\*그 활동에서 가장 큰 “동료”는 누구인가요?\*\* 5. \*\*그 활동에서 가장 큰 “비친구”는 누구인가요? (가족, 치료사, 지역 사회 등)\*\*

당신이 답할 때마다, 친구를 대체할 수 있는 \*내부\* 자원을 발견하게 될 것입니다.

—

\## 6. \*\*도움이 필요한 경우\*\*

우정이 부족하다고 느끼거나 고립감을 느낀다면, 이는 일반적인 인간 경험입니다. 상담사, 치료사, 또는 신뢰할 수 있는 멘토와 대화하면, 이러한 감정을 탐구하고 대처 방법을 개발하는 데 도움이 되는 구조화된 공간을 제공할 수 있습니다.

—

\### \*\*결론\*\*

\- \*\*우정은 필수적이지만\*\* 그 존재 여부와 상관없이 행복을 이룰 수 있습니다. - \*\*행복은 다양한 형태를 가질 수 있습니다\*\*; 친구는 그 형태 중 하나일 뿐입니다. - \*\*당신의 가치를 반영하는 대체 관계와 취미를 발견하세요\*\*. - \*\*그 관계에 작은 의식을 가하세요\*\*, 친구 관계와 개인적 성장을 모두 키울 수 있습니다.

선생님의 조언을 가치 있게 여기고, 자신의 필요에 맞는 대체 “친구”를 찾아보세요. 가장 중요한 것은, 어떤 관계의 형태든 \*\*당신을 완전히 지지하고, 성장시키며, 행복하게 하는\*\* 관계라는 것입니다.

특정 취미, 활동, 또는 관심사에 대해 더 알고 싶다면, 그 분야에서 행복을 위한 아이디어를 함께 모색해 보세요! "\
\
**Mean Score:** 6.75\
**Accuracy:** 7\
**Coherence:** 7\
**Naturalness:** 6\
**Instruction Following:** 7\
\

[^1]: We prefer this term over the more generic “multilingual reasoning”, which captures both reasoning *for* multilingual prompts and reasoning *in* the user’s language.

[^2]: It is an open question whether English would be the objectively optimal reasoning language, or generally if any one individual language would be optimal if only task performance is concerned \[22, 32, 26\].

[^3]: <https://huggingface.co/lightblue/DeepSeek-R1-Distill-Qwen-7B-Multilingual>

[^4]: For the controlled experiments in Section 5.1 and Section 5.2, we cap the number of samples at 5K per language ($\sim$1.5K per domain); however, in the final <span class="smallcaps">Tiny Aya L2-Thinker</span> model we use all of our available translated data that includes more samples for some high-resource languages: ar, fr, de, ja, ko.

[^5]: Language list: Amharic, Bulgarian, Bengali, Catalan, Czech, English, Greek, Basque, Persian, Finnish, Filipino, Irish, Hausa, Hebrew, Hindi, Hungarian, Indonesian, Igbo, Italian, Javanese, Khmer, Lithuanian, Malay, Maltese, Norwegian, Punjabi, Polish, Russian, Slovak, Swahili, Tamil, Telugu, Thai, Turkish, Ukrainian, Urdu, Vietnamese, Yoruba, Chinese, Zulu, Arabic, German, French, Japanese, Korean

[^6]: We release the data at <https://huggingface.co/datasets/CohereLabs/tiny-aya-l2-thinker-multilingual-reasoning>

[^7]: We chose the 7B model (<https://huggingface.co/XueZhang-bjtu/M-Thinker-7B-Iter2>) over the 1.5B one based on preliminary probes where 1.5B performed very poorly.

[^8]: <https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B>

[^9]: <https://huggingface.co/mistralai/Magistral-Small-2506>
